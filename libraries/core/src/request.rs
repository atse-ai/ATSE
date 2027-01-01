//! One request: the JSON of OpenAI's chat completions, plus `prompt` (raw text, no chat template) and the thinking controls.
//! Unknown fields are refused: a misspelled setting must not be ignored silently.

use serde::Deserialize;
use serde_json::Value;

use atse_runtime::Sampling;

use crate::{Error, Result};

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    /// The conversation: {"role": "user", "content": "..."}; `content` may be a list of {"type": "text", "text": "..."}.
    pub messages: Vec<Value>,
    /// Instead of `messages`: text the model continues as it is.
    pub prompt: Option<String>,
    /// Given to the chat template as they are; the model's calls come back as text.
    pub tools: Option<Value>,
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
    /// The answer ends before any of these texts.
    pub stop: Option<Stop>,
    /// Let the model think first (models that can); default: the model's own.
    pub thinking: Option<bool>,
    /// Tokens it may think; default 1024, -1 = no limit.
    pub thinking_budget: Option<i64>,
    /// "none", or one of the model's levels ("low", "medium", "high").
    pub reasoning_effort: Option<String>,
    /// {"type": "json_object"}, with "schema" if wanted, or {"type": "json_schema", "json_schema": {"schema": ...}}.
    pub response_format: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Request {
    pub fn from_json(text: &str) -> Result<Request> {
        serde_json::from_str(text).map_err(|e| Error::invalid(format!("request: {e}")))
    }

    /// The messages as the template reads them: text only. A picture is refused, not dropped: the model would answer about
    /// something it never saw.
    pub(crate) fn texts(&self) -> Result<Vec<Value>> {
        if self.messages.is_empty() {
            return Err(Error::invalid("the request needs 'messages' or 'prompt'"));
        }
        let mut out = Vec::with_capacity(self.messages.len());
        for (i, m) in self.messages.iter().enumerate() {
            let mut m = m.as_object().cloned().ok_or_else(|| Error::invalid(format!("messages[{i}] is not an object")))?;
            if !m.get("role").is_some_and(|r| r.as_str().is_some_and(|r| !r.is_empty())) {
                return Err(Error::invalid(format!("messages[{i}] needs a 'role'")));
            }
            let text = match m.get("content") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => {
                    let mut s = String::new();
                    for p in parts {
                        match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                            (Some("text" | "input_text"), Some(t)) => s.push_str(t),
                            (kind, _) => {
                                return Err(Error::invalid(format!("messages[{i}]: part {kind:?} is not supported, only text")))
                            }
                        }
                    }
                    s
                }
                Some(_) => return Err(Error::invalid(format!("messages[{i}]: 'content' must be text"))),
            };
            m.insert("content".into(), Value::String(text));
            out.push(Value::Object(m));
        }
        Ok(out)
    }

    /// (thinking on, budget in tokens or None = unlimited)
    pub(crate) fn thinking(&self, profile: &Value) -> Result<(bool, Option<usize>)> {
        let th = &profile["thinking"];
        if self.prompt.is_some() || th["supported"].as_bool() != Some(true) {
            if self.thinking == Some(true) {
                return Err(Error::invalid("this model, or a raw 'prompt', has no thinking mode"));
            }
            return Ok((false, None));
        }
        let mut on = self.thinking.unwrap_or(th["default"].as_bool().unwrap_or(true));
        let mut budget = Some(1024);
        match self.reasoning_effort.as_deref() {
            None => {}
            Some("none") => on = false,
            Some(name) => {
                let level = profile["effort"]["levels"].get(name)
                    .ok_or_else(|| Error::invalid(format!("reasoning_effort {name:?} is not one of this model's levels")))?;
                budget = level["think_budget"].as_u64().map(|b| b as usize).or(budget);
            }
        }
        match self.thinking_budget {
            None => {}
            Some(0) => on = false,
            Some(b) => budget = usize::try_from(b).ok(),
        }
        Ok((on, if on { budget } else { None }))
    }

    /// The request's values over the model's recommended ones.
    pub(crate) fn sampling(&self, profile: &Value, thinking: bool, seed: u64) -> Result<Sampling> {
        let d = &profile["sampling"][if thinking { "thinking" } else { "non_thinking" }];
        let pick = |name: &str, given: Option<f32>, default: f32, lo: f32, hi: f32| {
            let v = given.or(d[name].as_f64().map(|x| x as f32)).unwrap_or(default);
            if (lo..=hi).contains(&v) { Ok(v) } else { Err(Error::invalid(format!("{name} must be from {lo} to {hi}"))) }
        };
        let temperature = pick("temperature", self.temperature, 0.7, 0.0, 100.0)?;
        let top_p = pick("top_p", self.top_p, 1.0, 0.0, 1.0)?;
        let min_p = pick("min_p", self.min_p, 0.0, 0.0, 1.0)?;
        let presence = self.presence_penalty.or(profile["sampling"]["presence_penalty"].as_f64().map(|x| x as f32)).unwrap_or(0.0);
        if !presence.is_finite() {
            return Err(Error::invalid("presence_penalty must be a number"));
        }
        Ok(Sampling::Nucleus {
            temperature,
            top_k: self.top_k.or(d["top_k"].as_u64().map(|x| x as usize)).unwrap_or(0),
            top_p: if top_p == 0.0 { 1.0 } else { top_p },
            min_p,
            presence_penalty: presence,
            seed: self.seed.unwrap_or(seed),
        })
    }

    /// The JSON schema the answer must follow; None = free text.
    pub(crate) fn schema(&self) -> Result<Option<String>> {
        let Some(f) = &self.response_format else { return Ok(None) };
        let schema = match f["type"].as_str() {
            Some("text") => return Ok(None),
            Some("json_object") if f["schema"].is_null() => return Ok(Some(r#"{"type":"object"}"#.into())),
            Some("json_object") => &f["schema"],
            Some("json_schema") => &f["json_schema"]["schema"],
            _ => return Err(Error::invalid("response_format must have the type text, json_object or json_schema")),
        };
        if schema.is_object() { Ok(Some(schema.to_string())) } else { Err(Error::invalid("response_format: the schema must be an object")) }
    }

    pub(crate) fn stops(&self) -> Vec<String> {
        let all = match &self.stop {
            None => return Vec::new(),
            Some(Stop::One(s)) => std::slice::from_ref(s),
            Some(Stop::Many(v)) => v,
        };
        all.iter().filter(|s| !s.is_empty()).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_openai_requests_and_refuses_typos() {
        let r = Request::from_json(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],
                                       "max_completion_tokens":5,"stop":"x"}"#).unwrap();
        assert_eq!(r.texts().unwrap()[0]["content"], "ab");
        assert_eq!((r.max_tokens, r.stops()), (Some(5), vec!["x".to_string()]));
        assert!(Request::from_json(r#"{"max_token":5}"#).is_err());
        let image = Request::from_json(r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#).unwrap();
        assert!(image.texts().is_err());
    }
}
