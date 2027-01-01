//! A model's chat settings: defaults of atse/chat.py (QWEN3_PROFILE, PLAIN_PROFILE) with the file's own atse_chat.json over them.

use serde_json::{json, Map, Value};

use crate::{Error, Result};

const FORMAT: &str = "atse-chat/1";

fn thinking_profile() -> Value {
    json!({
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "thinking": {
            "supported": true, "default": true, "start": "<think>", "end": "</think>", "template_switch": "enable_thinking",
            "force_close": "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n"
        },
        "effort": {"levels": {"low": {"think_budget": 512}, "medium": {"think_budget": 2048}, "high": {"think_budget": 8192}}},
        "sampling": {
            "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
            "non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
            "presence_penalty": 0.0
        }
    })
}

fn plain_profile() -> Value {
    json!({
        "stop": [],
        "thinking": {"supported": false, "default": false},
        "sampling": {"non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}, "presence_penalty": 0.0}
    })
}

fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                merge(b.entry(k).or_insert(Value::Null), v);
            }
        }
        (b, o) => *b = o,
    }
}

/// `template`: the chat template; `own`: the model file's atse_chat.json.
pub fn read(template: &str, own: Option<&[u8]>) -> Result<Value> {
    let mut p = if template.contains("enable_thinking") { thinking_profile() } else { plain_profile() };
    if let Some(bytes) = own {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| Error::engine(format!("atse_chat.json: {e}")))?;
        if v.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(Error::engine(format!("atse_chat.json: format {:?}, expected {FORMAT:?}", v.get("format"))));
        }
        merge(&mut p, v);
    }
    Ok(p)
}

/// The text of the model's chat template: chat_template.jinja, else tokenizer_config.json (a text, or a list of named ones).
pub fn template(file: Option<Vec<u8>>, tokenizer_config: &Map<String, Value>) -> Option<String> {
    if let Some(f) = file {
        return String::from_utf8(f).ok();
    }
    match tokenizer_config.get("chat_template")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => {
            let t = a.iter().find(|t| t.get("name").and_then(Value::as_str) == Some("default"))?;
            t.get("template")?.as_str().map(str::to_string)
        }
        _ => None,
    }
}
