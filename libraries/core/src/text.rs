//! The chat template, and sorting generated tokens into thinking and answer text (python/atse_local/server/protocol.py).

use minijinja::{value::Kwargs, Environment, ErrorKind, Value as JValue};
use serde::Serialize;
use serde_json::Value;

use crate::{Error, Result};

// ---------------------------------------------------------------------------------------------------- template
pub struct Template {
    env: Environment<'static>,
    switch: Option<String>,
    bos: String,
}

/// JSON as Python's json.dumps(ensure_ascii=False) writes it: the models were trained on tool lists in that spacing.
struct Python;

impl serde_json::ser::Formatter for Python {
    fn begin_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn tojson(v: JValue, kwargs: Kwargs) -> std::result::Result<String, minijinja::Error> {
    let bad = |e: serde_json::Error| minijinja::Error::new(ErrorKind::BadSerialization, e.to_string());
    let indent: Option<usize> = kwargs.get("indent")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let mut out = Vec::new();
    match indent {
        Some(n) => {
            let pad = " ".repeat(n.min(16));
            v.serialize(&mut serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes())))
        }
        None => v.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Python)),
    }
    .map_err(bad)?;
    Ok(String::from_utf8(out).expect("serde_json writes UTF-8"))
}

/// `{% generation %}` / `{% endgeneration %}` mark text for training and print nothing.
fn without_generation_marks(src: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(src.len()), src);
    while let Some(i) = rest.find("{%") {
        let Some(end) = rest[i..].find("%}").map(|e| i + e + 2) else { break };
        let word = rest[i + 2..end - 2].trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..i]);
        if word != "generation" && word != "endgeneration" {
            out.push_str(&rest[i..end]);
        }
        rest = &rest[end..];
    }
    out + rest
}

impl Template {
    /// `switch`: the template's variable that turns thinking on.
    pub fn new(src: &str, bos: String, switch: Option<String>) -> Result<Template> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |m: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, m))
        });
        env.add_template_owned("chat", without_generation_marks(src)).map_err(|e| Error::engine(format!("chat template: {e:#}")))?;
        Ok(Template { env, switch, bos })
    }

    pub fn render(&self, messages: &[Value], tools: Option<&Value>, thinking: bool) -> Result<String> {
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), messages.into());
        ctx.insert("add_generation_prompt".into(), true.into());
        ctx.insert("bos_token".into(), self.bos.clone().into());
        if let Some(t) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
            ctx.insert("tools".into(), t.clone());
        }
        if let Some(s) = &self.switch {
            ctx.insert(s.clone(), thinking.into());
        }
        let t = self.env.get_template("chat").expect("added in new");
        t.render(JValue::from_serialize(&ctx)).map_err(|e| Error::invalid(format!("chat template: {e:#}")))
    }
}

// ---------------------------------------------------------------------------------------------------- tokens -> text
/// Token ids -> pieces of text, never half a character (vLLM's prefix / read offsets).
#[derive(Default)]
struct Decoder {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Decoder {
    fn new_text(&self, decode: &dyn Fn(&[u32]) -> String) -> Option<String> {
        let (old, new) = (decode(&self.ids[self.prefix..self.read]), decode(&self.ids[self.prefix..]));
        // by characters: the last one of `old` may have been incomplete and differ in `new`
        let n = old.chars().count();
        (new.chars().count() > n).then(|| new.chars().skip(n).collect())
    }

    fn push(&mut self, tok: u32, decode: &dyn Fn(&[u32]) -> String) -> String {
        self.ids.push(tok);
        match self.new_text(decode) {
            Some(t) if !t.ends_with('\u{fffd}') => {
                (self.prefix, self.read) = (self.read, self.ids.len());
                t
            }
            _ => String::new(),
        }
    }

    fn flush(&mut self, decode: &dyn Fn(&[u32]) -> String) -> String {
        let t = self.new_text(decode).unwrap_or_default();
        *self = Decoder::default();
        t
    }
}

/// The ids the splitter needs to know.
#[derive(Clone, Default)]
pub struct Marks {
    pub stop: Vec<u32>,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
}

pub struct Splitter {
    dec: Decoder,
    thinking: bool,
    /// a part starts without blank lines
    started: [bool; 2],
    stops: Vec<String>,
    /// answer text not given out yet: it may be the beginning of a stop text
    held: String,
    pub stopped: bool,
}

/// (thinking, text)
pub type Out = (bool, String);

impl Splitter {
    /// `in_think`: the prompt opened the thinking block already.
    pub fn new(in_think: bool, stops: Vec<String>) -> Splitter {
        Splitter { dec: Decoder::default(), thinking: in_think, started: [false; 2], stops, held: String::new(), stopped: false }
    }

    fn add(&mut self, text: String, out: &mut Vec<Out>) {
        let started = &mut self.started[self.thinking as usize];
        let text = if *started { text } else { text.trim_start().to_string() };
        if text.is_empty() {
            return;
        }
        *started = true;
        if self.thinking {
            out.push((true, text));
            return;
        }
        self.held += &text;
        if let Some(i) = self.stops.iter().filter_map(|s| self.held.find(s)).min() {
            self.held.truncate(i);
            self.stopped = true;
        }
        // hold back the longest end that could still become a stop text
        let keep = if self.stopped { 0 } else {
            self.stops.iter().flat_map(|s| s.char_indices().skip(1).map(move |(i, _)| &s[..i]))
                .filter(|start| self.held.ends_with(start)).map(str::len).max().unwrap_or(0)
        };
        let ready: String = self.held.drain(..self.held.len() - keep).collect();
        if !ready.is_empty() {
            out.push((false, ready));
        }
    }

    fn switch(&mut self, thinking: bool, decode: &dyn Fn(&[u32]) -> String, out: &mut Vec<Out>) {
        if self.thinking != thinking {
            let rest = self.dec.flush(decode);
            self.add(rest, out);
            self.thinking = thinking;
        }
    }

    /// One generated token. `forced`: the engine's own closing text after the thinking budget, which is not shown.
    pub fn push(&mut self, tok: u32, forced: bool, marks: &Marks, decode: &dyn Fn(&[u32]) -> String, out: &mut Vec<Out>) {
        if self.stopped || marks.stop.contains(&tok) {
            return;
        }
        if Some(tok) == marks.think_start {
            self.switch(true, decode, out);
        } else if Some(tok) == marks.think_end {
            self.switch(false, decode, out);
        } else if !forced {
            let t = self.dec.push(tok, decode);
            self.add(t, out);
        }
    }

    pub fn finish(&mut self, decode: &dyn Fn(&[u32]) -> String, out: &mut Vec<Out>) {
        if !self.stopped {
            let rest = self.dec.flush(decode);
            self.add(rest, out);
            if !self.held.is_empty() {
                out.push((false, std::mem::take(&mut self.held)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// one token = one byte
    fn bytes(ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().map(|&i| i as u8).collect::<Vec<_>>()).into_owned()
    }

    fn run(text: &str, in_think: bool, stops: &[&str]) -> (String, String, bool) {
        let marks = Marks { stop: vec![0], think_start: Some(1), think_end: Some(2) };
        let mut s = Splitter::new(in_think, stops.iter().map(|s| s.to_string()).collect());
        let mut out = Vec::new();
        for b in text.bytes() {
            s.push(b as u32, false, &marks, &bytes, &mut out);
        }
        s.finish(&bytes, &mut out);
        let part = |t: bool| out.iter().filter(|o| o.0 == t).map(|o| o.1.as_str()).collect::<String>();
        (part(true), part(false), s.stopped)
    }

    #[test]
    fn splits_thinking_characters_and_stops() {
        assert_eq!(run("\nwhy\u{2}\n\n¿Añò €?", true, &[]), ("why".into(), "¿Añò €?".into(), false));
        assert_eq!(run("one END two", false, &["END"]), (String::new(), "one ".into(), true));
        assert_eq!(run("one EN", false, &["END"]), (String::new(), "one EN".into(), false));
    }

    #[test]
    fn renders_like_jinja2() {
        let t = Template::new("{%- generation -%}{{ bos_token }}{% endgeneration %}{% for m in messages %}\n{{ m.role.upper() }}: {{ m.content.strip() }}\n\
                               {% endfor %}\n{% if tools %}{{ tools | tojson }}{% endif %}{% if enable_thinking %}T{% endif %}",
                              "B".into(), Some("enable_thinking".into())).unwrap();
        let msgs = [serde_json::json!({"role": "user", "content": " <é> "})];
        let tools = serde_json::json!([{"name": "f", "a": [1, 2]}]);
        assert_eq!(t.render(&msgs, Some(&tools), true).unwrap(), "BUSER: <é>\n[{\"name\": \"f\", \"a\": [1, 2]}]T");
    }
}
