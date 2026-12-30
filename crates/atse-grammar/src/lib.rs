//! Answers that must follow a JSON schema (2026-12-20): before each token, the tokens that can still lead to a valid answer.
//! The grammar work is llguidance's; this crate gives it the model's vocabulary and fits it to the engine's samplers
//! ([`atse_runtime::TokenConstraint`]).

use std::collections::HashMap;
use std::sync::Arc;

use atse_runtime::TokenConstraint;
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};

/// The compiler of one model's schemas: holds its vocabulary as bytes.
pub struct Grammars {
    factory: ParserFactory,
}

impl Grammars {
    /// `tokenizer`: the model's tokenizer.json; `vocab`: size of its output layer; `stop`: tokens that end an answer.
    pub fn new(tokenizer: &str, vocab: usize, stop: &[u32]) -> Result<Grammars, String> {
        let words = token_bytes(tokenizer, vocab)?;
        let stop: Vec<u32> = stop.iter().copied().filter(|&t| (t as usize) < vocab).collect();
        let first = *stop.first().ok_or("the model names no token that ends an answer")?;
        let trie = TokTrie::from(&TokRxInfo::new(vocab as u32, first), &words).with_eos_tokens(&stop);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        factory.quiet();
        Ok(Grammars { factory })
    }

    /// An answer that follows `schema` (JSON text), written on one line. Parts of a schema that cannot be enforced are left out
    /// of the check; a schema that makes no sense is an error.
    pub fn schema(&self, schema: &str) -> Result<JsonAnswer, String> {
        let mut schema: Value = serde_json::from_str(schema).map_err(|e| format!("not JSON: {e}"))?;
        let top = schema.as_object_mut().ok_or("a schema must be an object")?;
        // fixed separators: with free white space a model can write empty lines for ever
        let style = json!({"whitespace_flexible": false, "item_separator": ", ", "key_separator": ": ", "lenient": true});
        top.insert("x-guidance".into(), style);
        let parser = self.factory.create_parser(TopLevelGrammar::from_json_schema(schema)).map_err(|e| e.to_string())?;
        let mut m = Matcher::new(Ok(parser));
        m.compute_mask().map_err(|e| e.to_string())?; // a schema nothing can satisfy fails here, not in the answer
        Ok(JsonAnswer(m))
    }
}

pub struct JsonAnswer(Matcher);

impl TokenConstraint for JsonAnswer {
    fn allowed(&mut self) -> Result<Vec<u32>, String> {
        Ok(self.0.compute_mask_or_eos().map_err(|e| e.to_string())?.as_slice().to_vec())
    }

    fn took(&mut self, token: u32) -> Result<(), String> {
        if self.0.is_stopped() {
            return Ok(());
        }
        self.0.consume_token(token).map_err(|e| e.to_string())
    }

    fn forced(&mut self) -> Vec<u32> {
        // on a copy: the parser goes ahead over the forced text, and the real one must stay at the answer's last token
        let mut m = self.0.deep_clone();
        let bytes = m.compute_ff_bytes();
        let Some(env) = self.0.tok_env().ok().filter(|_| !bytes.is_empty()) else { return Vec::new() };
        let trie = env.tok_trie();
        let mut t = trie.greedy_tokenize(&bytes);
        // a space at the end mostly belongs to the next word's token
        if t.len() > 1 && t.last().is_some_and(|&x| trie.token(x).iter().all(u8::is_ascii_whitespace)) {
            t.pop();
        }
        t
    }

    fn fits(&mut self, tokens: &[u32]) -> usize {
        self.0.validate_tokens(tokens).unwrap_or(0)
    }
}

/// The bytes each token id stands for. Added tokens (chat and thinking marks) get the marker that keeps them out of any text.
fn token_bytes(tokenizer: &str, vocab: usize) -> Result<Vec<Vec<u8>>, String> {
    let t: Value = serde_json::from_str(tokenizer).map_err(|e| format!("tokenizer.json: {e}"))?;
    let byte_level = t["decoder"].to_string().contains("\"ByteLevel\"");
    let table = byte_table();
    let text = |s: &str| -> Vec<u8> {
        if byte_level {
            return s.chars().flat_map(|c| table.get(&c).map_or_else(|| c.to_string().into_bytes(), |&b| vec![b])).collect();
        }
        let hex = s.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'));
        if let Some(b) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            return vec![b];
        }
        s.replace('\u{2581}', " ").into_bytes()
    };
    let mut out = vec![Vec::new(); vocab];
    let mut put = |id: u64, b: Vec<u8>| {
        if let Some(x) = out.get_mut(id as usize) {
            *x = b;
        }
    };
    match &t["model"]["vocab"] {
        Value::Object(m) => m.iter().for_each(|(s, id)| put(id.as_u64().unwrap_or(u64::MAX), text(s))),
        Value::Array(a) => a.iter().enumerate().for_each(|(i, x)| put(i as u64, text(x[0].as_str().unwrap_or_default()))),
        _ => return Err("tokenizer.json has no vocabulary".into()),
    }
    for a in t["added_tokens"].as_array().into_iter().flatten() {
        let mut b = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        b.extend(a["content"].as_str().unwrap_or_default().as_bytes());
        put(a["id"].as_u64().unwrap_or(u64::MAX), b);
    }
    Ok(out)
}

/// GPT-2's byte-level alphabet: the character that stands for each byte, reversed.
fn byte_table() -> HashMap<char, u8> {
    let plain = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    let mut next = 256;
    (0..256u32)
        .map(|b| {
            let c = if plain(b) {
                b
            } else {
                next += 1;
                next - 1
            };
            (char::from_u32(c).expect("below the surrogates"), b as u8)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 256 single bytes (byte-level letters), two longer tokens, the end and a thinking mark.
    fn grammars() -> Grammars {
        let mut vocab: serde_json::Map<String, Value> =
            byte_table().into_iter().map(|(c, b)| (c.to_string(), json!(b))).collect();
        vocab.insert("\"city".into(), json!(256));
        vocab.insert("\u{120}12".into(), json!(257));
        let t = json!({"model": {"vocab": vocab}, "decoder": {"type": "ByteLevel"},
                       "added_tokens": [{"id": 258, "content": "<end>"}, {"id": 259, "content": "</think>"}]});
        Grammars::new(&t.to_string(), 270, &[258]).unwrap()
    }

    fn can(a: &mut JsonAnswer, t: u32) -> bool {
        a.allowed().unwrap().get(t as usize / 32).is_some_and(|w| w >> (t % 32) & 1 == 1)
    }

    #[test]
    fn only_tokens_that_fit_the_schema_are_allowed() {
        let g = grammars();
        let mut a = g
            .schema(
                r#"{"type":"object","properties":{"city":{"type":"string"},"people":{"type":"integer"}},
                    "required":["city","people"],"additionalProperties":false}"#,
            )
            .unwrap();
        assert!(can(&mut a, b'{' as u32) && !can(&mut a, b'H' as u32) && !can(&mut a, 258));
        let text = r#"{"city": "León", "people": 12}"#.as_bytes();
        for (i, &b) in text.iter().enumerate() {
            assert!(can(&mut a, b as u32), "byte {i} of the answer");
            assert!(!can(&mut a, 259) && !can(&mut a, 265));
            a.took(b as u32).unwrap();
        }
        assert!(can(&mut a, 258) && !can(&mut a, b' ' as u32), "only the end may follow");
        a.took(258).unwrap();
        assert!(can(&mut a, 258));
    }

    /// 12-28: the names and marks of a schema come as drafts, the values do not; asking for them changes nothing.
    #[test]
    fn forced_text_and_drafts_that_fit() {
        let g = grammars();
        let mut a = g
            .schema(r#"{"type":"object","properties":{"city":{"type":"string"},"people":{"type":"integer"}},
                        "required":["city","people"],"additionalProperties":false}"#)
            .unwrap();
        let first = a.allowed().unwrap();
        let f = a.forced();
        let text = |f: &[u32]| f.iter().flat_map(|&t| if t == 256 { b"\"city".to_vec() } else { vec![t as u8] }).collect::<Vec<u8>>();
        assert_eq!(text(&f), br#"{"city": ""#, "{f:?}");
        assert_eq!(a.fits(&f), f.len());
        assert_eq!(a.fits(&[b'{' as u32, b'x' as u32]), 1);
        assert_eq!(a.allowed().unwrap(), first);
        f.iter().for_each(|&t| a.took(t).unwrap());
        assert!(a.forced().is_empty(), "the value is the model's");
        for b in *b"Rome\"" {
            a.took(b as u32).unwrap();
        }
        assert_eq!(text(&a.forced()), br#", "people":"#);
        assert!(can(&mut a, b',' as u32) && !can(&mut a, b'}' as u32));
        for b in *b", \"people\": 5}" {
            a.took(b as u32).unwrap();
        }
        assert!(can(&mut a, 258));
        assert_eq!(a.fits(&[b'x' as u32]), 0);
    }

    #[test]
    fn longer_tokens_and_wrong_types() {
        let g = grammars();
        let mut a = g.schema(r#"{"type":"object","properties":{"city":{"type":"integer"}},"required":["city"]}"#).unwrap();
        a.took(b'{' as u32).unwrap();
        assert!(can(&mut a, 256));
        a.took(256).unwrap();
        for b in *b"\":" {
            a.took(b as u32).unwrap();
        }
        assert!(can(&mut a, 257));
        a.took(b' ' as u32).unwrap();
        assert!(!can(&mut a, b'"' as u32), "a number is required");
    }

    #[test]
    fn any_object_and_bad_schemas() {
        let g = grammars();
        let mut a = g.schema(r#"{"type":"object"}"#).unwrap();
        assert!(can(&mut a, b'{' as u32) && !can(&mut a, b'[' as u32));
        for bad in ["[]", "{", r#"{"type":"nonsense"}"#] {
            assert!(g.schema(bad).is_err(), "{bad}");
        }
    }
}
