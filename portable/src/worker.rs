//! The engine as a process of its own for ATSE Local (python/atse/anygpu.py): JSON lines, requests on stdin, answers on
//! stdout, one request at a time. A process keeps the graphics driver out of the Python program: if the driver fails,
//! only this process ends.
//!
//! Start: `{"ready": {...}}` or `{"error": "..."}`. Then, per request `{"id": n, "op": ...}`:
//!   generate {keep, tokens, max_new, temperature, top_k, top_p, min_p, presence_penalty, seed, stop, think}
//!                              -> `{"t": token, "f": forced}` per token, then `{"id": n, "ok": {tokens, stats...}}`
//!   feed {tokens} | truncate {keep} | snapshot | rewind_target {common} | info   -> `{"id": n, "ok": ...}`
//!   cancel {of: n}             ends request n at its next token (no answer of its own)
//! A failed request answers `{"id": n, "error": "..."}`. The process ends when stdin closes, so it never outlives its
//! parent.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

use serde_json::{json, Value};

use crate::{Engine, Error, Options, Result, Sampling, Think};

fn say(v: &Value) {
    let mut o = std::io::stdout().lock();
    // a closed pipe means the parent is gone: nobody is left to answer
    if writeln!(o, "{v}").and_then(|_| o.flush()).is_err() {
        std::process::exit(0);
    }
}

fn ids(v: &Value) -> Result<Vec<u32>> {
    let bad = || Error::msg("token ids: a list of whole numbers is needed");
    v.as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(bad)).collect()
}

fn info(e: &Engine) -> Value {
    let (w, kv, work) = e.memory();
    let c = &e.config;
    json!({"arch": format!("{:?}", c.arch).to_lowercase(), "layers": c.layers, "weight_bytes": w, "kv_bytes": kv,
           "work_bytes": work, "device": e.gpu.info.name, "api": format!("{:?}", e.gpu.info.backend),
           "max_tokens": e.opts.max_tokens, "eos_token_ids": c.eos_token_ids, "prompt_chunk": e.prompt_chunk(),
           "load_seconds": e.load_seconds, "hybrid": c.hybrid.is_some()})
}

fn generate(e: &mut Engine, r: &Value, id: u64, cancel: &AtomicU64) -> Result<Value> {
    let f = |k: &str, d: f64| r[k].as_f64().unwrap_or(d) as f32;
    let n = |k: &str| r[k].as_u64().unwrap_or(0) as usize;
    let s = Sampling { temperature: f("temperature", 0.0), top_k: n("top_k"), top_p: f("top_p", 1.0), min_p: f("min_p", 0.0),
                       seed: r["seed"].as_u64().unwrap_or(0) };
    let t = &r["think"];
    let think = match t["end"].as_u64() {
        None => None,
        Some(end) => Some(Think { start: t["start"].as_u64().map(|x| x as u32), end: end as u32,
                                  budget: t["budget"].as_u64().map(|x| x as usize),
                                  force: if t["force"].is_null() { Vec::new() } else { ids(&t["force"])? },
                                  open: t["open"].as_bool().unwrap_or(false) }),
    };
    let stop = if r["stop"].is_null() { Vec::new() } else { ids(&r["stop"])? };
    let mut on = |tok: u32, forced: bool| {
        say(&json!({"t": tok, "f": forced}));
        cancel.load(Ordering::Relaxed) != id
    };
    let (out, st) = e.continue_generate(n("keep"), &ids(&r["tokens"])?, n("max_new"), &s, f("presence_penalty", 0.0), &stop,
                                        think.as_ref(), &mut on)?;
    let steps = out.len().saturating_sub(1);
    Ok(json!({"generated_tokens": out.len(), "tokens": out, "reused_tokens": st.reused_tokens,
              "prompt_tokens": st.prompt_tokens, "think_tokens": st.think_tokens, "think_forced": st.think_forced,
              "time_to_first_token_s": st.time_to_first_token_s, "decode_s": st.decode_s,
              "decode_tokens_per_s": if st.decode_s > 0.0 { steps as f64 / st.decode_s } else { 0.0 },
              "stopped_on_eos": st.stopped_on_eos, "cancelled": st.cancelled, "seq_len": st.seq_len}))
}

fn answer(e: &mut Engine, r: &Value, id: u64, cancel: &AtomicU64) -> Result<Value> {
    let n = |k: &str| r[k].as_u64().map(|x| x as usize).ok_or_else(|| Error::msg(format!("{k} is missing")));
    Ok(match r["op"].as_str().unwrap_or("") {
        "generate" => generate(e, r, id, cancel)?,
        "feed" => {
            e.prefill(&ids(&r["tokens"])?)?;
            json!(e.seq_len())
        }
        "truncate" => {
            e.rewind(n("keep")?)?;
            json!(e.seq_len())
        }
        "snapshot" => json!(e.snapshot()?),
        "rewind_target" => json!(e.rewind_target(n("common")?)),
        "info" => info(e),
        o => return Err(Error::msg(format!("unknown request '{o}'"))),
    })
}

pub fn run(model: &Path, opts: Options) -> Result<()> {
    // stdin is read on its own thread so a cancel arrives while tokens are generated
    let cancel = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel::<Value>();
    let flag = cancel.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            match serde_json::from_str::<Value>(&line) {
                Ok(v) if v["op"] == "cancel" => flag.store(v["of"].as_u64().unwrap_or(0), Ordering::Relaxed),
                Ok(v) => {
                    if tx.send(v).is_err() {
                        break;
                    }
                }
                Err(e) => say(&json!({"error": format!("not JSON: {e}")})),
            }
        }
        std::process::exit(0);          // the parent closed the pipe or ended
    });
    let mut e = match Engine::load(model, opts) {
        Ok(e) => e,
        Err(err) => {
            say(&json!({"error": err.to_string()}));
            return Err(err);
        }
    };
    say(&json!({"ready": info(&e)}));
    for r in rx {
        let id = r["id"].as_u64().unwrap_or(0);
        match answer(&mut e, &r, id, &cancel) {
            Ok(v) => say(&json!({"id": id, "ok": v})),
            Err(err) => say(&json!({"id": id, "error": err.to_string()})),
        }
    }
    Ok(())
}
