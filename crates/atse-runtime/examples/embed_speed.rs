//! Rule E.1c (data_1130d/PLAN_E1.md): warm prefill / decode timing of one engine configuration.
//!
//! `cargo run --release -p atse-runtime --example embed_speed -- <model.atse> [max_tokens=2048] [rounds=7] [decode=32]`
//! ATSE_HOST_EMBED=1 keeps the input embedding in host RAM; ATSE_PREFILL_CHUNK as vram_audit (default 2048 when
//! max_tokens >= 8192, else 512). One warm-up prefill, then `rounds` x (reset, prefill of n - 1 tokens, `decode` greedy
//! tokens); n = max_tokens - decode - 8. Prints one JSON line with every round and the medians.

use atse_runtime::{Engine, EngineOptions, Sampling};

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: embed_speed <model.atse> [max_tokens] [rounds] [decode]")?;
    let max_tokens: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(2048);
    let rounds: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(7);
    let steps: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(32);
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut o = EngineOptions { max_tokens, ..Default::default() };
    o.prefill_chunk = env("ATSE_PREFILL_CHUNK").unwrap_or(if max_tokens >= 8192 { 2048 } else { 512 });
    if let Some(d) = env("ATSE_DEVICE") { o.device = d as i32; }
    o.embedding_on_host = env("ATSE_HOST_EMBED") == Some(1);
    let n = max_tokens - steps - 8;
    let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();

    let mut e = Engine::load(std::path::Path::new(&path), o.clone())?;
    e.prefill(&prompt[..n - 1])?;   // warm-up
    let (mut pf, mut dec) = (Vec::new(), Vec::new());
    for _ in 0..rounds {
        e.reset();
        let t = std::time::Instant::now();
        e.prefill(&prompt[..n - 1])?;
        pf.push(t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        e.continue_generate(n - 1, &prompt[n - 1..], steps, Sampling::Greedy, &[], None, &mut |_, _| true)?;
        dec.push(steps as f64 / t.elapsed().as_secs_f64());
    }
    let f = |v: &[f64]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
    println!("{{\"max_tokens\":{max_tokens},\"prefill_chunk\":{},\"host_embed\":{},\"prompt_tokens\":{n},\"rounds\":{rounds},\
\"prefill_s\":[{}],\"decode_tok_s\":[{}],\"prefill_median\":{:.4},\"decode_median\":{:.3}}}",
        o.prefill_chunk, o.embedding_on_host, f(&pf), f(&dec), median(&pf), median(&dec));
    Ok(())
}
