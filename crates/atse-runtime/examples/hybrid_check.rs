//! Hybrid-model check on the CUDA engine (2026-12-02): perplexity over token windows dumped by
//! `atse-anygpu score --dump-tokens`, greedy tokens from a prompt printed by `atse-anygpu run --print-ids`, and
//! prompt / generation speed.
//!
//! `cargo run --release -p atse-runtime --example hybrid_check -- <model.atse> [windows.json] [ids.txt]`
//! Env: ATSE_BENCH_PROMPT (benchmark prompt length, default 512), ATSE_DEVICE, ATSE_MAX_TOKENS (default 4096), ATSE_PREFILL_CHUNK, ATSE_SCRATCH_MIB (dequant scratch), ATSE_BENCH=1 (also time a 512-token prompt and 128 generated tokens).

use std::time::Instant;

use atse_runtime::{Engine, EngineOptions, Sampling};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: hybrid_check <model.atse> [windows.json] [ids.txt]")?;
    let windows = a.next();
    let ids = a.next();
    let max_tokens = std::env::var("ATSE_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut opts = EngineOptions { max_tokens, ..EngineOptions::default() };
    if let Some(c) = env("ATSE_PREFILL_CHUNK") {
        opts.prefill_chunk = c;
    }
    if let Some(d) = env("ATSE_DEVICE") {
        opts.device = d as i32;
    }
    if let Some(m) = env("ATSE_SCRATCH_MIB") {
        opts.dequant_scratch_bytes = m << 20;
    }
    let t0 = Instant::now();
    let mut e = Engine::load(std::path::Path::new(&path), opts)?;
    eprintln!("loaded in {:.1} s: weights {:.0} MiB, KV + states {:.0} MiB", t0.elapsed().as_secs_f64(),
              e.weight_bytes as f64 / 1048576.0, e.kv_bytes as f64 / 1048576.0);
    if let Ok((free, total)) = e.context().mem_info() {
        eprintln!("VRAM after load: {:.0} MiB free of {:.0} MiB", free as f64 / 1048576.0, total as f64 / 1048576.0);
    }
    if let Some(wp) = windows.filter(|s| s != "-") {
        let w: Vec<Vec<u32>> = serde_json::from_str(&std::fs::read_to_string(wp)?)?;
        let (mut sum, mut n) = (0f64, 0usize);
        for (i, win) in w.iter().enumerate() {
            let lp = e.score(win)?;
            let s: f64 = lp.iter().sum();
            sum -= s;
            n += lp.len();
            println!("window {i}: ppl {:.4}", (-s / lp.len() as f64).exp());
        }
        println!("perplexity {:.4} over {} windows", (sum / n as f64).exp(), w.len());
    }
    if let Some(ip) = ids {
        let line = std::fs::read_to_string(ip)?;
        let j: serde_json::Value = serde_json::from_str(line[line.find("IDS ").ok_or("no IDS line")? + 4..].lines().next().unwrap())?;
        let prompt: Vec<u32> = j["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let want: Vec<u32> = j["out"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        e.reset();
        let (got, _) = e.generate(&prompt, want.len(), Sampling::Greedy, &[])?;
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        println!("identical greedy tokens vs the reference: {same} / {}", want.len());
    }
    if std::env::var("ATSE_BENCH").is_ok_and(|v| v == "1") {
        let plen = env("ATSE_BENCH_PROMPT").unwrap_or(512);
        let prompt: Vec<u32> = (0..plen as u32).map(|i| (i * 7919 + 13) % 100_000).collect();
        for round in 0..2 {
            e.reset();
            let (out, st) = e.generate(&prompt, 128, Sampling::Greedy, &[])?;
            println!("round {round}: prompt {plen} tokens {:.0} tok/s ({:.3} s); generation {} tokens {:.1} tok/s",
                     plen as f64 / st.time_to_first_token_s, st.time_to_first_token_s, out.len(), st.decode_tokens_per_s);
        }
    }
    Ok(())
}
