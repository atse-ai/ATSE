//! Score a deterministic token sequence and print log-prob statistics (A/B correctness checks).
//!
//! `cargo run --release -p atse-runtime --example score -- <model.atse> [tokens]`
//! Env: ATSE_DEVICE, ATSE_SCRATCH_MIB, ATSE_PREFILL_CHUNK, ATSE_ATTN_BLOCK (as the profile example), and the A/B
//! switches the engine reads itself (ATSE_GEMM_LDC, ATSE_ATTN_PERGROUP).
//! Output (JSON): n, sum, max_abs (of log-probs), fnv64 hash of the f64 bit patterns (bit-identity check).

use atse_runtime::{Engine, EngineOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: score <model.atse> [tokens]")?;
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(1024);
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut o = EngineOptions { max_tokens: n + 8, ..Default::default() };
    if let Some(c) = env("ATSE_PREFILL_CHUNK") { o.prefill_chunk = c; }
    if let Some(b) = env("ATSE_ATTN_BLOCK") { o.attention_block = b; }
    if let Some(d) = env("ATSE_DEVICE") { o.device = d as i32; }
    if let Some(m) = env("ATSE_SCRATCH_MIB") { o.dequant_scratch_bytes = m << 20; }
    let mut e = Engine::load(std::path::Path::new(&path), o)?;
    let ids: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    let lp = e.score(&ids)?;
    let mut h: u64 = 0xcbf29ce484222325;
    for v in &lp {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    let sum: f64 = lp.iter().sum();
    let mx = lp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    println!("{{\"n\":{},\"sum\":{sum:.9},\"max_abs\":{mx:.6},\"fnv64\":\"{h:016x}\"}}", lp.len());
    Ok(())
}
