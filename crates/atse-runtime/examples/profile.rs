//! Where does inference time go?
//!
//! `cargo run --release -p atse-runtime --example profile -- <model.atse> [prompt_tokens] [decode_steps]`

use atse_runtime::{Engine, EngineOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: profile <model.atse> [prompt_tokens] [decode_steps]")?;
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(512);
    let steps: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(64);
    // Optional overrides: ATSE_PREFILL_CHUNK, ATSE_SCRATCH_MIB, ATSE_ATTN_BLOCK, ATSE_DEVICE, ATSE_KV_HALF=1, ATSE_HOST_EMBED=1
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut o = EngineOptions { max_tokens: n + steps + 8, ..Default::default() };
    if let Some(c) = env("ATSE_PREFILL_CHUNK") { o.prefill_chunk = c; }
    if let Some(b) = env("ATSE_ATTN_BLOCK") { o.attention_block = b; }
    if let Some(d) = env("ATSE_DEVICE") { o.device = d as i32; }
    if env("ATSE_KV_HALF") == Some(1) { o.kv_half = true; }
    if let Some(m) = env("ATSE_SCRATCH_MIB") { o.dequant_scratch_bytes = m << 20; }
    if let Some(v) = env("ATSE_VERIFY") { o.verify = v != 0; }
    if env("ATSE_HOST_EMBED") == Some(1) { o.embedding_on_host = true; }
    let mut e = Engine::load(std::path::Path::new(&path), o)?;
    let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    let _ = e.profile(&prompt[..16.min(n)], 4)?; // warm-up
    let r = e.profile(&prompt, steps)?;
    let total = |ops: &[(String, f64)]| ops.iter().map(|(_, v)| v).sum::<f64>();
    println!("prefill {} tokens: wall {:.2} ms; serialized op sum {:.2} ms", r.prompt_tokens, r.prefill_wall_ms, total(&r.prefill_ops_ms));
    for (k, v) in &r.prefill_ops_ms {
        println!("  {k:<14} {v:>8.2} ms  {:>5.1}%", 100.0 * v / total(&r.prefill_ops_ms));
    }
    println!("decode: wall {:.3} ms/token, CPU enqueue {:.3} ms/token; serialized op sum {:.3} ms/token",
        r.decode_wall_ms, r.decode_enqueue_ms, total(&r.decode_ops_ms));
    println!("decode GPU span (events around each step): {:.3} ms/token; host-side remainder {:.3} ms/token",
        r.decode_gpu_ms, r.decode_wall_ms - r.decode_gpu_ms);
    for (k, v) in &r.decode_ops_ms {
        println!("  {k:<14} {v:>8.3} ms  {:>5.1}%", 100.0 * v / total(&r.decode_ops_ms));
    }
    Ok(())
}
