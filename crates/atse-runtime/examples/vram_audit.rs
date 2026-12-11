//! VRAM plan step 1 (2026-11-30): where the device memory of a loaded engine goes, at a given context.
//!
//! `cargo run --release -p atse-runtime --example vram_audit -- <model.atse> [max_tokens=32768] [prompt_tokens=0]
//!  [decode_steps=16]`
//! Options from the environment as in examples/profile.rs: ATSE_PREFILL_CHUNK (default 2048 when max_tokens >= 8192,
//! as python/atse/chat.py), ATSE_ATTN_BLOCK, ATSE_DEVICE, ATSE_HOST_EMBED=1, ATSE_SCRATCH_MIB; the engine and the CUDA
//! library read their own ATSE_* switches (set python/atse/runtime.py BEST_DEFAULTS in the environment for the
//! measured configuration). ATSE_MLP_TILE=<tokens> tiles the prefill MLP (step 1 change).
//!
//! Device-wide used memory (cudaMemGetInfo) is sampled before the load, after the load, after a prompt of
//! `prompt_tokens` tokens (0 = max_tokens - decode_steps - 8) and after `decode_steps` greedy steps; deltas are
//! relative to the first sample, so other processes on the GPU only matter if they change during the run
//! (nvidia-smi is logged by the driver script). Prints one JSON object.

use atse_runtime::{Engine, EngineOptions, Sampling};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: vram_audit <model.atse> [max_tokens] [prompt_tokens] [decode_steps]")?;
    let max_tokens: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(32768);
    let prompt_n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let steps: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(16);
    let n = if prompt_n == 0 { max_tokens - steps - 8 } else { prompt_n };
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut o = EngineOptions { max_tokens, ..Default::default() };
    o.prefill_chunk = env("ATSE_PREFILL_CHUNK").unwrap_or(if max_tokens >= 8192 { 2048 } else { 512 });
    if let Some(b) = env("ATSE_ATTN_BLOCK") { o.attention_block = b; }
    if let Some(d) = env("ATSE_DEVICE") { o.device = d as i32; }
    if env("ATSE_HOST_EMBED") == Some(1) { o.embedding_on_host = true; }
    if let Some(m) = env("ATSE_SCRATCH_MIB") { o.dequant_scratch_bytes = m << 20; }

    let cuda = atse_cuda::Cuda::load()?;
    let probe = cuda.context(o.device)?;
    let used = |c: &atse_cuda::Context| -> Result<u64, Box<dyn std::error::Error>> {
        let (f, t) = c.mem_info()?;
        Ok(t - f)
    };
    let u0 = used(&probe)?;
    let t0 = std::time::Instant::now();
    let mut e = Engine::load(std::path::Path::new(&path), o.clone())?;
    let load_s = t0.elapsed().as_secs_f64();
    let u1 = used(e.context())?;
    let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    let t1 = std::time::Instant::now();
    e.prefill(&prompt[..n - 1])?;   // the last prompt token is fed by continue_generate
    let prefill_s = t1.elapsed().as_secs_f64();
    let u2 = used(e.context())?;
    let t2 = std::time::Instant::now();
    let (_toks, _) = e.continue_generate(n - 1, &prompt[n - 1..], steps, Sampling::Greedy, &[], None, &mut |_, _| true)?;
    let decode_s = t2.elapsed().as_secs_f64();
    let u3 = used(e.context())?;

    let mib = |b: u64| b as f64 / 1048576.0;
    let bufs = e.work_buffer_bytes();
    let work: u64 = bufs.iter().filter(|(k, _)| !k.ends_with("_total")).map(|(_, b)| *b).sum();
    let get = |name: &str| bufs.iter().find(|(k, _)| *k == name).map_or(0, |(_, b)| *b);
    let (weights, kv) = (get("weights_total"), get("kv_cache_total"));
    let peak = u1.max(u2).max(u3) - u0;
    let mut items: Vec<String> = bufs.iter().filter(|(_, b)| *b >= 1 << 20)
        .map(|(k, b)| format!("\"{k}\":{:.1}", mib(*b))).collect();
    items.sort();
    println!("{{\"model\":\"{}\",\"max_tokens\":{max_tokens},\"prefill_chunk\":{},\"prompt_tokens\":{n},\"decode_steps\":{steps},\
\"mlp_tile\":\"{}\",\"load_s\":{load_s:.2},\"prefill_s\":{prefill_s:.3},\"decode_tok_s\":{:.2},\
\"used_mib\":{{\"after_load\":{:.1},\"after_prefill\":{:.1},\"after_decode\":{:.1},\"peak\":{:.1}}},\
\"accounted_mib\":{{\"weights\":{:.1},\"kv_cache\":{:.1},\"work_buffers\":{:.1},\"unaccounted_at_peak\":{:.1}}},\
\"buffers_mib\":{{{}}}}}",
        path.replace('\\', "/"), o.prefill_chunk, std::env::var("ATSE_MLP_TILE").unwrap_or_default(),
        steps as f64 / decode_s.max(1e-9),
        mib(u1 - u0), mib(u2 - u0), mib(u3 - u0), mib(peak),
        mib(weights), mib(kv), mib(work), mib(peak) - mib(weights + kv + work), items.join(","));
    Ok(())
}
