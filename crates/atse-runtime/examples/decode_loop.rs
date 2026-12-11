//! Plain greedy generation for external profilers (e.g. Nsight Systems).
//! `cargo run --release -p atse-runtime --example decode_loop -- <model.atse> [prompt] [new]`
use atse_runtime::{Engine, EngineOptions, Sampling};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: decode_loop <model.atse> [prompt_tokens] [new_tokens]")?;
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(64);
    let new: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(256);
    let mut e = Engine::load(std::path::Path::new(&path), EngineOptions { max_tokens: n + new + 8, ..Default::default() })?;
    let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    let (_, s) = e.generate(&prompt, new, Sampling::Greedy, &[])?;
    println!("{s:?}");
    Ok(())
}
