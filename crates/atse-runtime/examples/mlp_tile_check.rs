//! VRAM plan step 1 check (rule M.1, NEXT_SESSION_1130b): the prefill MLP in token tiles (ATSE_MLP_TILE) must give
//! BIT-IDENTICAL results to the untiled MLP on the NRA MMQ path.
//!
//! `cargo run --release -p atse-runtime --example mlp_tile_check -- <model.atse> [tile=512] [chunk=2048] [tokens=6000]`
//! One process, two loads (the first engine is dropped before the second): ATSE_MLP_TILE unset, then = tile. Compared
//! bit for bit: the prefill logits of the last token (prompt of `tokens` tokens in chunks of `chunk`: several chunks,
//! a ragged last chunk), the per-token log-probabilities of score() over the same prompt (every position), and 32
//! greedy tokens after the prompt. Other ATSE_* switches come from the environment (set runtime.py BEST_DEFAULTS).
//! Prints one JSON line; exit code 1 when anything differs.

use atse_runtime::{Engine, EngineOptions, Sampling};

struct Out {
    logits: Vec<f32>,
    lp: Vec<f64>,
    greedy: Vec<u32>,
    g_bytes: u64,
}

fn run(path: &str, o: &EngineOptions, prompt: &[u32]) -> Result<Out, Box<dyn std::error::Error>> {
    let mut e = Engine::load(std::path::Path::new(path), o.clone())?;
    let g_bytes = e.work_buffer_bytes().iter().filter(|(k, _)| *k == "g" || *k == "u" || *k == "xb").map(|(_, b)| *b).sum();
    let lp = e.score(prompt)?;
    e.reset();
    let n = prompt.len();
    let logits = e.prefill(&prompt[..n - 1])?;
    let (greedy, _) = e.continue_generate(n - 1, &prompt[n - 1..], 32, Sampling::Greedy, &[], None, &mut |_, _| true)?;
    Ok(Out { logits, lp, greedy, g_bytes })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: mlp_tile_check <model.atse> [tile] [chunk] [tokens]")?;
    let tile: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(512);
    let chunk: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(2048);
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(6000);
    let dev = std::env::var("ATSE_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let o = EngineOptions { device: dev, max_tokens: (n + 64).next_multiple_of(128), prefill_chunk: chunk, ..Default::default() };
    // a deterministic token stream with repeats (so the greedy continuation is not trivial)
    let prompt: Vec<u32> = (0..n as u32).map(|i| ((i % 997) * 7919 + 13 + (i / 997) * 31) % 30_000).collect();

    std::env::remove_var("ATSE_MLP_TILE");
    let base = run(&path, &o, &prompt)?;
    std::env::set_var("ATSE_MLP_TILE", tile.to_string());
    let tiled = run(&path, &o, &prompt)?;
    std::env::remove_var("ATSE_MLP_TILE");

    let same_f32 = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let first_lp = base.lp.iter().zip(&tiled.lp).position(|(x, y)| x.to_bits() != y.to_bits());
    let ok_logits = same_f32(&base.logits, &tiled.logits);
    let ok_lp = base.lp.len() == tiled.lp.len() && first_lp.is_none();
    let ok_greedy = base.greedy == tiled.greedy;
    let ok = ok_logits && ok_lp && ok_greedy;
    println!("{{\"model\":\"{}\",\"tile\":{tile},\"chunk\":{chunk},\"tokens\":{n},\"logits_identical\":{ok_logits},\
\"logprobs_identical\":{ok_lp},\"first_logprob_diff\":{},\"greedy_identical\":{ok_greedy},\
\"g_u_xb_mib_untiled\":{:.1},\"g_u_xb_mib_tiled\":{:.1},\"pass\":{ok}}}",
        path.replace('\\', "/"), first_lp.map_or("null".to_string(), |p| p.to_string()),
        base.g_bytes as f64 / 1048576.0, tiled.g_bytes as f64 / 1048576.0);
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
