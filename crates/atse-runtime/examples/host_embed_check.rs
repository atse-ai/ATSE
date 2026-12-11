//! Rule E.1 check (data_1130d/PLAN_E1.md): the host-RAM input embedding (fast path, bf16 rows staged and expanded on
//! the GPU) must give BIT-IDENTICAL results to the device embedding table.
//!
//! `cargo run --release -p atse-runtime --example host_embed_check -- <model.atse> [chunk=2048] [tokens=6000]`
//! One process, two loads (the first engine is dropped before the second): embedding_on_host false, then true.
//! Compared bit for bit: the prefill logits of the last token, every score() log-prob, 32 greedy tokens. Other ATSE_*
//! switches come from the environment (set runtime.py BEST_DEFAULTS). Prints one JSON line; exit code 1 on a difference.

use atse_runtime::{Engine, EngineOptions, Sampling};

struct Out {
    logits: Vec<f32>,
    lp: Vec<f64>,
    greedy: Vec<u32>,
    host_rows_mib: f64,
}

fn run(path: &str, o: &EngineOptions, prompt: &[u32]) -> Result<Out, Box<dyn std::error::Error>> {
    let mut e = Engine::load(std::path::Path::new(path), o.clone())?;
    let host_rows_mib = e.work_buffer_bytes().iter().filter(|(k, _)| k.starts_with("host_embed")).map(|(_, b)| *b).sum::<u64>()
        as f64 / 1048576.0;
    let lp = e.score(prompt)?;
    e.reset();
    let n = prompt.len();
    let logits = e.prefill(&prompt[..n - 1])?;
    let (greedy, _) = e.continue_generate(n - 1, &prompt[n - 1..], 32, Sampling::Greedy, &[], None, &mut |_, _| true)?;
    Ok(Out { logits, lp, greedy, host_rows_mib })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: host_embed_check <model.atse> [chunk] [tokens]")?;
    let chunk: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(2048);
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(6000);
    let dev = std::env::var("ATSE_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut o = EngineOptions { device: dev, max_tokens: (n + 64).next_multiple_of(128), prefill_chunk: chunk, ..Default::default() };
    let prompt: Vec<u32> = (0..n as u32).map(|i| ((i % 997) * 7919 + 13 + (i / 997) * 31) % 30_000).collect();

    o.embedding_on_host = false;
    let base = run(&path, &o, &prompt)?;
    o.embedding_on_host = true;
    let host = run(&path, &o, &prompt)?;

    let ok_logits = base.logits.len() == host.logits.len()
        && base.logits.iter().zip(&host.logits).all(|(x, y)| x.to_bits() == y.to_bits());
    let first_lp = base.lp.iter().zip(&host.lp).position(|(x, y)| x.to_bits() != y.to_bits());
    let ok_lp = base.lp.len() == host.lp.len() && first_lp.is_none();
    let ok_greedy = base.greedy == host.greedy;
    let ok = ok_logits && ok_lp && ok_greedy;
    println!("{{\"model\":\"{}\",\"chunk\":{chunk},\"tokens\":{n},\"fast\":{},\"host_rows_mib\":{:.1},\
\"logits_identical\":{ok_logits},\"logprobs_identical\":{ok_lp},\"first_logprob_diff\":{},\"greedy_identical\":{ok_greedy},\
\"pass\":{ok}}}",
        path.replace('\\', "/"), std::env::var("ATSE_HOST_EMBED_FAST").map_or(true, |v| v != "0"), host.host_rows_mib,
        first_lp.map_or("null".to_string(), |p| p.to_string()));
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
