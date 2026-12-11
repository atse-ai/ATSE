//! Track 2 debugging (2026-11-30): are the verify step's logits the decode step's?
//!
//! `cargo run --release -p atse-runtime --example spec_check -- <model.atse> [prompt_tokens=512] [k=4]`
//! Greedy: prefill a prompt, then k single-token decode steps (logits after each). Verify: the same prompt, then one
//! verify step of the first token and the k - 1 next greedy tokens. Row i of the verify must equal decode step i.
use atse_runtime::{Engine, EngineOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: spec_check <model.atse> [prompt_tokens] [k]")?;
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(512);
    let k: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(4);
    let o = EngineOptions { max_tokens: 2048, kv_half: true, embedding_on_host: true, ..Default::default() };
    let mut e = Engine::load(std::path::Path::new(&path), o)?;
    let vocab = e.config.vocab;
    let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7919 + 13) % 30_000).collect();
    // greedy reference with logits per decode step
    e.reset();
    let mut last = e.prefill(&prompt)?;
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
    let mut toks = vec![argmax(&last)];
    let mut dec_logits = Vec::new();
    for i in 0..k {
        last = e.prefill(&[toks[i]])?;   // one token: the decode step's kernels
        dec_logits.push(last.clone());
        toks.push(argmax(&last));
    }
    // verify the first k greedy tokens in one step
    e.reset();
    let _ = e.prefill(&prompt)?;
    let a = e.verify(&toks[..k])?;
    let vl = e.last_verify_logits(k)?;
    for i in 0..k {
        let v = &vl[i * vocab..(i + 1) * vocab];
        let d = &dec_logits[i];
        let maxd = v.iter().zip(d).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let same = v.iter().zip(d).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        println!("row {i}: verify argmax {} decode argmax {} | max |logit diff| {maxd:.3e} | bit-identical {same}/{vocab}", a[i], toks[i + 1]);
    }
    Ok(())
}
