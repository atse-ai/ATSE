//! Speed of the kvc8 single-token attention (2026-11-29): one layer of the Qwen3-8B shape (32 query heads, 8 KV heads,
//! head_dim 128) with POS cached positions; reports microseconds per launch and the effective bandwidth (codes and
//! scales read once).
//!
//! `cargo run --release -p atse-cuda --example kvc8_bench -- [positions=32768] [iters=200] [heads=32] [kv_heads=8] [n_ctx_bound]`

use atse_cuda::{Context, Cuda};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let pos: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(32768);
    let iters: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(200);
    let heads: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(32);
    let kvh: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(8);
    let extra_bound: Option<usize> = a.next().map(|s| s.parse()).transpose()?;
    let d = 128usize;
    let mt = (pos + 128).max(extra_bound.unwrap_or(0));
    let cuda = Cuda::load()?;
    let ctx = cuda.context(0)?;
    let b = Context::kvc8_bytes(kvh, mt, d);
    let (kb, vb) = (ctx.alloc(b)?, ctx.alloc(b)?);
    // fill: stores of 4,096 positions at a time from a pseudo-random f32 block
    let chunk = 4096usize;
    let mut x = 12345u32;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x as f32 / u32::MAX as f32) - 0.5 }).collect()
    };
    let kf = ctx.upload_f32(&rnd(chunk * kvh * d))?;
    let vf = ctx.upload_f32(&rnd(chunk * kvh * d))?;
    let mut p0 = 0;
    while p0 < pos {
        let n = chunk.min(pos - p0);
        let posh: Vec<i32> = (p0 as i32..(p0 + n) as i32).collect();
        let pd = ctx.upload_i32(&posh)?;
        ctx.kvc8_store(kf.view(), vf.view(), kb.view(), vb.view(), pd.view(), n, kvh, d, mt, &posh)?;
        p0 += n;
    }
    let qs: f32 = std::env::var("KVC8_BENCH_QSCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let q = ctx.upload_f32(&rnd(heads * d).iter().map(|v| v * qs).collect::<Vec<f32>>())?;
    let out = ctx.alloc((heads * d * 4) as u64)?;
    let scratch = ctx.alloc((heads * mt.div_ceil(128) * 130 * 4) as u64)?;
    let posh = [(pos - 1) as i32];
    let pd = ctx.upload_i32(&posh)?;
    let mut bounds = vec![pos]; if let Some(b) = extra_bound { bounds.push(b); }
    for bound in bounds {
        for _ in 0..10 {
            ctx.kvc8_attention(q.view(), kb.view(), vb.view(), pd.view(), out.view(), scratch.view(), heads, kvh, d, mt, &posh, bound)?;
        }
        ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            ctx.kvc8_attention(q.view(), kb.view(), vb.view(), pd.view(), out.view(), scratch.view(), heads, kvh, d, mt, &posh, bound)?;
        }
        ctx.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        // bytes read: K and V codes, K group params (2 f32 per channel and group), V row params (2 f32 per row)
        let bytes = (2 * kvh * pos * d + kvh * pos.div_ceil(128) * d * 8 + kvh * pos * 8) as f64;
        println!("positions {pos}, n_ctx bound {bound}: {us:.1} us per launch, {:.0} GB/s effective", bytes / us / 1e3);
        if std::env::var("KVC8_BENCH_DUMP").is_ok() {
            let o = ctx.download_f32(out.view(), heads * d)?;
            let text: Vec<String> = o.iter().map(|x| format!("{x:.9e}")).collect();
            std::fs::write(format!("{}_{pos}_{bound}.txt", std::env::var("KVC8_BENCH_DUMP")?), text.join("
"))?;
        }
    }
    Ok(())
}
