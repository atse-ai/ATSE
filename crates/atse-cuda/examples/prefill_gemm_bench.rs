//! Phase 2.1: prefill GEMM cost through the engine's own path (`gemm_bf16`: bf16 x bf16 -> f32, cuBLAS).
//!
//! `cargo run --release -p atse-cuda --example prefill_gemm_bench -- [device] [repeats]`
//!
//! For Qwen3-8B projection shapes and M prompt tokens, it compares:
//!   full    : one GEMM over all N weight rows (what a large enough dequant scratch allows);
//!   tiledS  : the engine's tiled path for an S MiB dequant scratch (`Engine::matmul_rows`): one GEMM per row tile
//!             into a tile buffer, then a strided copy into y;
//!   ldcS    : the same tiles written directly into y with a leading dimension (no copy). Not an engine path yet:
//!             it measures what removing the copy would save.
//! Times are medians of 20 calls (CUDA events) after 5 warm-up calls, repeated `repeats` times interleaved.
//! TFLOP/s = 2 M N K / t. Output: one JSON object per line on stdout.

use atse_cuda::{Context, Cuda};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn bench(ctx: &Context, mut f: impl FnMut() -> atse_cuda::Result<()>) -> f32 {
    for _ in 0..5 {
        f().unwrap();
    }
    median((0..20).map(|_| ctx.time_ms(&mut f).unwrap()).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let device: i32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let repeats: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(3);
    let cuda = Cuda::load()?;
    let info = cuda.device_info(device)?;
    eprintln!("device {device}: {} (sm_{}{})", info.name, info.compute_capability.0, info.compute_capability.1);
    let ctx = cuda.context(device)?;
    let shapes: [(&str, usize, usize); 5] = [
        ("q_proj", 4096, 4096),
        ("kv_proj", 1024, 4096),
        ("o_proj", 4096, 4096),
        ("gate_up", 12288, 4096),
        ("down", 4096, 12288),
    ];
    for rep in 0..repeats {
        for m in [512usize, 2048] {
            for (name, n, k) in shapes {
                let w = ctx.alloc((n * k * 2) as u64)?;
                ctx.memset(w.view(), 0x3c)?;
                let xb = ctx.alloc((m * k * 2) as u64)?;
                ctx.memset(xb.view(), 0x3c)?;
                let y = ctx.alloc((m * n * 4) as u64)?;
                let flops = 2.0 * (m * n * k) as f64;
                let mut rec = vec![format!("\"rep\":{rep}"), format!("\"shape\":\"{name}\""), format!("\"m\":{m}"),
                                   format!("\"n\":{n}"), format!("\"k\":{k}")];
                let t = bench(&ctx, || ctx.gemm_bf16(xb.view(), w.view(), y.view(), m, n, k, 0.0));
                rec.push(format!("\"full_ms\":{t:.4},\"full_tflops\":{:.2}", flops / (t as f64 * 1e9)));
                for mib in [32usize, 64, 128] {
                    let tile = ((mib << 20) / (k * 2)).max(1).min(n);
                    if tile >= n {
                        rec.push(format!("\"tiled{mib}_ms\":{t:.4},\"ldc{mib}_ms\":{t:.4},\"tile{mib}\":{n}"));
                        continue;
                    }
                    let yt = ctx.alloc((m * tile * 4) as u64)?;
                    let tt = bench(&ctx, || {
                        let mut r = 0;
                        while r < n {
                            let rows = tile.min(n - r);
                            let wv = w.view().slice((r * k * 2) as u64, (rows * k * 2) as u64)?;
                            let ytv = yt.view().slice(0, (m * rows * 4) as u64)?;
                            ctx.gemm_bf16(xb.view(), wv, ytv, m, rows, k, 0.0)?;
                            let dst = y.view().slice((r * 4) as u64, y.bytes() - (r * 4) as u64)?;
                            ctx.copy_2d(dst, (n * 4) as u64, ytv, (rows * 4) as u64, (rows * 4) as u64, m as u64)?;
                            r += rows;
                        }
                        Ok(())
                    });
                    let tl = bench(&ctx, || {
                        let mut r = 0;
                        while r < n {
                            let rows = tile.min(n - r);
                            let wv = w.view().slice((r * k * 2) as u64, (rows * k * 2) as u64)?;
                            let dst = y.view().slice((r * 4) as u64, y.bytes() - (r * 4) as u64)?;
                            ctx.gemm_bf16_ldc(xb.view(), wv, dst, m, rows, k, n, 0.0)?;
                            r += rows;
                        }
                        Ok(())
                    });
                    rec.push(format!("\"tiled{mib}_ms\":{tt:.4},\"ldc{mib}_ms\":{tl:.4},\"tile{mib}\":{tile}"));
                }
                println!("{{{}}}", rec.join(","));
            }
        }
    }
    Ok(())
}
