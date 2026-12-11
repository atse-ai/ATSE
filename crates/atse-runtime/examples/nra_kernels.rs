//! ATSE-NRA Phase 4: single-token GEMV timing of SSF-G (b3, b4) against ATSE int4 (g128) on
//! Qwen3-8B / 1.7B shapes. Synthetic payloads (timing does not depend on the values).
//!
//! `ATSE_NRA_KERNEL=v2|v3|v4 cargo run --release -p atse-runtime --example nra_kernels -- [device] [iters]`
//!
//! Prints one JSON line per (shape, kind): median-of-5 CUDA-event µs per call and the achieved
//! weight-stream bandwidth (payload bytes / time).

use atse_cuda::{Context, Cuda, NraSpec};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let device: i32 = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let iters: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(50);
    let cuda = Cuda::load()?;
    let ctx = cuda.context(device)?;
    let kernel = std::env::var("ATSE_NRA_KERNEL").unwrap_or_else(|_| "v3".into());
    // (name, rows, cols): Qwen3-8B q/o, k/v, gate/up, down; Qwen3-1.7B gate/up and down
    let shapes = [("8B.q_o", 4096, 4096), ("8B.k_v", 1024, 4096), ("8B.gate_up", 12288, 4096), ("8B.down", 4096, 12288),
                  ("1.7B.gate_up", 6144, 2048), ("1.7B.down", 2048, 6144)];
    let time = |g: &dyn Fn() -> atse_cuda::Result<()>| -> Result<f32, Box<dyn std::error::Error>> {
        g()?;
        let mut v = Vec::new();
        for _ in 0..5 {
            v.push(ctx.time_ms(|| {
                for _ in 0..iters {
                    g()?;
                }
                Ok(())
            })? * 1000.0 / iters as f32);
        }
        Ok(median(v))
    };
    for (name, n, k) in shapes {
        let x = ctx.upload_f32(&(0..k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>())?;
        let y = ctx.alloc((n * 4) as u64)?;
        for bits in [3u8, 4] {
            let q = NraSpec { kind: 2, bits, group: 128 };
            let wpr = (k * bits as usize).div_ceil(32);
            let mpr = ((k / 128) * 4).div_ceil(32);
            let words: Vec<u8> = (0..(n * (wpr + mpr) * 4)).map(|i| ((i * 2654435761usize) >> 13) as u8).collect();
            let mut aux = vec![1.0f32; q.aux_len(n, k)];
            for (i, v) in aux.iter_mut().enumerate() {
                *v = 0.5 + (i % 7) as f32 * 0.1;
            }
            let wb = ctx.upload(&words)?;
            let ab = ctx.upload_f32(&aux)?;
            let us = time(&|| ctx.nra_gemv(x.view(), wb.view(), ab.view(), y.view(), 1, n, k, q))?;
            println!("{}", serde_json::json!({"shape": name, "rows": n, "cols": k, "kind": format!("ssfg-b{bits}"),
                "kernel": kernel, "us": us, "weight_GBps": words.len() as f64 / us as f64 / 1e3}));
        }
        let pb = Context::quant_payload_bytes(n, k, 128, 4, false);
        let payload: Vec<u8> = (0..pb as usize).map(|i| if i < n * k / 2 { (i * 7) as u8 } else { 0x3c }).collect();
        let p = ctx.upload(&payload)?;
        let us = time(&|| ctx.qgemv(x.view(), p.view(), y.view(), 1, n, k, 128, 4, false))?;
        println!("{}", serde_json::json!({"shape": name, "rows": n, "cols": k, "kind": "int4-g128", "kernel": "qgemv",
            "us": us, "weight_GBps": pb as f64 / us as f64 / 1e3}));
    }
    Ok(())
}
