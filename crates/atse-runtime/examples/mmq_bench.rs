//! Gen 1 (2026-11-26): the prefill MMQ path split into its two kernels, at the Qwen3-8B projection shapes:
//! nra_mmq_quant (x * c -> int8 per 32-block + f32 block scales) and nra_mmq_gemm (the int8 MMQ GEMM),
//! for comparison with the cuBLASLt int8 ceiling (experiments/benchmarks/int8_ceiling.py, same M, K, N).
//!
//! `cargo run --release -p atse-runtime --example mmq_bench -- [device] [m=512] [reps=3]`
//! Environment: ATSE_MMQ_WM / ATSE_MMQ_ORDER / ATSE_B5_PLANAR pick the kernel variant (read by the backend; 2026-11-30:
//! ATSE_MMQ_WM=3 / 3b with ATSE_MMQ_V3CFG = 22 | 41 | 21 and ATSE_MMQ_V3LDM = 0 | 1 for the MMQ rewrite);
//! ATSE_BENCH_BITS = 4 (default) | 5 (with ATSE_B5_PLANAR=1: planar b5, the engine's relayout).
//! Synthetic SSF-G (group 128) payloads; several weight copies rotate so each call reads weights from DRAM
//! (>= 256 MB cycled, >> the 48 MB L2). Per shape: median over `reps` of (20 calls timed with CUDA events) / 20.
//! One JSON line per shape and kernel: ms per call, TOPS (2 M N K / t) for the GEMM.

use atse_cuda::{Context, Cuda, NraSpec};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let device: i32 = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let m: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(512);
    let reps: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(3);
    let cuda = Cuda::load()?;
    let ctx = cuda.context(device)?;
    let ev = |k: &str| std::env::var(k).unwrap_or_else(|_| "default".into());
    // 2026-11-30: ATSE_MMQ_V3CFG / ATSE_MMQ_V3LDM pick the variant of ATSE_MMQ_WM=3 (k_nra_mmq_pc)
    let variant = format!("WM={} ORDER={} BITS={} PLANAR={} V3CFG={} V3LDM={}", ev("ATSE_MMQ_WM"), ev("ATSE_MMQ_ORDER"),
                          ev("ATSE_BENCH_BITS"), ev("ATSE_B5_PLANAR"), ev("ATSE_MMQ_V3CFG"), ev("ATSE_MMQ_V3LDM"));
    let bits: u8 = std::env::var("ATSE_BENCH_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let planar = bits == 5 && std::env::var("ATSE_B5_PLANAR").as_deref() == Ok("1");
    let q0 = NraSpec { kind: 2, bits, group: 128 };
    let q = if planar { NraSpec { kind: q0.kind + 8, ..q0 } } else { q0 };
    if !ctx.nra_mmq_supported(4096, q) {
        return Err("this CUDA backend has no MMQ for this spec (set ATSE_CUDA_LIB to cuda/build_dev3)".into());
    }
    // (name, rows n = output features, cols k = input features), Qwen3-8B
    let shapes = [("q", 4096usize, 4096usize), ("k", 1024, 4096), ("v", 1024, 4096), ("o", 4096, 4096),
                  ("gate", 12288, 4096), ("up", 12288, 4096), ("down", 4096, 12288),
                  ("qkv_fused", 6144, 4096), ("gateup_fused", 24576, 4096)];
    let kmax = 12288usize;
    let xv: Vec<f32> = (0..m * kmax).map(|i| (((i.wrapping_mul(2654435761)) >> 7) % 2001) as f32 / 1000.0 - 1.0).collect();
    let x = ctx.upload_f32(&xv)?;
    let qbuf = ctx.alloc(Context::nra_mmq_scratch_bytes(m, kmax))?;
    let y = ctx.alloc((m * 24576 * 4) as u64)?;
    for (name, n, k) in shapes {
        let wb = q0.word_bytes(n, k) as usize;
        let copies = (256usize << 20).div_ceil(wb).clamp(2, 32);
        let words: Vec<u8> = (0..wb).map(|i| ((i.wrapping_mul(2654435761)) >> 13) as u8).collect();
        let words = if planar { atse_cuda::nra_b5_planar(&words, n, k) } else { words };
        let mut aux = vec![1.0f32; q.aux_len(n, k)];
        for (i, v) in aux.iter_mut().enumerate() {
            *v = 0.5 + (i % 7) as f32 * 0.1;
        }
        let ws: Vec<_> = (0..copies).map(|_| ctx.upload(&words)).collect::<Result<_, _>>()?;
        let ab = ctx.upload_f32(&aux)?;
        let xs = x.view().slice(0, (m * k * 4) as u64)?;
        // warm-up
        for i in 0..4 {
            ctx.nra_mmq_quant(xs, ab.view(), qbuf.view(), m, n, k, q)?;
            ctx.nra_mmq_gemm(qbuf.view(), ws[i % copies].view(), ab.view(), y.view(), m, n, k, q, 0, n)?;
        }
        ctx.synchronize()?;
        let calls = 20usize;
        let mut tq = Vec::new();
        let mut tg = Vec::new();
        for _ in 0..reps {
            tq.push(ctx.time_ms(|| {
                for _ in 0..calls {
                    ctx.nra_mmq_quant(xs, ab.view(), qbuf.view(), m, n, k, q)?;
                }
                Ok(())
            })? / calls as f32);
            let mut c = 0usize;
            tg.push(ctx.time_ms(|| {
                for _ in 0..calls {
                    ctx.nra_mmq_gemm(qbuf.view(), ws[c % copies].view(), ab.view(), y.view(), m, n, k, q, 0, n)?;
                    c += 1;
                }
                Ok(())
            })? / calls as f32);
        }
        let (mq, mg) = (median(tq.clone()), median(tg.clone()));
        let tops = 2.0 * m as f64 * n as f64 * k as f64 / (mg as f64 * 1e9);
        println!("{}", serde_json::json!({"shape": name, "m": m, "n": n, "k": k, "quant_ms": mq, "quant_reps": tq,
            "gemm_ms": mg, "gemm_reps": tg, "gemm_tops": (tops * 10.0).round() / 10.0, "weight_bytes": wb,
            "copies": copies, "variant": variant}));
    }
    Ok(())
}
