//! Decode-shape micro-benchmarks: is fused quantized GEMV worth having?
//!
//! `cargo run --release -p atse-cuda --example kernel_bench -- [device]`
//!
//! For y = x · Wᵀ with m tokens (1 = autoregressive decode), compares:
//!   bf16  : cuBLAS GEMM on bf16 weights (x converted to bf16)
//!   int8  : fused ATSE qgemv on int8 sym g128 payload
//!   int4  : fused ATSE qgemv on int4 asym g128 payload
//!   deq4  : dequantize int4 -> bf16 buffer, then cuBLAS (the "decompress first" path)
//!   vq2   : fused ATSE vq_gemv on a 2-bit VQ payload (dim 4, 256-entry codebook, group 128)
//!   dvq2  : dequantize VQ -> bf16, then cuBLAS
//! Times are medians of 50 runs measured with CUDA events; "GB/s" is weight
//! bytes read per second (decode GEMV is memory-bandwidth bound).

use atse_cuda::{Context, Cuda, PinnedBuffer};

const VQ2: atse_cuda::VqSpec = atse_cuda::VqSpec { dim: 4, index_bits: 8, group: 128, stages: 1 };

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn bench(ctx: &Context, mut f: impl FnMut() -> atse_cuda::Result<()>) -> f32 {
    for _ in 0..5 {
        f().unwrap();
    }
    median((0..50).map(|_| ctx.time_ms(&mut f).unwrap()).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device: i32 = std::env::args().nth(1).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let cuda = Cuda::load()?;
    let info = cuda.device_info(device)?;
    println!("device {device}: {} (sm_{}{}), {:.1} GiB", info.name, info.compute_capability.0,
        info.compute_capability.1, info.total_mem_bytes as f64 / (1u64 << 30) as f64);
    let ctx = cuda.context(device)?;

    let shapes: [(&str, usize, usize); 8] = [
        ("qwen3-0.6b q_proj", 2048, 1024),
        ("qwen3-0.6b gate/up", 3072, 1024),
        ("qwen3-0.6b down", 1024, 3072),
        ("qwen3-0.6b lm_head", 151_936, 1024),
        ("8b-class q/o", 4096, 4096),
        ("8b-class gate/up", 14_336, 4096),
        ("8b-class down", 4096, 14_336),
        ("8b-class lm_head", 128_256, 4096),
    ];
    println!("{:<22} {:>2} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}   (us; weight GB/s)", "shape (N x K)", "m", "bf16", "int8", "int4", "deq4+bf16", "vq2", "dvq2+bf16");
    for (name, n, k) in shapes {
        let w = ctx.alloc((n * k * 2) as u64)?;
        ctx.memset(w.view(), 0x3c)?;
        let p8b = Context::quant_payload_bytes(n, k, 128, 8, true);
        let p4b = Context::quant_payload_bytes(n, k, 128, 4, false);
        let p8 = ctx.alloc(p8b)?;
        let p4 = ctx.alloc(p4b)?;
        // Payload contents do not affect speed; fill with small codes / scales.
        ctx.memset(p8.view(), 0x11)?;
        ctx.memset(p4.view(), 0x11)?;
        let wtmp = ctx.alloc((n * k * 2) as u64)?;
        let pvb = Context::vq_payload_bytes(n, k, VQ2);
        let pv = ctx.alloc(pvb)?;
        ctx.memset(pv.view(), 0x11)?;
        for m in [1usize, 8] {
            let x = ctx.alloc((m * k * 4) as u64)?;
            ctx.memset(x.view(), 0)?;
            let xb = ctx.alloc((m * k * 2) as u64)?;
            let y = ctx.alloc((m * n * 4) as u64)?;
            let t_bf16 = bench(&ctx, || {
                ctx.f32_to_bf16(x.view(), xb.view(), m * k)?;
                ctx.gemm_bf16(xb.view(), w.view(), y.view(), m, n, k, 0.0)
            });
            let t8 = bench(&ctx, || ctx.qgemv(x.view(), p8.view(), y.view(), m, n, k, 128, 8, true));
            let t4 = bench(&ctx, || ctx.qgemv(x.view(), p4.view(), y.view(), m, n, k, 128, 4, false));
            let td = bench(&ctx, || {
                ctx.dequant_bf16(p4.view(), wtmp.view(), n, k, 128, 4, false)?;
                ctx.f32_to_bf16(x.view(), xb.view(), m * k)?;
                ctx.gemm_bf16(xb.view(), wtmp.view(), y.view(), m, n, k, 0.0)
            });
            let tv = bench(&ctx, || ctx.vq_gemv(x.view(), pv.view(), y.view(), m, n, k, VQ2));
            let tdv = bench(&ctx, || {
                ctx.vq_dequant_bf16(pv.view(), wtmp.view(), n, k, VQ2)?;
                ctx.f32_to_bf16(x.view(), xb.view(), m * k)?;
                ctx.gemm_bf16(xb.view(), wtmp.view(), y.view(), m, n, k, 0.0)
            });
            let gbs = |bytes: u64, ms: f32| bytes as f64 / (ms as f64 * 1e-3) / 1e9;
            println!("{:<22} {:>2} {:>5.0} {:>4.0} {:>5.0} {:>4.0} {:>5.0} {:>4.0} {:>6.0} {:>6.0} {:>4.0} {:>6.0}",
                format!("{name} {n}x{k}"), m,
                t_bf16 * 1e3, gbs((n * k * 2) as u64, t_bf16),
                t8 * 1e3, gbs(p8b, t8),
                t4 * 1e3, gbs(p4b, t4),
                td * 1e3, tv * 1e3, gbs(pvb, tv), tdv * 1e3);
        }
    }

    // Host -> device bandwidth: pageable (synchronous upload) vs pinned (async).
    let bytes = 256usize << 20;
    let host = vec![1u8; bytes];
    let dst = ctx.alloc(bytes as u64)?;
    let t0 = std::time::Instant::now();
    for _ in 0..5 {
        dst.upload(&host)?;
    }
    let pageable = bytes as f64 * 5.0 / t0.elapsed().as_secs_f64() / 1e9;
    let mut pinned = PinnedBuffer::new(&cuda, bytes)?;
    pinned.as_mut_slice()?.fill(1);
    let ms = median((0..5).map(|_| ctx.time_ms(|| pinned.upload_async(&ctx, dst.view())).unwrap()).collect());
    println!("H2D 256 MiB: pageable {pageable:.1} GB/s, pinned {:.1} GB/s", bytes as f64 / (ms as f64 * 1e-3) / 1e9);
    Ok(())
}
