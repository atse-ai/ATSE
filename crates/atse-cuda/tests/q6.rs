//! Q4b (2026-12-14): 6-bit symmetric quant (4 codes in 3 bytes): GPU dequant and GEMV vs the CPU dequantizer.

use atse_compression::quant::{dequantize_f32, quantize};
use atse_core::DType;
use atse_cuda::Cuda;
use atse_format::QuantParams;

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 0.2
        })
        .collect()
}

#[test]
fn q6_dequant_and_gemv_match_cpu() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let dev = std::env::var("ATSE_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = cuda.context(dev).unwrap();
    let (n, k, g) = (96usize, 512usize, 128usize);
    let w = rnd(n * k, 3);
    let raw: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let p = QuantParams { bits: 6, symmetric: true, group_size: g as u32, sub6: false, uneven: false };
    let q = quantize(DType::F32, &[n as u64, k as u64], &raw, p).unwrap();
    let cpu = dequantize_f32(&[n as u64, k as u64], p, &q.payload).unwrap();
    let rel_w: f32 = {
        let num: f32 = cpu.iter().zip(&w).map(|(a, b)| (a - b) * (a - b)).sum();
        (num / w.iter().map(|b| b * b).sum::<f32>()).sqrt()
    };
    eprintln!("6-bit weight rel err {rel_w:.4}");
    assert!(rel_w < 0.03);
    let pay = ctx.upload(&q.payload).unwrap();
    // dequant rows 10..60
    let out = ctx.alloc((50 * k * 2) as u64).unwrap();
    ctx.dequant_bf16_rows(pay.view(), out.view(), n, k, g, 6, true, 10, 50).unwrap();
    let mut ob = vec![0u8; 50 * k * 2];
    out.download(&mut ob).unwrap();
    let mut md = 0f32;
    for (i, c) in ob.chunks_exact(2).enumerate() {
        let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
        md = md.max((v - cpu[10 * k + i]).abs());
    }
    eprintln!("dequant max diff {md:e}");
    assert!(md < 2e-3, "dequant differs: {md}");
    // GEMV, m = 1 and 3
    for m in [1usize, 3] {
        let x = rnd(m * k, 9 + m as u32);
        let xb = ctx.upload_f32(&x).unwrap();
        let y = ctx.alloc((m * n * 4) as u64).unwrap();
        ctx.qgemv(xb.view(), pay.view(), y.view(), m, n, k, g, 6, true).unwrap();
        let yd = ctx.download_f32(y.view(), m * n).unwrap();
        let mut md = 0f32;
        for t in 0..m {
            for r in 0..n {
                let refv: f32 = (0..k).map(|j| cpu[r * k + j] * x[t * k + j]).sum();
                md = md.max((yd[t * n + r] - refv).abs() / (refv.abs() + 1e-2));
            }
        }
        eprintln!("gemv m {m} max rel diff {md:e}");
        assert!(md < 1e-3, "gemv m {m} differs: {md}");
    }
}

/// 12-26: rows of a 6-bit word table read by id (tied models keep the table packed) equal the CPU dequantizer exactly.
#[test]
fn q6_embedding_rows_match_cpu() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let dev = std::env::var("ATSE_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = cuda.context(dev).unwrap();
    if !ctx.has_embed_quant6() {
        panic!("the CUDA backend has no embed_quant6: rebuild it");
    }
    for (k, g) in [(1024usize, 32usize), (320, 64), (512, 128)] {
        let n = 200usize;
        let raw: Vec<u8> = rnd(n * k, 5).iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = QuantParams { bits: 6, symmetric: true, group_size: g as u32, sub6: false, uneven: false };
        let q = quantize(DType::F32, &[n as u64, k as u64], &raw, p).unwrap();
        let cpu = dequantize_f32(&[n as u64, k as u64], p, &q.payload).unwrap();
        let pay = ctx.upload(&q.payload).unwrap();
        let ids = [199i32, 0, 7, 7, 131];
        let idb = ctx.upload_i32(&ids).unwrap();
        let out = ctx.alloc((ids.len() * k * 4) as u64).unwrap();
        ctx.embed_quant(pay.view(), idb.view(), out.view(), ids.len(), n, k, 6, g, true, &ids).unwrap();
        let got = ctx.download_f32(out.view(), ids.len() * k).unwrap();
        for (t, &id) in ids.iter().enumerate() {
            assert_eq!(&got[t * k..(t + 1) * k], &cpu[id as usize * k..(id as usize + 1) * k], "k {k} g {g} row {id}");
        }
        assert!(ctx.embed_quant(pay.view(), idb.view(), out.view(), ids.len(), 150, k, 6, g, true, &ids).is_err());
    }
}
