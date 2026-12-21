//! GPU op tests against CPU references, run on every CUDA device present.
//! Skipped (with a message) when the backend library or a GPU is unavailable.
#![allow(clippy::needless_range_loop)] // index-based loops mirror the math of the references

use std::sync::Arc;

use atse_core::DType;
use atse_cuda::{Context, Cuda, DeviceBuffer, NraSpec};
use atse_format::QuantParams;
use half::bf16;

fn devices() -> Vec<(Arc<Cuda>, Context)> {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built (scripts/build_cuda.ps1)");
        return vec![];
    };
    let n = cuda.device_count().unwrap();
    if n == 0 {
        eprintln!("SKIP: no CUDA device");
    }
    (0..n).map(|d| (cuda.clone(), cuda.context(d).unwrap())).collect()
}

fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x as f32 / u32::MAX as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect()
}

fn round_bf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| bf16::from_f32(*x).to_f32()).collect()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn matmul_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f64;
            for t in 0..k {
                acc += x[i * k + t] as f64 * w[j * k + t] as f64;
            }
            y[i * n + j] = acc as f32;
        }
    }
    y
}

#[test]
fn device_info_and_pool() {
    for (cuda, ctx) in devices() {
        let info = cuda.device_info(ctx.device()).unwrap();
        eprintln!("device {}: {} sm_{}{}", info.index, info.name, info.compute_capability.0, info.compute_capability.1);
        assert!(info.total_mem_bytes > 0);
        let a = ctx.alloc(1000).unwrap();
        let ptr = a.view().ptr();
        drop(a);
        let b = ctx.alloc(900).unwrap(); // same size class -> pool hit
        assert_eq!(b.view().ptr(), ptr);
        let s = ctx.pool_stats().unwrap();
        assert!(s.pool_hits >= 1 && s.in_use_bytes >= 900);
        assert!(b.view().slice(0, 2000).is_err(), "out-of-bounds view must fail");
        let big = ctx.alloc(1 << 50);
        assert_eq!(big.err().unwrap().status, atse_cuda::status::OUT_OF_MEMORY);
        let data: Vec<u8> = (0..900).map(|i| i as u8).collect();
        b.upload(&data).unwrap();
        let mut back = vec![0u8; 900];
        b.download(&mut back).unwrap();
        assert_eq!(back, data);
    }
}

#[test]
fn gemm_bf16_matches_reference() {
    for (_, ctx) in devices() {
        for (m, n, k) in [(1, 3072, 1024), (7, 96, 200), (64, 128, 256)] {
            let x = round_bf16(&rnd(m * k, 1, 1.0));
            let w = round_bf16(&rnd(n * k, 2, 0.05));
            let dx = ctx.upload(&to_bf16_bytes(&x)).unwrap();
            let dw = ctx.upload(&to_bf16_bytes(&w)).unwrap();
            let dy = ctx.alloc((m * n * 4) as u64).unwrap();
            ctx.gemm_bf16(dx.view(), dw.view(), dy.view(), m, n, k, 0.0).unwrap();
            let y = ctx.download_f32(dy.view(), m * n).unwrap();
            let r = matmul_ref(&x, &w, m, n, k);
            assert!(max_rel(&y, &r) < 1e-4, "gemm {m}x{n}x{k}: {}", max_rel(&y, &r));
            assert!(ctx.gemm_bf16(dx.view(), dw.view(), dy.view(), m + 1, n, k, 0.0).is_err(), "shape check");
            if k % 8 == 0 {
                let dxf = ctx.upload_f32(&x).unwrap();
                ctx.gemv_bf16(dxf.view(), dw.view(), dy.view(), m, n, k).unwrap();
                let y = ctx.download_f32(dy.view(), m * n).unwrap();
                assert!(max_rel(&y, &r) < 1e-5, "gemv {m}x{n}x{k}: {}", max_rel(&y, &r));
                // 12-19 (U0): verify steps run up to 8 rows in one launch; each row must equal its own m = 1 launch
                for r in 0..m.min(8) {
                    let one = ctx.alloc((n * 4) as u64).unwrap();
                    let xr = dxf.view().slice((r * k * 4) as u64, (k * 4) as u64).unwrap();
                    ctx.gemv_bf16(xr, dw.view(), one.view(), 1, n, k).unwrap();
                    let o = ctx.download_f32(one.view(), n).unwrap();
                    assert!(o.iter().zip(&y[r * n..(r + 1) * n]).all(|(a, b)| a.to_bits() == b.to_bits()), "gemv row {r} of {m}");
                }
            }
        }
    }
}

#[test]
fn elementwise_norm_rope_embedding_argmax() {
    for (_, ctx) in devices() {
        let (rows, cols) = (5, 1000);
        let x = rnd(rows * cols, 3, 2.0);
        let w = rnd(cols, 4, 1.0);
        let dx = ctx.upload_f32(&x).unwrap();
        let dw = ctx.upload_f32(&w).unwrap();
        let out = ctx.alloc((rows * cols * 4) as u64).unwrap();
        ctx.rmsnorm(dx.view(), dw.view(), out.view(), rows, cols, 1e-6, false).unwrap();
        let got = ctx.download_f32(out.view(), rows * cols).unwrap();
        let mut r = vec![0f32; rows * cols];
        for i in 0..rows {
            let row = &x[i * cols..(i + 1) * cols];
            let inv = 1.0 / ((row.iter().map(|v| (v * v) as f64).sum::<f64>() / cols as f64 + 1e-6).sqrt());
            for j in 0..cols {
                r[i * cols + j] = (row[j] as f64 * inv * w[j] as f64) as f32;
            }
        }
        assert!(max_rel(&got, &r) < 1e-5);

        // RoPE (rotate-half) on [tokens=3, heads=2, dim=8].
        let (t, h, d) = (3, 2, 8);
        let q = rnd(t * h * d, 5, 1.0);
        let pos = [0i32, 5, 1000];
        let dq = ctx.upload_f32(&q).unwrap();
        let dp = ctx.upload_i32(&pos).unwrap();
        ctx.rope(dq.view(), dp.view(), t, h, d, 1_000_000.0).unwrap();
        let got = ctx.download_f32(dq.view(), t * h * d).unwrap();
        let mut r = q.clone();
        for ti in 0..t {
            for hi in 0..h {
                for i in 0..d / 2 {
                    let f = 1.0 / 1_000_000f64.powf(2.0 * i as f64 / d as f64);
                    let a = pos[ti] as f64 * f;
                    let base = (ti * h + hi) * d;
                    let (x1, x2) = (q[base + i] as f64, q[base + i + d / 2] as f64);
                    r[base + i] = (x1 * a.cos() - x2 * a.sin()) as f32;
                    r[base + i + d / 2] = (x2 * a.cos() + x1 * a.sin()) as f32;
                }
            }
        }
        assert!(max_rel(&got, &r) < 2e-4, "rope {}", max_rel(&got, &r));

        // silu_mul + add
        let g = rnd(100, 6, 3.0);
        let u = rnd(100, 7, 1.0);
        let (dg, du) = (ctx.upload_f32(&g).unwrap(), ctx.upload_f32(&u).unwrap());
        let o = ctx.alloc(400).unwrap();
        ctx.silu_mul(dg.view(), du.view(), o.view(), 100, false).unwrap();
        ctx.add(o.view(), du.view(), 100).unwrap();
        let got = ctx.download_f32(o.view(), 100).unwrap();
        let r: Vec<f32> = g.iter().zip(&u).map(|(a, b)| a / (1.0 + (-a).exp()) * b + b).collect();
        assert!(max_rel(&got, &r) < 1e-5);

        // embedding (bf16 table) + argmax
        let (vocab, hid) = (50, 16);
        let table = round_bf16(&rnd(vocab * hid, 8, 1.0));
        let dt = ctx.upload(&to_bf16_bytes(&table)).unwrap();
        let ids = [3i32, 49, 0];
        let di = ctx.upload_i32(&ids).unwrap();
        let de = ctx.alloc((3 * hid * 4) as u64).unwrap();
        ctx.embedding(dt.view(), di.view(), de.view(), 3, hid, vocab, &ids).unwrap();
        let got = ctx.download_f32(de.view(), 3 * hid).unwrap();
        for (t, &id) in ids.iter().enumerate() {
            assert_eq!(&got[t * hid..(t + 1) * hid], &table[id as usize * hid..(id as usize + 1) * hid]);
        }
        assert!(ctx.embedding(dt.view(), di.view(), de.view(), 3, hid, vocab, &[3, 50, 0]).is_err());
        let logits = rnd(2 * 70_000, 9, 1.0);
        let dl = ctx.upload_f32(&logits).unwrap();
        let da = ctx.alloc(8).unwrap();
        ctx.argmax(dl.view(), da.view(), 2, 70_000).unwrap();
        let got = ctx.download_i32(da.view(), 2).unwrap();
        for r in 0..2 {
            let row = &logits[r * 70_000..(r + 1) * 70_000];
            let best = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            assert_eq!(got[r] as usize, best);
        }
    }
}

#[test]
fn attention_with_gqa_and_causal_mask() {
    for (_, ctx) in devices() {
      for kv_half in [false, true] {
        let (heads, kvh, d, max_t) = (4, 2, 16, 32);
        // Prefill 5 tokens at positions 0..5, then decode 1 token at position 5.
        let mut kc = vec![0f32; kvh * max_t * d];
        let mut vc = vec![0f32; kvh * max_t * d];
        let elem = Context::kv_elem_bytes(kv_half);
        let dkc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let dvc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let prefill: Vec<i32> = (5..25).collect(); // 20 tokens: cuBLAS GEMM path
        for (positions, seed) in [(vec![0i32, 1, 2, 3, 4], 10u32), (vec![5], 20), (prefill, 30), (vec![25], 40)] {
            let t = positions.len();
            let q = rnd(t * heads * d, seed, 1.0);
            let k = rnd(t * kvh * d, seed + 1, 1.0);
            let v = rnd(t * kvh * d, seed + 2, 1.0);
            let (dq, dk, dv) = (ctx.upload_f32(&q).unwrap(), ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap());
            let dp = ctx.upload_i32(&positions).unwrap();
            ctx.kv_store(dk.view(), dv.view(), dkc.view(), dvc.view(), dp.view(), t, kvh, d, max_t, &positions, kv_half).unwrap();
            for ti in 0..t {
                for h in 0..kvh {
                    for i in 0..d {
                        kc[(h * max_t + positions[ti] as usize) * d + i] = k[(ti * kvh + h) * d + i];
                        vc[(h * max_t + positions[ti] as usize) * d + i] = v[(ti * kvh + h) * d + i];
                    }
                }
            }
            let scratch = ctx.alloc(Context::attention_scratch_bytes(t, heads, d, max_t)).unwrap();
            let out = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            // Tight bound, and a fixed bound (graph mode) must give the same result.
            ctx.attention(dq.view(), dkc.view(), dvc.view(), dp.view(), out.view(), scratch.view(), t, heads, kvh, d, max_t, &positions, None, kv_half).unwrap();
            let got = ctx.download_f32(out.view(), t * heads * d).unwrap();
            ctx.attention(dq.view(), dkc.view(), dvc.view(), dp.view(), out.view(), scratch.view(), t, heads, kvh, d, max_t, &positions, Some(max_t), kv_half).unwrap();
            // Different score strides can select different cuBLAS kernels: equal up to rounding.
            let fixed = ctx.download_f32(out.view(), t * heads * d).unwrap();
            assert!(max_rel(&fixed, &got) < 1e-4, "fixed vs tight bound: {}", max_rel(&fixed, &got));
            let mut r = vec![0f32; t * heads * d];
            for ti in 0..t {
                for h in 0..heads {
                    let kh = h / (heads / kvh);
                    let p = positions[ti] as usize;
                    let s: Vec<f64> = (0..=p)
                        .map(|j| (0..d).map(|i| q[(ti * heads + h) * d + i] as f64 * kc[(kh * max_t + j) * d + i] as f64).sum::<f64>() / (d as f64).sqrt())
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for i in 0..d {
                        r[(ti * heads + h) * d + i] = (0..=p).map(|j| e[j] / z * vc[(kh * max_t + j) * d + i] as f64).sum::<f64>() as f32;
                    }
                }
            }
            let tol = if kv_half { 3e-3 } else { 1e-5 };
            assert!(max_rel(&got, &r) < tol, "attention t={t} half={kv_half}: {}", max_rel(&got, &r));
        }
        let bad_pos = [40i32];
        let dp = ctx.upload_i32(&bad_pos).unwrap();
        let x = ctx.alloc(4096).unwrap();
        assert!(ctx.attention(x.view(), dkc.view(), dvc.view(), dp.view(), x.view(), x.view(), 1, heads, kvh, d, max_t, &bad_pos, None, kv_half).is_err());
      }
    }
}

#[test]
fn graph_capture_and_replay() {
    for (_, ctx) in devices() {
        let x = ctx.upload_f32(&[1.0, 2.0, 3.0]).unwrap();
        let y = ctx.upload_f32(&[10.0, 20.0, 30.0]).unwrap();
        let g = ctx.capture(|| ctx.add(x.view(), y.view(), 3)).unwrap_or_else(|e| panic!("capture failed: {e}"));
        // Capture records only: nothing has executed yet.
        assert_eq!(ctx.download_f32(x.view(), 3).unwrap(), [1.0, 2.0, 3.0]);
        for _ in 0..3 {
            g.launch().unwrap();
        }
        assert_eq!(ctx.download_f32(x.view(), 3).unwrap(), [31.0, 62.0, 93.0]);
        // A failing op inside capture aborts cleanly and the context stays usable.
        assert!(ctx.capture(|| ctx.add(x.view(), y.view(), 1000)).is_err());
        ctx.add(x.view(), y.view(), 3).unwrap();
        assert_eq!(ctx.download_f32(x.view(), 3).unwrap(), [41.0, 82.0, 123.0]);
    }
}

#[test]
fn quantized_kernels_match_cpu_quantizer() {
    for (_, ctx) in devices() {
        for (bits, sym, group) in [(8u8, true, 128u32), (8, true, 0), (4, false, 128), (4, false, 32), (4, true, 64), (8, false, 64)] {
            let (n, k) = (96usize, 512usize);
            let w = rnd(n * k, 11, 0.05);
            let raw = atse_compression::quant::from_f32(DType::BF16, &w).unwrap();
            let p = QuantParams { bits, symmetric: sym, group_size: group, sub6: false, uneven: false };
            let q = atse_compression::quant::quantize(DType::BF16, &[n as u64, k as u64], &raw, p).unwrap();
            let deq_cpu = atse_compression::quant::dequantize_f32(&[n as u64, k as u64], p, &q.payload).unwrap();
            let dp = ctx.upload(&q.payload).unwrap();

            // dequant -> bf16 must equal CPU dequant rounded to bf16 exactly.
            let dout = ctx.alloc((n * k * 2) as u64).unwrap();
            ctx.dequant_bf16(dp.view(), dout.view(), n, k, group as usize, bits, sym).unwrap();
            let mut bytes = vec![0u8; n * k * 2];
            dout.download(&mut bytes).unwrap();
            let gpu: Vec<f32> = bytes.as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes(*c).to_f32()).collect();
            assert_eq!(gpu, round_bf16(&deq_cpu), "dequant bits={bits} sym={sym} g={group}");

            // fused qgemv vs x · dequant(W)^T computed in f64.
            for m in [1usize, 3, 9] {
                let x = rnd(m * k, 12 + m as u32, 1.0);
                let dx = ctx.upload_f32(&x).unwrap();
                let dy = ctx.alloc((m * n * 4) as u64).unwrap();
                ctx.qgemv(dx.view(), dp.view(), dy.view(), m, n, k, group as usize, bits, sym).unwrap();
                let y = ctx.download_f32(dy.view(), m * n).unwrap();
                let r = matmul_ref(&x, &deq_cpu, m, n, k);
                assert!(max_rel(&y, &r) < 1e-5, "qgemv m={m} bits={bits} sym={sym} g={group}: {}", max_rel(&y, &r));
            }
        }
    }
}


#[test]
fn vq_kernels_match_cpu_decoder() {
    use atse_format::VqParams;
    use atse_cuda::VqSpec;
    for (_, ctx) in devices() {
        let (n, k, group) = (96usize, 512usize, 128usize);
        // (dim, index_bits, stages): fast paths (8-bit, dim 4 / 8, 1..4 stages) and the generic kernel.
        for (d, bits, stages) in [(4usize, 8u8, 1usize), (8, 8, 1), (8, 8, 2), (8, 8, 3), (4, 8, 2), (8, 8, 4), (2, 8, 2), (4, 10, 1)] {
            let q = VqSpec { dim: d, index_bits: bits, group, stages };
            let p = VqParams { dim: d as u8, index_bits: bits, group: group as u32, stages: stages as u8 };
            let ksz = 1usize << bits;
            // Random payload: indices of every stage, positive scales, codebooks in [-1, 1].
            let nidx = stages * n * k / d;
            let idx: Vec<usize> = (0..nidx).map(|i| ((i * 2654435761usize) >> 7) % ksz).collect();
            let mut payload: Vec<u8> = if bits <= 8 {
                idx.iter().map(|&i| i as u8).collect()
            } else {
                idx.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect()
            };
            let scales = rnd(n * k / group, 21, 0.05);
            let cb = rnd(stages * ksz * d, 22 + stages as u32, 1.0);
            payload.extend(scales.iter().flat_map(|s| half::f16::from_f32(s.abs() + 0.01).to_le_bytes()));
            payload.extend(cb.iter().flat_map(|c| half::f16::from_f32(*c).to_le_bytes()));
            assert_eq!(payload.len() as u64, Context::vq_payload_bytes(n, k, q));
            let wq = atse_compression::vq::dequantize_f32(&[n as u64, k as u64], p, &payload).unwrap();
            let dp = ctx.upload(&payload).unwrap();
            let out = ctx.alloc((n * k * 2) as u64).unwrap();
            ctx.vq_dequant_bf16(dp.view(), out.view(), n, k, q).unwrap();
            let mut b = vec![0u8; n * k * 2];
            out.download(&mut b).unwrap();
            let gpu: Vec<f32> = b.as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes(*c).to_f32()).collect();
            assert_eq!(gpu, round_bf16(&wq), "vq dequant must equal the CPU decoder ({q:?})");
            // Row range (tiling) gives the same rows.
            let part = ctx.alloc((32 * k * 2) as u64).unwrap();
            ctx.vq_dequant_bf16_rows(dp.view(), part.view(), n, k, q, 40, 32).unwrap();
            let mut pb = vec![0u8; 32 * k * 2];
            part.download(&mut pb).unwrap();
            assert_eq!(&pb[..], &b[40 * k * 2..72 * k * 2], "row-range dequant ({q:?})");
            if !Context::vq_gemv_supported(k, q) {
                assert!(ctx.vq_gemv(dp.view(), dp.view(), dp.view(), 1, n, k, q).is_err(), "{q:?} has no fused kernel");
                continue;
            }
            for m in [1usize, 3, 7] {
                let x = rnd(m * k, 30 + m as u32, 1.0);
                let dx = ctx.upload_f32(&x).unwrap();
                let dy = ctx.alloc((m * n * 4) as u64).unwrap();
                ctx.vq_gemv(dx.view(), dp.view(), dy.view(), m, n, k, q).unwrap();
                let y = ctx.download_f32(dy.view(), m * n).unwrap();
                let r = matmul_ref(&x, &wq, m, n, k);
                assert!(max_rel(&y, &r) < 1e-5, "vq_gemv m={m} {q:?}: {}", max_rel(&y, &r));
            }
        }
    }
}

#[test]
fn gemm_bf16_ldc_writes_column_blocks() {
    for (_, ctx) in devices() {
        let (m, n, k) = (37, 300, 256);
        let x = round_bf16(&rnd(m * k, 3, 1.0));
        let w = round_bf16(&rnd(n * k, 4, 0.05));
        let dx = ctx.upload(&to_bf16_bytes(&x)).unwrap();
        let dw = ctx.upload(&to_bf16_bytes(&w)).unwrap();
        let full = ctx.alloc((m * n * 4) as u64).unwrap();
        ctx.gemm_bf16(dx.view(), dw.view(), full.view(), m, n, k, 0.0).unwrap();
        let yf = ctx.download_f32(full.view(), m * n).unwrap();
        let dy = ctx.alloc((m * n * 4) as u64).unwrap();
        ctx.memset(dy.view(), 0xff).unwrap();
        let mut r = 0;
        for rows in [128usize, 100, 72] {
            let wv = dw.view().slice((r * k * 2) as u64, (rows * k * 2) as u64).unwrap();
            let dst = dy.view().slice((r * 4) as u64, dy.bytes() - (r * 4) as u64).unwrap();
            ctx.gemm_bf16_ldc(dx.view(), wv, dst, m, rows, k, n, 0.0).unwrap();
            r += rows;
        }
        let y = ctx.download_f32(dy.view(), m * n).unwrap();
        let r = matmul_ref(&x, &w, m, n, k);
        assert!(max_rel(&y, &r) < 1e-4, "ldc tiles vs reference: {}", max_rel(&y, &r));
        assert!(max_rel(&y, &yf) < 1e-5, "ldc tiles vs full gemm: {}", max_rel(&y, &yf));
        assert!(ctx.gemm_bf16_ldc(dx.view(), dw.view(), dy.view(), m, n, k, n - 1, 0.0).is_err(), "ldc < n");
        let short = dy.view().slice(0, ((m - 1) * n * 4) as u64).unwrap();
        assert!(ctx.gemm_bf16_ldc(dx.view(), dw.view(), short, m, n, k, n, 0.0).is_err(), "y bounds");
    }
}

/// 12-19: 5- and 6-bit experts with two-level scales read as stored (table group code 3) give the same bits as with the scales
/// expanded to one f16 per group of 32 (code 2): decode (t = 1), verify (4) and tiled prompt steps (64).
#[test]
fn moe_two_level_scales_match_expanded() {
    let half = |v: f32| half::f16::from_f32(v);
    for (_, ctx) in devices() {
        if !ctx.has_moe_sub6() {
            eprintln!("skipped: the CUDA library has no two-level scales");
            continue;
        }
        let (h, i, ne, k) = (256usize, 512usize, 4usize, 3usize);
        let mut s = 12345u64;
        let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let (mut keep, mut two, mut plain) = (Vec::new(), Vec::new(), Vec::new());
        for e in 0..ne {
            let (bgu, bd) = [(5usize, 5usize), (6, 6), (5, 6), (6, 5)][e % 4];   // gate / up and down widths
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (n, c, bits) in [(i, h, bgu), (i, h, bgu), (h, i, bd)] {
                let codes: Vec<u8> = (0..n * c * bits / 8).map(|_| r() as u8).collect();
                let g = n * c / 32;
                let sc: Vec<u32> = (0..g).map(|_| r() % 64).collect();
                let sup: Vec<half::f16> = (0..n * c / 256).map(|_| half(1e-4 + (r() % 1000) as f32 * 3e-6)).collect();
                let mut packed: Vec<u8> = sc.chunks_exact(4)
                    .flat_map(|q| (q[0] | q[1] << 6 | q[2] << 12 | q[3] << 18).to_le_bytes()[..3].to_vec()).collect();
                packed.extend(sup.iter().flat_map(|v| v.to_le_bytes()));
                let exp: Vec<u8> = (0..g).flat_map(|j| half(sc[j] as f32 * sup[j / 8].to_f32()).to_le_bytes()).collect();
                let (dc, dp, de) = (ctx.upload(&codes).unwrap(), ctx.upload(&packed).unwrap(), ctx.upload(&exp).unwrap());
                a.extend([dc.view().ptr(), dp.view().ptr()]);
                b.extend([dc.view().ptr(), de.view().ptr()]);
                keep.push((dc, dp, de));
            }
            let fmt = (bgu | bd << 8) as u64;
            a.push(fmt | 3 << 16 | 3 << 24);
            b.push(fmt | 2 << 16 | 2 << 24);
            two.extend(a);
            plain.extend(b);
        }
        let up = |t: &[u64]| ctx.upload(&t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let (two, plain) = (up(&two), up(&plain));
        for t in [1usize, 4, 64] {
            let x = ctx.upload_f32(&rnd(t * h, 7, 1.0)).unwrap();
            let idx: Vec<u8> = (0..t * k).flat_map(|j| (((j / k + j % k) % ne) as i32).to_le_bytes()).collect();
            let idx = ctx.upload(&idx).unwrap();
            let w = ctx.upload_f32(&vec![1.0 / k as f32; t * k]).unwrap();
            let scr = ctx.alloc(ctx.moe_b4_scratch(t, k, h, i).unwrap()).unwrap();
            let run = |tab: &DeviceBuffer| {
                let out = ctx.alloc((t * h * 4) as u64).unwrap();
                let spec = NraSpec { kind: 2, bits: 4, group: 128 };
                ctx.moe_b4_decode(x.view(), tab.view(), idx.view(), w.view(), t, k, h, i, spec, scr.view(), None, None, out.view()).unwrap();
                ctx.download_f32(out.view(), t * h).unwrap()
            };
            let (a, b) = (run(&two), run(&plain));
            assert!(a.iter().any(|v| *v != 0.0) && a.iter().all(|v| v.is_finite()), "t {t}: empty output");
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "t {t}: layouts differ");
        }
    }
}

/// 12-19: a long prompt chunk (the 32 x 32 expert kernels, t >= 128) gives what the same tokens give one at a time (the
/// per-slot decode kernels), for 3-, 4-, 5-, 6-bit and bf16 experts mixed in one table.
#[test]
fn moe_prompt_chunk_matches_single_tokens() {
    for (_, ctx) in devices() {
        let (h, i, k) = (256usize, 512usize, 3usize);
        let fmts: [(usize, usize); 7] = [(5, 5), (6, 6), (4, 4), (5, 6), (3, 3), (16, 16), (4, 5)];
        let mut s = 99u64;
        let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let (mut keep, mut tab) = (Vec::new(), Vec::<u64>::new());
        for (bgu, bd) in fmts {
            for (n, c, bits) in [(i, h, bgu), (i, h, bgu), (h, i, bd)] {
                let f32s = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                let (codes, aux): (Vec<u8>, Vec<u8>) = match bits {
                    16 => ((0..n * c).flat_map(|_| half::bf16::from_f32((r() % 2001) as f32 * 1e-5 - 0.01).to_le_bytes()).collect(),
                           vec![0u8; 16]),
                    5 | 6 => ((0..n * c * bits / 8).map(|_| r() as u8).collect(),
                              (0..n * c / 128).flat_map(|_| half::f16::from_f32(1e-4 + (r() % 1000) as f32 * 1e-6).to_le_bytes()).collect()),
                    _ => {
                        let mods = n * ((c / 128) * 4).div_ceil(32) * 4;
                        let nlev = 1usize << bits;
                        let mut a: Vec<f32> = (0..n + c).map(|_| 0.05 + (r() % 1000) as f32 * 5e-5).collect();
                        a.extend((0..nlev).map(|q| q as f32 - (nlev as f32 - 1.0) / 2.0));
                        a.extend((0..16).map(|q| 0.5 + q as f32 / 16.0));
                        ((0..n * c * bits / 8 + mods).map(|_| r() as u8).collect(), f32s(a))
                    }
                };
                let (dc, da) = (ctx.upload(&codes).unwrap(), ctx.upload(&aux).unwrap());
                tab.extend([dc.view().ptr(), da.view().ptr()]);
                keep.push((dc, da));
            }
            tab.push((bgu | bd << 8) as u64);
        }
        let tab = ctx.upload(&tab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let spec = || NraSpec { kind: 2, bits: 4, group: 128 };
        // 331 tokens: full, partial and single-slot tiles; 128: the threshold
        for t in [128usize, 331] {
            let xs = rnd(t * h, 11, 1.0);
            let ids: Vec<i32> = (0..t * k).map(|j| { let (a, q) = (j / k, j % k);
                if a == 0 { q as i32 } else { (if q == 0 { a * a % 3 } else if q == 1 { 3 + a % 2 } else { 5 + (a % 9 == 0) as usize }) as i32 } }).collect();
            let wt: Vec<f32> = (0..t * k).map(|j| 0.1 + (j % 7) as f32 * 0.1).collect();
            let run = |x: &[f32], id: &[i32], w: &[f32]| {
                let t = id.len() / k;
                let x = ctx.upload_f32(x).unwrap();
                let id = ctx.upload(&id.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                let w = ctx.upload_f32(w).unwrap();
                let scr = ctx.alloc(ctx.moe_b4_scratch(t, k, h, i).unwrap()).unwrap();
                let out = ctx.alloc((t * h * 4) as u64).unwrap();
                ctx.moe_b4_decode(x.view(), tab.view(), id.view(), w.view(), t, k, h, i, spec(), scr.view(), None, None, out.view()).unwrap();
                ctx.download_f32(out.view(), t * h).unwrap()
            };
            let all = run(&xs, &ids, &wt);
            for a in 0..t {
                let one = run(&xs[a * h..(a + 1) * h], &ids[a * k..(a + 1) * k], &wt[a * k..(a + 1) * k]);
                let m = one.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(m > 0.0 && m.is_finite(), "t {t} token {a}: empty");
                // silu_mul + int8 re-quantization between the two products: a rounding step of one code can differ
                let e = one.iter().zip(&all[a * h..]).fold(0f32, |e, (p, q)| e.max((p - q).abs()));
                assert!(e <= 2e-3 * m, "t {t} token {a}: max difference {e} of {m}");
            }
        }
        drop(keep);
    }
}

/// 12-21: experts with uneven 5-bit levels (table format 21) give what the same weights give as bf16 experts (format 16), in every
/// path: decode (t = 1), verify (4), tiled (64) and tensor-core (331) steps. Scales are powers of two, so bf16 holds the weights exactly.
#[test]
fn moe_uneven_levels_match_bf16() {
    use atse_format::QuantParams;
    for (_, ctx) in devices() {
        if !ctx.has_moe_uneven5() {
            eprintln!("skipped: the CUDA library has no uneven levels");
            continue;
        }
        let (h, i, ne, k) = (256usize, 512usize, 4usize, 3usize);
        let mut s = 4242u64;
        let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let (mut keep, mut a, mut b) = (Vec::new(), Vec::<u64>::new(), Vec::<u64>::new());
        for _ in 0..ne {
            for (n, c) in [(i, h), (i, h), (h, i)] {
                let codes: Vec<u8> = (0..n * c / 8 * 5).map(|_| r() as u8).collect();
                let sc: Vec<u8> = (0..n * c / 32).flat_map(|_| half::f16::from_f32(1.0 / (1u32 << (9 + r() % 4)) as f32).to_le_bytes()).collect();
                let p = QuantParams { bits: 5, symmetric: true, group_size: 32, sub6: false, uneven: true };
                let w = atse_compression::quant::dequantize_f32(&[n as u64, c as u64], p, &[codes.clone(), sc.clone()].concat()).unwrap();
                assert_eq!(w, round_bf16(&w), "the weights are exact in bf16");
                let (dc, ds, dw) = (ctx.upload(&codes).unwrap(), ctx.upload(&sc).unwrap(), ctx.upload(&to_bf16_bytes(&w)).unwrap());
                a.extend([dc.view().ptr(), ds.view().ptr()]);
                b.extend([dw.view().ptr(), dw.view().ptr()]);
                keep.push((dc, ds, dw));
            }
            a.push(21 | 2 << 16 | 2 << 24);
            b.push(16);
        }
        let up = |t: &[u64]| ctx.upload(&t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let (a, b) = (up(&a), up(&b));
        for t in [1usize, 4, 64, 331] {
            let x = ctx.upload_f32(&rnd(t * h, 7, 1.0)).unwrap();
            let idx: Vec<u8> = (0..t * k).flat_map(|j| (((j / k + j % k) % ne) as i32).to_le_bytes()).collect();
            let idx = ctx.upload(&idx).unwrap();
            let w = ctx.upload_f32(&vec![1.0 / k as f32; t * k]).unwrap();
            let scr = ctx.alloc(ctx.moe_b4_scratch(t, k, h, i).unwrap()).unwrap();
            let run = |tab: &DeviceBuffer| {
                let out = ctx.alloc((t * h * 4) as u64).unwrap();
                let spec = NraSpec { kind: 2, bits: 4, group: 128 };
                ctx.moe_b4_decode(x.view(), tab.view(), idx.view(), w.view(), t, k, h, i, spec, scr.view(), None, None, out.view()).unwrap();
                ctx.download_f32(out.view(), t * h).unwrap()
            };
            let (p, q) = (run(&a), run(&b));
            for tok in 0..t {
                let (p, q) = (&p[tok * h..(tok + 1) * h], &q[tok * h..(tok + 1) * h]);
                let m = q.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(m > 0.0 && m.is_finite(), "t {t}: empty output");
                let e = p.iter().zip(q).fold(0f32, |e, (p, q)| e.max((p - q).abs()));
                assert!(e <= 2e-3 * m, "t {t} token {tok}: max difference {e} of {m}");
            }
        }
    }
}
