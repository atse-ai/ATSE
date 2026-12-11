//! VRAM plan step 2 (2026-11-30): the kvc8 cache with 4-bit V (atse_cuda_kvc8_v_bits(4); engine ATSE_KVC8_V=4), every
//! device. One test function (the V format is process-wide backend state; this file is its own test binary, so the
//! 8-bit tests in kvc8.rs are not affected):
//! 1. chunked / one / single-token stores give identical buffers; the dequantized V equals a host reference of the
//!    4-bit formulas (per row and 32-dim group: lo16 = f16(min), s16 = f16((max - lo16) / 15), code =
//!    clamp(rint((x - lo16) / s16), 0, 15), x' = lo16 + code s16) on >= 99.9% of values, within one step elsewhere;
//!    K is unchanged (= the 8-bit reference) ; the V error vs the f16 input is printed for the record;
//! 2. single-token attention (v2 kernel and v1 via the same entry) on the packed cache vs an f64 reference on the
//!    dequantized cache (GQA 1 / 2 / 4 / 8, closed and open K groups);
//! 3. kvc8_qkr (fused single-token path) == rmsnorm + rope + kvc8_store bit for bit with 4-bit V.
//! The V buffers are allocated with Context::kvc8_v_bytes(.., 4) (80 bytes per row), so any write past the 4-bit
//! layout would show up as a size-check error or a corrupted neighbour.

use atse_cuda::{Context, Cuda};
use half::f16;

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

fn h(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

/// 4-bit V reference of one 32-value group (inputs already f16-rounded): (dequantized values, step s16).
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn v4_group(x: &[f32]) -> (Vec<f32>, f32) {
    let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let lo16 = h(lo);
    let s16 = h((hi - lo16) / 15.0);
    let out = x.iter().map(|&v| {
        let c = if s16 > 0.0 { ((v - lo16) / s16).round_ties_even().clamp(0.0, 15.0) } else { 0.0 };
        lo16 + c * s16
    }).collect();
    (out, s16)
}

/// dequantized V [kvh][n][d] (f32, before the f16 rounding of the dequant output) and the step per value
fn v_reference(v: &[f32], kvh: usize, d: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut vo, mut st) = (vec![0f32; kvh * n * d], vec![0f32; kvh * n * d]);
    for hh in 0..kvh {
        for p in 0..n {
            for g in 0..d / 32 {
                let x: Vec<f32> = (0..32).map(|e| h(v[(p * kvh + hh) * d + g * 32 + e])).collect();
                let (q, s) = v4_group(&x);
                for e in 0..32 {
                    vo[(hh * n + p) * d + g * 32 + e] = q[e];
                    st[(hh * n + p) * d + g * 32 + e] = s;
                }
            }
        }
    }
    (vo, st)
}

struct Cache {
    kb: atse_cuda::DeviceBuffer,
    vb: atse_cuda::DeviceBuffer,
}

#[allow(clippy::too_many_arguments)]
fn store(ctx: &Context, c: &Cache, k: &[f32], v: &[f32], kvh: usize, d: usize, mt: usize, p0: usize, n: usize) {
    let row = kvh * d;
    let kd = ctx.upload_f32(&k[p0 * row..(p0 + n) * row]).unwrap();
    let vd = ctx.upload_f32(&v[p0 * row..(p0 + n) * row]).unwrap();
    let posh: Vec<i32> = (p0 as i32..(p0 + n) as i32).collect();
    let pos = ctx.upload_i32(&posh).unwrap();
    ctx.kvc8_store(kd.view(), vd.view(), c.kb.view(), c.vb.view(), pos.view(), n, kvh, d, mt, &posh).unwrap();
}

fn dequant(ctx: &Context, c: &Cache, kvh: usize, d: usize, mt: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let b = (kvh * n * d * 2) as u64;
    let (ko, vo) = (ctx.alloc(b).unwrap(), ctx.alloc(b).unwrap());
    ctx.kvc8_dequant(c.kb.view(), c.vb.view(), ko.view(), vo.view(), kvh, d, mt, n, n).unwrap();
    ctx.synchronize().unwrap();
    let dl = |x: &atse_cuda::DeviceBuffer| {
        let mut raw = vec![0u8; b as usize];
        x.download(&mut raw).unwrap();
        raw.chunks(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect::<Vec<f32>>()
    };
    (dl(&ko), dl(&vo))
}

fn raw(x: &atse_cuda::DeviceBuffer, n: u64) -> Vec<u8> {
    let mut r = vec![0u8; n as usize];
    x.download(&mut r).unwrap();
    r
}

#[test]
fn kvc8_v4_store_dequant_attention_qkr() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (kvh, d, mt, n) = (4usize, 128usize, 700usize, 600usize);
    let k = rnd(n * kvh * d, 21, 1.5);
    let mut v = rnd(n * kvh * d, 23, 1.0);
    for i in (0..v.len()).step_by(d) {
        v[i + 40] += 6.0;   // one outlier per row in group 1: the other groups keep their own range
    }
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        assert!(ctx.has_kvc8() && ctx.has_kvc8_v4(), "backend without the 4-bit V cache (set ATSE_CUDA_LIB to cuda/build_dev)");
        ctx.kvc8_v_bits(4).unwrap();
        let (bk, bv) = (Context::kvc8_bytes(kvh, mt, d), Context::kvc8_v_bytes(kvh, mt, d, 4));
        assert_eq!(bv, (kvh * mt * 80) as u64);
        let mk = || {
            let c = Cache { kb: ctx.alloc(bk).unwrap(), vb: ctx.alloc(bv).unwrap() };
            ctx.memset(c.kb.view(), 0).unwrap();
            ctx.memset(c.vb.view(), 0).unwrap();
            c
        };
        // 1. stores
        let a = mk();
        let mut p = 0;
        for chunk in [300usize, 1, 1, 81, 128, 89] {
            store(&ctx, &a, &k, &v, kvh, d, mt, p, chunk);
            p += chunk;
        }
        let one = mk();
        store(&ctx, &one, &k, &v, kvh, d, mt, 0, n);
        let single = mk();
        for t in 0..n {
            store(&ctx, &single, &k, &v, kvh, d, mt, t, 1);
        }
        ctx.synchronize().unwrap();
        assert!(raw(&a.vb, bv) == raw(&one.vb, bv), "dev {dev}: chunked V buffer != one store");
        assert!(raw(&single.vb, bv) == raw(&one.vb, bv), "dev {dev}: single-token V buffer != one store");
        // K is the unchanged 8-bit format: compared after dequant as in tests/kvc8.rs (the raw K buffer also holds
        // the f16 ring of the open K group, whose unused slots may keep rows of an earlier group after chunked stores)
        let kdiff = raw(&a.kb, bk).iter().zip(raw(&one.kb, bk)).filter(|(x, y)| **x != *y).count();
        let (ka_chunked, _) = dequant(&ctx, &a, kvh, d, mt, n);
        let (_ka, va) = dequant(&ctx, &one, kvh, d, mt, n);
        assert!(ka_chunked.iter().zip(&_ka).all(|(x, y)| x.to_bits() == y.to_bits()), "dev {dev}: chunked K != one store");
        eprintln!("dev {dev}: K dequant identical (chunked vs one); raw K buffer bytes differing: {kdiff} of {bk}");
        let (vr, vst) = v_reference(&v, kvh, d, n);
        let mut eq = 0usize;
        let (mut e2, mut x2) = (0f64, 0f64);
        for hh in 0..kvh {
            for pp in 0..n {
                for e in 0..d {
                    let i = (hh * n + pp) * d + e;
                    if va[i] == h(vr[i]) {
                        eq += 1;
                    } else {
                        assert!((va[i] - vr[i]).abs() <= 1.0001 * vst[i] + 2e-3 * vr[i].abs() + 1e-6,
                                "dev {dev} V [{hh} {pp} {e}]: {} vs {} (step {})", va[i], vr[i], vst[i]);
                    }
                    let x = h(v[(pp * kvh + hh) * d + e]) as f64;
                    e2 += (va[i] as f64 - x).powi(2);
                    x2 += x * x;
                }
            }
        }
        assert!(eq as f64 >= 0.999 * va.len() as f64, "dev {dev}: only {eq}/{} V values equal the reference", va.len());
        eprintln!("dev {dev}: 4-bit V stores identical (chunked / single / one) and = reference; relative L2 error of V \
                   vs its f16 input {:.4} (random data, for the record)", (e2 / x2).sqrt());
        // 2. attention on the packed cache
        for (heads, nb) in [(4usize, 0usize), (8, 0), (16, 0), (32, 0), (8, 700)] {
            for &qp in &[0usize, 127, 128, 383, 384, 450, 599] {
                let q = rnd(heads * d, 31 + qp as u32, 2.0);
                let qb = ctx.upload_f32(&q).unwrap();
                let posh = [qp as i32];
                let pos = ctx.upload_i32(&posh).unwrap();
                let ob = ctx.alloc((heads * d * 4) as u64).unwrap();
                let n_ctx = if nb > 0 { nb } else { qp + 1 };
                let sc = ctx.alloc((heads * n_ctx.div_ceil(128) * 130 * 4) as u64).unwrap();
                let c = mk();
                store(&ctx, &c, &k, &v, kvh, d, mt, 0, qp + 1);
                let (kq, vq) = dequant(&ctx, &c, kvh, d, mt, qp + 1);
                ctx.kvc8_attention(qb.view(), c.kb.view(), c.vb.view(), pos.view(), ob.view(), sc.view(), heads, kvh, d,
                                   mt, &posh, n_ctx).unwrap();
                ctx.synchronize().unwrap();
                let got = ctx.download_f32(ob.view(), heads * d).unwrap();
                let nn = qp + 1;
                let (mut maxe, mut maxo) = (0f64, 0f64);
                for hh in 0..heads {
                    let g = hh / (heads / kvh);
                    let s: Vec<f64> = (0..nn)
                        .map(|j| (0..d).map(|e| q[hh * d + e] as f64 * kq[(g * nn + j) * d + e] as f64).sum::<f64>()
                            / (d as f64).sqrt())
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = w.iter().sum();
                    for e in 0..d {
                        let r = (0..nn).map(|j| w[j] * vq[(g * nn + j) * d + e] as f64).sum::<f64>() / z;
                        maxe = maxe.max((got[hh * d + e] as f64 - r).abs());
                        maxo = maxo.max(r.abs());
                    }
                }
                assert!(maxe <= 2e-3 * maxo.max(0.1), "dev {dev} heads {heads} pos {qp}: max |err| {maxe} (out {maxo})");
            }
        }
        eprintln!("dev {dev}: kvc8_attention with 4-bit V = reference (GQA 1 / 2 / 4 / 8, closed and open groups)");
        // 3. fused single-token path
        let (heads, kvh2, mt2, n2) = (16usize, 8usize, 400usize, 300usize);
        let (eps, theta) = (1e-6f32, 1e6f32);
        let qw: Vec<f32> = rnd(d, 41, 0.5).iter().map(|x| 1.0 + x).collect();
        let kw: Vec<f32> = rnd(d, 43, 0.5).iter().map(|x| 1.0 + x).collect();
        let (bk2, bv2) = (Context::kvc8_bytes(kvh2, mt2, d), Context::kvc8_v_bytes(kvh2, mt2, d, 4));
        let bufs = || {
            let (kb, vb) = (ctx.alloc(bk2).unwrap(), ctx.alloc(bv2).unwrap());
            ctx.memset(kb.view(), 0).unwrap();
            ctx.memset(vb.view(), 0).unwrap();
            (kb, vb)
        };
        let (ka, va2) = bufs();
        let (kf, vf) = bufs();
        let (qwb, kwb) = (ctx.upload_f32(&qw).unwrap(), ctx.upload_f32(&kw).unwrap());
        for p in 0..n2 {
            let q = rnd(heads * d, 1000 + p as u32, 3.0);
            let kk = rnd(kvh2 * d, 2000 + p as u32, 3.0);
            let vv = rnd(kvh2 * d, 3000 + p as u32, 1.0);
            let posh = [p as i32];
            let pos = ctx.upload_i32(&posh).unwrap();
            let (q1, k1, v1) = (ctx.upload_f32(&q).unwrap(), ctx.upload_f32(&kk).unwrap(), ctx.upload_f32(&vv).unwrap());
            ctx.rmsnorm(q1.view(), qwb.view(), q1.view(), heads, d, eps, false).unwrap();
            ctx.rmsnorm(k1.view(), kwb.view(), k1.view(), kvh2, d, eps, false).unwrap();
            ctx.rope(q1.view(), pos.view(), 1, heads, d, theta).unwrap();
            ctx.rope(k1.view(), pos.view(), 1, kvh2, d, theta).unwrap();
            ctx.kvc8_store(k1.view(), v1.view(), ka.view(), va2.view(), pos.view(), 1, kvh2, d, mt2, &posh).unwrap();
            let (q2, k2, v2) = (ctx.upload_f32(&q).unwrap(), ctx.upload_f32(&kk).unwrap(), ctx.upload_f32(&vv).unwrap());
            ctx.kvc8_qkr(q2.view(), k2.view(), v2.view(), qwb.view(), kwb.view(), kf.view(), vf.view(), pos.view(), heads, kvh2,
                         d, mt2, &posh, eps, theta).unwrap();
        }
        ctx.synchronize().unwrap();
        assert!(raw(&ka, bk2) == raw(&kf, bk2), "dev {dev}: qkr K buffer differs");
        assert!(raw(&va2, bv2) == raw(&vf, bv2), "dev {dev}: qkr V buffer differs (4-bit)");
        eprintln!("dev {dev}: kvc8_qkr == rmsnorm + rope + kvc8_store with 4-bit V over {n2} decode steps");
        ctx.kvc8_v_bits(8).unwrap();
    }
}
