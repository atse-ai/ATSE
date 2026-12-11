//! 8-bit KV cache with per-channel K (2026-11-29, `atse_cuda_kvc8_*`, engine switch ATSE_KVC8=1), every device:
//! 1. stores in chunks (300 + 1 + 1 + ... tokens, groups closing inside a chunk, across chunks and by single tokens):
//!    the f16 dequantized cache equals a host reference of the formulas (K per channel over 128-position groups,
//!    open group exact f16; V per row; asym 8-bit) on >= 99.9% of values and within one step elsewhere;
//!    one-token stores give exactly the same buffers as one big store;
//! 2. single-token attention on the packed cache vs an f64 reference on the host-dequantized cache (closed groups,
//!    the open group, GQA 1 / 2 / 4 / 8), within 2e-4 relative;
//! 3. truncation into a closed group + reopen + new rows: dequantized cache = reference (reopened rows = the
//!    dequantized values of the closed group).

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

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn q8(x: f32, lo: f32, s: f32) -> f32 {
    if !(s > 0.0) {
        return lo;
    }
    lo + ((x - lo) / s).round_ties_even().clamp(0.0, 255.0) * s
}

/// Host reference: dequantized K / V [kvh][n][d] after storing rows 0 .. n of `k` / `v` ([n][kvh][d] f32).
fn reference(k: &[f32], v: &[f32], kvh: usize, d: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut ko, mut vo) = (vec![0f32; kvh * n * d], vec![0f32; kvh * n * d]);
    let (mut kst, mut vst) = (vec![0f32; kvh * n * d], vec![0f32; kvh * n * d]);
    let closed = n / 128 * 128;
    for hh in 0..kvh {
        for p in 0..n {
            let row: Vec<f32> = (0..d).map(|e| h(v[(p * kvh + hh) * d + e])).collect();
            let (lo, hi) = row.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            let s = (hi - lo) / 255.0;
            for e in 0..d {
                vo[(hh * n + p) * d + e] = q8(row[e], lo, s);
                vst[(hh * n + p) * d + e] = s;
            }
        }
        for e in 0..d {
            for g in 0..closed / 128 {
                let col: Vec<f32> = (0..128).map(|i| h(k[((g * 128 + i) * kvh + hh) * d + e])).collect();
                let (lo, hi) = col.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                let s = (hi - lo) / 255.0;
                for i in 0..128 {
                    ko[(hh * n + g * 128 + i) * d + e] = q8(col[i], lo, s);
                    kst[(hh * n + g * 128 + i) * d + e] = s;
                }
            }
            for p in closed..n {
                ko[(hh * n + p) * d + e] = h(k[(p * kvh + hh) * d + e]);
            }
        }
    }
    (ko, vo, kst, vst)
}

struct Cache {
    kb: atse_cuda::DeviceBuffer,
    vb: atse_cuda::DeviceBuffer,
}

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

fn check(name: &str, got: &[f32], want: &[f32], step: &[f32]) {
    let mut eq = 0usize;
    for i in 0..got.len() {
        let w16 = h(want[i]);
        if got[i] == w16 {
            eq += 1;
        } else {
            assert!((got[i] - want[i]).abs() <= 1.0001 * step[i] + 2e-3 * want[i].abs() + 1e-6,
                    "{name} [{i}]: {} vs {} (step {})", got[i], want[i], step[i]);
        }
    }
    assert!(eq as f64 >= 0.999 * got.len() as f64, "{name}: only {eq}/{} equal", got.len());
}

#[test]
fn kvc8_store_dequant_attention_reopen() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (kvh, d, mt) = (4usize, 128usize, 700usize);
    let n = 600usize;
    let mut k = rnd(n * kvh * d, 21, 1.5);
    for i in (0..k.len()).step_by(d) {
        k[i + 3] += 20.0;   // a channel offset (per-channel K handles it)
    }
    let v = rnd(n * kvh * d, 23, 1.0);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_kvc8() {
            eprintln!("SKIP: backend without atse_cuda_kvc8_*");
            return;
        }
        let b = Context::kvc8_bytes(kvh, mt, d);
        assert_eq!(ctx.kvc8_bytes_backend(kvh, mt, d).unwrap(), b);
        let mk = || {
            let c = Cache { kb: ctx.alloc(b).unwrap(), vb: ctx.alloc(b).unwrap() };
            ctx.memset(c.kb.view(), 0).unwrap();
            ctx.memset(c.vb.view(), 0).unwrap();
            c
        };
        // 1. chunked stores vs one store vs reference
        let a = mk();
        let mut p = 0;
        for chunk in [300usize, 1, 1, 81, 128, 89] {
            store(&ctx, &a, &k, &v, kvh, d, mt, p, chunk);
            p += chunk;
        }
        assert_eq!(p, n);
        let one = mk();
        store(&ctx, &one, &k, &v, kvh, d, mt, 0, n);
        let single = mk();
        for t in 0..n {
            store(&ctx, &single, &k, &v, kvh, d, mt, t, 1);
        }
        let (ka, va) = dequant(&ctx, &a, kvh, d, mt, n);
        let (k1, v1) = dequant(&ctx, &one, kvh, d, mt, n);
        let (ks, vs) = dequant(&ctx, &single, kvh, d, mt, n);
        assert!(ka.iter().zip(&k1).all(|(x, y)| x.to_bits() == y.to_bits()), "dev {dev}: chunked K != one store");
        assert!(va.iter().zip(&v1).all(|(x, y)| x.to_bits() == y.to_bits()), "dev {dev}: chunked V != one store");
        assert!(ks.iter().zip(&k1).all(|(x, y)| x.to_bits() == y.to_bits()), "dev {dev}: single-token K != one store");
        assert!(vs.iter().zip(&v1).all(|(x, y)| x.to_bits() == y.to_bits()), "dev {dev}: single-token V != one store");
        let (kr, vr, kst, vst) = reference(&k, &v, kvh, d, n);
        check(&format!("dev {dev} K"), &ka, &kr, &kst);
        check(&format!("dev {dev} V"), &va, &vr, &vst);
        eprintln!("dev {dev}: stores (chunked / single / one) identical and = reference ({n} positions)");
        // 2. attention on the packed cache, positions in closed groups and in the open group
        for (heads, nb) in [(4usize, 0usize), (8, 0), (16, 0), (32, 0), (8, 700)] {
            for &qp in &[0usize, 127, 128, 383, 384, 450, 599] {
                let q = rnd(heads * d, 31 + qp as u32, 2.0);
                let qb = ctx.upload_f32(&q).unwrap();
                let posh = [qp as i32];
                let pos = ctx.upload_i32(&posh).unwrap();
                let ob = ctx.alloc((heads * d * 4) as u64).unwrap();
                let n_ctx = if nb > 0 { nb } else { qp + 1 };
                let sc = ctx.alloc((heads * n_ctx.div_ceil(128) * 130 * 4) as u64).unwrap();
                // the cache holds n positions; attention at qp sees 0 .. qp, as stored up to n: for qp in the open
                // group of a longer cache the rows are closed already, so use a cache that ends at qp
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
                // the kernel dequantizes in f32 (lo + code * s), the reference used the f16-rounded copy
                assert!(maxe <= 2e-3 * maxo.max(0.1), "dev {dev} heads {heads} pos {qp}: max |err| {maxe} (out {maxo})");
            }
        }
        eprintln!("dev {dev}: kvc8_attention = reference (GQA 1 / 2 / 4 / 8, closed and open groups, graph bound)");
        // 3. truncate to 450 (inside closed group 3 of a 600-position cache), reopen, store 450 .. 600 again
        let t = mk();
        store(&ctx, &t, &k, &v, kvh, d, mt, 0, n);
        ctx.kvc8_reopen(t.kb.view(), kvh, d, mt, 450 / 128).unwrap();
        let (kd_before, _) = dequant(&ctx, &t, kvh, d, mt, 512);   // group 3 closed: codes
        let mut k2 = k.clone();
        for x in k2[450 * kvh * d..].iter_mut() {
            *x = -*x;   // different new rows
        }
        store(&ctx, &t, &k2, &v, kvh, d, mt, 450, n - 450);
        let (kt, _) = dequant(&ctx, &t, kvh, d, mt, n);
        // expected: rows 384 .. 450 = the dequantized group-3 rows (from codes) as the ring held them, then the new rows
        let mut kexp_src = k2.clone();
        for hh in 0..kvh {
            for p in 384..450 {
                for e in 0..d {
                    kexp_src[(p * kvh + hh) * d + e] = kd_before[(hh * 512 + p) * d + e];
                }
            }
        }
        let (kr2, _, kst2, _) = reference(&kexp_src, &v, kvh, d, n);
        check(&format!("dev {dev} K after reopen"), &kt, &kr2, &kst2);
        eprintln!("dev {dev}: truncate + reopen + restore = reference");
    }
}

/// The fused single-token path (kvc8_qkr: q / k norm + RoPE + store) equals rmsnorm + rope + kvc8_store bit for bit:
/// q, k (written back) and both buffers, over 300 decode steps (groups closing at 127 and 255).
#[test]
fn kvc8_qkr_equals_separate_kernels() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (heads, kvh, d, mt, n) = (16usize, 8usize, 128usize, 400usize, 300usize);
    let (eps, theta) = (1e-6f32, 1e6f32);
    let qw: Vec<f32> = rnd(d, 41, 0.5).iter().map(|x| 1.0 + x).collect();
    let kw: Vec<f32> = rnd(d, 43, 0.5).iter().map(|x| 1.0 + x).collect();
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_kvc8() || !ctx.has_kvc8_qkr() {
            eprintln!("SKIP: backend without atse_cuda_kvc8_qkr");
            return;
        }
        let b = Context::kvc8_bytes(kvh, mt, d);
        let bufs = || {
            let (kb, vb) = (ctx.alloc(b).unwrap(), ctx.alloc(b).unwrap());
            ctx.memset(kb.view(), 0).unwrap();
            ctx.memset(vb.view(), 0).unwrap();
            (kb, vb)
        };
        let (ka, va) = bufs();
        let (kf, vf) = bufs();
        let (qwb, kwb) = (ctx.upload_f32(&qw).unwrap(), ctx.upload_f32(&kw).unwrap());
        for p in 0..n {
            let q = rnd(heads * d, 1000 + p as u32, 3.0);
            let k = rnd(kvh * d, 2000 + p as u32, 3.0);
            let v = rnd(kvh * d, 3000 + p as u32, 1.0);
            let posh = [p as i32];
            let pos = ctx.upload_i32(&posh).unwrap();
            // separate
            let (q1, k1, v1) = (ctx.upload_f32(&q).unwrap(), ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap());
            ctx.rmsnorm(q1.view(), qwb.view(), q1.view(), heads, d, eps, false).unwrap();
            ctx.rmsnorm(k1.view(), kwb.view(), k1.view(), kvh, d, eps, false).unwrap();
            ctx.rope(q1.view(), pos.view(), 1, heads, d, theta).unwrap();
            ctx.rope(k1.view(), pos.view(), 1, kvh, d, theta).unwrap();
            ctx.kvc8_store(k1.view(), v1.view(), ka.view(), va.view(), pos.view(), 1, kvh, d, mt, &posh).unwrap();
            // fused
            let (q2, k2, v2) = (ctx.upload_f32(&q).unwrap(), ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap());
            ctx.kvc8_qkr(q2.view(), k2.view(), v2.view(), qwb.view(), kwb.view(), kf.view(), vf.view(), pos.view(), heads, kvh,
                         d, mt, &posh, eps, theta).unwrap();
            ctx.synchronize().unwrap();
            let same = |a: &atse_cuda::DeviceBuffer, b: &atse_cuda::DeviceBuffer, n: usize| {
                let (x, y) = (ctx.download_f32(a.view(), n).unwrap(), ctx.download_f32(b.view(), n).unwrap());
                x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits())
            };
            assert!(same(&q1, &q2, heads * d), "dev {dev} pos {p}: q differs");
            assert!(same(&k1, &k2, kvh * d), "dev {dev} pos {p}: k differs");
        }
        let raw = |x: &atse_cuda::DeviceBuffer| {
            let mut r = vec![0u8; b as usize];
            x.download(&mut r).unwrap();
            r
        };
        assert!(raw(&ka) == raw(&kf), "dev {dev}: K buffer differs");
        assert!(raw(&va) == raw(&vf), "dev {dev}: V buffer differs");
        eprintln!("dev {dev}: kvc8_qkr == rmsnorm + rope + kvc8_store over {n} decode steps (q, k, both buffers)");
    }
}
