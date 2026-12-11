//! Tensor-core flash prefill attention (2026-11-29, `atse_cuda_attention_flash_tc`, ATSE_PREFILL_ATTN=tc) against an
//! f64 CPU reference on the same f16-rounded K / V: GQA ratios 1 / 2 / 4, query counts 1 .. 200 (partial 64-query
//! blocks), cache prefixes before the queries (0, 37, 300: partial 64-position tiles), Q with a large outlier
//! channel (the hi / lo split of Q). Not bit-identical by design (f16 mma, P in f16): max |error| <= 3e-3 x the output
//! scale, and the error is not biased (mean signed error << max). Runs on every CUDA device.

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

#[test]
fn flash_tc_matches_reference() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let d = 128usize;
    let cases = [(16usize, 8usize, 1usize, 0usize), (16, 8, 37, 0), (16, 8, 64, 37), (32, 8, 200, 300), (8, 8, 130, 5),
                 (16, 4, 2, 511)];
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_attention_flash_tc() {
            eprintln!("SKIP: backend without atse_cuda_attention_flash_tc");
            return;
        }
        for (ci, &(heads, kvh, t, pre)) in cases.iter().enumerate() {
            let n_ctx = pre + t;
            let mt = n_ctx + 3;
            let mut q = rnd(t * heads * d, 11 + ci as u32, 2.0);
            for i in (0..q.len()).step_by(d) {
                q[i + 5] *= 40.0;   // an outlier channel: |q.k| up to ~100 before scaling
            }
            let k = rnd(n_ctx * kvh * d, 13 + ci as u32, 1.5);
            let v = rnd(n_ctx * kvh * d, 17 + ci as u32, 1.0);
            let cache = Context::kv_cache_bytes(kvh, mt, d, true);
            let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
            let posh_all: Vec<i32> = (0..n_ctx as i32).collect();
            let (kb, vb, pall) = (ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap(), ctx.upload_i32(&posh_all).unwrap());
            ctx.kv_store(kb.view(), vb.view(), kc.view(), vc.view(), pall.view(), n_ctx, kvh, d, mt, &posh_all, true).unwrap();
            let posh: Vec<i32> = (pre as i32..n_ctx as i32).collect();
            let pos = ctx.upload_i32(&posh).unwrap();
            let qb = ctx.upload_f32(&q).unwrap();
            let ob = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            ctx.attention_flash_tc(qb.view(), kc.view(), vc.view(), pos.view(), ob.view(), t, heads, kvh, d, mt, &posh)
                .unwrap();
            ctx.synchronize().unwrap();
            let got = ctx.download_f32(ob.view(), t * heads * d).unwrap();
            let h16 = |x: f32| f16::from_f32(x).to_f32() as f64;
            let (mut maxe, mut sume, mut maxo, mut n) = (0f64, 0f64, 0f64, 0usize);
            let scale = 1.0 / (d as f64).sqrt();
            for ti in 0..t {
                let p = posh[ti] as usize;
                for h in 0..heads {
                    let g = h / (heads / kvh);
                    let qr = &q[(ti * heads + h) * d..(ti * heads + h + 1) * d];
                    let s: Vec<f64> = (0..=p)
                        .map(|j| (0..d).map(|e| qr[e] as f64 * h16(k[(j * kvh + g) * d + e])).sum::<f64>() * scale)
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = w.iter().sum();
                    for e in 0..d {
                        let r = (0..=p).map(|j| w[j] * h16(v[(j * kvh + g) * d + e])).sum::<f64>() / z;
                        let gv = got[(ti * heads + h) * d + e] as f64;
                        maxe = maxe.max((gv - r).abs());
                        sume += gv - r;
                        maxo = maxo.max(r.abs());
                        n += 1;
                    }
                }
            }
            let mean = sume / n as f64;
            eprintln!("dev {dev} heads {heads}/{kvh} t {t:>3} prefix {pre:>3}: max |err| {maxe:.2e}, mean err {mean:+.1e}, max |out| {maxo:.3}");
            assert!(maxe <= 3e-3 * maxo.max(0.1), "dev {dev} case {ci}: max |err| {maxe} vs out scale {maxo}");
            assert!(mean.abs() <= 0.1 * maxe.max(1e-7), "dev {dev} case {ci}: biased error {mean} (max {maxe})");
        }
    }
}

/// 2026-11-30: the tc kernel reading the kvc8 buffers directly is bit-identical to kvc8_dequant + the f16 tc kernel:
/// caches stored in chunks (closed groups and the open ring), queries at the end of the cache, GQA 1 / 2 / 4.
#[test]
fn flash_tc_kvc8_equals_dequant_path() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let d = 128usize;
    // (heads, kv_heads, cached before, new tokens)
    let cases = [(16usize, 8usize, 0usize, 300usize), (32, 8, 200, 100), (8, 8, 256, 64), (16, 4, 127, 2), (32, 8, 0, 64)];
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_attention_flash_tc_kvc8() || !ctx.has_kvc8() {
            eprintln!("SKIP: backend without atse_cuda_attention_flash_tc_kvc8");
            return;
        }
        for (ci, &(heads, kvh, pre, t)) in cases.iter().enumerate() {
            let n = pre + t;
            let mt = n + 40;
            let mut k = rnd(n * kvh * d, 101 + ci as u32, 1.5);
            for i in (0..k.len()).step_by(d) {
                k[i + 7] += 12.0;
            }
            let v = rnd(n * kvh * d, 103 + ci as u32, 1.0);
            let q = rnd(t * heads * d, 105 + ci as u32, 3.0);
            let b = Context::kvc8_bytes(kvh, mt, d);
            let (kb, vb) = (ctx.alloc(b).unwrap(), ctx.alloc(b).unwrap());
            ctx.memset(kb.view(), 0).unwrap();
            ctx.memset(vb.view(), 0).unwrap();
            let row = kvh * d;
            for (p0, len) in [(0, pre), (pre, t)] {
                if len == 0 {
                    continue;
                }
                let posh: Vec<i32> = (p0 as i32..(p0 + len) as i32).collect();
                let pd = ctx.upload_i32(&posh).unwrap();
                let (kd, vd) = (ctx.upload_f32(&k[p0 * row..(p0 + len) * row]).unwrap(), ctx.upload_f32(&v[p0 * row..(p0 + len) * row]).unwrap());
                ctx.kvc8_store(kd.view(), vd.view(), kb.view(), vb.view(), pd.view(), len, kvh, d, mt, &posh).unwrap();
            }
            let posh: Vec<i32> = (pre as i32..n as i32).collect();
            let pd = ctx.upload_i32(&posh).unwrap();
            let qb = ctx.upload_f32(&q).unwrap();
            // reference: dequant to f16, then the f16 tc kernel
            let fb = Context::kv_cache_bytes(kvh, mt, d, true);
            let (kf, vf) = (ctx.alloc(fb).unwrap(), ctx.alloc(fb).unwrap());
            ctx.kvc8_dequant(kb.view(), vb.view(), kf.view(), vf.view(), kvh, d, mt, mt, n).unwrap();
            let o1 = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            ctx.attention_flash_tc(qb.view(), kf.view(), vf.view(), pd.view(), o1.view(), t, heads, kvh, d, mt, &posh).unwrap();
            let o2 = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            ctx.attention_flash_tc_kvc8(qb.view(), kb.view(), vb.view(), pd.view(), o2.view(), t, heads, kvh, d, mt, &posh).unwrap();
            ctx.synchronize().unwrap();
            let (a, c) = (ctx.download_f32(o1.view(), t * heads * d).unwrap(), ctx.download_f32(o2.view(), t * heads * d).unwrap());
            let same = a.iter().zip(&c).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            eprintln!("dev {dev} heads {heads}/{kvh} cached {pre} + {t}: {same}/{} values bit-identical", a.len());
            assert_eq!(same, a.len(), "dev {dev} case {ci}: direct kvc8 tc != dequant + tc");
        }
    }
}
