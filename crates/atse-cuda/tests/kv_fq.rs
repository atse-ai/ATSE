//! KV compression emulation (2026-11-28, `atse_cuda_kv_fakequant`): quantize-dequantize in place in the f16 cache.
//! 1. Scheme parsing (no GPU).
//! 2. Every device, for several schemes:
//!    - one 300-token store + fakequant vs a host reference of the same formulas (per-channel K over token groups,
//!      per-row V groups, residual window, sym / asym): every value within half a step of the f16 input, >= 99% equal
//!      to the reference (GPU FMA contraction may move the last bit), untouched rows bit-identical;
//!    - 300 single-token stores + fakequant (the decode path) give exactly the same cache as the 300-token store.

use atse_cuda::{Context, Cuda, KvFakeQuant, KvFqK};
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
fn kv_fakequant_parse() {
    let q = KvFakeQuant::parse("k=chan:4:128,v=4:64,r=128,asym=1").unwrap();
    assert_eq!(q, KvFakeQuant { k: KvFqK::Channels { tokens: 128 }, k_bits: 4, v_bits: 4, v_group: 64, resid: 128, asym: true,
                                rot_k: false, rot_v: false, nuq: false, pre: false });
    let q = KvFakeQuant::parse("k=row:4:32,v=4:32,rot=kv,nuq=1").unwrap();
    assert!(q.rot_k && q.rot_v && q.nuq && !q.pre);
    assert!(KvFakeQuant::parse("k=chan:4:128,pre=1,v=4,rot=v").unwrap().pre);
    let r = KvFakeQuant::parse("row8").unwrap();
    assert_eq!((r.k, r.k_bits, r.v_bits, r.v_group, r.resid, r.asym), (KvFqK::Rows { group: 0 }, 8, 8, 0, 0, false));
    assert_eq!(KvFakeQuant::parse("v=2:32").unwrap().k, KvFqK::None);
    for bad in ["k=chan:4", "k=row:9", "v=1", "x=1", "k", "r=-1", "k=chan:4:128,rot=k", "rot=v", "k=row:4,pre=1",
                "k=chan:4:128,nuq=1", "k=row:8,nuq=1", "rot=x"] {
        assert!(KvFakeQuant::parse(bad).is_err(), "{bad} should not parse");
    }
    let (kb, vb) = KvFakeQuant::parse("k=chan:4:128,v=4:64,asym=1").unwrap().bits_per_value(128);
    assert!((kb - 4.25).abs() < 1e-9 && (vb - 4.5).abs() < 1e-9, "{kb} {vb}");
}

/// Host reference of fq_value (cuda/kernels/kvfq.cu). `!(s > 0)` as in the kernel (a NaN scale counts as zero).
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn fq(x: f32, lo: f32, hi: f32, bits: usize, asym: bool) -> f32 {
    if asym {
        let qm = ((1u32 << bits) - 1) as f32;
        let s = (hi - lo) / qm;
        if !(s > 0.0) {
            return lo;
        }
        lo + ((x - lo) / s).round_ties_even().clamp(0.0, qm) * s
    } else {
        let qm = ((1u32 << (bits - 1)) - 1) as f32;
        let s = lo.abs().max(hi.abs()) / qm;
        if !(s > 0.0) {
            return 0.0;
        }
        (x / s).round_ties_even().clamp(-qm, qm) * s
    }
}

/// Host reference: the f16 cache [kv_heads, max_tokens, d] after storing positions 0..t and applying `q`.
fn reference(src: &[f32], kvh: usize, d: usize, mt: usize, t: usize, q: &KvFakeQuant, is_k: bool) -> (Vec<f32>, Vec<bool>, Vec<f32>) {
    let mut c = vec![0f32; kvh * mt * d];
    for p in 0..t {
        for h in 0..kvh {
            for e in 0..d {
                c[(h * mt + p) * d + e] = f16::from_f32(src[(p * kvh + h) * d + e]).to_f32();
            }
        }
    }
    let orig = c.clone();
    let mut touched = vec![false; c.len()];
    let mut step = vec![0f32; c.len()];
    let rows = |c: &mut Vec<f32>, touched: &mut Vec<bool>, step: &mut Vec<f32>, bits: usize, g: usize| {
        for p in 0..t.saturating_sub(q.resid) {
            for h in 0..kvh {
                for g0 in (0..d).step_by(g) {
                    let i0 = (h * mt + p) * d + g0;
                    let seg = &orig[i0..i0 + g];
                    let (lo, hi) = seg.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                    let s = if q.asym { (hi - lo) / ((1u32 << bits) - 1) as f32 } else { lo.abs().max(hi.abs()) / ((1u32 << (bits - 1)) - 1) as f32 };
                    for i in i0..i0 + g {
                        c[i] = f16::from_f32(fq(orig[i], lo, hi, bits, q.asym)).to_f32();
                        touched[i] = true;
                        step[i] = s;
                    }
                }
            }
        }
    };
    let whole = |g: usize| if g == 0 { d } else { g };
    if is_k {
        match q.k {
            KvFqK::None => {}
            KvFqK::Rows { group } => rows(&mut c, &mut touched, &mut step, q.k_bits, whole(group)),
            KvFqK::Channels { tokens: g } => {
                // a group closes when position e = p - resid satisfies (e + 1) % g == 0, p < t
                let closed = t.saturating_sub(q.resid) / g;
                for gi in 0..closed {
                    for h in 0..kvh {
                        for e in 0..d {
                            let idx = |p: usize| (h * mt + p) * d + e;
                            let vals: Vec<f32> = (gi * g..(gi + 1) * g).map(|p| orig[idx(p)]).collect();
                            let (lo, hi) = vals.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                            let s = if q.asym { (hi - lo) / ((1u32 << q.k_bits) - 1) as f32 } else { lo.abs().max(hi.abs()) / ((1u32 << (q.k_bits - 1)) - 1) as f32 };
                            for p in gi * g..(gi + 1) * g {
                                c[idx(p)] = f16::from_f32(fq(orig[idx(p)], lo, hi, q.k_bits, q.asym)).to_f32();
                                touched[idx(p)] = true;
                                step[idx(p)] = s;
                            }
                        }
                    }
                }
            }
        }
    } else if q.v_bits > 0 {
        rows(&mut c, &mut touched, &mut step, q.v_bits, whole(q.v_group));
    }
    (c, touched, step)
}

#[test]
fn kv_fakequant_matches_reference_and_decode_equals_prefill() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let schemes = [
        "k=chan:4:128,v=4:64,r=32,asym=1",
        "k=chan:2:64,v=2:32,r=16,asym=1",
        "k=row:8,v=8",               // row8: the ATSE_KV8 row scheme
        "k=chan:4:128,v=none,r=0,asym=0",
        "k=row:4:32,v=4:128,r=5,asym=1",
    ];
    let (kvh, d, mt, t) = (4usize, 128usize, 384usize, 300usize);
    let kh = rnd(t * kvh * d, 3, 2.0);
    let vh = rnd(t * kvh * d, 5, 1.0);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_kv_fakequant() {
            eprintln!("SKIP: backend without atse_cuda_kv_fakequant");
            return;
        }
        let cache = Context::kv_cache_bytes(kvh, mt, d, true);
        let (kb, vb) = (ctx.upload_f32(&kh).unwrap(), ctx.upload_f32(&vh).unwrap());
        for s in schemes {
            let q = KvFakeQuant::parse(s).unwrap();
            let run = |single: bool| {
                let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
                ctx.memset(kc.view(), 0).unwrap();
                ctx.memset(vc.view(), 0).unwrap();
                let step = if single { 1 } else { t };
                for t0 in (0..t).step_by(step) {
                    let n = step.min(t - t0);
                    let posh: Vec<i32> = (t0 as i32..(t0 + n) as i32).collect();
                    let pos = ctx.upload_i32(&posh).unwrap();
                    let row = (kvh * d * 4) as u64;
                    let ks = kb.view().slice(t0 as u64 * row, n as u64 * row).unwrap();
                    let vs = vb.view().slice(t0 as u64 * row, n as u64 * row).unwrap();
                    ctx.kv_store(ks, vs, kc.view(), vc.view(), pos.view(), n, kvh, d, mt, &posh, true).unwrap();
                    ctx.kv_fakequant(kc.view(), vc.view(), pos.view(), n, kvh, d, mt, &posh, &q, 1e6).unwrap();
                }
                ctx.synchronize().unwrap();
                let dl = |b: &atse_cuda::DeviceBuffer| {
                    let mut raw = vec![0u8; cache as usize];
                    b.download(&mut raw).unwrap();
                    raw.chunks(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect::<Vec<f32>>()
                };
                (dl(&kc), dl(&vc))
            };
            let (kg, vg) = run(false);
            for (name, got, src, is_k) in [("K", &kg, &kh, true), ("V", &vg, &vh, false)] {
                let (want, touched, stepv) = reference(src, kvh, d, mt, t, &q, is_k);
                let (mut eq, mut n_t) = (0usize, 0usize);
                for h in 0..kvh {
                    for p in 0..t {
                        for e in 0..d {
                            let i = (h * mt + p) * d + e;
                            let x = f16::from_f32(src[(p * kvh + h) * d + e]).to_f32();
                            if !touched[i] {
                                assert_eq!(got[i].to_bits(), x.to_bits(), "dev {dev} {s} {name} p {p} h {h} e {e}: untouched row changed");
                                continue;
                            }
                            n_t += 1;
                            eq += (got[i] == want[i]) as usize;
                            let tol = 0.5001 * stepv[i] + 2e-3 * x.abs().max(1e-3);
                            assert!((got[i] - x).abs() <= tol, "dev {dev} {s} {name} p {p} h {h} e {e}: {} vs {x} (step {})", got[i], stepv[i]);
                        }
                    }
                }
                assert!(n_t == 0 || eq as f64 >= 0.99 * n_t as f64, "dev {dev} {s} {name}: only {eq}/{n_t} equal to the reference");
                eprintln!("dev {dev} {s:<34} {name}: {n_t} quantized, {eq} equal to the host reference");
            }
            let (kd, vd) = run(true);
            assert!(kd.iter().zip(&kg).all(|(a, b)| a.to_bits() == b.to_bits()), "dev {dev} {s}: K decode-path cache != prefill cache");
            assert!(vd.iter().zip(&vg).all(|(a, b)| a.to_bits() == b.to_bits()), "dev {dev} {s}: V decode-path cache != prefill cache");
        }
    }
}

// ---- 2026-11-29 arms: Hadamard rotation (rot), non-uniform levels (nuq), K per channel before RoPE (pre) ----

const LM: [&[f32]; 3] = [&[0.4528, 1.5104], &[0.2451, 0.7560, 1.3439, 2.1520],
                         &[0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326]];

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn nuq(x: f32, mu: f32, sigma: f32, bits: usize) -> f32 {
    if !(sigma > 0.0) {
        return mu;
    }
    let lv = LM[bits - 2];
    let z = (x - mu).abs() / sigma;
    let mut k = 0;
    for i in 1..lv.len() {
        if z > 0.5 * (lv[i - 1] + lv[i]) {
            k = i;
        }
    }
    mu + (lv[k] * sigma).copysign(x - mu)
}

fn rot_sign(d: usize) -> f32 {
    if (d as u32).wrapping_mul(0x2545F491).count_ones() & 1 == 1 { -1.0 } else { 1.0 }
}

fn fwht(v: &mut [f32]) {
    let n = v.len();
    let mut len = 1;
    while len < n {
        for i in 0..n {
            if i & len == 0 {
                let (a, b) = (v[i], v[i + len]);
                v[i] = a + b;
                v[i + len] = a - b;
            }
        }
        len <<= 1;
    }
    let s = 1.0 / (n as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= s);
}

/// Host reference of k_kv_fq_rows with rot / nuq: one stored row in, the row the cache holds after.
fn row_ref(row: &[f32], bits: usize, g: usize, asym: bool, rot: bool, nq: bool) -> Vec<f32> {
    let d = row.len();
    let mut v: Vec<f32> = row.iter().enumerate().map(|(i, &x)| if rot { x * rot_sign(i) } else { x }).collect();
    if rot {
        fwht(&mut v);
    }
    let mut out = v.clone();
    for g0 in (0..d).step_by(g) {
        let seg = &v[g0..g0 + g];
        let s1: f32 = seg.iter().sum();
        let s2: f32 = seg.iter().map(|x| x * x).sum();
        let (lo, hi) = seg.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        for i in g0..g0 + g {
            out[i] = if nq {
                let mu = if asym { s1 / g as f32 } else { 0.0 };
                nuq(v[i], mu, (s2 / g as f32 - mu * mu).max(0.0).sqrt(), bits)
            } else {
                fq(v[i], lo, hi, bits, asym)
            };
        }
    }
    if rot {
        fwht(&mut out);
        out.iter_mut().enumerate().for_each(|(i, x)| *x *= rot_sign(i));
    }
    out.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

/// Host reference of k_kv_fq_kchan_pre: the RoPE'd rows p0 .. p0 + g of one head, quantized per channel of the
/// un-RoPE'd values, re-RoPE'd.
fn pre_ref(rows: &[Vec<f32>], p0: usize, bits: usize, asym: bool, theta: f32) -> Vec<Vec<f32>> {
    let d = rows[0].len();
    let half = d / 2;
    let ang = |p: usize, j: usize| {
        let a = (p as f32) * (1.0 / theta.powf((2.0 * j as f32) / d as f32));
        (a.cos(), a.sin())
    };
    let un: Vec<Vec<f32>> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (0..d)
                .map(|e| {
                    let j = e % half;
                    let (c, s) = ang(p0 + i, j);
                    let (a, b) = (r[j], r[j + half]);
                    if e < half { a * c + b * s } else { b * c - a * s }
                })
                .collect()
        })
        .collect();
    let rng: Vec<(f32, f32)> = (0..d)
        .map(|e| un.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), r| (a.min(r[e]), b.max(r[e]))))
        .collect();
    un.iter()
        .enumerate()
        .map(|(i, u)| {
            let mut o = vec![0f32; d];
            for j in 0..half {
                let (c, s) = ang(p0 + i, j);
                let ua = fq(u[j], rng[j].0, rng[j].1, bits, asym);
                let ub = fq(u[j + half], rng[j + half].0, rng[j + half].1, bits, asym);
                o[j] = f16::from_f32(ua * c - ub * s).to_f32();
                o[j + half] = f16::from_f32(ub * c + ua * s).to_f32();
            }
            o
        })
        .collect()
}

#[test]
fn kv_fakequant_rot_nuq_pre_match_reference() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let schemes = [
        "k=row:4:32,v=4:32,rot=kv,asym=1",
        "k=row:4,v=4:64,rot=kv",
        "k=row:4:32,v=4:32,nuq=1,asym=1",
        "k=row:3:64,v=2:32,rot=kv,nuq=1",
        "k=chan:4:128,pre=1,v=4:32,rot=v,asym=1,r=16",
        "k=chan:2:64,pre=1,asym=0",
    ];
    let theta = 1e6f32;
    let (kvh, d, mt, t) = (4usize, 128usize, 384usize, 300usize);
    let kh = rnd(t * kvh * d, 7, 2.0);
    let vh = rnd(t * kvh * d, 11, 1.0);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_kv_fakequant() {
            eprintln!("SKIP: backend without atse_cuda_kv_fakequant");
            return;
        }
        let cache = Context::kv_cache_bytes(kvh, mt, d, true);
        let (kb, vb) = (ctx.upload_f32(&kh).unwrap(), ctx.upload_f32(&vh).unwrap());
        for s in schemes {
            let q = KvFakeQuant::parse(s).unwrap();
            let run = |single: bool| {
                let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
                ctx.memset(kc.view(), 0).unwrap();
                ctx.memset(vc.view(), 0).unwrap();
                let step = if single { 1 } else { t };
                for t0 in (0..t).step_by(step) {
                    let n = step.min(t - t0);
                    let posh: Vec<i32> = (t0 as i32..(t0 + n) as i32).collect();
                    let pos = ctx.upload_i32(&posh).unwrap();
                    let row = (kvh * d * 4) as u64;
                    let ks = kb.view().slice(t0 as u64 * row, n as u64 * row).unwrap();
                    let vs = vb.view().slice(t0 as u64 * row, n as u64 * row).unwrap();
                    ctx.kv_store(ks, vs, kc.view(), vc.view(), pos.view(), n, kvh, d, mt, &posh, true).unwrap();
                    ctx.kv_fakequant(kc.view(), vc.view(), pos.view(), n, kvh, d, mt, &posh, &q, theta).unwrap();
                }
                ctx.synchronize().unwrap();
                let dl = |b: &atse_cuda::DeviceBuffer| {
                    let mut raw = vec![0u8; cache as usize];
                    b.download(&mut raw).unwrap();
                    raw.chunks(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect::<Vec<f32>>()
                };
                (dl(&kc), dl(&vc))
            };
            let (kg, vg) = run(false);
            let whole = |g: usize| if g == 0 { d } else { g };
            let h16 = |src: &[f32], p: usize, h: usize| -> Vec<f32> {
                (0..d).map(|e| f16::from_f32(src[(p * kvh + h) * d + e]).to_f32()).collect()
            };
            let last = t.saturating_sub(q.resid);
            for (name, got, src, is_k) in [("K", &kg, &kh, true), ("V", &vg, &vh, false)] {
                // want[h][p] for every quantized row; None = the row stays as stored
                let mut want: Vec<Vec<Option<Vec<f32>>>> = vec![vec![None; t]; kvh];
                for (h, wh) in want.iter_mut().enumerate() {
                    if is_k {
                        match q.k {
                            KvFqK::None => {}
                            KvFqK::Channels { tokens: g } => {
                                assert!(q.pre);
                                for gi in 0..last / g {
                                    let rows: Vec<Vec<f32>> = (gi * g..(gi + 1) * g).map(|p| h16(src, p, h)).collect();
                                    for (i, r) in pre_ref(&rows, gi * g, q.k_bits, q.asym, theta).into_iter().enumerate() {
                                        wh[gi * g + i] = Some(r);
                                    }
                                }
                            }
                            KvFqK::Rows { group } => {
                                for (p, w) in wh.iter_mut().enumerate().take(last) {
                                    *w = Some(row_ref(&h16(src, p, h), q.k_bits, whole(group), q.asym, q.rot_k, q.nuq));
                                }
                            }
                        }
                    } else if q.v_bits > 0 {
                        for (p, w) in wh.iter_mut().enumerate().take(last) {
                            *w = Some(row_ref(&h16(src, p, h), q.v_bits, whole(q.v_group), q.asym, q.rot_v, q.nuq));
                        }
                    }
                }
                let (mut n_t, mut close, mut err2, mut sig2) = (0usize, 0usize, 0f64, 0f64);
                for (h, wh) in want.iter().enumerate() {
                    for (p, w) in wh.iter().enumerate() {
                        let x = h16(src, p, h);
                        let g = &got[(h * mt + p) * d..(h * mt + p + 1) * d];
                        match w {
                            None => assert!(g.iter().zip(&x).all(|(a, b)| a.to_bits() == b.to_bits()),
                                            "dev {dev} {s} {name} p {p} h {h}: untouched row changed"),
                            Some(w) => {
                                for e in 0..d {
                                    n_t += 1;
                                    close += ((g[e] - w[e]).abs() <= 2e-3 * w[e].abs() + 2e-3) as usize;
                                    err2 += ((g[e] - x[e]) as f64).powi(2);
                                    sig2 += (x[e] as f64).powi(2);
                                }
                            }
                        }
                    }
                }
                let rel = if sig2 > 0.0 { (err2 / sig2).sqrt() } else { 0.0 };
                eprintln!("dev {dev} {s:<44} {name}: {n_t} quantized, {close} match the host reference, rel. rms error {rel:.4}");
                // a flipped rounding decision (FMA contraction) moves a whole rotated row: allow 2%
                assert!(n_t == 0 || close as f64 >= 0.98 * n_t as f64, "dev {dev} {s} {name}: only {close}/{n_t} match");
                let bits = if is_k { q.k_bits } else { q.v_bits };
                assert!(n_t == 0 || rel < 3.0 / (1u32 << bits) as f64, "dev {dev} {s} {name}: rel. rms error {rel}");
            }
            let (kd, vd) = run(true);
            assert!(kd.iter().zip(&kg).all(|(a, b)| a.to_bits() == b.to_bits()), "dev {dev} {s}: K decode-path cache != prefill cache");
            assert!(vd.iter().zip(&vg).all(|(a, b)| a.to_bits() == b.to_bits()), "dev {dev} {s}: V decode-path cache != prefill cache");
        }
    }
}
