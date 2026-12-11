//! Long-context packed KV cache for hybrid models (kernels/hybrid_long.cu, 2026-12-09): store in several chunks (groups
//! closed across steps, the open-group ring), dequantize and compare with the stored values (within the quantization
//! step), then prompt attention (tensor cores, packed cache) and decode attention (split-K) against the f16 attention
//! kernel run on the dequantized cache. Device: ATSE_TEST_DEV (default 0; the prompt kernel needs > 64 KiB shared
//! memory, sm_80+).

use atse_cuda::{Context, Cuda};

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

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f64, |m, &v| m.max(v.abs() as f64)).max(1e-12);
    a.iter().zip(b).fold(0f64, |m, (&x, &y)| m.max((x as f64 - y as f64).abs())) / scale
}

fn f16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
}

#[test]
fn hyb_kvq_store_prefill_decode() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let dev: i32 = std::env::var("ATSE_TEST_DEV").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx: Context = cuda.context(dev).unwrap();
    if !ctx.has_hyb_kvq() {
        eprintln!("SKIP: backend without hyb_kvq");
        return;
    }
    let (heads, kvh, d, mt) = (16usize, 4usize, 256usize, 1024usize);
    let chunks = [100usize, 200, 37, 300, 1];
    let total: usize = chunks.iter().sum();
    // K with per-channel offsets / scales (channel outliers), V plain
    let chan_off = rnd(d, 91, 3.0);
    let chan_sc: Vec<f32> = rnd(d, 92, 1.0).iter().map(|x| 0.5 + x.abs() * 4.0).collect();
    let k_all: Vec<f32> = rnd(total * kvh * d, 7, 1.0)
        .iter()
        .enumerate()
        .map(|(i, x)| chan_off[i % d] + x * chan_sc[i % d])
        .collect();
    let v_all = rnd(total * kvh * d, 8, 1.0);
    for (kb, vb, tol_kv) in [(8u32, 8u32, 0.02f64), (8, 4, 0.08), (4, 4, 0.08), (4, 3, 0.2), (3, 3, 0.2), (4, 2, 0.4), (2, 2, 0.4)] {
        let (kbytes, vbytes) = ctx.hyb_kvq_bytes(kvh, mt, kb, vb).expect("combination built");
        let (kc, vc) = (ctx.alloc(kbytes).unwrap(), ctx.alloc(vbytes).unwrap());
        let mut p0 = 0usize;
        let mut worst_pre = 0f64;
        for &t in &chunks {
            let pos: Vec<i32> = (p0 as i32..(p0 + t) as i32).collect();
            let kk = &k_all[p0 * kvh * d..(p0 + t) * kvh * d];
            let vv = &v_all[p0 * kvh * d..(p0 + t) * kvh * d];
            let (kbuf, vbuf, posb) = (ctx.upload_f32(kk).unwrap(), ctx.upload_f32(vv).unwrap(), ctx.upload_i32(&pos).unwrap());
            ctx.hyb_kvq_store(kbuf.view(), vbuf.view(), kc.view(), vc.view(), posb.view(), t, kvh, mt, &pos, kb, vb).unwrap();
            let n_ctx = p0 + t;
            // dequantized cache vs the stored values (f16-rounded)
            let (kd, vd) = (ctx.alloc((kvh * mt * d * 2) as u64).unwrap(), ctx.alloc((kvh * mt * d * 2) as u64).unwrap());
            ctx.hyb_kvq_dequant(kc.view(), vc.view(), kd.view(), vd.view(), kvh, mt, mt, n_ctx, kb, vb).unwrap();
            let mut kh = vec![0u8; kvh * mt * d * 2];
            let mut vh = vec![0u8; kvh * mt * d * 2];
            kd.download(&mut kh).unwrap();
            vd.download(&mut vh).unwrap();
            let (kh, vh) = (f16s(&kh), f16s(&vh));
            let (mut gk, mut rk, mut gv, mut rv) = (vec![], vec![], vec![], vec![]);
            for p in 0..n_ctx {
                for h in 0..kvh {
                    for c in 0..d {
                        gk.push(kh[(h * mt + p) * d + c]);
                        rk.push(k_all[(p * kvh + h) * d + c]);
                        gv.push(vh[(h * mt + p) * d + c]);
                        rv.push(v_all[(p * kvh + h) * d + c]);
                    }
                }
            }
            let (ek, ev) = (max_rel(&gk, &rk), max_rel(&gv, &rv));
            // V rotation (default; ATSE_KVQ_VROT=0 off) makes the per-element error Gaussian-like: larger max on these
            // outlier-free random rows (the LM quality run is the measure there)
            let tol_v = if !std::env::var("ATSE_KVQ_VROT").is_ok_and(|v| v == "0") { tol_kv * 4.0 } else { tol_kv };
            assert!(ek < tol_kv && ev < tol_v, "k{kb}v{vb} after {n_ctx}: dequant error k {ek:.4} v {ev:.4}");
            // prompt attention: packed vs f16 kernel on the dequantized cache
            let q = rnd(t * heads * d, 100 + p0 as u32, 1.0);
            let qb = ctx.upload_f32(&q).unwrap();
            let out = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            let refo = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            if t > 1 {
                ctx.hyb_kvq_attn_prefill(qb.view(), kc.view(), vc.view(), posb.view(), out.view(), t, heads, kvh, mt, &pos, kb, vb)
                    .unwrap();
            } else {
                let nsplit = 3;
                let sc = ctx.alloc(ctx.hyb_kvq_decode_scratch_bytes(heads, nsplit).unwrap()).unwrap();
                ctx.hyb_kvq_attn_decode(qb.view(), kc.view(), vc.view(), posb.view(), out.view(), sc.view(), heads, kvh, mt,
                                        nsplit, kb, vb)
                    .unwrap();
            }
            let scr = ctx.alloc(Context::attention_scratch_bytes(t, heads, d, n_ctx)).unwrap();
            ctx.attention(qb.view(), kd.view(), vd.view(), posb.view(), refo.view(), scr.view(), t, heads, kvh, d, mt, &pos,
                          None, true)
                .unwrap();
            let got = ctx.download_f32(out.view(), t * heads * d).unwrap();
            let want = ctx.download_f32(refo.view(), t * heads * d).unwrap();
            let e = max_rel(&got, &want);
            worst_pre = worst_pre.max(e);
            // f16 Q / P in the tensor-core kernel vs f32 in the reference
            assert!(e < 2e-2, "k{kb}v{vb} chunk at {p0} (t {t}): attention rel error {e:.5}");
            // decode on the last position of the chunk vs the same reference row (every split count)
            if t > 1 {
                let last = vec![(p0 + t - 1) as i32];
                let lb = ctx.upload_i32(&last).unwrap();
                let ql = qb.view().slice(((t - 1) * heads * d * 4) as u64, (heads * d * 4) as u64).unwrap();
                for nsplit in [1usize, 2, 5, 64] {
                    let sc = ctx.alloc(ctx.hyb_kvq_decode_scratch_bytes(heads, nsplit).unwrap()).unwrap();
                    let o1 = ctx.alloc((heads * d * 4) as u64).unwrap();
                    ctx.hyb_kvq_attn_decode(ql, kc.view(), vc.view(), lb.view(), o1.view(), sc.view(), heads, kvh, mt, nsplit,
                                            kb, vb)
                        .unwrap();
                    let g1 = ctx.download_f32(o1.view(), heads * d).unwrap();
                    let e1 = max_rel(&g1, &want[(t - 1) * heads * d..]);
                    assert!(e1 < 2e-3, "k{kb}v{vb} decode at {} nsplit {nsplit}: rel error {e1:.6}", p0 + t - 1);
                }
            }
            p0 += t;
        }
        eprintln!("k{kb}v{vb}: OK (worst prompt-attention rel error {worst_pre:.5}; K {kbytes} B, V {vbytes} B per layer at {mt})");
    }
}

/// Prompt-attention speed on the packed cache (not run by default): ATSE_BENCH_CTX positions already in the cache
/// (default 32768), one chunk of ATSE_BENCH_T queries (default 2048) at the end. Prints ms and TFLOPS (4 flops per
/// query-key-dim: Q K^T and P V).
#[test]
#[ignore]
fn hyb_kvq_prefill_bench() {
    let Ok(cuda) = Cuda::load() else { return };
    let dev: i32 = std::env::var("ATSE_TEST_DEV").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx: Context = cuda.context(dev).unwrap();
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, t) = (env("ATSE_BENCH_CTX", 32768), env("ATSE_BENCH_T", 2048));
    let (heads, kvh, d) = (16usize, 4usize, 256usize);
    let mt = n + t;
    for (kb, vb) in [(8u32, 8u32), (4, 4)] {
        let (kbytes, vbytes) = ctx.hyb_kvq_bytes(kvh, mt, kb, vb).unwrap();
        let (kc, vc) = (ctx.alloc(kbytes).unwrap(), ctx.alloc(vbytes).unwrap());
        // fill the cache in chunks of 4096 with random rows
        let mut p0 = 0;
        while p0 < n + t {
            let c = 4096.min(n + t - p0);
            let pos: Vec<i32> = (p0 as i32..(p0 + c) as i32).collect();
            let kk = ctx.upload_f32(&rnd(c * kvh * d, p0 as u32 + 1, 2.0)).unwrap();
            let vv = ctx.upload_f32(&rnd(c * kvh * d, p0 as u32 + 2, 1.0)).unwrap();
            let pb = ctx.upload_i32(&pos).unwrap();
            ctx.hyb_kvq_store(kk.view(), vv.view(), kc.view(), vc.view(), pb.view(), c, kvh, mt, &pos, kb, vb).unwrap();
            p0 += c;
        }
        let pos: Vec<i32> = (n as i32..(n + t) as i32).collect();
        let pb = ctx.upload_i32(&pos).unwrap();
        let q = ctx.upload_f32(&rnd(t * heads * d, 5, 1.0)).unwrap();
        let out = ctx.alloc((t * heads * d * 4) as u64).unwrap();
        let run = || ctx.hyb_kvq_attn_prefill(q.view(), kc.view(), vc.view(), pb.view(), out.view(), t, heads, kvh, mt, &pos, kb, vb).unwrap();
        run();
        ctx.synchronize().unwrap();
        let reps = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            run();
        }
        ctx.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let keys: f64 = (0..t).map(|i| (n + i + 1) as f64).sum();
        let flops = keys * heads as f64 * d as f64 * 4.0;
        eprintln!("k{kb}v{vb} ctx {n} t {t}: {ms:.2} ms, {:.1} TFLOPS", flops / ms / 1e9);
    }
}
