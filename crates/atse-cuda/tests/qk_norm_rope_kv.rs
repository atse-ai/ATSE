//! Gen 1 (2026-11-27, opt-in ATSE_DECODE_QKR=1): atse_cuda_qk_norm_rope_kv (Qwen3 q / k per-head RMSNorm + RoPE +
//! KV store in one launch) must be bit-identical to the five separate launches the engine runs otherwise
//! (rmsnorm q, rmsnorm k, rope q, rope k, kv_store): q, k, and both caches, f16 and f32 caches, 1 and 5 tokens,
//! Qwen3-8B head shapes. Runs on every CUDA device.

use atse_cuda::Cuda;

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
fn qk_norm_rope_kv_is_bit_identical_to_separate_launches() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (heads, kvh, d, max_tokens, eps, theta) = (32usize, 8usize, 128usize, 64usize, 1e-6f32, 1e6f32);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        assert!(ctx.has_qk_norm_rope_kv(), "dev {dev}: backend has no qk_norm_rope_kv (old DLL?)");
        for half in [true, false] {
            for (t, p0) in [(1usize, 37i32), (5, 3)] {
                let pos: Vec<i32> = (0..t as i32).map(|i| p0 + i).collect();
                let qh = rnd(t * heads * d, 11 + t as u32, 3.0);
                let kh = rnd(t * kvh * d, 23 + t as u32, 3.0);
                let vh = rnd(t * kvh * d, 31 + t as u32, 1.0);
                let qn = ctx.upload_f32(&rnd(d, 5, 1.5)).unwrap();
                let kn = ctx.upload_f32(&rnd(d, 7, 1.5)).unwrap();
                let posv = ctx.upload_i32(&pos).unwrap();
                let eb = atse_cuda::Context::kv_elem_bytes(half);
                let cache = (kvh * max_tokens * d) as u64 * eb;
                let mut outs = Vec::new();
                for fused in [false, true] {
                    let (q, k, v) = (ctx.upload_f32(&qh).unwrap(), ctx.upload_f32(&kh).unwrap(), ctx.upload_f32(&vh).unwrap());
                    let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
                    ctx.memset(kc.view(), 0).unwrap();
                    ctx.memset(vc.view(), 0).unwrap();
                    if fused {
                        ctx.qk_norm_rope_kv(q.view(), k.view(), v.view(), qn.view(), kn.view(), kc.view(), vc.view(), posv.view(),
                                            t, heads, kvh, d, max_tokens, &pos, eps, theta, half).unwrap();
                    } else {
                        ctx.rmsnorm(q.view(), qn.view(), q.view(), t * heads, d, eps, false).unwrap();
                        ctx.rmsnorm(k.view(), kn.view(), k.view(), t * kvh, d, eps, false).unwrap();
                        ctx.rope(q.view(), posv.view(), t, heads, d, theta).unwrap();
                        ctx.rope(k.view(), posv.view(), t, kvh, d, theta).unwrap();
                        ctx.kv_store(k.view(), v.view(), kc.view(), vc.view(), posv.view(), t, kvh, d, max_tokens, &pos, half).unwrap();
                    }
                    let qo = ctx.download_f32(q.view(), t * heads * d).unwrap();
                    let ko = ctx.download_f32(k.view(), t * kvh * d).unwrap();
                    let (mut kco, mut vco) = (vec![0u8; cache as usize], vec![0u8; cache as usize]);
                    kc.download(&mut kco).unwrap();
                    vc.download(&mut vco).unwrap();
                    outs.push((qo, ko, kco, vco));
                }
                let (a, b) = (&outs[0], &outs[1]);
                let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits());
                assert!(same(&a.0, &b.0), "dev {dev} half {half} t {t}: q differs");
                assert!(same(&a.1, &b.1), "dev {dev} half {half} t {t}: k differs");
                assert!(a.2 == b.2, "dev {dev} half {half} t {t}: k cache differs");
                assert!(a.3 == b.3, "dev {dev} half {half} t {t}: v cache differs");
            }
            eprintln!("qk_norm_rope_kv dev {dev} half {half}: bit-identical");
        }
    }
}
