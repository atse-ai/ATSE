//! Gen 1 Track 1.3 (2026-11-27; written untested, for the 11-28 session): 8-bit KV cache (ATSE_KV8=1).
//! 1. kv_store into the int8 cache: every dequantized value within half a quantization step (s / 2) of the input, and
//!    s = amax / 127 per (head, position).
//! 2. split decode attention (ATSE_DECODE_ATTN=split) on the int8 cache vs a host f64 reference that uses the
//!    dequantized cache: relative error < 1e-4 (same values, f32 summation).
//! The switches are read once per process by the DLL, so the test re-runs itself with them set. Every device.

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

const NAME: &str = "int8_kv_cache_store_and_split_attention";

#[test]
fn int8_kv_cache_store_and_split_attention() {
    if std::env::var("ATSE_KV8").as_deref() != Ok("1") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
            .env("ATSE_KV8", "1")
            .env("ATSE_DECODE_ATTN", "split")
            .output()
            .unwrap();
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        print!("{}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success(), "kv8 child test process failed");
        return;
    }
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (heads, kvh, d, max_tokens) = (32usize, 8usize, 128usize, 512usize);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        let cache = Context::kv_cache_bytes(kvh, max_tokens, d, true);
        assert_eq!(cache, (kvh * max_tokens * (d + 4)) as u64);
        let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
        ctx.memset(kc.view(), 0).unwrap();
        ctx.memset(vc.view(), 0).unwrap();
        // fill positions 0..300 with one kv_store of 300 tokens
        let t = 300usize;
        let kh = rnd(t * kvh * d, 3, 2.0);
        let vh = rnd(t * kvh * d, 5, 1.0);
        let (kb, vb) = (ctx.upload_f32(&kh).unwrap(), ctx.upload_f32(&vh).unwrap());
        let posh: Vec<i32> = (0..t as i32).collect();
        let pos = ctx.upload_i32(&posh).unwrap();
        ctx.kv_store(kb.view(), vb.view(), kc.view(), vc.view(), pos.view(), t, kvh, d, max_tokens, &posh, true).unwrap();
        let dl = |b: &atse_cuda::DeviceBuffer| {
            let mut raw = vec![0u8; cache as usize];
            b.download(&mut raw).unwrap();
            let codes: Vec<i8> = raw[..kvh * max_tokens * d].iter().map(|&x| x as i8).collect();
            let sc: Vec<f32> = raw[kvh * max_tokens * d..].chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            (codes, sc)
        };
        let (kq, ks) = dl(&kc);
        let (vq, vs) = dl(&vc);
        let deq = |codes: &[i8], sc: &[f32], h: usize, p: usize, e: usize| codes[(h * max_tokens + p) * d + e] as f32 * sc[h * max_tokens + p];
        for p in 0..t {
            for h in 0..kvh {
                let src = |x: &[f32], e: usize| x[(p * kvh + h) * d + e];
                let amax_k = (0..d).map(|e| src(&kh, e).abs()).fold(0f32, f32::max);
                let s = ks[h * max_tokens + p];
                assert!((s - amax_k / 127.0).abs() <= 1e-6 * amax_k.max(1e-6), "dev {dev} p {p} h {h}: k scale");
                for e in 0..d {
                    assert!((deq(&kq, &ks, h, p, e) - src(&kh, e)).abs() <= 0.5001 * s + 1e-7, "dev {dev} p {p} h {h} e {e}: k code");
                    let sv = vs[h * max_tokens + p];
                    assert!((deq(&vq, &vs, h, p, e) - src(&vh, e)).abs() <= 0.5001 * sv + 1e-7, "dev {dev} p {p} h {h} e {e}: v code");
                }
            }
        }
        // split attention for one query at position 299 against the dequantized cache
        let q = rnd(heads * d, 9, 1.0);
        let qb = ctx.upload_f32(&q).unwrap();
        let p1 = [299i32];
        let pb = ctx.upload_i32(&p1).unwrap();
        let out = ctx.alloc((heads * d * 4) as u64).unwrap();
        let scr = ctx.alloc(Context::attention_scratch_bytes(1, heads, d, max_tokens)).unwrap();
        ctx.attention(qb.view(), kc.view(), vc.view(), pb.view(), out.view(), scr.view(), 1, heads, kvh, d, max_tokens, &p1,
                      Some(max_tokens), true).unwrap();
        let got = ctx.download_f32(out.view(), heads * d).unwrap();
        let scale = 1.0 / (d as f64).sqrt();
        let (mut num, mut den) = (0f64, 0f64);
        for hq in 0..heads {
            let h = hq / (heads / kvh);
            let sc: Vec<f64> = (0..=299).map(|p| (0..d).map(|e| q[hq * d + e] as f64 * deq(&kq, &ks, h, p, e) as f64).sum::<f64>() * scale).collect();
            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = w.iter().sum();
            for e in 0..d {
                let r: f64 = (0..=299).map(|p| w[p] * deq(&vq, &vs, h, p, e) as f64).sum::<f64>() / z;
                num += (got[hq * d + e] as f64 - r).powi(2);
                den += r * r;
            }
        }
        let rel = (num / den).sqrt();
        assert!(rel < 1e-4, "dev {dev}: split attention on the int8 cache, relative L2 {rel:.3e}");
        eprintln!("kv8 dev {dev}: store within s/2, split attention rel L2 {rel:.2e}");
    }
}
