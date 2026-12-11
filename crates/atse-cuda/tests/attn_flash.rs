//! Opt-in flash-style multi-token attention (ATSE_PREFILL_ATTN=flash; f16 KV cache, head_dim 128) against an f64 CPU
//! reference on the same f16-rounded K / V: GQA ratios 1 / 2 / 4, prompt chunks of 2 .. 200 tokens starting at
//! position 0 and in the middle of the cache (each query sees positions 0 .. its own position).
//!
//! The switch is read by the DLL's CRT getenv once per process, and Rust's std::env::set_var does not reach it on
//! Windows, so the test re-runs itself in a child process with the variable in its environment block.
//! Runs on every CUDA device (restrict with CUDA_VISIBLE_DEVICES).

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

const NAME: &str = "flash_attention_matches_reference";

#[test]
fn flash_attention_matches_reference() {
    if std::env::var("ATSE_PREFILL_ATTN").as_deref() != Ok("flash") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
            .env("ATSE_PREFILL_ATTN", "flash")
            .output()
            .unwrap();
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        print!("{}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success(), "flash-attention child test process failed");
        return;
    }
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (d, kvh, max_t) = (128usize, 8usize, 2048usize);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        let k = rnd(max_t * kvh * d, 17, 1.0);
        let v = rnd(max_t * kvh * d, 18, 1.0);
        let elem = Context::kv_elem_bytes(true);
        let dkc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let dvc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let all: Vec<i32> = (0..max_t as i32).collect();
        let (dk, dv, dall) = (ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap(), ctx.upload_i32(&all).unwrap());
        ctx.kv_store(dk.view(), dv.view(), dkc.view(), dvc.view(), dall.view(), max_t, kvh, d, max_t, &all, true).unwrap();
        let r16 = |x: f32| f16::from_f32(x).to_f32() as f64;
        let kc = |h: usize, j: usize, i: usize| r16(k[(j * kvh + h) * d + i]);
        let vc = |h: usize, j: usize, i: usize| r16(v[(j * kvh + h) * d + i]);
        for heads in [8usize, 16, 32] {
            for (t, p0) in [(2usize, 0usize), (7, 3), (16, 0), (17, 40), (64, 100), (200, 0), (130, 1700)] {
                let q = rnd(t * heads * d, (heads * 1000 + t + p0) as u32, 1.0);
                let pos: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
                let (dq, dp) = (ctx.upload_f32(&q).unwrap(), ctx.upload_i32(&pos).unwrap());
                let out = ctx.alloc((t * heads * d * 4) as u64).unwrap();
                let scratch = ctx.alloc(Context::attention_scratch_bytes(t, heads, d, max_t)).unwrap();
                ctx.attention(dq.view(), dkc.view(), dvc.view(), dp.view(), out.view(), scratch.view(), t, heads, kvh, d,
                              max_t, &pos, None, true).unwrap();
                let got = ctx.download_f32(out.view(), t * heads * d).unwrap();
                let mut err = 0f64;
                let mut scale = 0f64;
                for ti in 0..t {
                    let p = pos[ti] as usize;
                    for h in 0..heads {
                        let kh = h / (heads / kvh);
                        let s: Vec<f64> = (0..=p)
                            .map(|j| (0..d).map(|i| q[(ti * heads + h) * d + i] as f64 * kc(kh, j, i)).sum::<f64>()
                                / (d as f64).sqrt())
                            .collect();
                        let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                        let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                        let z: f64 = e.iter().sum();
                        for i in 0..d {
                            let r = (0..=p).map(|j| e[j] / z * vc(kh, j, i)).sum::<f64>();
                            err = err.max((got[(ti * heads + h) * d + i] as f64 - r).abs());
                            scale = scale.max(r.abs());
                        }
                    }
                }
                let rel = err / scale.max(1e-6);
                assert!(rel < 1e-4, "dev {dev} heads {heads} t {t} p0 {p0}: max rel err {rel:.3e}");
            }
            eprintln!("flash attention dev {dev} heads {heads} / kv {kvh}: ok");
        }
    }
}
