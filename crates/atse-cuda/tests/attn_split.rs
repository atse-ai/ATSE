//! Opt-in split-K single-token attention (ATSE_DECODE_ATTN=split; f16 KV cache, head_dim 128) against an f64 CPU
//! reference on the same f16-rounded K / V, for GQA ratios 1 / 2 / 4 / 8, positions at and around the 128-position
//! split edges and the end of the cache, with the tight and the fixed (graph-mode) context bound.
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

const NAME: &str = "split_attention_matches_reference";

#[test]
fn split_attention_matches_reference() {
    if std::env::var("ATSE_DECODE_ATTN").as_deref() != Ok("split") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
            .env("ATSE_DECODE_ATTN", "split")
            .output()
            .unwrap();
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        print!("{}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success(), "split-attention child test process failed");
        return;
    }
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (d, kvh, max_t) = (128usize, 8usize, 2048usize);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        // fill the whole cache once (positions 0 .. max_t), keep the f16-rounded copy for the reference
        let k = rnd(max_t * kvh * d, 7, 1.0);
        let v = rnd(max_t * kvh * d, 8, 1.0);
        let elem = Context::kv_elem_bytes(true);
        let dkc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let dvc = ctx.alloc((kvh * max_t * d) as u64 * elem).unwrap();
        let all: Vec<i32> = (0..max_t as i32).collect();
        let (dk, dv, dall) = (ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap(), ctx.upload_i32(&all).unwrap());
        ctx.kv_store(dk.view(), dv.view(), dkc.view(), dvc.view(), dall.view(), max_t, kvh, d, max_t, &all, true).unwrap();
        let r16 = |x: f32| f16::from_f32(x).to_f32() as f64;
        // cache layout [kv head][position][dim]; the input is [position][kv head][dim]
        let kc = |h: usize, j: usize, i: usize| r16(k[(j * kvh + h) * d + i]);
        let vc = |h: usize, j: usize, i: usize| r16(v[(j * kvh + h) * d + i]);
        for heads in [8usize, 16, 32, 64] {
            let q = rnd(heads * d, heads as u32 + 100, 1.0);
            let dq = ctx.upload_f32(&q).unwrap();
            let scratch = ctx.alloc(Context::attention_scratch_bytes(1, heads, d, max_t)).unwrap();
            let out = ctx.alloc((heads * d * 4) as u64).unwrap();
            for p in [0usize, 1, 31, 32, 127, 128, 129, 255, 576, 1000, 2047] {
                let pos = [p as i32];
                let dp = ctx.upload_i32(&pos).unwrap();
                let mut r = vec![0f64; heads * d];
                for h in 0..heads {
                    let kh = h / (heads / kvh);
                    let s: Vec<f64> = (0..=p)
                        .map(|j| (0..d).map(|i| q[h * d + i] as f64 * kc(kh, j, i)).sum::<f64>() / (d as f64).sqrt())
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for i in 0..d {
                        r[h * d + i] = (0..=p).map(|j| e[j] / z * vc(kh, j, i)).sum::<f64>();
                    }
                }
                let scale = r.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-6);
                for bound in [None, Some(max_t)] {
                    ctx.attention(dq.view(), dkc.view(), dvc.view(), dp.view(), out.view(), scratch.view(), 1, heads, kvh, d,
                                  max_t, &pos, bound, true).unwrap();
                    let got = ctx.download_f32(out.view(), heads * d).unwrap();
                    let err = got.iter().zip(&r).fold(0f64, |m, (g, e)| m.max((*g as f64 - e).abs())) / scale;
                    assert!(err < 1e-4, "dev {dev} heads {heads} pos {p} bound {bound:?}: max rel err {err:.3e}");
                }
            }
            eprintln!("split attention dev {dev} heads {heads} / kv {kvh}: ok");
        }
    }
}
