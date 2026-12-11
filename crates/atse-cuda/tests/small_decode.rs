//! Opt-in one-row RMSNorm and argmax for single-token decode (ATSE_DECODE_SMALL=1; k_rmsnorm_1x, k_argmax_1x).
//! RMSNorm against an f64 CPU reference (relative 1e-5); argmax exact (largest value, lowest index on ties, NaN never
//! chosen), including a planted tie, an odd length (scalar tail), and NaNs. The switch is read by the DLL's CRT getenv
//! once per process, so the test re-runs itself in a child with the variable set. Runs on every CUDA device.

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

const NAME: &str = "small_decode_kernels_match_reference";

#[test]
fn small_decode_kernels_match_reference() {
    if std::env::var("ATSE_DECODE_SMALL").as_deref() != Ok("1") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
            .env("ATSE_DECODE_SMALL", "1")
            .output()
            .unwrap();
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        print!("{}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success(), "small-decode child test process failed");
        return;
    }
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    for d in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(d).unwrap();
        for cols in [1024usize, 4096, 5120, 16384] {
            let x = rnd(cols, cols as u32, 3.0);
            let w = rnd(cols, cols as u32 + 1, 1.0);
            let (dx, dw, dy) = (ctx.upload_f32(&x).unwrap(), ctx.upload_f32(&w).unwrap(), ctx.alloc((cols * 4) as u64).unwrap());
            ctx.rmsnorm(dx.view(), dw.view(), dy.view(), 1, cols, 1e-6, false).unwrap();
            let y = ctx.download_f32(dy.view(), cols).unwrap();
            let ms: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / cols as f64;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            let mut err = 0f64;
            let mut mx = 0f64;
            for i in 0..cols {
                let r = x[i] as f64 * inv * w[i] as f64;
                err = err.max((y[i] as f64 - r).abs());
                mx = mx.max(r.abs());
            }
            assert!(err / mx < 1e-5, "dev {d} rmsnorm 1x{cols}: rel err {}", err / mx);
        }
        for (cols, seed) in [(151936usize, 1u32), (151937, 2), (1000, 3), (7, 4)] {
            let mut x = rnd(cols, seed, 10.0);
            // planted tie: the maximum appears twice; the lower index must win
            let (a, b) = (cols / 3, cols - 1);
            x[a] = 50.0;
            x[b] = 50.0;
            if cols > 10 {
                x[5] = f32::NAN;
            }
            let dx = ctx.upload_f32(&x).unwrap();
            let out = ctx.alloc(4).unwrap();
            ctx.argmax(dx.view(), out.view(), 1, cols).unwrap();
            let got = ctx.download_i32(out.view(), 1).unwrap()[0] as usize;
            assert_eq!(got, a.min(b), "dev {d} argmax {cols}");
        }
        eprintln!("small decode kernels dev {d}: ok");
    }
}
