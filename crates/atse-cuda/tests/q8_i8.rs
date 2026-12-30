//! Gen 1 (opt-in ATSE_DECODE=q8): q8 single-token GEMV of a symmetric 8-bit quant tensor (k_q8_plain_xq +
//! k_q8_i8_gemv), against an exact CPU emulation of the same scheme: x quantized to int8 per 32-block (s = amax / 127,
//! round to nearest even), int32 dot products per block, f64 accumulation of w_scale (f16) * s * isum. Only the f32
//! summation order differs. Per-row (group 0) and group-128 scales; odd row counts. Runs on every CUDA device.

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
fn q8_i8_gemv_matches_its_emulation() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    for d in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(d).unwrap();
        for &(n, k, group) in &[(37usize, 128usize, 0usize), (64, 1024, 128), (201, 4096, 0), (201, 4096, 128), (5, 12288, 128)] {
            if !ctx.q8_i8_supported(k, group) {
                panic!("dev {d}: backend has no q8_i8 path (old DLL? set ATSE_CUDA_LIB to cuda/build_dev)");
            }
            let g = if group == 0 { k } else { group };
            let codes: Vec<i8> = rnd(n * k, (n * k) as u32 + 3, 127.0).iter().map(|v| v.round() as i8).collect();
            let scales: Vec<f16> = rnd(n * (k / g), 77, 0.02).iter().map(|v| f16::from_f32(v.abs() + 1e-3)).collect();
            let mut payload: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
            payload.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
            let x = rnd(k, k as u32 + 9, 2.0);
            let (dp, dx) = (ctx.upload(&payload).unwrap(), ctx.upload_f32(&x).unwrap());
            let sc = ctx.alloc(Context::nra_q8_scratch_bytes(k) + 16).unwrap();
            let y = ctx.alloc((n * 4) as u64).unwrap();
            ctx.q8_i8_gemv(dx.view(), sc.view(), dp.view(), y.view(), n, k, group).unwrap();
            let yg = ctx.download_f32(y.view(), n).unwrap();
            // emulation
            let kb = k / 32;
            let mut xq = vec![0i32; k];
            let mut sx = vec![0f32; kb];
            let (mut xq2, mut sx2) = (vec![0i32; k], vec![0f32; kb]);   // residual (ATSE_DECODE_Q8_RES=1)
            for b in 0..kb {
                let amax = x[b * 32..b * 32 + 32].iter().fold(0f32, |a, v| a.max(v.abs()));
                let s = amax / 127.0;
                sx[b] = s;
                for j in b * 32..b * 32 + 32 {
                    xq[j] = if s > 0.0 { (x[j] / s).round_ties_even() as i32 } else { 0 };
                }
                if Context::q8_res() {
                    let r: Vec<f32> = (b * 32..b * 32 + 32).map(|j| x[j] - s * xq[j] as f32).collect();
                    let s2 = r.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                    sx2[b] = s2;
                    for (o, j) in (b * 32..b * 32 + 32).enumerate() {
                        xq2[j] = if s2 > 0.0 { (r[o] / s2).round_ties_even() as i32 } else { 0 };
                    }
                }
            }
            for i in 0..n {
                let mut acc = 0f64;
                let mut bound = 0f64;
                for b in 0..kb {
                    let isum: i64 = (b * 32..b * 32 + 32).map(|j| codes[i * k + j] as i64 * xq[j] as i64).sum();
                    let isum2: i64 = (b * 32..b * 32 + 32).map(|j| codes[i * k + j] as i64 * xq2[j] as i64).sum();
                    let ws = scales[i * (k / g) + (b * 32) / g].to_f32() as f64;
                    acc += ws * (sx[b] as f64 * isum as f64 + sx2[b] as f64 * isum2 as f64);
                    bound += (b * 32..b * 32 + 32).map(|j| (ws * codes[i * k + j] as f64 * x[j] as f64).abs()).sum::<f64>();
                }
                let gv = yg[i] as f64;
                assert!((gv - acc).abs() <= 1e-5 * bound + 1e-6, "dev {d} {n}x{k} g{group} row {i}: gpu {gv} vs emulation {acc}");
            }
            eprintln!("q8_i8 dev {d} {n}x{k} group {group}: ok");
        }
    }

}

/// 2026-12-24: the drafter's head: the first rows equal the full call's (every m), and the pick is the argmax with its
/// softmax probability.
#[test]
fn first_rows_and_draft_pick() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    for d in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(d).unwrap();
        assert!(ctx.has_draft_pick(), "dev {d}: old DLL");
        let (n, k, group) = (5003usize, 1024usize, 128usize);
        let mut payload: Vec<u8> = rnd(n * k, 5, 127.0).iter().map(|v| v.round() as i8 as u8).collect();
        payload.extend(rnd(n * (k / group), 77, 0.02).iter().flat_map(|v| f16::from_f32(v.abs() + 1e-3).to_le_bytes()));
        let dp = ctx.upload(&payload).unwrap();
        for &(m, rows) in &[(1usize, 1usize), (1, 4096), (3, 4097), (4, 5003), (8, 2048)] {
            let x = ctx.upload_f32(&rnd(m * k, 9, 0.05)).unwrap();
            let sc = ctx.alloc((m * (k + k / 8)) as u64 + 16).unwrap();
            let (y, yf) = (ctx.alloc((m * rows * 4) as u64).unwrap(), ctx.alloc((m * n * 4) as u64).unwrap());
            ctx.q8_i8_gemv_first(x.view(), sc.view(), dp.view(), y.view(), n, rows, k, group, m).unwrap();
            ctx.q8_i8_gemv_mt(x.view(), sc.view(), dp.view(), yf.view(), n, k, group, m).unwrap();
            let (a, b) = (ctx.download_f32(y.view(), m * rows).unwrap(), ctx.download_f32(yf.view(), m * n).unwrap());
            let out = ctx.alloc((m * 8) as u64).unwrap();
            ctx.draft_pick(y.view(), out.view(), m, rows).unwrap();
            let o = ctx.download_i32(out.view(), 2 * m).unwrap();
            for r in 0..m {
                let row = &a[r * rows..(r + 1) * rows];
                assert_eq!(row, &b[r * n..r * n + rows], "dev {d} m {m} row {r}");
                let best = (0..rows).fold(0, |i, j| if row[j] > row[i] { j } else { i });
                let p = 1.0 / row.iter().map(|&v| ((v - row[best]) as f64).exp()).sum::<f64>();
                assert_eq!(o[2 * r] as usize, best, "dev {d} m {m} rows {rows}");
                let pg = f32::from_bits(o[2 * r + 1] as u32) as f64;
                assert!((pg - p).abs() <= 1e-4 * p, "dev {d}: {pg} vs {p}");
            }
        }
    }
}
