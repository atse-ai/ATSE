//! 12-27: the two 8-bit products of a stream mixer (8,192 -> 256 -> 8,192): time per launch and distance to a plain product on the CPU.
//! low_rank_bench [tokens 512] [rounds 60]      ATSE_Q8TC_SPLIT=0: without shares of the columns
use atse_cuda::Cuda;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().unwrap()).collect();
    let (m, rounds, group) = (*a.first().unwrap_or(&512), *a.get(1).unwrap_or(&60), 32usize);
    let ctx = Cuda::load().unwrap().context(0).unwrap();
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 24) as u32 };
    for (n, k) in [(256usize, 8192usize), (8192, 256), (2048, 2048)] {
        let w: Vec<i8> = (0..n * k).map(|_| (rnd() % 255) as i32 as i16 as i32 - 127).map(|v| v as i8).collect();
        let sc: Vec<half::f16> = (0..n * k / group).map(|_| half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5)).collect();
        let mut p: Vec<u8> = w.iter().map(|&v| v as u8).collect();
        p.extend(sc.iter().flat_map(|v| v.to_le_bytes()));
        let x: Vec<f32> = (0..m * k).map(|_| (rnd() % 20001) as f32 * 1e-4 - 1.0).collect();
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (dx, dp) = (ctx.upload(&bytes).unwrap(), ctx.upload(&p).unwrap());
        let (scr, dy) = (ctx.alloc((m * (k + k / 8)) as u64).unwrap(), ctx.alloc((m * n * 4) as u64).unwrap());
        let run = || ctx.q8_i8_gemm_tc(dx.view(), scr.view(), dp.view(), dy.view(), n, k, group, m).unwrap();
        run();
        let mut t: Vec<f64> = (0..rounds).map(|_| {
            ctx.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..8 { run(); }
            ctx.synchronize().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / 8.0
        }).collect();
        t.sort_by(f64::total_cmp);
        let mut out = vec![0u8; m * n * 4];
        dy.download(&mut out).unwrap();
        // the same rounding of the inputs (largest value of 32 -> 127), sums in f64
        let (mut se, mut sy) = (0f64, 0f64);
        for tk in (0..m).step_by((m / 24).max(1)) {
            let q: Vec<(Vec<i32>, f32)> = x[tk * k..(tk + 1) * k].chunks(32).map(|c| {
                let sx = c.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                (c.iter().map(|v| if sx > 0.0 { (v / sx).round_ties_even() as i32 } else { 0 }).collect(), sx)
            }).collect();
            for i in (0..n).step_by((n / 64).max(1)) {
                let y: f64 = q.iter().enumerate().map(|(b, (v, sx))| {
                    let d: i32 = v.iter().enumerate().map(|(j, &e)| e * w[i * k + b * 32 + j] as i32).sum();
                    d as f64 * *sx as f64 * sc[(i * k + b * 32) / group].to_f64()
                }).sum();
                let at = (tk * n + i) * 4;
                let g = f32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as f64;
                se += (g - y) * (g - y);
                sy += y * y;
            }
        }
        println!("{k:5} -> {n:5}, {m} tokens: median {:.3} ms, best {:.3}, distance to a plain product {:.1e}", t[t.len() / 2], t[0], (se / sy).sqrt());
    }
}
