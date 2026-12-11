//! Track 2 debugging (2026-11-30): q8_i8_gemv vs q8_i8_gemv_mt per row at the real output-head shape (n = 151,936,
//! k = 4,096, group 128). `cargo run --release -p atse-cuda --example q8head_check -- [n] [k]`
use atse_cuda::{Context, Cuda};

fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(6364136223846793005) | 1;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ((x >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 2.0 }).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let n: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(151_936);
    let k: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(4096);
    let group = 128usize;
    let ctx = Cuda::load()?.context(0)?;
    let codes: Vec<u8> = rnd(n * k, 3).iter().map(|v| ((v * 40.0) as i8) as u8).collect();
    let scales: Vec<u8> = rnd(n * (k / group), 5).iter().flat_map(|v| half::f16::from_f32(v.abs() * 0.01 + 1e-3).to_le_bytes()).collect();
    let pb = ctx.upload(&[codes, scales].concat())?;
    for m in [2usize, 4, 8] {
        let x = rnd(m * k, 50 + m as u64);
        let xb = ctx.upload_f32(&x)?;
        let sc = ctx.alloc((m * (k + k / 8)) as u64)?;
        let ym = ctx.alloc((m * n * 4) as u64)?;
        ctx.q8_i8_gemv_mt(xb.view(), sc.view(), pb.view(), ym.view(), n, k, group, m)?;
        let got = ctx.download_f32(ym.view(), m * n)?;
        for tok in 0..m {
            let x1 = ctx.upload_f32(&x[tok * k..(tok + 1) * k])?;
            let s1 = ctx.alloc(Context::nra_q8_scratch_bytes(k))?;
            let y1 = ctx.alloc((n * 4) as u64)?;
            ctx.q8_i8_gemv(x1.view(), s1.view(), pb.view(), y1.view(), n, k, group)?;
            let want = ctx.download_f32(y1.view(), n)?;
            let same = got[tok * n..(tok + 1) * n].iter().zip(&want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            let first = got[tok * n..(tok + 1) * n].iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits());
            println!("n {n} k {k} m {m} row {tok}: {same}/{n} bit-identical, first difference at {first:?}");
        }
    }
    Ok(())
}
