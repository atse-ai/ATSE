//! 12-24: time of the routed experts of one prompt piece (random 5-bit experts, two-level scales, H 2048, I 512, 256 experts,
//! 8 per token, uneven routing).   moe_prompt_bench [tokens 4096] [rounds 20]     prints the fastest round and a checksum
use atse_cuda::{Cuda, NraSpec};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().unwrap()).collect();
    let (t, rounds) = (*a.first().unwrap_or(&4096), *a.get(1).unwrap_or(&20));
    let (h, i, e, k) = (2048usize, 512usize, 256usize, 8usize);
    let ctx = Cuda::load().unwrap().context(0).unwrap();
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    // one matrix: codes, then 6-bit scale codes and f16 super scales
    let (cb, sb) = (h * i * 5 / 8, h * i / 32 * 6 / 8 + h * i / 256 * 2);
    let one = (cb + sb).next_multiple_of(256);
    let mut b = vec![0u8; 3 * one * e];
    for m in 0..3 * e {
        let p = &mut b[m * one..(m + 1) * one];
        p[..cb + sb].chunks_mut(8).for_each(|c| { let r = rnd().to_le_bytes(); c.copy_from_slice(&r[..c.len()]) });
        let sup = cb + h * i / 32 * 6 / 8;
        p[sup..cb + sb].chunks_mut(2).for_each(|c| c.copy_from_slice(&0x1400u16.to_le_bytes()));
    }
    let w = ctx.upload(&b).unwrap();
    let tab: Vec<u8> = (0..e).flat_map(|x| (0..3).flat_map(move |m| [(x * 3 + m) * one, (x * 3 + m) * one + cb])
        .map(|o| w.view().ptr() + o as u64).chain([5 | 3 << 16 | 3 << 24]).collect::<Vec<u64>>()).flat_map(|v| v.to_le_bytes()).collect();
    let tab = ctx.upload(&tab).unwrap();
    let x: Vec<u8> = (0..t * h).flat_map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
    let x = ctx.upload(&x).unwrap();
    let mut ids = Vec::new();
    for _ in 0..t {
        let mut p: Vec<i32> = Vec::new();
        while p.len() < k {
            let u = (rnd() % 1_000_000) as f64 / 1e6;
            let c = ((u.powf(1.7) * e as f64) as i32).min(e as i32 - 1);   // the first experts are used more
            if !p.contains(&c) { p.push(c); }
        }
        ids.extend(p);
    }
    let idx = ctx.upload(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let wt = ctx.upload(&vec![0.125f32; t * k].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let out = ctx.alloc((t * h * 4) as u64).unwrap();
    let spec = NraSpec { kind: 2, bits: 4, group: 32 };
    let scr = ctx.alloc(ctx.moe_b4_scratch(t, k, h, i).unwrap()).unwrap();
    let mut best = f64::MAX;
    for _ in 0..rounds {
        ctx.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        ctx.moe_b4_decode(x.view(), tab.view(), idx.view(), wt.view(), t, k, h, i, spec.clone(), scr.view(), None, None, out.view()).unwrap();
        ctx.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    let o = ctx.download_f32(out.view(), t * h).unwrap();
    println!("t {t}: {best:.2} ms, sum of |out| {:.6}", o.iter().map(|v| v.abs() as f64).sum::<f64>());
}
