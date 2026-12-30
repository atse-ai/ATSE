//! 12-24: time of the linear attention steps of one prompt piece (32 value heads, 16 key heads, 128 wide).
//! linear_prompt_bench [tokens 4096] [rounds 20]     fastest round of each step, and each kernel's distance to the recurrent one
use atse_cuda::Cuda;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().unwrap()).collect();
    let (t, rounds) = (*a.first().unwrap_or(&4096), *a.get(1).unwrap_or(&20));
    let (nv, nk, dv) = (32usize, 16usize, 128usize);
    let (vd, cc) = (nv * dv, 2 * nk * 128 + nv * dv);
    let ctx = Cuda::load().unwrap().context(0).unwrap();
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 20) % 20001) as f32 / 10000.0 - 1.0 };
    let mut up = |n: usize, sc: f32| ctx.upload(&(0..n).flat_map(|_| (rnd() * sc).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let (x, w, b, al, z) = (up(t * cc, 1.0), up(cc * 4, 0.5), up(t * nv, 2.0), up(t * nv, 1.0), up(t * vd, 1.0));
    let (alog, dt, nw) = (up(nv, 1.0), up(nv, 1.0), up(dv, 1.0));
    let zero = |n: usize| ctx.upload(&vec![0u8; n]).unwrap();
    let (cst, conv, gb, out) = (zero(cc * 12), zero(t * cc * 4), zero(t * nv * 8), zero(t * vd * 4));
    let time = |f: &dyn Fn()| (0..rounds).map(|_| {
        ctx.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        f();
        ctx.synchronize().unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    }).fold(f64::MAX, f64::min);
    println!("tokens {t}");
    println!("  conv        {:.3} ms", time(&|| ctx.hyb_conv_silu(x.view(), w.view(), cst.view(), conv.view(), t, cc).unwrap()));
    println!("  g, beta     {:.3} ms", time(&|| ctx.hyb_gbeta(b.view(), al.view(), alog.view(), dt.view(), gb.view(), t, nv).unwrap()));
    println!("  unit q, k   {:.3} ms", time(&|| ctx.hyb_l2norm_qk(conv.view(), t, nk, cc).unwrap()));
    let mut base: Vec<f32> = Vec::new();
    for (mode, name) in [(1, "recurrent"), (2, "chunk"), (3, "tensor cores"), (4, "chunk of 64 columns"), (5, "tensor cores, 64 columns"), (0, "default")] {
        let ms = time(&|| {
            let st = zero(atse_cuda::Context::hyb_state_bytes(nv, dv) as usize);
            ctx.synchronize().unwrap();
            ctx.hyb_delta_rule_mode(conv.view(), gb.view(), st.view(), out.view(), t, nv, nk, cc, dv, vd, mode).unwrap();
            ctx.synchronize().unwrap();
        });
        let o = ctx.download_f32(out.view(), t * vd).unwrap();
        if mode == 1 { base = o.clone(); }
        let (d, n) = o.iter().zip(&base).fold((0f64, 0f64), |(d, n), (a, b)| (d + ((a - b) as f64).powi(2), n + (*b as f64).powi(2)));
        println!("  delta {name:20} {ms:.3} ms   relative distance {:.2e}", (d / n).sqrt());
    }
    println!("  gated norm  {:.3} ms", time(&|| ctx.hyb_gated_norm(out.view(), z.view(), nw.view(), t, nv, dv, vd, 1e-6).unwrap()));
}
