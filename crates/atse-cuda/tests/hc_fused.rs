//! 12-28: the fused stream kernels of prompt pieces against the separate ones: the same bits, and how long both take.

use atse_cuda::Cuda;

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 2.0
        })
        .collect()
}

fn same(a: &[f32], b: &[f32], what: &str) {
    let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!((a.len(), bad), (b.len(), 0), "{what}: values that differ");
}

#[test]
fn fused_streams_give_the_same_bits() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let dev = std::env::var("ATSE_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = cuda.context(dev).unwrap();
    let (t, s, h, eps) = (512usize, 4usize, 2048usize, 1e-6f32);
    if !ctx.has_hc_fused(s, h) {
        eprintln!("SKIP: this backend build has no fused stream kernels");
        return;
    }
    let up = |n: usize, seed: u32| ctx.upload_f32(&rnd(n, seed)).unwrap();
    let c = s * h;
    let (x1, x2) = (up(t * c, 1), up(t * c, 1));
    let (o, i, w, u, inj) = (up(t * h, 2), up(t * s, 3), up(c, 4), up(t * c, 5), up(s * c, 6));
    let f = |n: usize| ctx.alloc((n * 4) as u64).unwrap();
    let (y1, y2, m1, m2, g1, g2) = (f(t * c), f(t * c), f(t * h), f(t * h), f(t * s), f(t * s));
    let get = |b: &atse_cuda::DeviceBuffer, n: usize| ctx.download_f32(b.view(), n).unwrap();

    ctx.hc_add(x1.view(), o.view(), i.view(), t, s, h).unwrap();
    ctx.hc_norm(x1.view(), w.view(), y1.view(), t, s, h, eps).unwrap();
    ctx.hc_mix(y1.view(), u.view(), Some((inj.view(), g1.view())), m1.view(), t, s, h).unwrap();
    ctx.hc_add_norm(x2.view(), o.view(), i.view(), w.view(), y2.view(), t, s, h, eps).unwrap();
    ctx.hc_mix_inject(y2.view(), u.view(), inj.view(), m2.view(), g2.view(), t, s, h).unwrap();
    same(&get(&x1, t * c), &get(&x2, t * c), "streams");
    same(&get(&y1, t * c), &get(&y2, t * c), "norm");
    same(&get(&m1, t * h), &get(&m2, t * h), "mixed");
    same(&get(&g1, t * s), &get(&g2, t * s), "inject");

    let time = |go: &dyn Fn()| {
        ctx.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        (0..200).for_each(|_| go());
        ctx.synchronize().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / 200.0
    };
    for round in 0..3 {
        let a = time(&|| {
            ctx.hc_add(x1.view(), o.view(), i.view(), t, s, h).unwrap();
            ctx.hc_norm(x1.view(), w.view(), y1.view(), t, s, h, eps).unwrap();
        });
        let b = time(&|| ctx.hc_add_norm(x2.view(), o.view(), i.view(), w.view(), y2.view(), t, s, h, eps).unwrap());
        let c = time(&|| ctx.hc_mix(y1.view(), u.view(), Some((inj.view(), g1.view())), m1.view(), t, s, h).unwrap());
        let d = time(&|| ctx.hc_mix_inject(y1.view(), u.view(), inj.view(), m2.view(), g2.view(), t, s, h).unwrap());
        eprintln!("round {round}, {t} tokens: add + norm {a:.0} us, fused {b:.0} | mix + inject {c:.0} us, fused {d:.0}");
    }
}
