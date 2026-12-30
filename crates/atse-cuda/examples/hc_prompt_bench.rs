//! 12-24: memory-bound part of a stream mixer (4 streams of 2,048) and the residual add over one prompt piece, in passes of n tokens.
//! hc_prompt_bench [tokens 4096] [rounds 20]
use atse_cuda::Cuda;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().unwrap()).collect();
    let (t, rounds, s, h) = (*a.first().unwrap_or(&4096), *a.get(1).unwrap_or(&20), 4usize, 2048usize);
    let ctx = Cuda::load().unwrap().context(0).unwrap();
    let c = s * h;
    let buf = |n: usize| ctx.upload(&vec![0x3cu8; n * 4]).unwrap();
    let (x, na, up, inj, w, injw, out, o) = (buf(t * c), buf(t * c), buf(t * c), buf(t * s), buf(c), buf(c * s), buf(t * h), buf(t * h));
    let cut = |b: &atse_cuda::DeviceBuffer, r: usize, n: usize, w: usize| b.view().slice((r * w * 4) as u64, (n * w * 4) as u64).unwrap();
    for pass in [t, 2048, 1024, 512, 256] {
        for together in [false, true] {
            let mut best = f64::MAX;
            for _ in 0..rounds {
                ctx.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                if !together { ctx.hc_add(x.view(), o.view(), inj.view(), t, s, h).unwrap(); }
                for r in (0..t).step_by(pass) {
                    let n = pass.min(t - r);
                    if together { ctx.hc_add(cut(&x, r, n, c), cut(&o, r, n, h), cut(&inj, r, n, s), n, s, h).unwrap(); }
                    ctx.hc_norm(cut(&x, r, n, c), w.view(), cut(&na, 0, n, c), n, s, h, 1e-6).unwrap();
                    ctx.memset(cut(&up, 0, n, c), 0x3c).unwrap();   // stands for the matrix that writes the gates
                    ctx.hc_mix(cut(&na, 0, n, c), cut(&up, 0, n, c), Some((injw.view(), cut(&inj, r, n, s))), cut(&out, r, n, h), n, s, h).unwrap();
                }
                ctx.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("passes of {pass:5}{}: {best:.3} ms", if together { ", add inside" } else { "            " });
        }
    }
}
