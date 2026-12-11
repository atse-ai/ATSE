//! Gen 1 (2026-11-27, Track 1.1, opt-in ATSE_DECODE_ANQ=1): the fused single-token decode prologues must be
//! bit-identical to the separate kernels the engine runs otherwise:
//! - add_norm_q8 == add (x += o) + rmsnorm (one-row kernel, ATSE_DECODE_SMALL=1) + nra_mmq_quant (m = 1) per linear;
//! - silu_q8 == silu_mul + nra_mmq_quant (m = 1).
//! Hidden sizes 4096 (Qwen3-8B) and 1024 / 2048; 1..3 linears; with and without the add. The one-row RMSNorm is read
//! by the DLL's getenv once per process, so the test re-runs itself with ATSE_DECODE_SMALL=1. Runs on every device.

use atse_cuda::{Context, Cuda, NraSpec};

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

const NAME: &str = "anq_kernels_are_bit_identical_to_the_separate_launches";

fn bytes(ctx: &Context, b: &atse_cuda::DeviceBuffer, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    b.download(&mut v).unwrap();
    let _ = ctx;
    v
}

#[test]
fn anq_kernels_are_bit_identical_to_the_separate_launches() {
    if std::env::var("ATSE_DECODE_SMALL").as_deref() != Ok("1") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
            .env("ATSE_DECODE_SMALL", "1")
            .env("ATSE_DECODE_ATTN", "split")
            .output()
            .unwrap();
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        print!("{}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success(), "anq child test process failed");
        return;
    }
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let q = NraSpec { kind: 2, bits: 4, group: 128 };
    for d in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(d).unwrap();
        assert!(ctx.has_anq(), "dev {d}: backend has no add_norm_q8 / silu_q8 (old DLL?)");
        for &k in &[4096usize, 2048, 1024] {
            for np in 1..=3usize {
                for with_add in [false, true] {
                    let rows: Vec<usize> = (0..np).map(|p| 64 + 32 * p).collect();
                    let xh = rnd(k, 3 + k as u32, 2.0);
                    let oh = rnd(k, 5 + k as u32, 0.7);
                    let wn = ctx.upload_f32(&rnd(k, 7, 1.3)).unwrap();
                    let auxs: Vec<_> = rows.iter().enumerate()
                        .map(|(p, &n)| {
                            let mut a = rnd(n + k + 64, 11 + p as u32, 1.0);
                            for v in a.iter_mut().skip(n).take(k) { *v = v.abs() + 0.05; }   // column scales c > 0
                            ctx.upload_f32(&a).unwrap()
                        })
                        .collect();
                    let stride = k + k / 8;
                    // separate launches
                    let x1 = ctx.upload_f32(&xh).unwrap();
                    let o1 = ctx.upload_f32(&oh).unwrap();
                    let xn1 = ctx.alloc((k * 4) as u64).unwrap();
                    let q1 = ctx.alloc((np * stride) as u64).unwrap();
                    if with_add {
                        ctx.add(x1.view(), o1.view(), k).unwrap();
                    }
                    ctx.rmsnorm(x1.view(), wn.view(), xn1.view(), 1, k, 1e-6, false).unwrap();
                    for (p, &n) in rows.iter().enumerate() {
                        let qp = q1.view().slice((p * stride) as u64, stride as u64).unwrap();
                        ctx.nra_mmq_quant(xn1.view(), auxs[p].view(), qp, 1, n, k, q).unwrap();
                    }
                    // fused
                    let x2 = ctx.upload_f32(&xh).unwrap();
                    let o2 = ctx.upload_f32(&oh).unwrap();
                    let xn2 = ctx.alloc((k * 4) as u64).unwrap();
                    let q2 = ctx.alloc((np * stride) as u64).unwrap();
                    let parts: Vec<_> = rows.iter().enumerate().map(|(p, &n)| (auxs[p].view(), n)).collect();
                    ctx.add_norm_q8(x2.view(), if with_add { Some(o2.view()) } else { None }, wn.view(), xn2.view(), 1e-6, k,
                                    q2.view(), &parts).unwrap();
                    let tag = format!("dev {d} k {k} parts {np} add {with_add}");
                    assert_eq!(bytes(&ctx, &x1, k * 4), bytes(&ctx, &x2, k * 4), "{tag}: x differs");
                    assert_eq!(bytes(&ctx, &xn1, k * 4), bytes(&ctx, &xn2, k * 4), "{tag}: xn differs");
                    assert_eq!(bytes(&ctx, &q1, np * stride), bytes(&ctx, &q2, np * stride), "{tag}: q8 activations differ");
                }
            }
            // SiLU-mul + quantization (k plays the intermediate size here)
            let n = 96usize;
            let mut a = rnd(n + k + 64, 17, 1.0);
            for v in a.iter_mut().skip(n).take(k) { *v = v.abs() + 0.05; }
            let aux = ctx.upload_f32(&a).unwrap();
            let g = ctx.upload_f32(&rnd(k, 19, 4.0)).unwrap();
            let u = ctx.upload_f32(&rnd(k, 23, 2.0)).unwrap();
            let act = ctx.alloc((k * 4) as u64).unwrap();
            let qa = ctx.alloc((k + k / 8) as u64).unwrap();
            let qb = ctx.alloc((k + k / 8) as u64).unwrap();
            ctx.silu_mul(g.view(), u.view(), act.view(), k, false).unwrap();
            ctx.nra_mmq_quant(act.view(), aux.view(), qa.view(), 1, n, k, q).unwrap();
            ctx.silu_q8(g.view(), u.view(), aux.view(), n, k, qb.view()).unwrap();
            assert_eq!(bytes(&ctx, &qa, k + k / 8), bytes(&ctx, &qb, k + k / 8), "dev {d} k {k}: silu_q8 differs");
            eprintln!("anq dev {d} k {k}: bit-identical");
        }
        // attention + q8 activations of the o projection (Qwen3-8B heads: 32 x 128, 8 KV heads), f16 cache (split path
        // with ATSE_DECODE_ATTN=split: merge + q8) and f32 cache (fallback quantization after the attention)
        let (heads, kvh, hd, max_tokens) = (32usize, 8usize, 128usize, 1024usize);
        let kq = heads * hd;
        for half in [true, false] {
            for p in [5usize, 300, 1000] {
                let qv = ctx.upload_f32(&rnd(kq, 29 + p as u32, 1.0)).unwrap();
                let cache_elems = kvh * max_tokens * hd;
                let mk = |seed: u32| -> atse_cuda::DeviceBuffer {
                    let v = rnd(cache_elems, seed, 1.0);
                    if half {
                        let b: Vec<u8> = v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect();
                        ctx.upload(&b).unwrap()
                    } else {
                        ctx.upload_f32(&v).unwrap()
                    }
                };
                let (kc, vc) = (mk(31), mk(37));
                let posh = [p as i32];
                let pos = ctx.upload_i32(&posh).unwrap();
                let scr = ctx.alloc(Context::attention_scratch_bytes(1, heads, hd, max_tokens)).unwrap();
                let n = 4096usize;
                let mut a = rnd(n + kq + 64, 41, 1.0);
                for v in a.iter_mut().skip(n).take(kq) { *v = v.abs() + 0.05; }
                let aux = ctx.upload_f32(&a).unwrap();
                let (o1, o2) = (ctx.alloc((kq * 4) as u64).unwrap(), ctx.alloc((kq * 4) as u64).unwrap());
                let (qa, qb) = (ctx.alloc((kq + kq / 8) as u64).unwrap(), ctx.alloc((kq + kq / 8) as u64).unwrap());
                ctx.attention(qv.view(), kc.view(), vc.view(), pos.view(), o1.view(), scr.view(), 1, heads, kvh, hd, max_tokens,
                              &posh, Some(max_tokens), half).unwrap();
                ctx.nra_mmq_quant(o1.view(), aux.view(), qa.view(), 1, n, kq, q).unwrap();
                assert!(ctx.attention_set_q8out(Some((aux.view(), n, qb.view()))).unwrap());
                ctx.attention(qv.view(), kc.view(), vc.view(), pos.view(), o2.view(), scr.view(), 1, heads, kvh, hd, max_tokens,
                              &posh, Some(max_tokens), half).unwrap();
                let tag = format!("dev {d} attention half {half} pos {p}");
                assert_eq!(bytes(&ctx, &o1, kq * 4), bytes(&ctx, &o2, kq * 4), "{tag}: attention output differs");
                assert_eq!(bytes(&ctx, &qa, kq + kq / 8), bytes(&ctx, &qb, kq + kq / 8), "{tag}: o q8 activations differ");
            }
            eprintln!("anq dev {d} attention q8out half {half}: bit-identical");
        }
    }
}
