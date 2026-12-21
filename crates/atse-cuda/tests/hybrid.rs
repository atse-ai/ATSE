//! Hybrid kernels (kernels/hybrid.cu, 2026-12-02) against CPU references written from transformers
//! `modeling_qwen3_5.py`: causal conv + SiLU with its state, q / k L2 norm, g / beta, the recurrent gated delta rule
//! (a 4B hybrid model's shape: 16 key heads, 32 value heads), the gated RMSNorm, the attention output gate and the gated-attention
//! q / k norm + partial RoPE + half KV store. Several chunks in a row, so the carried states are checked too.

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

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f64, |m, &v| m.max(v.abs() as f64)).max(1e-12);
    a.iter().zip(b).fold(0f64, |m, (&x, &y)| m.max((x as f64 - y as f64).abs())) / scale
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// CPU reference of the whole linear-attention core for one chunk: conv (state continued), L2 norm, g / beta,
/// delta rule (state `s` [nv][dk][dv] row-major, as transformers), gated norm. Returns the gated-norm output.
#[allow(clippy::too_many_arguments)]
fn cpu_linear_chunk(x: &[f32], ab: &[f32], z: &[f32], conv_w: &[f32], conv_st: &mut [f32], a_log: &[f32], dtb: &[f32],
                    norm_w: &[f32], s: &mut [f32], t: usize, nk: usize, nv: usize, dv: usize, eps: f32) -> Vec<f32> {
    let dk = 128;
    let kd = nk * dk;
    let c = 2 * kd + nv * dv;
    // conv + silu
    let mut y = vec![0f32; t * c];
    for ch in 0..c {
        let mut hist = [conv_st[ch], conv_st[c + ch], conv_st[2 * c + ch]];
        for ti in 0..t {
            let xt = x[ti * c + ch];
            let sum = conv_w[ch * 4] * hist[0] + conv_w[ch * 4 + 1] * hist[1] + conv_w[ch * 4 + 2] * hist[2] + conv_w[ch * 4 + 3] * xt;
            y[ti * c + ch] = silu(sum);
            hist = [hist[1], hist[2], xt];
        }
        conv_st[ch] = hist[0];
        conv_st[c + ch] = hist[1];
        conv_st[2 * c + ch] = hist[2];
    }
    // l2 norm of q and k heads, q / sqrt(dk)
    for ti in 0..t {
        for hh in 0..2 * nk {
            let row = &mut y[ti * c + hh * dk..ti * c + hh * dk + dk];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
                if hh < nk {
                    *v /= (dk as f32).sqrt();
                }
            }
        }
    }
    // delta rule + gated norm
    let vd = nv * dv;
    let mut out = vec![0f32; t * vd];
    for ti in 0..t {
        for hv in 0..nv {
            let kh = hv / (nv / nk);
            let b = ab[ti * 2 * nv + hv];
            let a = ab[ti * 2 * nv + nv + hv] + dtb[hv];
            let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
            let g = -a_log[hv].exp() * sp;
            let beta = 1.0 / (1.0 + (-b).exp());
            let q = &y[ti * c + kh * dk..ti * c + kh * dk + dk];
            let k = &y[ti * c + kd + kh * dk..ti * c + kd + kh * dk + dk];
            let v = &y[ti * c + 2 * kd + hv * dv..ti * c + 2 * kd + hv * dv + dv];
            let st = &mut s[hv * dk * dv..(hv + 1) * dk * dv];
            let dec = g.exp();
            st.iter_mut().for_each(|e| *e *= dec);
            for col in 0..dv {
                let kv: f32 = (0..dk).map(|r| st[r * dv + col] * k[r]).sum();
                let delta = (v[col] - kv) * beta;
                for r in 0..dk {
                    st[r * dv + col] += k[r] * delta;
                }
                out[ti * vd + hv * dv + col] = (0..dk).map(|r| st[r * dv + col] * q[r]).sum();
            }
            let o = &mut out[ti * vd + hv * dv..ti * vd + hv * dv + dv];
            let inv = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / dv as f32 + eps).sqrt();
            for (i, e) in o.iter_mut().enumerate() {
                *e = norm_w[i] * (*e * inv) * silu(z[ti * vd + hv * dv + i]);
            }
        }
    }
    out
}

#[test]
fn hyb_linear_attention_matches_cpu_reference() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (nk, nv, dv, eps) = (16usize, 32usize, 128usize, 1e-6f32);
    let c = 2 * nk * 128 + nv * dv;
    let vd = nv * dv;
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        assert!(ctx.has_hyb(), "dev {dev}: backend has no hybrid kernels (old DLL?)");
        let conv_w = rnd(c * 4, 3, 0.5);
        let a_log = rnd(nv, 5, 1.0);
        let dtb = rnd(nv, 7, 1.0);
        let norm_w = rnd(dv, 9, 1.0).iter().map(|w| 1.0 + w).collect::<Vec<_>>();
        let (wb, alb, dtbb, nwb) = (ctx.upload_f32(&conv_w).unwrap(), ctx.upload_f32(&a_log).unwrap(),
                                    ctx.upload_f32(&dtb).unwrap(), ctx.upload_f32(&norm_w).unwrap());
        let conv_st = ctx.upload_f32(&vec![0f32; 3 * c]).unwrap();
        let state = ctx.upload_f32(&vec![0f32; nv * dv * 128]).unwrap();
        let mut cpu_conv = vec![0f32; 3 * c];
        let mut cpu_s = vec![0f32; nv * 128 * dv];
        // chunks of 7, 1, 1, 20 tokens: prefill, two decode steps, a second prefill; 100 and 64: the prompt kernel (12-20)
        for (ci, &t) in [7usize, 1, 1, 20, 100, 64, 1].iter().enumerate() {
            let x = rnd(t * c, 100 + ci as u32, 1.0);
            let ab = rnd(t * 2 * nv, 200 + ci as u32, 2.0);
            let z = rnd(t * vd, 300 + ci as u32, 2.0);
            let want = cpu_linear_chunk(&x, &ab, &z, &conv_w, &mut cpu_conv, &a_log, &dtb, &norm_w, &mut cpu_s, t, nk, nv, dv, eps);
            let bpart: Vec<f32> = (0..t * nv).map(|i| ab[(i / nv) * 2 * nv + i % nv]).collect();
            let apart: Vec<f32> = (0..t * nv).map(|i| ab[(i / nv) * 2 * nv + nv + i % nv]).collect();
            let (xb, zb) = (ctx.upload_f32(&x).unwrap(), ctx.upload_f32(&z).unwrap());
            let (bbuf, abuf) = (ctx.upload_f32(&bpart).unwrap(), ctx.upload_f32(&apart).unwrap());
            let conv = ctx.alloc((t * c * 4) as u64).unwrap();
            let gb = ctx.alloc((t * 2 * nv * 4) as u64).unwrap();
            let out = ctx.alloc((t * vd * 4) as u64).unwrap();
            ctx.hyb_conv_silu(xb.view(), wb.view(), conv_st.view(), conv.view(), t, c).unwrap();
            ctx.hyb_l2norm_qk(conv.view(), t, nk, c).unwrap();
            ctx.hyb_gbeta(bbuf.view(), abuf.view(), alb.view(), dtbb.view(), gb.view(), t, nv).unwrap();
            ctx.hyb_delta_rule(conv.view(), gb.view(), state.view(), out.view(), t, nv, nk, c, dv, vd).unwrap();
            ctx.hyb_gated_norm(out.view(), zb.view(), nwb.view(), t, nv, dv, vd, eps).unwrap();
            let got = ctx.download_f32(out.view(), t * vd).unwrap();
            let e = max_rel(&got, &want);
            // bf16 recurrent state (the default since M1, 12-12; ATSE_HYB_STATE16=0 = f32) is rounded every token
            let tol = if atse_cuda::Context::hyb_state_bytes(1, 1) == 128 * 4 { 2e-4 } else { 5e-3 };
            eprintln!("dev {dev} chunk {ci} ({t} tokens): max error / max |value| = {e:.2e} (limit {tol:.0e})");
            assert!(e < tol, "chunk {ci}: error {e}");
        }
    }
}

#[test]
fn hyb_gated_attention_prologue_matches_cpu_reference() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (heads, kvh, d, rot, max_tokens, eps, theta) = (16usize, 4usize, 256usize, 64usize, 64usize, 1e-6f32, 1e7f32);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        for (t, p0) in [(1usize, 41i32), (6, 2)] {
            let pos: Vec<i32> = (0..t as i32).map(|i| p0 + i).collect();
            let qg = rnd(t * heads * 2 * d, 11 + t as u32, 3.0);
            let k = rnd(t * kvh * d, 23 + t as u32, 3.0);
            let v = rnd(t * kvh * d, 31 + t as u32, 1.0);
            let qn: Vec<f32> = rnd(d, 5, 0.5).iter().map(|w| 1.0 + w).collect();
            let kn: Vec<f32> = rnd(d, 7, 0.5).iter().map(|w| 1.0 + w).collect();
            let attn = rnd(t * heads * d, 51, 2.0);
            // CPU: rmsnorm * w, rotate-half on the first `rot` dims (pairs i, i + rot/2), the rest unchanged
            let prep = |x: &[f32], w: &[f32], p: i32| -> Vec<f32> {
                let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
                let h: Vec<f32> = x.iter().zip(w).map(|(a, b)| a * inv * b).collect();
                let mut o = h.clone();
                for i in 0..rot / 2 {
                    let f = 1.0f32 / theta.powf((2.0 * i as f32) / rot as f32);
                    let (c, s) = ((p as f32 * f).cos(), (p as f32 * f).sin());
                    o[i] = h[i] * c - h[i + rot / 2] * s;
                    o[i + rot / 2] = h[i + rot / 2] * c + h[i] * s;
                }
                o
            };
            let (qgb, kb, vb) = (ctx.upload_f32(&qg).unwrap(), ctx.upload_f32(&k).unwrap(), ctx.upload_f32(&v).unwrap());
            let (qnb, knb, posb) = (ctx.upload_f32(&qn).unwrap(), ctx.upload_f32(&kn).unwrap(), ctx.upload_i32(&pos).unwrap());
            let qo = ctx.alloc((t * heads * d * 4) as u64).unwrap();
            let cache = (kvh * max_tokens * d * 2) as u64;
            let (kc, vc) = (ctx.alloc(cache).unwrap(), ctx.alloc(cache).unwrap());
            ctx.hyb_qk_rope_kv(qgb.view(), kb.view(), vb.view(), qnb.view(), knb.view(), qo.view(), kc.view(), vc.view(),
                               posb.view(), t, heads, kvh, d, rot, max_tokens, &pos, eps, theta).unwrap();
            let got_q = ctx.download_f32(qo.view(), t * heads * d).unwrap();
            let mut want_q = Vec::new();
            for ti in 0..t {
                for h in 0..heads {
                    let b = (ti * heads + h) * 2 * d;
                    want_q.extend(prep(&qg[b..b + d], &qn, pos[ti]));
                }
            }
            let eq = max_rel(&got_q, &want_q);
            let mut kcache = vec![0u8; cache as usize];
            kc.download(&mut kcache).unwrap();
            let mut got_k = Vec::new();
            let mut want_k = Vec::new();
            for ti in 0..t {
                for h in 0..kvh {
                    let off = ((h * max_tokens + pos[ti] as usize) * d) * 2;
                    got_k.extend(kcache[off..off + 2 * d].chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()));
                    want_k.extend(prep(&k[(ti * kvh + h) * d..(ti * kvh + h + 1) * d], &kn, pos[ti]));
                }
            }
            let ek = max_rel(&got_k, &want_k);
            // gate
            let ab = ctx.upload_f32(&attn).unwrap();
            ctx.hyb_attn_gate(ab.view(), qgb.view(), t, heads, d).unwrap();
            let got_a = ctx.download_f32(ab.view(), t * heads * d).unwrap();
            let want_a: Vec<f32> = (0..t * heads * d)
                .map(|i| {
                    let (row, j) = (i / d, i % d);
                    attn[i] / (1.0 + (-qg[row * 2 * d + d + j]).exp())
                })
                .collect();
            let ea = max_rel(&got_a, &want_a);
            eprintln!("dev {dev} t {t}: q {eq:.2e}, k cache (f16) {ek:.2e}, gate {ea:.2e}");
            assert!(eq < 1e-5 && ek < 2e-3 && ea < 1e-6, "q {eq} k {ek} gate {ea}");
        }
    }
}

#[test]
fn embed_quant_matches_reference_dequantization() {
    use atse_core::DType;
    use atse_format::QuantParams;
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (vocab, hidden) = (300usize, 512usize);
    let table = rnd(vocab * hidden, 77, 0.5);
    let raw: Vec<u8> = table.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
    let ids: Vec<i32> = vec![0, 299, 17, 17, 150];
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        for (bits, sym) in [(4u8, false), (4, true), (8, true)] {
            let p = QuantParams { bits, symmetric: sym, group_size: 128, sub6: false, uneven: false };
            let q = atse_compression::quant::quantize(DType::BF16, &[vocab as u64, hidden as u64], &raw, p).unwrap();
            let deq = atse_compression::quant::dequantize_f32(&[vocab as u64, hidden as u64], p, &q.payload).unwrap();
            let pb = ctx.upload(&q.payload).unwrap();
            let ib = ctx.upload_i32(&ids).unwrap();
            let out = ctx.alloc((ids.len() * hidden * 4) as u64).unwrap();
            ctx.embed_quant(pb.view(), ib.view(), out.view(), ids.len(), vocab, hidden, bits, 128, sym, &ids).unwrap();
            let got = ctx.download_f32(out.view(), ids.len() * hidden).unwrap();
            let want: Vec<f32> = ids.iter().flat_map(|&i| deq[i as usize * hidden..(i as usize + 1) * hidden].to_vec()).collect();
            assert_eq!(got, want, "dev {dev} int{bits} sym {sym}: not bit-identical to dequantize_f32");
        }
        eprintln!("dev {dev}: embed_quant bit-identical for int4 asym, int4 sym, int8 sym");
    }
}

#[test]
fn q8_i4_gemv_matches_float_product() {
    use atse_core::DType;
    use atse_format::QuantParams;
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    // k divisible by both group sizes tested (128 and 96)
    let (n, k) = (300usize, 4608usize);
    let w = rnd(n * k, 91, 0.05);
    let raw: Vec<u8> = w.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
    let x = rnd(k, 93, 1.0);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        for (sym, group) in [(false, 128usize), (true, 128), (false, 96)] {
            let p = QuantParams { bits: 4, symmetric: sym, group_size: group as u32, sub6: false, uneven: false };
            let q = atse_compression::quant::quantize(DType::BF16, &[n as u64, k as u64], &raw, p).unwrap();
            let deq = atse_compression::quant::dequantize_f32(&[n as u64, k as u64], p, &q.payload).unwrap();
            let want: Vec<f32> = (0..n).map(|r| (0..k).map(|j| deq[r * k + j] as f64 * x[j] as f64).sum::<f64>() as f32).collect();
            let pb = ctx.upload(&q.payload).unwrap();
            let xb = ctx.upload_f32(&x).unwrap();
            let sc = ctx.alloc(ctx.q8_i4_scratch_bytes(k).unwrap()).unwrap();
            let yb = ctx.alloc((n * 4) as u64).unwrap();
            ctx.q8_i4_gemv(xb.view(), sc.view(), pb.view(), yb.view(), n, k, group, sym).unwrap();
            let got = ctx.download_f32(yb.view(), n).unwrap();
            let num: f64 = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
            let rel = (num / den).sqrt();
            eprintln!("dev {dev} int4 sym {sym} g{group}: relative L2 error vs the f32 product {rel:.2e} (int8 activations)");
            assert!(rel < 1e-2, "sym {sym} g{group}: {rel}");
        }
    }
}

#[test]
fn hyb_attn_decode_matches_generic_attention() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (d, max_tokens) = (256usize, 1024usize);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        for (heads, kvh) in [(16usize, 4usize), (24, 4)] {
            let cache: Vec<u8> = rnd(kvh * max_tokens * d, 7, 1.0).iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
            let vcache: Vec<u8> = rnd(kvh * max_tokens * d, 9, 1.0).iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
            let (kc, vc) = (ctx.upload(&cache).unwrap(), ctx.upload(&vcache).unwrap());
            let q = ctx.upload_f32(&rnd(heads * d, 11, 2.0)).unwrap();
            for p in [0i32, 299, 999] {
                let posb = ctx.upload_i32(&[p]).unwrap();
                // generic path (scores / softmax / weighted sum over the context present)
                let n_ctx = p as usize + 1;
                let sb = atse_cuda::Context::attention_scratch_bytes(1, heads, d, max_tokens);
                let scratch = ctx.alloc(sb.max(ctx.hyb_attn_decode_scratch_bytes(heads, max_tokens).unwrap())).unwrap();
                let ref_out = ctx.alloc((heads * d * 4) as u64).unwrap();
                ctx.attention(q.view(), kc.view(), vc.view(), posb.view(), ref_out.view(), scratch.view(), 1, heads, kvh, d,
                              max_tokens, &[p], Some(n_ctx), true).unwrap();
                let want = ctx.download_f32(ref_out.view(), heads * d).unwrap();
                // split kernel, launched for the whole max_tokens (as in the decode graph)
                let out = ctx.alloc((heads * d * 4) as u64).unwrap();
                ctx.hyb_attn_decode(q.view(), kc.view(), vc.view(), posb.view(), out.view(), scratch.view(), heads, kvh, d,
                                    max_tokens, max_tokens).unwrap();
                let got = ctx.download_f32(out.view(), heads * d).unwrap();
                let e = max_rel(&got, &want);
                eprintln!("dev {dev} heads {heads}/{kvh} position {p}: max error / max |value| = {e:.2e}");
                assert!(e < 1e-4, "heads {heads} p {p}: {e}");
            }
        }
    }
}

#[test]
fn hyb_attn_prefill_matches_generic_attention() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    let (d, mt) = (256usize, 1024usize);
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        for (heads, kvh) in [(16usize, 2usize), (16, 4), (4, 2), (2, 2)] {
            if !ctx.has_hyb_attn_prefill(heads, kvh) {
                eprintln!("dev {dev}: no hyb_attn_prefill for {heads} / {kvh}");
                continue;
            }
            // positions past the chunk hold NaN: they must not reach the output
            for (t, p0) in [(16usize, 0usize), (37, 0), (100, 29), (300, 211), (512, 512)] {
                let n = p0 + t;
                let half = |seed: u32, amp: f32| -> Vec<u8> {
                    let x = rnd(kvh * mt * d, seed, amp);
                    x.iter().enumerate().flat_map(|(i, &v)| {
                        half::f16::from_f32(if i / d % mt < n { v } else { f32::NAN }).to_le_bytes()
                    }).collect()
                };
                let (kc, vc) = (ctx.upload(&half(3, 1.5)).unwrap(), ctx.upload(&half(4, 1.0)).unwrap());
                let q = ctx.upload_f32(&rnd(t * heads * d, 5, 1.5)).unwrap();
                let pos: Vec<i32> = (p0 as i32..n as i32).collect();
                let pb = ctx.upload_i32(&pos).unwrap();
                let (o1, o2) = (ctx.alloc((t * heads * d * 4) as u64).unwrap(), ctx.alloc((t * heads * d * 4) as u64).unwrap());
                let scr = ctx.alloc(atse_cuda::Context::attention_scratch_bytes(t, heads, d, n)).unwrap();
                ctx.attention(q.view(), kc.view(), vc.view(), pb.view(), o1.view(), scr.view(), t, heads, kvh, d, mt, &pos,
                              None, true).unwrap();
                ctx.hyb_attn_prefill(q.view(), kc.view(), vc.view(), pb.view(), o2.view(), t, heads, kvh, mt, &pos).unwrap();
                let (a, b) = (ctx.download_f32(o1.view(), t * heads * d).unwrap(), ctx.download_f32(o2.view(), t * heads * d).unwrap());
                let e = max_rel(&b, &a);
                eprintln!("dev {dev} heads {heads} / {kvh} t {t} p0 {p0}: {e:.2e}");
                assert!(b.iter().all(|x| x.is_finite()) && e < 5e-3, "heads {heads} / {kvh} t {t} p0 {p0}: {e}");
            }
        }
    }
}
