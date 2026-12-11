//! Kernel self-test against the CPU reference decoders of the format crates, on real tensors of a model file:
//! `y = W x` on the GPU (decode and prefill kernels) vs f64 products of the reference reconstruction
//! (atse-nra `decode_f32`, atse-compression `dequantize_f32`, dense values; bf16-rounded where the loader
//! uploads bf16).

use atse_core::DType;
use atse_format::{Encoding, QuantParams};
use atse_shards::ShardedModel;

use crate::gpu::{Gpu, Step};
use crate::model::{record_matmul, to_f32, Linear, Loader};
use crate::sample::next_rand;
use crate::shaders::WFmt;
use crate::{Error, Result};

pub struct Check {
    pub tensor: String,
    pub format: String,
    pub tokens: usize,
    /// ||y_gpu - y_ref|| / ||y_ref||
    pub rel_l2: f64,
    pub pass: bool,
}

/// Exact reconstruction of a stored matrix (row-major f32).
fn reference(ld: &Loader, name: &str) -> Result<Vec<f32>> {
    let t = ld.entry(name)?;
    let f = ld.model.shard_of(name).expect("listed");
    let err = |e: &dyn std::fmt::Display| Error::msg(format!("{name}: {e}"));
    Ok(match t.encoding {
        Encoding::Quant => {
            let p = QuantParams::decode(&t.encoding_params).map_err(|e| err(&e))?;
            let payload = f.tensor_data(name).map_err(|e| err(&e))?;
            atse_compression::quant::dequantize_f32(&t.shape, p, &payload).map_err(|e| err(&e))?
        }
        Encoding::Nra => {
            let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| err(&e))?;
            let payload = f.tensor_data(name).map_err(|e| err(&e))?;
            atse_nra::NraTensor::parse(p, &t.shape, &payload).and_then(|nt| nt.decode_f32()).map_err(|e| err(&e))?
        }
        _ => {
            let (dt, raw) = ld.dense(name)?;
            to_f32(dt, &raw)?
        }
    })
}

fn bf16_round(v: &[f32]) -> Vec<f32> {
    let b = atse_compression::quant::from_f32(DType::BF16, v).expect("bf16");
    to_f32(DType::BF16, &b).expect("bf16")
}

fn check(gpu: &Gpu, ld: &Loader, name: &str, n: usize, k: usize, tokens: &[usize]) -> Result<Vec<Check>> {
    let lin: Linear = ld.linear(name, n, k)?;
    let mut w = reference(ld, name)?;
    if lin.fmt == WFmt::Bf16 {
        w = bf16_round(&w);
    }
    let dummy = gpu.alloc(16, "dummy")?;
    let mut out = Vec::new();
    let mut rng = 12345u64;
    for &m in tokens {
        let x: Vec<f32> = (0..m * k).map(|_| (next_rand(&mut rng) * 2.0 - 1.0) as f32).collect();
        let xb = gpu.upload_f32(&x, "x")?;
        let yb = gpu.alloc((m * n * 4) as u64, "y")?;
        let mut st = Step::default();
        record_matmul(&mut st, &lin, &dummy, &xb, 0, k, &yb, n, 0, m, false);
        gpu.run(&st)?;
        let y = gpu.download_f32(&yb, 0, m * n)?;
        let (mut num, mut den) = (0f64, 0f64);
        for t in 0..m {
            let xr = &x[t * k..(t + 1) * k];
            for r in 0..n {
                let wr = &w[r * k..(r + 1) * k];
                let want: f64 = wr.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                let d = y[t * n + r] as f64 - want;
                num += d * d;
                den += want * want;
            }
        }
        let rel = (num / den.max(1e-300)).sqrt();
        out.push(Check { tensor: name.into(), format: lin.how.clone(), tokens: m, rel_l2: rel, pass: rel < 2e-5 && rel.is_finite() });
    }
    Ok(out)
}

/// Check the matrices of the first and last layer and the output head.
pub fn run(gpu: &Gpu, model: &ShardedModel, cfg: &crate::ModelConfig) -> Result<Vec<Check>> {
    let ld = Loader { model, gpu, streamed: Default::default() };
    let (h, qd, kvd, im) = (cfg.hidden, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.intermediate);
    let last = cfg.layers - 1;
    let mut v = Vec::new();
    let all = [1, 3, 8, 9, 70];
    for (l, part, n, k) in [(0, "self_attn.q_proj", qd, h), (0, "self_attn.v_proj", kvd, h), (0, "mlp.down_proj", h, im),
                            (last, "self_attn.o_proj", h, qd), (last, "mlp.gate_proj", im, h)] {
        v.extend(check(gpu, &ld, &format!("model.layers.{l}.{part}.weight"), n, k, &all)?);
    }
    let head = if ld.has("lm_head.weight") { "lm_head.weight" } else { "model.embed_tokens.weight" };
    v.extend(check(gpu, &ld, head, cfg.vocab, h, &[1, 9])?);
    Ok(v)
}

/// Effective weight bandwidth of the matrix kernels on one tensor: (GB/s at m = 1, tokens/s-equivalent at m = 64).
pub fn bench(gpu: &Gpu, model: &ShardedModel, name: &str, reps: usize) -> Result<Vec<(usize, f64, f64)>> {
    let ld = Loader { model, gpu, streamed: Default::default() };
    let t = ld.entry(name)?;
    let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
    let lin = ld.linear(name, n, k)?;
    let dummy = gpu.alloc(16, "dummy")?;
    let mut out = Vec::new();
    for m in [1usize, 4, 64] {
        let xb = gpu.upload_f32(&vec![0.5f32; m * k], "x")?;
        let yb = gpu.alloc((m * n * 4) as u64, "y")?;
        let mut st = Step::default();
        for _ in 0..reps {
            record_matmul(&mut st, &lin, &dummy, &xb, 0, k, &yb, n, 0, m, false);
        }
        gpu.run(&st)?;
        gpu.wait()?;
        let t0 = std::time::Instant::now();
        gpu.run(&st)?;
        gpu.wait()?;
        let s = t0.elapsed().as_secs_f64() / reps as f64;
        out.push((m, lin.bytes() as f64 / s / 1e9, s * 1e6));
    }
    Ok(out)
}
