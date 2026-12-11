//! Model configuration: copied from `crates/atse-runtime/src/config.rs` (same parsing and YaRN table), so this crate
//! does not depend on the CUDA runtime crate. Keep the two in step when one changes.


use serde_json::Value;

use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Arch {
    /// Llama / Mistral family: no q/k norms, no attention bias.
    Llama,
    /// Qwen3: per-head RMSNorm on q and k before RoPE, no attention bias.
    Qwen3,
    /// Hybrid text model (`qwen3_5` and its `_text` form; portable engine only): Gated DeltaNet linear
    /// attention in most layers, gated full attention (partial RoPE) in every `full_attention_interval`-th layer,
    /// zero-centered RMSNorm weights (1 + w).
    Hybrid,
}

/// Linear-attention (Gated DeltaNet) shape of a [`Arch::Hybrid`] model.
#[derive(Debug, Clone, PartialEq)]
pub struct Hybrid {
    /// Per layer: true = full (softmax) attention, false = linear attention.
    pub full: Vec<bool>,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// YaRN RoPE scaling from config.json (`rope_scaling` / `rope_parameters` with type "yarn"); the engine can also
    /// set one at load time ([`crate::EngineOptions::rope_yarn`]) to run past the trained context.
    pub rope_yarn: Option<Yarn>,
    /// `max_position_embeddings` (the trained context), when given.
    pub max_position: Option<usize>,
    pub tie_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    /// Rotated dimensions of each head (head_dim unless partial rotary).
    pub rot_dim: usize,
    /// Hybrid: linear-attention layout.
    pub hybrid: Option<Hybrid>,
}

impl ModelConfig {
    pub fn from_json(text: &str) -> Result<ModelConfig> {
        let top: Value = serde_json::from_str(text).map_err(|e| Error::from_string(format!("config.json: {e}")))?;
        let mt = top.get("model_type").and_then(Value::as_str).unwrap_or("");
        if matches!(mt, "qwen3_5" | "qwen3_5_text") {
            return Self::hybrid(&top);
        }
        let v = top;
        let get = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let req = |k: &str| get(k).ok_or_else(|| Error::from_string(format!("config.json lacks '{k}'")));
        let model_type = v.get("model_type").and_then(Value::as_str).unwrap_or("");
        let arch = match model_type {
            "qwen3" => Arch::Qwen3,
            "llama" | "mistral" => Arch::Llama,
            other => return Err(Error::from_string(format!(
                "model_type '{other}' (supported: llama, mistral, qwen3)"
            ))),
        };
        if v.get("attention_bias").and_then(Value::as_bool).unwrap_or(false) {
            return Err(Error::from_string("attention_bias = true".into()));
        }
        // RoPE: legacy top-level `rope_theta` / `rope_scaling`, or the
        // `rope_parameters` block written by transformers >= 5. Default and YaRN RoPE are implemented.
        let max_position = get("max_position_embeddings");
        let mut rope_yarn = None;
        let rope_params = v.get("rope_parameters").filter(|r| !r.is_null());
        for rs in [v.get("rope_scaling").filter(|r| !r.is_null()), rope_params].into_iter().flatten() {
            let ty = rs.get("rope_type").or_else(|| rs.get("type")).and_then(Value::as_str).unwrap_or("default");
            match ty {
                "default" => {}
                "yarn" => rope_yarn = Some(Yarn::from_json(rs, max_position)?),
                other => {
                    return Err(Error::from_string(format!(
                        "rope_type '{other}' (default and yarn RoPE are implemented)"
                    )))
                }
            }
        }
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| v.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32;
        if let Some(act) = v.get("hidden_act").and_then(Value::as_str) {
            if act != "silu" {
                return Err(Error::from_string(format!("hidden_act '{act}'")));
            }
        }
        let hidden = req("hidden_size")?;
        let heads = req("num_attention_heads")?;
        let eos_token_ids = match v.get("eos_token_id") {
            Some(Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            _ => vec![],
        };
        Ok(ModelConfig {
            arch,
            hidden,
            intermediate: req("intermediate_size")?,
            layers: req("num_hidden_layers")?,
            heads,
            kv_heads: get("num_key_value_heads").unwrap_or(heads),
            head_dim: get("head_dim").unwrap_or(hidden / heads),
            vocab: req("vocab_size")?,
            rms_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_theta,
            rope_yarn,
            max_position,
            tie_embeddings: v.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
            bos_token_id: v.get("bos_token_id").and_then(Value::as_u64).map(|x| x as u32),
            eos_token_ids,
            rot_dim: get("head_dim").unwrap_or(hidden / heads),
            hybrid: None,
        })
    }

    /// Hybrid text model (the multimodal wrapper's `text_config`, or a text-only config).
    fn hybrid(top: &Value) -> Result<ModelConfig> {
        let v = top.get("text_config").unwrap_or(top);
        let get = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let req = |k: &str| get(k).ok_or_else(|| Error::from_string(format!("config.json (hybrid) lacks '{k}'")));
        let hidden = req("hidden_size")?;
        let heads = req("num_attention_heads")?;
        let head_dim = get("head_dim").unwrap_or(hidden / heads);
        let layers = req("num_hidden_layers")?;
        let rp = v.get("rope_parameters").filter(|r| !r.is_null());
        let rf = |k: &str| rp.and_then(|r| r.get(k)).or_else(|| v.get(k)).and_then(Value::as_f64);
        if let Some(t) = rp.and_then(|r| r.get("rope_type")).and_then(Value::as_str) {
            if t != "default" {
                return Err(Error::from_string(format!("hybrid: rope_type '{t}' (default is implemented)")));
            }
        }
        if !v.get("attn_output_gate").and_then(Value::as_bool).unwrap_or(true) {
            return Err(Error::from_string("hybrid: attn_output_gate = false is not implemented".into()));
        }
        if let Some(g) = v.get("output_gate_type").and_then(Value::as_str) {
            if g != "swish" {
                return Err(Error::from_string(format!("hybrid: output_gate_type '{g}'")));
            }
        }
        let rot_dim = ((head_dim as f64) * rf("partial_rotary_factor").unwrap_or(1.0)) as usize;
        let interval = get("full_attention_interval").unwrap_or(4);
        let full: Vec<bool> = match v.get("layer_types").and_then(Value::as_array) {
            Some(a) => a.iter().map(|t| t.as_str() == Some("full_attention")).collect(),
            None => (0..layers).map(|i| (i + 1) % interval == 0).collect(),
        };
        if full.len() != layers {
            return Err(Error::from_string("hybrid: layer_types length != num_hidden_layers".into()));
        }
        let hy = Hybrid {
            full,
            k_heads: req("linear_num_key_heads")?,
            v_heads: req("linear_num_value_heads")?,
            k_dim: req("linear_key_head_dim")?,
            v_dim: req("linear_value_head_dim")?,
            conv_kernel: get("linear_conv_kernel_dim").unwrap_or(4),
        };
        let eos = |x: &Value| match x {
            Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            Value::Array(a) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            _ => vec![],
        };
        Ok(ModelConfig {
            arch: Arch::Hybrid,
            hidden,
            intermediate: req("intermediate_size")?,
            layers,
            heads,
            kv_heads: get("num_key_value_heads").unwrap_or(heads),
            head_dim,
            vocab: req("vocab_size")?,
            rms_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_theta: rf("rope_theta").unwrap_or(10_000_000.0) as f32,
            rope_yarn: None,
            max_position: get("max_position_embeddings"),
            tie_embeddings: top.get("tie_word_embeddings").or_else(|| v.get("tie_word_embeddings"))
                .and_then(Value::as_bool).unwrap_or(false),
            bos_token_id: v.get("bos_token_id").and_then(Value::as_u64).map(|x| x as u32),
            eos_token_ids: v.get("eos_token_id").or_else(|| top.get("eos_token_id")).map(eos).unwrap_or_default(),
            rot_dim,
            hybrid: Some(hy),
        })
    }
}

/// YaRN RoPE scaling (Peng et al. 2023), as computed by Hugging Face transformers (`_compute_yarn_parameters`):
/// frequencies of low-rotation pairs are interpolated by `factor`, high-rotation pairs keep their frequency, with a
/// linear ramp between `beta_slow` and `beta_fast` rotations over `original_max`; cos / sin are multiplied by the
/// attention factor (default 0.1 ln(factor) + 1).
#[derive(Debug, Clone, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original_max: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention_factor: Option<f64>,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
    pub truncate: bool,
}

impl Yarn {
    /// YaRN with the paper / transformers defaults (beta_fast 32, beta_slow 1).
    pub fn new(factor: f64, original_max: usize) -> Yarn {
        Yarn { factor, original_max, beta_fast: 32.0, beta_slow: 1.0, attention_factor: None, mscale: None,
               mscale_all_dim: None, truncate: true }
    }

    fn from_json(rs: &Value, max_position: Option<usize>) -> Result<Yarn> {
        let f = |k: &str| rs.get(k).and_then(Value::as_f64);
        let factor = f("factor").ok_or_else(|| Error::from_string("yarn rope_scaling lacks 'factor'".into()))?;
        let original_max = rs
            .get("original_max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .or(max_position)
            .ok_or_else(|| Error::from_string("yarn rope_scaling: no original_max_position_embeddings".into()))?;
        let mut y = Yarn::new(factor, original_max);
        y.beta_fast = f("beta_fast").unwrap_or(32.0);
        y.beta_slow = f("beta_slow").unwrap_or(1.0);
        y.attention_factor = f("attention_factor");
        y.mscale = f("mscale");
        y.mscale_all_dim = f("mscale_all_dim");
        y.truncate = rs.get("truncate").and_then(Value::as_bool).unwrap_or(true);
        y.check()?;
        Ok(y)
    }

    pub fn check(&self) -> Result<()> {
        if !(self.factor >= 1.0 && self.factor.is_finite()) || self.original_max == 0 {
            return Err(Error::from_string(format!(
                "yarn: factor {} / original_max {} (need factor >= 1)",
                self.factor, self.original_max
            )));
        }
        Ok(())
    }

    /// (inverse frequencies of the head_dim / 2 rotation pairs, cos / sin factor).
    pub fn table(&self, head_dim: usize, theta: f64) -> (Vec<f32>, f32) {
        let dim = head_dim as f64;
        let corr =
            |rot: f64| (dim * (self.original_max as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * theta.ln());
        let (mut low, mut high) = (corr(self.beta_fast), corr(self.beta_slow));
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let (low, high) = (low.max(0.0), high.min(dim - 1.0));
        let high = if low == high { high + 0.001 } else { high };
        let tab = (0..head_dim / 2)
            .map(|i| {
                let extrap = 1.0 / theta.powf((2 * i) as f64 / dim);
                let interp = extrap / self.factor;
                // share of the original (extrapolated) frequency: 1 for fast pairs, 0 for slow ones
                let keep = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                (interp * (1.0 - keep) + extrap * keep) as f32
            })
            .collect();
        let get_mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
        let att = match (self.attention_factor, self.mscale, self.mscale_all_dim) {
            (Some(a), _, _) => a,
            (None, Some(m), Some(ma)) => get_mscale(self.factor, m) / get_mscale(self.factor, ma),
            _ => get_mscale(self.factor, 1.0),
        };
        (tab, att as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen3_and_rejects_unsupported() {
        let c = ModelConfig::from_json(r#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,
            "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
            "vocab_size":151936,"rms_norm_eps":1e-6,"rope_theta":1000000,"tie_word_embeddings":true,
            "eos_token_id":151643,"attention_bias":false,"rope_scaling":null,"hidden_act":"silu"}"#).unwrap();
        assert_eq!((c.arch.clone(), c.head_dim, c.kv_heads, c.eos_token_ids.clone()), (Arch::Qwen3, 128, 8, vec![151643]));
        let base = r#""hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"vocab_size":10"#;
        assert!(ModelConfig::from_json(&format!(r#"{{"model_type":"gpt2",{base}}}"#)).is_err());
        assert!(ModelConfig::from_json(&format!(r#"{{"model_type":"llama","attention_bias":true,{base}}}"#)).is_err());
        // yarn without factor is refused, other scalings too; a complete yarn block parses
        assert!(ModelConfig::from_json(&format!(r#"{{"model_type":"llama","rope_scaling":{{"type":"yarn"}},{base}}}"#)).is_err());
        assert!(ModelConfig::from_json(&format!(r#"{{"model_type":"llama","rope_scaling":{{"type":"dynamic","factor":2}},{base}}}"#)).is_err());
        let y = ModelConfig::from_json(&format!(
            r#"{{"model_type":"llama","rope_scaling":{{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}},{base}}}"#
        ))
        .unwrap();
        assert_eq!(y.rope_yarn, Some(Yarn::new(4.0, 32768)));
        let l = ModelConfig::from_json(&format!(r#"{{"model_type":"llama",{base}}}"#)).unwrap();
        assert_eq!((l.head_dim, l.kv_heads, l.rope_theta), (16, 4, 10_000.0));
        // transformers >= 5 layout
        let n = ModelConfig::from_json(&format!(
            r#"{{"model_type":"llama","rope_parameters":{{"rope_theta":1000000.0,"rope_type":"default"}},{base}}}"#
        ))
        .unwrap();
        assert_eq!(n.rope_theta, 1_000_000.0);
        assert!(ModelConfig::from_json(&format!(
            r#"{{"model_type":"llama","rope_parameters":{{"rope_theta":5e5,"rope_type":"llama3"}},{base}}}"#
        ))
        .is_err());
    }

    #[test]
    fn yarn_table() {
        // head_dim 128, theta 1e6, factor 4, original 32768 (Qwen3's recommended long-context setting)
        let (tab, att) = Yarn::new(4.0, 32768).table(128, 1e6);
        assert_eq!(tab.len(), 64);
        assert!((att - (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
        // fast pairs keep their frequency, the slowest are divided by the factor, monotone in between
        assert!((tab[0] - 1.0).abs() < 1e-7);
        let extrap = |i: usize| 1.0 / 1e6f64.powf(2.0 * i as f64 / 128.0);
        assert!((tab[63] as f64 - extrap(63) / 4.0).abs() / (extrap(63) / 4.0) < 1e-6);
        assert!(tab.windows(2).all(|w| w[1] < w[0]));
        // reference: transformers 5.17 ROPE_INIT_FUNCTIONS["yarn"] on Qwen3-0.6B's config, rope_scaling
        // {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768} (2026-11-28)
        let want = [(1usize, 0.8058422207832336f64), (2, 0.6493816375732422), (30, 0.0010643609566614032),
                    (31, 0.000802959781140089), (32, 0.0006029411451891065), (33, 0.0004503235686570406),
                    (62, 3.8498163235090033e-07), (63, 3.102344408034696e-07)];
        for (i, w) in want {
            assert!((tab[i] as f64 - w).abs() / w < 2e-6, "pair {i}: {} vs {w}", tab[i]);
        }
        assert!((att as f64 - 1.138629436111989).abs() < 1e-6);
        // factor 1 is the unscaled table
        let (t1, a1) = Yarn::new(1.0, 32768).table(128, 1e6);
        assert_eq!(a1, 1.0);
        assert!(t1.iter().enumerate().all(|(i, &x)| ((x as f64 - extrap(i)) / extrap(i)).abs() < 1e-6));
    }
}
