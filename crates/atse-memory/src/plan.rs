//! Device placement planning with explicit memory accounting.
//!
//! Autoregressive decoding reads every weight for every token, so weights
//! that are not resident in VRAM must cross PCIe each token (~25 GB/s on
//! PCIe 4.0 x16 vs hundreds of GB/s of VRAM bandwidth). The planner therefore
//! budgets VRAM *before* loading: CUDA context + library workspace, KV cache
//! for the requested context, activation / logits buffers, then as many
//! transformer layers as fit (in order), leaving the rest on the host.

/// Architecture numbers that determine runtime memory, independent of weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDims {
    pub layers: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub vocab: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeSpec {
    pub max_tokens: u64,
    pub batch: u64,
    /// Bytes per KV element (2 = fp16/bf16).
    pub kv_bytes_per_elem: u64,
    /// Tokens processed per forward step during prefill (activation sizing).
    pub prefill_chunk: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceBudget {
    pub total_bytes: u64,
    /// CUDA context, cuBLAS handles/workspace, allocator slack.
    pub reserved_bytes: u64,
    /// Fraction of `total_bytes` deliberately left free (fragmentation, other apps).
    pub safety_fraction: f64,
}

impl DeviceBudget {
    pub fn usable(&self) -> u64 {
        let margin = (self.total_bytes as f64 * self.safety_fraction) as u64;
        self.total_bytes.saturating_sub(self.reserved_bytes).saturating_sub(margin)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlacementPlan {
    pub usable_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_bytes: u64,
    pub resident_global_bytes: u64,
    pub gpu_layers: u64,
    pub cpu_layers: u64,
    pub gpu_weight_bytes: u64,
    pub host_weight_bytes: u64,
    pub free_bytes_after: u64,
    pub fits_entirely: bool,
    /// Bytes that must cross PCIe per generated token with this plan.
    pub per_token_transfer_bytes: u64,
    pub notes: Vec<String>,
}

pub fn kv_cache_bytes(d: &ModelDims, r: &RuntimeSpec) -> u64 {
    2 * d.layers * d.kv_heads * d.head_dim * r.max_tokens * r.batch * r.kv_bytes_per_elem
}

/// Conservative activation estimate for one forward step of `prefill_chunk`
/// tokens in fp32: residual + norm out + q/k/v + attention scores for one
/// layer at a time + MLP intermediates + full-vocab logits.
pub fn activation_bytes(d: &ModelDims, r: &RuntimeSpec) -> u64 {
    let t = r.prefill_chunk * r.batch;
    let per_token = 4 * d.hidden + (d.heads + 2 * d.kv_heads) * d.head_dim + 3 * d.intermediate + d.vocab;
    let scores = r.batch * d.heads * r.prefill_chunk * r.max_tokens;
    4 * (t * per_token + scores)
}

/// `layer_bytes[i]` = weight bytes of layer *i* as stored for execution;
/// `global_bytes` = weights needed on the GPU regardless of layers (final
/// norm, output head; the embedding table may be kept on the host).
pub fn plan(d: &ModelDims, r: &RuntimeSpec, dev: &DeviceBudget, layer_bytes: &[u64], global_bytes: u64) -> PlacementPlan {
    let usable = dev.usable();
    let kv = kv_cache_bytes(d, r);
    let act = activation_bytes(d, r);
    let mut notes = Vec::new();
    let fixed = kv + act + global_bytes;
    let mut remaining = usable.saturating_sub(fixed);
    if fixed > usable {
        notes.push(format!(
            "KV cache ({:.2} GiB) + activations ({:.2} GiB) + global weights ({:.2} GiB) exceed usable VRAM ({:.2} GiB): reduce context or batch",
            gib(kv), gib(act), gib(global_bytes), gib(usable)
        ));
    }
    let mut gpu_layers = 0u64;
    let mut gpu_w = 0u64;
    for &b in layer_bytes {
        if b > remaining || fixed > usable {
            break;
        }
        remaining -= b;
        gpu_w += b;
        gpu_layers += 1;
    }
    let total_layers = layer_bytes.len() as u64;
    let host_w: u64 = layer_bytes[gpu_layers as usize..].iter().sum();
    let fits = gpu_layers == total_layers && fixed <= usable;
    if !fits && fixed <= usable {
        notes.push(format!(
            "{} of {} layers offloaded to host: ~{:.2} GiB cross PCIe per token; expect transfer-bound decoding. Consider stronger quantization.",
            total_layers - gpu_layers, total_layers, gib(host_w)
        ));
    }
    PlacementPlan {
        usable_bytes: usable,
        kv_cache_bytes: kv,
        activation_bytes: act,
        resident_global_bytes: global_bytes,
        gpu_layers,
        cpu_layers: total_layers - gpu_layers,
        gpu_weight_bytes: gpu_w + global_bytes,
        host_weight_bytes: host_w,
        free_bytes_after: if fixed <= usable { remaining } else { 0 },
        fits_entirely: fits,
        per_token_transfer_bytes: host_w,
        notes,
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    // Llama-3-8B-like dimensions.
    const D: ModelDims = ModelDims { layers: 32, hidden: 4096, intermediate: 14336, heads: 32, kv_heads: 8, head_dim: 128, vocab: 128_256 };

    fn layer_bytes(bits_per_weight: f64) -> Vec<u64> {
        let params = 4 * 4096 * 4096 / 4 * 3 / 2 + 3 * 4096 * 14336; // q,o full + k,v GQA + mlp (approx)
        vec![(params as f64 * bits_per_weight / 8.0) as u64; 32]
    }

    #[test]
    fn kv_cache_math() {
        let r = RuntimeSpec { max_tokens: 8192, batch: 1, kv_bytes_per_elem: 2, prefill_chunk: 512 };
        // 2 (k,v) * 32 layers * 8 heads * 128 dim * 8192 tokens * 2 bytes = 1 GiB
        assert_eq!(kv_cache_bytes(&D, &r), 1 << 30);
    }

    #[test]
    fn bf16_8b_does_not_fit_16gb_but_int4_does() {
        let r = RuntimeSpec { max_tokens: 8192, batch: 1, kv_bytes_per_elem: 2, prefill_chunk: 512 };
        let dev = DeviceBudget { total_bytes: 16 << 30, reserved_bytes: 600 << 20, safety_fraction: 0.05 };
        let head = 128_256 * 4096 * 2; // bf16 output head
        let bf16 = plan(&D, &r, &dev, &layer_bytes(16.0), head);
        assert!(!bf16.fits_entirely && bf16.gpu_layers > 0 && bf16.cpu_layers > 0, "{bf16:?}");
        assert!(bf16.per_token_transfer_bytes > 0 && !bf16.notes.is_empty());
        let int4 = plan(&D, &r, &dev, &layer_bytes(4.25), head);
        assert!(int4.fits_entirely, "{int4:?}");
        assert_eq!(int4.per_token_transfer_bytes, 0);
        assert!(int4.free_bytes_after > 0);
    }

    #[test]
    fn oversized_context_is_reported() {
        let r = RuntimeSpec { max_tokens: 1 << 20, batch: 1, kv_bytes_per_elem: 2, prefill_chunk: 512 };
        let dev = DeviceBudget { total_bytes: 16 << 30, reserved_bytes: 600 << 20, safety_fraction: 0.05 };
        let p = plan(&D, &r, &dev, &layer_bytes(4.25), 0);
        assert_eq!(p.gpu_layers, 0);
        assert!(p.notes[0].contains("reduce context"));
    }
}
