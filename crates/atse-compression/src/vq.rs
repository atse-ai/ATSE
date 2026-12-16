//! Vector-codebook (VQ) reconstruction on the CPU (FORMAT_SPEC §4.5.3).
//!
//! Codes are produced by quantizers outside this repository (GPTQ-style error feedback
//! with learned codebooks; the ATSE model builds). This module only decodes
//! them: `x = (Σ_s codebook_s[idx_s][j]) · scale[group]` (one stage for plain VQ).

use atse_core::DType;
use atse_format::VqParams;
use half::f16;

use crate::quant::from_f32;
use crate::{CompressionError, Result};

pub fn dequantize_f32(shape: &[u64], p: VqParams, payload: &[u8]) -> Result<Vec<f32>> {
    let l = p.layout(shape).map_err(|e| CompressionError::Quantize(e.to_string()))?;
    if payload.len() as u64 != l.total {
        return Err(CompressionError::Corrupt { codec: "vq", detail: format!("payload {} bytes, expected {}", payload.len(), l.total) });
    }
    let (rows, cols) = (l.rows as usize, l.cols as usize);
    let (d, g) = (p.dim as usize, p.group as usize);
    let stages = p.stages.max(1) as usize;
    let idx = &payload[..l.index_bytes as usize];
    let sc = &payload[l.index_bytes as usize..(l.index_bytes + l.scale_bytes) as usize];
    let cb: Vec<f32> = payload[(l.index_bytes + l.scale_bytes) as usize..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c).to_f32())
        .collect();
    let k = p.codebook_size();
    let wide = p.index_width() == 2;
    let vecs_per_row = cols / d;
    let groups_per_row = cols / g;
    let per_stage = rows * vecs_per_row;
    let mut out = vec![0f32; rows * cols];
    let mut acc = vec![0f32; d];
    for r in 0..rows {
        for v in 0..vecs_per_row {
            acc.fill(0.0);
            // Sum the stages in order in f32, then scale (the GPU kernels do the same).
            for st in 0..stages {
                let i = st * per_stage + r * vecs_per_row + v;
                let code = if wide { u16::from_le_bytes([idx[2 * i], idx[2 * i + 1]]) as usize } else { idx[i] as usize };
                if code >= k {
                    return Err(CompressionError::Corrupt { codec: "vq", detail: format!("index {code} >= codebook size {k}") });
                }
                let c = &cb[(st * k + code) * d..(st * k + code + 1) * d];
                for j in 0..d {
                    acc[j] += c[j];
                }
            }
            let gi = r * groups_per_row + (v * d) / g;
            let s = f16::from_le_bytes([sc[2 * gi], sc[2 * gi + 1]]).to_f32();
            for j in 0..d {
                out[r * cols + v * d + j] = acc[j] * s;
            }
        }
    }
    Ok(out)
}

pub fn dequantize(dtype: DType, shape: &[u64], p: VqParams, payload: &[u8]) -> Result<Vec<u8>> {
    from_f32(dtype, &dequantize_f32(shape, p, payload)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_known_payload_and_rejects_bad_index() {
        // 1 row x 8 cols, dim 4, group 8, 2-entry codebook (index_bits 1).
        let p = VqParams::new(4, 1, 8);
        let mut payload = vec![1u8, 0]; // vectors -> codebook[1], codebook[0]
        payload.extend_from_slice(&f16::from_f32(2.0).to_le_bytes()); // scale
        for v in [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0] {
            payload.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let out = dequantize_f32(&[1, 8], p, &payload).unwrap();
        assert_eq!(out, [-2.0, -4.0, -6.0, -8.0, 2.0, 4.0, 6.0, 8.0]);
        payload[0] = 5;
        assert!(dequantize_f32(&[1, 8], p, &payload).is_err());
        assert!(dequantize_f32(&[1, 8], p, &payload[1..]).is_err());
    }

    #[test]
    fn residual_stages_sum_before_scaling() {
        // 1 row x 4 cols, dim 4, group 4, 2 stages of 2 entries each.
        let p = VqParams { dim: 4, index_bits: 1, group: 4, stages: 2 };
        let mut payload = vec![1u8, 0]; // stage 0 -> entry 1, stage 1 -> entry 0
        payload.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for v in [0.0f32, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.25, -0.25, 0.5, -0.5, 9.0, 9.0, 9.0, 9.0] {
            payload.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let out = dequantize_f32(&[1, 4], p, &payload).unwrap();
        assert_eq!(out, [0.625, 0.875, 1.75, 1.75]);
    }
}
