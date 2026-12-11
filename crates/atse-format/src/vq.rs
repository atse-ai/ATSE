//! Vector-codebook encoding parameters and payload layout (FORMAT_SPEC §4.5.3).
//!
//! The tensor is viewed as `[rows, cols]` (last dimension = cols). Each row is
//! cut into vectors of `dim` consecutive elements; each vector is replaced by
//! an index into a per-tensor codebook of `2^index_bits` entries of `dim`
//! f16 values. Each group of `group` consecutive elements of a row shares one
//! f16 scale: `x = codebook[idx][j] · scale`.
//!
//! Residual (multi-stage) VQ, params version 2: `stages` S ∈ 2..=4 codebooks,
//! one index per vector per stage, and `x = scale · Σ_s codebook_s[idx_s][j]`.
//!
//! Payload, in this order:
//! 1. `idx`: for each stage s = 0..S, `rows × cols/dim` indices; u8 if
//!    index_bits ≤ 8, else u16 LE.
//! 2. `scales`: `rows × cols/group` f16.
//! 3. `codebook`: for each stage, `2^index_bits × dim` f16.
//!
//! Single-stage tensors are always written with params version 1 (unchanged
//! from format v1.2), so older readers keep reading them.

use atse_core::checked_numel;

use crate::error::{FormatError, Result};

pub const VQ_PARAMS_VERSION: u8 = 1;
/// Params version used when `stages > 1`.
pub const VQ_PARAMS_VERSION_RESIDUAL: u8 = 2;
pub const VQ_MAX_STAGES: u8 = 4;
pub const VQ_PARAMS_LEN: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VqParams {
    /// Elements per vector (1..=16).
    pub dim: u8,
    /// log2 of the codebook size (1..=16).
    pub index_bits: u8,
    /// Elements per scale group along the last dimension (multiple of dim).
    pub group: u32,
    /// Residual codebook stages (1 = plain VQ).
    pub stages: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VqLayout {
    pub rows: u64,
    pub cols: u64,
    pub index_bytes: u64,
    pub scale_bytes: u64,
    pub codebook_bytes: u64,
    pub total: u64,
}

impl VqLayout {
    pub fn bits_per_element(&self) -> f64 {
        self.total as f64 * 8.0 / (self.rows * self.cols) as f64
    }
}

impl VqParams {
    pub fn codebook_size(&self) -> usize {
        1usize << self.index_bits
    }

    pub fn index_width(&self) -> u64 {
        if self.index_bits <= 8 { 1 } else { 2 }
    }

    /// Plain (single-stage) VQ parameters.
    pub fn new(dim: u8, index_bits: u8, group: u32) -> VqParams {
        VqParams { dim, index_bits, group, stages: 1 }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut v = if self.stages <= 1 {
            vec![VQ_PARAMS_VERSION, self.dim, self.index_bits, 0]
        } else {
            vec![VQ_PARAMS_VERSION_RESIDUAL, self.dim, self.index_bits, self.stages]
        };
        v.extend_from_slice(&self.group.to_le_bytes());
        v
    }

    pub fn decode(b: &[u8]) -> Result<VqParams> {
        let bad = |d: String| FormatError::invalid("vq params", d);
        if b.len() != VQ_PARAMS_LEN {
            return Err(bad(format!("expected {VQ_PARAMS_LEN} bytes, got {}", b.len())));
        }
        let stages = match b[0] {
            VQ_PARAMS_VERSION if b[3] == 0 => 1,
            VQ_PARAMS_VERSION_RESIDUAL if (2..=VQ_MAX_STAGES).contains(&b[3]) => b[3],
            VQ_PARAMS_VERSION | VQ_PARAMS_VERSION_RESIDUAL => {
                return Err(bad(format!("params version {} with stage byte {}", b[0], b[3])))
            }
            v => return Err(bad(format!("unknown params version {v}"))),
        };
        let p = VqParams { dim: b[1], index_bits: b[2], group: u32::from_le_bytes(b[4..8].try_into().unwrap()), stages };
        if !(1..=16).contains(&p.dim) || !(1..=16).contains(&p.index_bits) {
            return Err(bad(format!("dim {} / index_bits {} out of range", p.dim, p.index_bits)));
        }
        if p.group == 0 || !p.group.is_multiple_of(p.dim as u32) {
            return Err(bad(format!("group {} must be a positive multiple of dim {}", p.group, p.dim)));
        }
        Ok(p)
    }

    pub fn layout(&self, shape: &[u64]) -> Result<VqLayout> {
        let bad = |d: String| FormatError::invalid("vq layout", d);
        let (&cols, lead) = shape.split_last().ok_or_else(|| bad("rank-0 tensors cannot be VQ-encoded".into()))?;
        let rows = checked_numel(lead).ok_or_else(|| bad("shape overflow".into()))?;
        if rows == 0 || cols == 0 {
            return Err(bad("empty tensor".into()));
        }
        if cols % self.group as u64 != 0 {
            return Err(bad(format!("last dim {cols} not divisible by group {}", self.group)));
        }
        let s = self.stages.max(1) as u64;
        let index_bytes = s * rows * (cols / self.dim as u64) * self.index_width();
        let scale_bytes = rows * (cols / self.group as u64) * 2;
        let codebook_bytes = s * self.codebook_size() as u64 * self.dim as u64 * 2;
        Ok(VqLayout { rows, cols, index_bytes, scale_bytes, codebook_bytes, total: index_bytes + scale_bytes + codebook_bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_layout() {
        let p = VqParams::new(4, 8, 128);
        assert_eq!(VqParams::decode(&p.encode()).unwrap(), p);
        assert_eq!(p.encode()[0], 1, "single-stage stays params v1");
        let l = p.layout(&[4096, 4096]).unwrap();
        assert_eq!(l.index_bytes, 4096 * 1024);
        assert_eq!(l.scale_bytes, 4096 * 32 * 2);
        assert_eq!(l.codebook_bytes, 256 * 4 * 2);
        assert!((l.bits_per_element() - (2.0 + 0.125 + 2048.0 * 8.0 / (4096.0 * 4096.0))).abs() < 1e-9);
        let p12 = VqParams::new(4, 12, 128);
        assert_eq!(p12.layout(&[8, 128]).unwrap().index_bytes, 8 * 32 * 2);
        assert!(VqParams::decode(&[1, 3, 8, 0, 128, 0, 0, 0]).is_err(), "group not multiple of dim");
        assert!(VqParams::decode(&[1, 4, 0, 0, 128, 0, 0, 0]).is_err());
        assert!(p.layout(&[4, 100]).is_err());
    }

    #[test]
    fn residual_stages() {
        let p = VqParams { dim: 8, index_bits: 8, group: 128, stages: 3 };
        let e = p.encode();
        assert_eq!((e[0], e[3]), (2, 3));
        assert_eq!(VqParams::decode(&e).unwrap(), p);
        let l = p.layout(&[4096, 4096]).unwrap();
        assert_eq!(l.index_bytes, 3 * 4096 * 512);
        assert_eq!(l.codebook_bytes, 3 * 256 * 8 * 2);
        assert!((l.bits_per_element() - (3.125 + 3.0 * 256.0 * 8.0 * 16.0 / (4096.0 * 4096.0))).abs() < 1e-9);
        assert!(VqParams::decode(&[2, 8, 8, 1, 128, 0, 0, 0]).is_err(), "v2 needs >= 2 stages");
        assert!(VqParams::decode(&[2, 8, 8, 5, 128, 0, 0, 0]).is_err(), "too many stages");
        assert!(VqParams::decode(&[1, 8, 8, 2, 128, 0, 0, 0]).is_err(), "v1 has no stages");
    }
}
