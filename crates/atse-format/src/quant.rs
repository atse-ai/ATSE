//! Quantized-tensor encoding parameters and payload layout (FORMAT_SPEC §4.5).
//!
//! A quantized tensor is viewed as a matrix `[rows, cols]`, where `cols` is
//! the last dimension and `rows` the product of the others. Each row is cut
//! into groups of `group_size` consecutive elements; each group has its own
//! scale (and, for asymmetric schemes, its own minimum).
//!
//! Payload (the tensor's raw byte stream), in this order:
//! 1. `q`: `rows × cols` codes, row-major. 8-bit: one `i8` (symmetric) or
//!    `u8` (asymmetric) per element. 4-bit: two codes per byte, element `2j`
//!    in the low nibble and `2j+1` in the high nibble, unsigned 0..15.
//! 2. `scales`: `rows × groups_per_row` f16, little-endian.
//! 3. `mins` (asymmetric only): `rows × groups_per_row` f16.
//!
//! Reconstruction: symmetric `x = q · s` (4-bit: `x = (q − 8) · s`);
//! asymmetric `x = q · s + m`.

use atse_core::{checked_numel, DType};

use crate::error::{FormatError, Result};

pub const QUANT_PARAMS_VERSION: u8 = 1;
pub const QUANT_PARAMS_LEN: usize = 8;
/// Scale / min storage dtype code (only f16 in v1).
pub const SCALE_DTYPE_F16: u8 = DType::F16 as u8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantParams {
    /// 4 or 8.
    pub bits: u8,
    pub symmetric: bool,
    /// Elements per group along the last dimension; 0 = whole row (per-channel).
    pub group_size: u32,
}

impl QuantParams {
    pub fn encode(&self) -> Vec<u8> {
        let mut v = vec![QUANT_PARAMS_VERSION, self.bits, self.symmetric as u8, SCALE_DTYPE_F16];
        v.extend_from_slice(&self.group_size.to_le_bytes());
        v
    }

    pub fn decode(b: &[u8]) -> Result<QuantParams> {
        let bad = |d: String| FormatError::invalid("quantization params", d);
        if b.len() != QUANT_PARAMS_LEN {
            return Err(bad(format!("expected {QUANT_PARAMS_LEN} bytes, got {}", b.len())));
        }
        if b[0] != QUANT_PARAMS_VERSION {
            return Err(bad(format!("unknown params version {}", b[0])));
        }
        if b[1] != 4 && b[1] != 5 && b[1] != 6 && b[1] != 8 {
            return Err(bad(format!("unsupported bit width {}", b[1])));
        }
        if b[2] > 1 {
            return Err(bad(format!("bad symmetric flag {}", b[2])));
        }
        if b[3] != SCALE_DTYPE_F16 {
            return Err(bad(format!("unsupported scale dtype code {}", b[3])));
        }
        Ok(QuantParams { bits: b[1], symmetric: b[2] == 1, group_size: u32::from_le_bytes(b[4..8].try_into().unwrap()) })
    }

    /// Payload layout for a tensor of `shape`, or an error explaining why the
    /// shape is incompatible with these parameters.
    pub fn layout(&self, shape: &[u64]) -> Result<QuantLayout> {
        let bad = |d: String| FormatError::invalid("quantized layout", d);
        let (&cols, lead) = shape.split_last().ok_or_else(|| bad("rank-0 tensors cannot be quantized".into()))?;
        let rows = checked_numel(lead).ok_or_else(|| bad("shape overflow".into()))?;
        if cols == 0 || rows == 0 {
            return Err(bad("empty tensors cannot be quantized".into()));
        }
        let group = if self.group_size == 0 { cols } else { self.group_size as u64 };
        if cols % group != 0 {
            return Err(bad(format!("last dim {cols} not divisible by group size {group}")));
        }
        if self.bits == 4 && group % 2 != 0 {
            return Err(bad(format!("4-bit groups must be even, got {group}")));
        }
        // Q4b (2026-12-14): 6-bit symmetric, 4 codes (q + 32) little-endian in 3 bytes, groups of 16k
        if self.bits == 6 && (!self.symmetric || group % 16 != 0) {
            return Err(bad(format!("6-bit quantization is symmetric with groups of a multiple of 16, got {group}")));
        }
        // Q3 (2026-12-15): 5-bit symmetric, 20 bytes per 32 codes (low nibbles, then a u32 of high bits)
        if self.bits == 5 && (!self.symmetric || group % 32 != 0) {
            return Err(bad(format!("5-bit quantization is symmetric with groups of a multiple of 32, got {group}")));
        }
        let groups_per_row = cols / group;
        let numel = rows.checked_mul(cols).ok_or_else(|| bad("shape overflow".into()))?;
        let q_bytes = match self.bits { 8 => numel, 6 => numel / 4 * 3, 5 => numel / 8 * 5, _ => numel / 2 };
        let n_groups = rows * groups_per_row;
        let scale_bytes = n_groups * 2;
        let min_bytes = if self.symmetric { 0 } else { n_groups * 2 };
        Ok(QuantLayout {
            rows,
            cols,
            group,
            groups_per_row,
            q_bytes,
            scale_bytes,
            min_bytes,
            total: q_bytes + scale_bytes + min_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLayout {
    pub rows: u64,
    pub cols: u64,
    pub group: u64,
    pub groups_per_row: u64,
    pub q_bytes: u64,
    pub scale_bytes: u64,
    pub min_bytes: u64,
    pub total: u64,
}

impl QuantLayout {
    /// Effective storage bits per element, including scales / mins.
    pub fn bits_per_element(&self) -> f64 {
        self.total as f64 * 8.0 / (self.rows * self.cols) as f64
    }
}

/// Logical dtypes that may be quantized (reconstruction target).
pub fn quantizable_dtype(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16 | DType::F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_roundtrip_and_layout() {
        let p = QuantParams { bits: 4, symmetric: false, group_size: 128 };
        assert_eq!(QuantParams::decode(&p.encode()).unwrap(), p);
        let l = p.layout(&[1024, 4096]).unwrap();
        assert_eq!(l.q_bytes, 1024 * 4096 / 2);
        assert_eq!(l.scale_bytes, 1024 * 32 * 2);
        assert_eq!(l.min_bytes, l.scale_bytes);
        assert!((l.bits_per_element() - 4.25).abs() < 1e-9);

        let p8 = QuantParams { bits: 8, symmetric: true, group_size: 0 };
        let l = p8.layout(&[3, 5, 7]).unwrap();
        assert_eq!((l.rows, l.cols, l.groups_per_row, l.total), (15, 7, 1, 105 + 30));

        assert!(p.layout(&[]).is_err());
        assert!(p.layout(&[4, 100]).is_err(), "100 % 128");
        assert!(QuantParams { bits: 4, symmetric: true, group_size: 3 }.layout(&[1, 9]).is_err());
        assert!(QuantParams::decode(&[1, 3, 0, 9, 0, 0, 0, 0]).is_err());
        assert!(QuantParams::decode(&[2, 8, 0, 9, 0, 0, 0, 0]).is_err());
    }
}
