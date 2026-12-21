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
/// 12-19 (U4): two-level scales: 6-bit codes per group under one f16 per 256 elements (FORMAT_SPEC 4.5.2).
pub const SCALE_DTYPE_SUB6: u8 = 0xE6;
/// 12-21: 5-bit codes with uneven levels ([`UNEVEN5`]), with one f16 per group or two-level scales (as 0xE6).
pub const SCALE_DTYPE_UNEVEN_F16: u8 = 0xE7;
pub const SCALE_DTYPE_UNEVEN_SUB6: u8 = 0xE8;

/// 12-21: magnitudes of the uneven 5-bit codes: round(127 sinh(1.75 (2 j + 1) / 31) / sinh(1.75)). Finer steps near zero, no
/// zero. A code is a sign (high bit, 1 = negative) and an index j (low 4 bits); weight = +-UNEVEN5[j] * scale. Per 32 weights 20
/// bytes: 16 bytes of indices, two per byte in order (even weight in the low half), then a u32 of signs (bit i = weight i's).
pub const UNEVEN5: [u8; 16] = [3, 8, 13, 18, 24, 30, 36, 43, 51, 59, 68, 77, 88, 100, 113, 127];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantParams {
    /// 4 or 8.
    pub bits: u8,
    pub symmetric: bool,
    /// Elements per group along the last dimension; 0 = whole row (per-channel).
    pub group_size: u32,
    /// 12-19: two-level scales (5- / 6-bit symmetric, groups of 32 or 64, last dim % 256 == 0); false = one f16 per group.
    pub sub6: bool,
    /// 12-21: 5-bit codes stand for the uneven levels of [`UNEVEN5`] instead of -16..15.
    pub uneven: bool,
}

impl QuantParams {
    pub fn encode(&self) -> Vec<u8> {
        let mut v = vec![QUANT_PARAMS_VERSION, self.bits, self.symmetric as u8, match (self.uneven, self.sub6) {
            (false, false) => SCALE_DTYPE_F16,
            (false, true) => SCALE_DTYPE_SUB6,
            (true, false) => SCALE_DTYPE_UNEVEN_F16,
            (true, true) => SCALE_DTYPE_UNEVEN_SUB6,
        }];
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
        if !matches!(b[3], SCALE_DTYPE_F16 | SCALE_DTYPE_SUB6 | SCALE_DTYPE_UNEVEN_F16 | SCALE_DTYPE_UNEVEN_SUB6) {
            return Err(bad(format!("unsupported scale dtype code {}", b[3])));
        }
        Ok(QuantParams { bits: b[1], symmetric: b[2] == 1, group_size: u32::from_le_bytes(b[4..8].try_into().unwrap()),
                         sub6: matches!(b[3], SCALE_DTYPE_SUB6 | SCALE_DTYPE_UNEVEN_SUB6),
                         uneven: matches!(b[3], SCALE_DTYPE_UNEVEN_F16 | SCALE_DTYPE_UNEVEN_SUB6) })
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
        if self.uneven && !(self.bits == 5 && self.symmetric) {
            return Err(bad(format!("uneven levels need 5-bit symmetric codes, got {}-bit", self.bits)));
        }
        if self.sub6 && !((self.bits == 5 || self.bits == 6) && self.symmetric && matches!(group, 32 | 64) && cols % 256 == 0) {
            return Err(bad(format!("two-level scales need 5- / 6-bit symmetric codes, groups of 32 or 64 and a last dim \
                                    that is a multiple of 256; got {}-bit, group {group}, last dim {cols}", self.bits)));
        }
        let groups_per_row = cols / group;
        let numel = rows.checked_mul(cols).ok_or_else(|| bad("shape overflow".into()))?;
        let q_bytes = match self.bits { 8 => numel, 6 => numel / 4 * 3, 5 => numel / 8 * 5, _ => numel / 2 };
        let n_groups = rows * groups_per_row;
        let scale_bytes = if self.sub6 { n_groups / 4 * 3 + rows * (cols / 256) * 2 } else { n_groups * 2 };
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

impl QuantParams {
    /// The same parameters with one f16 scale per group.
    pub fn plain(&self) -> QuantParams {
        QuantParams { sub6: false, ..*self }
    }

    /// A two-level payload rewritten with one f16 scale per group (`plain()` layout): scale = f16(code * super).
    pub fn expand_sub6(&self, shape: &[u64], payload: &[u8]) -> Result<Vec<u8>> {
        let l = self.layout(shape)?;
        if !self.sub6 || payload.len() as u64 != l.total {
            return Err(FormatError::invalid("two-level scales", format!("{} payload bytes, expected {}", payload.len(), l.total)));
        }
        let (q, g) = (l.q_bytes as usize, (l.rows * l.groups_per_row) as usize);
        let (codes, sup) = payload[q..].split_at(g / 4 * 3);
        let per = (256 / l.group) as usize;
        let mut out = Vec::with_capacity(q + g * 2);
        out.extend_from_slice(&payload[..q]);
        for i in 0..g {
            let c = &codes[i / 4 * 3..i / 4 * 3 + 3];
            let v = (u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16) >> (6 * (i % 4)) & 63;
            let j = i / per * 2;
            let s = half::f16::from_le_bytes([sup[j], sup[j + 1]]).to_f32();
            out.extend_from_slice(&half::f16::from_f32(v as f32 * s).to_le_bytes());
        }
        Ok(out)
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
        let p = QuantParams { bits: 4, symmetric: false, group_size: 128, sub6: false, uneven: false };
        assert_eq!(QuantParams::decode(&p.encode()).unwrap(), p);
        let l = p.layout(&[1024, 4096]).unwrap();
        assert_eq!(l.q_bytes, 1024 * 4096 / 2);
        assert_eq!(l.scale_bytes, 1024 * 32 * 2);
        assert_eq!(l.min_bytes, l.scale_bytes);
        assert!((l.bits_per_element() - 4.25).abs() < 1e-9);

        let p8 = QuantParams { bits: 8, symmetric: true, group_size: 0, sub6: false, uneven: false };
        let l = p8.layout(&[3, 5, 7]).unwrap();
        assert_eq!((l.rows, l.cols, l.groups_per_row, l.total), (15, 7, 1, 105 + 30));

        assert!(p.layout(&[]).is_err());
        assert!(p.layout(&[4, 100]).is_err(), "100 % 128");
        assert!(QuantParams { bits: 4, symmetric: true, group_size: 3, sub6: false, uneven: false }.layout(&[1, 9]).is_err());
        assert!(QuantParams::decode(&[1, 3, 0, 9, 0, 0, 0, 0]).is_err());
        assert!(QuantParams::decode(&[2, 8, 0, 9, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn uneven_levels() {
        for sub6 in [false, true] {
            let p = QuantParams { bits: 5, symmetric: true, group_size: 32, sub6, uneven: true };
            assert_eq!(QuantParams::decode(&p.encode()).unwrap(), p);
            assert_eq!(p.layout(&[4, 512]).unwrap(), QuantParams { uneven: false, ..p }.layout(&[4, 512]).unwrap());
        }
        assert!(QuantParams { bits: 6, symmetric: true, group_size: 32, sub6: false, uneven: true }.layout(&[1, 256]).is_err());
        assert!(UNEVEN5.windows(2).all(|w| w[0] < w[1]) && UNEVEN5[0] > 0 && UNEVEN5[15] == 127);
    }

    #[test]
    fn two_level_scales() {
        let p = QuantParams { bits: 5, symmetric: true, group_size: 32, sub6: true, uneven: false };
        assert_eq!(QuantParams::decode(&p.encode()).unwrap(), p);
        let l = p.layout(&[512, 2048]).unwrap();
        assert!((l.bits_per_element() - 5.25).abs() < 1e-9);
        // 2 rows x 512: 4 supers, 32 codes
        let shape = [2u64, 512];
        let l = p.layout(&shape).unwrap();
        let q: Vec<u8> = (0..l.q_bytes).map(|i| i as u8).collect();
        let code = |i: usize| ((i * 7 + 3) % 64) as u32;
        let sup = [0.5f32, 0.001, 3.25, 0.0];
        let mut pl = q.clone();
        for u in 0..8 {
            let v = (0..4).fold(0u32, |a, e| a | code(u * 4 + e) << (6 * e));
            pl.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        sup.iter().for_each(|&s| pl.extend_from_slice(&half::f16::from_f32(s).to_le_bytes()));
        let out = p.expand_sub6(&shape, &pl).unwrap();
        assert_eq!(out.len() as u64, p.plain().layout(&shape).unwrap().total);
        assert_eq!(&out[..q.len()], &q[..]);
        for i in 0..32 {
            let want = half::f16::from_f32(code(i) as f32 * half::f16::from_f32(sup[i / 8]).to_f32());
            assert_eq!(out[q.len() + 2 * i..q.len() + 2 * i + 2], want.to_le_bytes(), "scale {i}");
        }
        assert!(p.expand_sub6(&shape, &pl[1..]).is_err());
        assert!(QuantParams { bits: 5, symmetric: true, group_size: 128, sub6: true, uneven: false }.layout(&[1, 256]).is_err());
        assert!(QuantParams { bits: 8, symmetric: true, group_size: 32, sub6: true, uneven: false }.layout(&[1, 256]).is_err());
        assert!(QuantParams { bits: 5, symmetric: true, group_size: 32, sub6: true, uneven: false }.layout(&[1, 128]).is_err());
    }
}
