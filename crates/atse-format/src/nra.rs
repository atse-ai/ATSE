//! ATSE-NRA tensor encoding: parameters and payload layout
//! (docs/formats/NRA_BINARY_FORMAT.md, spec v0.1; research draft, not yet a stable format).
//!
//! The tensor is viewed as `[rows, cols]` (last dimension = cols, a multiple of 32).
//! All integers little-endian. Bit fields are packed LSB-first into u32 words,
//! each row starting on a word boundary.
//!
//! Kinds (byte 1 of the params):
//! - `SSF`  (1): `w = r_i · c_j · φ[q_ij]`; codes `bits` wide.
//! - `SSFG` (2): SSF × `2^((e - 8)/4)` per (row, group of `group` columns); e 4-bit.
//! - `SBE`  (3): `w = c_j · Σ_t α_it · s_ijt`, `bits` = K sign planes.
//! - `ECSQ` (4): `w = r_i · c_j · Δ · q_ij`, q = symbol − 128 entropy-coded per
//!   block of `row_block` rows (static rANS, one stream per block).
//!
//! Payload of the fixed-rate kinds, in this order:
//! 1. codes / planes: SSF/SSFG `rows × ⌈cols·bits/32⌉` u32 (row-major);
//!    SBE `bits × rows × cols/32` u32 (plane-major; bit 1 = +1).
//! 2. SSFG only: modifiers, `rows × ⌈(cols/group)/8⌉` u32 (8 × 4 bits per word).
//! 3. scale fields (LS16 u16): SSF/SSFG `r[rows]`, `c[cols]`; SBE `α[rows × bits]`, `c[cols]`.
//! 4. SSF/SSFG with `table == 0`: the per-tensor state table, `2^(bits-1)` LS16 u16
//!    (positive half, ascending).
//! 5. zero padding to a multiple of 4 bytes.
//!
//! ECSQ payload: `[n_blocks u32][Δ LS16 u16][reserved u16 = 0][offsets u64 × (n_blocks + 1)]`
//! `[r u16 × rows][c u16 × cols][pad to 8][streams]`. Offsets are relative to the
//! start of `streams`; offset[0] = 0 and offset[n_blocks] = stream length.

use atse_core::checked_numel;

use crate::error::{FormatError, Result};

pub const NRA_PARAMS_VERSION: u8 = 1;
/// Params version of the interleaved-lane ECSQ layout (ECSQ-IL, Phase 2).
pub const NRA_PARAMS_VERSION_LANES: u8 = 2;
/// Lanes per row block in ECSQ-IL.
pub const ECSQ_LANES: u8 = 32;
pub const NRA_PARAMS_LEN: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NraKind {
    Ssf = 1,
    SsfGroup = 2,
    Sbe = 3,
    Ecsq = 4,
}

impl NraKind {
    pub fn from_code(c: u8) -> Option<NraKind> {
        match c {
            1 => Some(NraKind::Ssf),
            2 => Some(NraKind::SsfGroup),
            3 => Some(NraKind::Sbe),
            4 => Some(NraKind::Ecsq),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            NraKind::Ssf => "ssf",
            NraKind::SsfGroup => "ssfg",
            NraKind::Sbe => "sbe",
            NraKind::Ecsq => "ecsq",
        }
    }

    pub fn fixed_rate(self) -> bool {
        self != NraKind::Ecsq
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NraParams {
    pub kind: NraKind,
    /// SSF/SSFG: code width b (1..=8). SBE: planes K (1..=8). ECSQ: 8 (symbol width).
    pub bits: u8,
    /// SSF/SSFG: fixed state table id (1 gauss, 2 laplace, 3 t4) or 0 = stored per tensor. Else 0.
    pub table: u8,
    /// SSFG: columns per modifier group (multiple of 32). Else 0.
    pub group: u32,
    /// ECSQ: rows per entropy-coded block (≥ 1). Else 0.
    pub row_block: u32,
    /// ECSQ stream layout: 0 = v1 (one sequential rANS stream per row block, params version 1);
    /// 32 = ECSQ-IL (32 interleaved rANS lanes per row block, shared per-tensor table, params version 2).
    pub lanes: u8,
}

/// Byte sizes of the sections of a fixed-rate payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NraLayout {
    pub rows: u64,
    pub cols: u64,
    pub code_bytes: u64,
    pub mod_bytes: u64,
    pub scale_bytes: u64,
    pub table_bytes: u64,
    /// Total payload bytes; for ECSQ only the fixed part (header + scales), the
    /// streams come on top.
    pub total: u64,
}

impl NraLayout {
    pub fn bits_per_element(&self) -> f64 {
        self.total as f64 * 8.0 / (self.rows * self.cols) as f64
    }
}

pub fn ecsq_header_bytes(n_blocks: u64) -> u64 {
    8 + 8 * (n_blocks + 1)
}

/// Dot trellis (2026-12-25), the `table` id of SSFG b4 group 32 tensors whose codes are read as 12-bit windows:
/// weight e of a block of 32 reads nibbles e, e + 1, e + 2 (mod 32) and its level is the sum of the four signed bytes
/// of window * 0x8fee93dd (mod 2^32), over 128. Same layout and size as a fixed-table SSFG b4 tensor.
/// With 5 bits the window takes the low nibbles of the three codes and, as bit 12, the fifth bit of code e; multiplier 0xde8fd157.
pub const TABLE_DOT: u8 = 5;

impl NraParams {
    pub fn encode(&self) -> Vec<u8> {
        let ver = if self.lanes == 0 { NRA_PARAMS_VERSION } else { NRA_PARAMS_VERSION_LANES };
        let mut v = vec![ver, self.kind as u8, self.bits, self.table];
        v.extend_from_slice(&self.group.to_le_bytes());
        v.extend_from_slice(&self.row_block.to_le_bytes());
        v.extend_from_slice(&[self.lanes, 0, 0, 0]);
        v
    }

    pub fn decode(b: &[u8]) -> Result<NraParams> {
        let bad = |d: String| FormatError::invalid("nra params", d);
        if b.len() != NRA_PARAMS_LEN {
            return Err(bad(format!("expected {NRA_PARAMS_LEN} bytes, got {}", b.len())));
        }
        let lanes = match b[0] {
            NRA_PARAMS_VERSION => 0,
            NRA_PARAMS_VERSION_LANES => b[12],
            v => return Err(bad(format!("unknown params version {v}"))),
        };
        let kind = NraKind::from_code(b[1]).ok_or_else(|| bad(format!("unknown kind {}", b[1])))?;
        let p = NraParams {
            kind,
            bits: b[2],
            table: b[3],
            group: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            row_block: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            lanes,
        };
        let reserved = if b[0] == NRA_PARAMS_VERSION { &b[12..16] } else { &b[13..16] };
        if reserved != [0; 3].as_slice() && reserved != [0; 4].as_slice() {
            return Err(bad("reserved bytes must be zero".into()));
        }
        if b[0] == NRA_PARAMS_VERSION_LANES && (p.kind != NraKind::Ecsq || p.lanes != ECSQ_LANES) {
            return Err(bad(format!("params version 2 is ECSQ with {ECSQ_LANES} lanes only")));
        }
        p.check().map_err(bad)?;
        Ok(p)
    }

    fn check(&self) -> std::result::Result<(), String> {
        match self.kind {
            NraKind::Ssf | NraKind::SsfGroup => {
                if !(1..=8).contains(&self.bits) {
                    return Err(format!("code width {} out of 1..=8", self.bits));
                }
                if self.table == TABLE_DOT {
                    if self.kind != NraKind::SsfGroup || !(4..=5).contains(&self.bits) || self.group != 32 {
                        return Err("the dot trellis (table 5) is SSFG with 4 or 5 bits and groups of 32".into());
                    }
                } else if self.table > 3 {
                    return Err(format!("unknown state table {}", self.table));
                }
                if self.kind == NraKind::SsfGroup && (self.group == 0 || !self.group.is_multiple_of(32)) {
                    return Err(format!("modifier group {} must be a positive multiple of 32", self.group));
                }
                if self.kind == NraKind::Ssf && self.group != 0 {
                    return Err("SSF has no modifier group".into());
                }
                if self.row_block != 0 {
                    return Err("row_block is ECSQ-only".into());
                }
            }
            NraKind::Sbe => {
                if !(1..=8).contains(&self.bits) {
                    return Err(format!("planes {} out of 1..=8", self.bits));
                }
                if self.table != 0 || self.group != 0 || self.row_block != 0 {
                    return Err("SBE takes no table / group / row_block".into());
                }
            }
            NraKind::Ecsq => {
                if self.bits != 8 || self.table != 0 || self.group != 0 || self.row_block == 0 {
                    return Err("ECSQ needs bits 8, table 0, group 0, row_block >= 1".into());
                }
            }
        }
        Ok(())
    }

    /// True for the dot trellis (see [`TABLE_DOT`]).
    pub fn is_dot(&self) -> bool {
        self.kind == NraKind::SsfGroup && self.table == TABLE_DOT
    }

    /// Levels of the state map (SSF/SSFG).
    pub fn levels(&self) -> usize {
        1usize << self.bits
    }

    pub fn ecsq_blocks(&self, rows: u64) -> u64 {
        rows.div_ceil(self.row_block as u64)
    }

    pub fn layout(&self, shape: &[u64]) -> Result<NraLayout> {
        let bad = |d: String| FormatError::invalid("nra layout", d);
        let (&cols, lead) = shape.split_last().ok_or_else(|| bad("rank-0 tensors cannot be NRA-encoded".into()))?;
        let rows = checked_numel(lead).ok_or_else(|| bad("shape overflow".into()))?;
        if rows == 0 || cols == 0 {
            return Err(bad("empty tensor".into()));
        }
        if !cols.is_multiple_of(32) {
            return Err(bad(format!("last dim {cols} must be a multiple of 32")));
        }
        let b = self.bits as u64;
        let (code_bytes, mut mod_bytes, scale_bytes, mut table_bytes) = match self.kind {
            NraKind::Ssf | NraKind::SsfGroup => (rows * (cols * b).div_ceil(32) * 4, 0, 2 * (rows + cols), 0),
            NraKind::Sbe => (b * rows * (cols / 32) * 4, 0, 2 * (rows * b + cols), 0),
            NraKind::Ecsq if self.lanes != 0 => {
                // ECSQ-IL: variable table; the layout minimum is the 8-byte header + offsets + scales
                let fixed = 8 + 8 * (self.ecsq_blocks(rows) + 1) + 2 * (rows + cols);
                return Ok(NraLayout { rows, cols, code_bytes: 0, mod_bytes: 0, scale_bytes: 2 * (rows + cols), table_bytes: 0, total: fixed });
            }
            NraKind::Ecsq => {
                let hdr = ecsq_header_bytes(self.ecsq_blocks(rows));
                let fixed = (hdr + 2 * (rows + cols)).div_ceil(8) * 8;
                return Ok(NraLayout { rows, cols, code_bytes: 0, mod_bytes: 0, scale_bytes: 2 * (rows + cols), table_bytes: 0, total: fixed });
            }
        };
        if self.kind == NraKind::SsfGroup {
            if !cols.is_multiple_of(self.group as u64) {
                return Err(bad(format!("last dim {cols} not divisible by modifier group {}", self.group)));
            }
            mod_bytes = rows * (cols / self.group as u64).div_ceil(8) * 4;
        }
        if self.kind != NraKind::Sbe && self.table == 0 {
            table_bytes = 2 * (self.levels() as u64 / 2);
        }
        let total = (code_bytes + mod_bytes + scale_bytes + table_bytes).div_ceil(4) * 4;
        Ok(NraLayout { rows, cols, code_bytes, mod_bytes, scale_bytes, table_bytes, total })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_roundtrip_and_layout() {
        let p = NraParams { kind: NraKind::SsfGroup, bits: 3, table: 1, group: 128, row_block: 0, lanes: 0 };
        assert_eq!(NraParams::decode(&p.encode()).unwrap(), p);
        let l = p.layout(&[64, 256]).unwrap();
        assert_eq!(l.code_bytes, 64 * 24 * 4);
        assert_eq!(l.mod_bytes, 64 * 4);
        assert_eq!(l.scale_bytes, 2 * (64 + 256));
        let e = NraParams { kind: NraKind::Ecsq, bits: 8, table: 0, group: 0, row_block: 16, lanes: 0 };
        let il = NraParams { lanes: 32, ..e };
        assert_eq!(il.encode()[0], 2);
        assert_eq!(NraParams::decode(&il.encode()).unwrap(), il);
        assert_eq!(e.encode()[0], 1, "v1 ECSQ keeps params version 1");
        assert_eq!(NraParams::decode(&e.encode()).unwrap(), e);
        assert!(NraParams::decode(&[1, 9, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
        assert!(p.layout(&[4, 100]).is_err());
    }
}
