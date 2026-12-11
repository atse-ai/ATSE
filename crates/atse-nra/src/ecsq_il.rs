//! ECSQ-IL: interleaved-lane rANS for ECSQ states (params version 2; docs/formats/ECSQ_IL.md).
//!
//! One static frequency table per tensor (12-bit precision, the normalization of
//! `atse_nf::rans`). Each row block of `row_block` rows is coded as `LANES` = 32
//! independent rANS lanes: element e of the block (row-major) belongs to lane e % 32
//! and is that lane's (e / 32)-th symbol. A lane's stream is
//! `[final state u32]` (in the block header) + bytes read forward, exactly the
//! single-stream coder of `atse_nf::rans` applied to the lane's symbol sequence.
//!
//! Block layout: `[state u32 × 32][byte length u32 × 32][lane 0 bytes][lane 1 bytes]…`.
//! Partial final blocks and lane counts that differ by one are handled by the
//! element → lane rule; nothing is padded.

use crate::{invalid, NraError, Result};

pub const LANES: usize = 32;
pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS;
pub const RANS_L: u32 = 1 << 23;

/// Shared per-tensor model: present symbols with their 12-bit frequencies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    pub table: Vec<(u8, u16)>,
    pub freq: [u32; 256],
    pub cum: [u32; 257],
}

impl Model {
    pub fn from_symbols(sym: &[u8]) -> Model {
        let mut counts = [0u64; 256];
        for &s in sym {
            counts[s as usize] += 1;
        }
        let freq = atse_nf::rans::normalize(&counts);
        let table = (0..256).filter(|&s| freq[s] > 0).map(|s| (s as u8, freq[s] as u16)).collect();
        Model::from_table(table).expect("normalized table is valid")
    }

    pub fn from_table(table: Vec<(u8, u16)>) -> Result<Model> {
        let mut freq = [0u32; 256];
        for &(s, f) in &table {
            if freq[s as usize] != 0 || f == 0 {
                return invalid("ECSQ-IL table: duplicate or zero-frequency symbol");
            }
            freq[s as usize] = f as u32;
        }
        let mut cum = [0u32; 257];
        for i in 0..256 {
            cum[i + 1] = cum[i] + freq[i];
        }
        if !table.is_empty() && cum[256] != PROB_SCALE {
            return invalid("ECSQ-IL table: frequencies do not sum to 4096");
        }
        if freq[0] != 0 {
            return invalid("ECSQ-IL table: symbol 0 (state -128) is not allowed");
        }
        Ok(Model { table, freq, cum })
    }

    pub fn slots(&self) -> Vec<u8> {
        let mut slot = vec![0u8; PROB_SCALE as usize];
        for s in 0..256 {
            for x in self.cum[s]..self.cum[s + 1] {
                slot[x as usize] = s as u8;
            }
        }
        slot
    }
}

/// Number of symbols of lane `l` in a block of `n` symbols.
#[inline]
pub fn lane_count(n: usize, l: usize) -> usize {
    if n > l { (n - l).div_ceil(LANES) } else { 0 }
}

/// Encode one block's symbols (row-major) into `out`.
pub fn encode_block(m: &Model, sym: &[u8], out: &mut Vec<u8>) {
    let n = sym.len();
    let mut states = [0u32; LANES];
    let mut lanes: Vec<Vec<u8>> = vec![Vec::new(); LANES];
    for l in 0..LANES {
        let mut st = RANS_L;
        let mut rev = Vec::with_capacity(lane_count(n, l) / 2 + 4);
        let cnt = lane_count(n, l);
        for t in (0..cnt).rev() {
            let s = sym[t * LANES + l] as usize;
            let (f, c) = (m.freq[s], m.cum[s]);
            let x_max = ((RANS_L >> PROB_BITS) << 8) * f;
            while st >= x_max {
                rev.push(st as u8);
                st >>= 8;
            }
            st = ((st / f) << PROB_BITS) + (st % f) + c;
        }
        states[l] = st;
        rev.reverse();
        lanes[l] = rev;
    }
    for s in states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for l in &lanes {
        out.extend_from_slice(&(l.len() as u32).to_le_bytes());
    }
    for l in &lanes {
        out.extend_from_slice(l);
    }
}

/// Decode one block of `n` symbols. Lanes are independent: this loop is the
/// reference for the GPU (one thread per lane).
pub fn decode_block(m: &Model, slot: &[u8], block: &[u8], n: usize, out: &mut [u8]) -> Result<()> {
    let hdr = 8 * LANES;
    if block.len() < hdr || out.len() < n {
        return invalid("ECSQ-IL block shorter than its lane header");
    }
    let word = |i: usize| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
    let mut start = hdr;
    for l in 0..LANES {
        let len = word(LANES + l) as usize;
        let end = start.checked_add(len).filter(|&e| e <= block.len())
            .ok_or_else(|| NraError::Invalid(format!("ECSQ-IL lane {l} exceeds the block")))?;
        let bytes = &block[start..end];
        let mut p = 0usize;
        let mut st = word(l);
        for t in 0..lane_count(n, l) {
            let x = st & (PROB_SCALE - 1);
            let s = slot[x as usize] as usize;
            if m.freq[s] == 0 {
                return invalid("ECSQ-IL: slot maps to an absent symbol");
            }
            out[t * LANES + l] = s as u8;
            st = m.freq[s] * (st >> PROB_BITS) + x - m.cum[s];
            while st < RANS_L {
                let b = *bytes.get(p).ok_or_else(|| NraError::Invalid(format!("ECSQ-IL lane {l} truncated")))?;
                st = (st << 8) | b as u32;
                p += 1;
            }
        }
        if st != RANS_L || p != len {
            return invalid(format!("ECSQ-IL lane {l}: final state / length mismatch"));
        }
        start = end;
    }
    if start != block.len() {
        return invalid("ECSQ-IL block has trailing bytes");
    }
    Ok(())
}
