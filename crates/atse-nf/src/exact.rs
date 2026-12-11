//! ATSE-NF Exact (experimental): lossless floating-point tensor coding.
//!
//! E1 measured that only the exponent field of BF16 weights is redundant
//! (≈ 2.6 of 8 bits); sign and mantissa are incompressible and contexts
//! (neighbours, rows, columns) gain less than their table cost. The codec
//! therefore:
//! - splits each element into an exponent symbol (entropy-coded with
//!   per-block static rANS) and the remaining bits (stored raw, packed);
//! - codes fixed-size blocks independently (random / partial access);
//! - falls back to storing the block verbatim when coding would not shrink it.
//!
//! Block layout: `[mode: u8]` then either raw bytes (mode 0) or
//! `[rANS exponent stream][raw remainder bytes]` (mode 1).
//! Exactness is verified by tests; nothing is ever approximated.

use crate::rans;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatKind {
    /// 1 sign, 8 exponent, 7 mantissa: exponent symbol + 1 raw byte (sign | mantissa).
    Bf16,
    /// 1 sign, 5 exponent, 10 mantissa: 5-bit exponent symbol + 11 raw bits (stored as 2 bytes).
    F16,
    /// 1 sign, 8 exponent, 23 mantissa: exponent symbol + 3 raw bytes.
    F32,
}

impl FloatKind {
    pub fn elem_bytes(self) -> usize {
        match self {
            FloatKind::Bf16 | FloatKind::F16 => 2,
            FloatKind::F32 => 4,
        }
    }
    fn raw_bytes(self) -> usize {
        match self {
            FloatKind::Bf16 => 1,
            FloatKind::F16 => 2,
            FloatKind::F32 => 3,
        }
    }
    #[inline]
    fn split(self, e: &[u8]) -> (u8, [u8; 3]) {
        match self {
            FloatKind::Bf16 => {
                let v = u16::from_le_bytes([e[0], e[1]]);
                (((v >> 7) & 0xFF) as u8, [((v >> 8) & 0x80) as u8 | (v & 0x7F) as u8, 0, 0])
            }
            FloatKind::F16 => {
                let v = u16::from_le_bytes([e[0], e[1]]);
                let rest = (v & 0x3FF) | ((v >> 15) << 10); // 11 bits
                (((v >> 10) & 0x1F) as u8, [rest as u8, (rest >> 8) as u8, 0])
            }
            FloatKind::F32 => {
                let v = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                let rest = (v & 0x7F_FFFF) | ((v >> 31) << 23); // 24 bits
                (((v >> 23) & 0xFF) as u8, [rest as u8, (rest >> 8) as u8, (rest >> 16) as u8])
            }
        }
    }
    #[inline]
    fn join(self, exp: u8, r: &[u8], out: &mut [u8]) {
        match self {
            FloatKind::Bf16 => {
                let v = ((r[0] as u16 & 0x80) << 8) | ((exp as u16) << 7) | (r[0] as u16 & 0x7F);
                out.copy_from_slice(&v.to_le_bytes());
            }
            FloatKind::F16 => {
                let rest = r[0] as u16 | ((r[1] as u16) << 8);
                let v = ((rest >> 10) << 15) | ((exp as u16 & 0x1F) << 10) | (rest & 0x3FF);
                out.copy_from_slice(&v.to_le_bytes());
            }
            FloatKind::F32 => {
                let rest = r[0] as u32 | ((r[1] as u32) << 8) | ((r[2] as u32) << 16);
                let v = ((rest >> 23) << 31) | ((exp as u32) << 23) | (rest & 0x7F_FFFF);
                out.copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExactError {
    #[error("input length {0} is not a multiple of the element size")]
    Length(usize),
    #[error(transparent)]
    Rans(#[from] rans::RansError),
    #[error("corrupt block: {0}")]
    Corrupt(&'static str),
}

/// Encode one block of little-endian elements.
pub fn encode_block(kind: FloatKind, data: &[u8]) -> Result<Vec<u8>, ExactError> {
    let es = kind.elem_bytes();
    if !data.len().is_multiple_of(es) {
        return Err(ExactError::Length(data.len()));
    }
    let n = data.len() / es;
    let rb = kind.raw_bytes();
    let mut exps = Vec::with_capacity(n);
    let mut raw = Vec::with_capacity(n * rb);
    let mut bits = BitWriter::default();
    for e in data.chunks_exact(es) {
        let (x, r) = kind.split(e);
        exps.push(x);
        if kind == FloatKind::F16 {
            bits.put(r[0] as u32 | ((r[1] as u32) << 8), 11);
        } else {
            raw.extend_from_slice(&r[..rb]);
        }
    }
    if kind == FloatKind::F16 {
        raw = bits.finish();
    }
    let mut out = vec![1u8];
    rans::encode(&exps, &mut out);
    out.extend_from_slice(&raw);
    if out.len() > data.len() {
        // Coding does not help (e.g. random data): store verbatim.
        let mut v = Vec::with_capacity(data.len() + 1);
        v.push(0);
        v.extend_from_slice(data);
        return Ok(v);
    }
    Ok(out)
}

/// Decode one block into `out` (which must have the original byte length).
pub fn decode_block(kind: FloatKind, block: &[u8], out: &mut [u8]) -> Result<(), ExactError> {
    let es = kind.elem_bytes();
    if !out.len().is_multiple_of(es) {
        return Err(ExactError::Length(out.len()));
    }
    let n = out.len() / es;
    match block.first() {
        Some(0) => {
            if block.len() != out.len() + 1 {
                return Err(ExactError::Corrupt("raw block size"));
            }
            out.copy_from_slice(&block[1..]);
            Ok(())
        }
        Some(1) => {
            let mut exps = vec![0u8; n];
            let used = rans::decode(&block[1..], &mut exps)?;
            let raw = &block[1 + used..];
            if kind == FloatKind::F16 {
                if raw.len() != (n * 11).div_ceil(8) {
                    return Err(ExactError::Corrupt("remainder size"));
                }
                let mut br = BitReader { buf: raw, pos: 0 };
                for (i, o) in out.chunks_exact_mut(es).enumerate() {
                    let r = br.get(11);
                    kind.join(exps[i], &[r as u8, (r >> 8) as u8], o);
                }
                return Ok(());
            }
            let rb = kind.raw_bytes();
            if raw.len() != n * rb {
                return Err(ExactError::Corrupt("remainder size"));
            }
            for (i, o) in out.chunks_exact_mut(es).enumerate() {
                kind.join(exps[i], &raw[i * rb..(i + 1) * rb], o);
            }
            Ok(())
        }
        _ => Err(ExactError::Corrupt("unknown block mode")),
    }
}

/// LSB-first bit packing (used for the 11-bit FP16 remainder).
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, bits: u32) {
        self.acc |= (v as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize, // bit position
}

impl BitReader<'_> {
    fn get(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..bits {
            let p = self.pos + i as usize;
            v |= (((self.buf[p / 8] >> (p % 8)) & 1) as u32) << i;
        }
        self.pos += bits as usize;
        v
    }
}

/// Encode a whole tensor in independent blocks of `block_elems` elements.
pub fn encode_tensor(kind: FloatKind, data: &[u8], block_elems: usize) -> Result<Vec<Vec<u8>>, ExactError> {
    let es = kind.elem_bytes();
    if !data.len().is_multiple_of(es) {
        return Err(ExactError::Length(data.len()));
    }
    data.chunks(block_elems * es).map(|b| encode_block(kind, b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    fn gaussianish(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                let mut s = 0.0;
                for _ in 0..4 {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    s += x as f32 / u32::MAX as f32 - 0.5;
                }
                s * 0.03
            })
            .collect()
    }

    fn check(kind: FloatKind, data: &[u8]) -> usize {
        let blocks = encode_tensor(kind, data, 4096).unwrap();
        let mut back = vec![0u8; data.len()];
        let es = kind.elem_bytes();
        for (i, b) in blocks.iter().enumerate() {
            let start = i * 4096 * es;
            let end = (start + 4096 * es).min(data.len());
            decode_block(kind, b, &mut back[start..end]).unwrap();
        }
        assert_eq!(back, data, "{kind:?} not exact");
        blocks.iter().map(Vec::len).sum()
    }

    #[test]
    fn exact_for_all_float_kinds_including_specials() {
        let mut v = gaussianish(20_000, 3);
        v.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE / 3.0, f32::MAX, -1e-40]);
        let b: Vec<u8> = v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect();
        let h: Vec<u8> = v.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect();
        let f: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        // NaN payloads too: inject arbitrary NaN bit patterns.
        let mut f = f;
        f.extend_from_slice(&0x7FC1_2345u32.to_le_bytes());
        let nb = check(FloatKind::Bf16, &b);
        let nh = check(FloatKind::F16, &h);
        let nf = check(FloatKind::F32, &f);
        assert!(nb < b.len() * 7 / 10, "bf16 {nb} vs {}", b.len());
        assert!(nh < h.len(), "f16 should shrink a little");
        assert!(nf < f.len());
    }

    #[test]
    fn incompressible_input_falls_back_to_raw() {
        let mut x = 99u64;
        let noise: Vec<u8> = (0..16384).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
        let blocks = encode_tensor(FloatKind::Bf16, &noise, 4096).unwrap();
        assert!(blocks.iter().all(|b| b[0] == 0 && b.len() == 8193));
        assert_eq!(blocks.len(), 2);
        assert_eq!(check(FloatKind::Bf16, &noise), noise.len() + 2, "two blocks, one mode byte each");
        assert!(encode_block(FloatKind::Bf16, &[1, 2, 3]).is_err());
        let mut out = [0u8; 4];
        assert!(decode_block(FloatKind::Bf16, &[7, 1, 2], &mut out).is_err());
    }
}
