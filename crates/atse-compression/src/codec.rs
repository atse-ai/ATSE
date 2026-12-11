//! Lossless block codecs. Every codec reproduces the raw bytes exactly; a
//! decoded block whose size differs from the recorded `raw_size` is treated
//! as corruption.

use atse_core::DType;
use atse_format::Codec;
use atse_nf::exact::FloatKind;

use crate::{CompressionError, Result};

/// What a codec needs to know about the elements of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Elem {
    /// Element size in bytes (byte shuffling).
    pub size: usize,
    /// Float layout, for field-aware codecs (ExpRans). None = opaque bytes.
    pub float: Option<FloatKind>,
}

impl Elem {
    /// Opaque bytes (e.g. quantized payloads).
    pub const BYTES: Elem = Elem { size: 1, float: None };

    pub fn for_dtype(d: DType) -> Elem {
        let float = match d {
            DType::BF16 => Some(FloatKind::Bf16),
            DType::F16 => Some(FloatKind::F16),
            DType::F32 => Some(FloatKind::F32),
            _ => None,
        };
        Elem { size: d.size_bytes(), float }
    }
}

pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Byte-plane shuffle: `out[k * n + i] = data[i * elem + k]`.
pub fn shuffle(data: &[u8], elem: usize) -> Vec<u8> {
    debug_assert!(elem > 0 && data.len().is_multiple_of(elem));
    let n = data.len() / elem;
    let mut out = vec![0u8; data.len()];
    for (i, chunk) in data.chunks_exact(elem).enumerate() {
        for (k, &b) in chunk.iter().enumerate() {
            out[k * n + i] = b;
        }
    }
    out
}

/// Inverse of [`shuffle`], writing into `out`.
pub fn unshuffle_into(data: &[u8], elem: usize, out: &mut [u8]) {
    debug_assert_eq!(data.len(), out.len());
    let n = data.len() / elem;
    for (i, chunk) in out.chunks_exact_mut(elem).enumerate() {
        for (k, b) in chunk.iter_mut().enumerate() {
            *b = data[k * n + i];
        }
    }
}

/// Encode `raw` with `codec`.
pub fn compress(codec: Codec, raw: &[u8], elem: Elem, zstd_level: i32) -> Result<Vec<u8>> {
    let size = elem.size;
    match codec {
        Codec::Raw => Ok(raw.to_vec()),
        Codec::Zstd => zstd::bulk::compress(raw, zstd_level)
            .map_err(|e| CompressionError::Unsupported(format!("zstd: {e}"))),
        Codec::Lz4 => Ok(lz4_flex::block::compress_prepend_size(raw)),
        Codec::ShuffleZstd => {
            if size < 2 || !raw.len().is_multiple_of(size) {
                return Err(CompressionError::Unsupported(format!("shuffle needs element size >= 2 dividing {}", raw.len())));
            }
            zstd::bulk::compress(&shuffle(raw, size), zstd_level)
                .map_err(|e| CompressionError::Unsupported(format!("zstd: {e}")))
        }
        Codec::ExpRans => {
            let kind = elem.float.ok_or_else(|| CompressionError::Unsupported("exp-rans needs a float dtype".into()))?;
            atse_nf::exact::encode_block(kind, raw).map_err(|e| CompressionError::Unsupported(e.to_string()))
        }
    }
}

/// Decode `stored` into `out`, which must be exactly the block's raw size.
pub fn decompress_into(codec: Codec, stored: &[u8], elem: Elem, out: &mut [u8]) -> Result<()> {
    let size = elem.size;
    let corrupt = |codec: &'static str, d: String| CompressionError::Corrupt { codec, detail: d };
    match codec {
        Codec::Raw => {
            if stored.len() != out.len() {
                return Err(corrupt("raw", format!("{} stored bytes for {} raw", stored.len(), out.len())));
            }
            out.copy_from_slice(stored);
        }
        Codec::Zstd => {
            let n = zstd::bulk::decompress_to_buffer(stored, out).map_err(|e| corrupt("zstd", e.to_string()))?;
            if n != out.len() {
                return Err(corrupt("zstd", format!("decoded {n} bytes, expected {}", out.len())));
            }
        }
        Codec::Lz4 => {
            if stored.len() < 4 {
                return Err(corrupt("lz4", "missing size prefix".into()));
            }
            let declared = u32::from_le_bytes(stored[..4].try_into().unwrap()) as usize;
            if declared != out.len() {
                return Err(corrupt("lz4", format!("declares {declared} bytes, expected {}", out.len())));
            }
            let n = lz4_flex::block::decompress_into(&stored[4..], out).map_err(|e| corrupt("lz4", e.to_string()))?;
            if n != out.len() {
                return Err(corrupt("lz4", format!("decoded {n} bytes, expected {}", out.len())));
            }
        }
        Codec::ShuffleZstd => {
            let mut tmp = vec![0u8; out.len()];
            let n = zstd::bulk::decompress_to_buffer(stored, &mut tmp).map_err(|e| corrupt("shuffle-zstd", e.to_string()))?;
            if n != out.len() || size < 2 || n % size != 0 {
                return Err(corrupt("shuffle-zstd", format!("decoded {n} bytes, expected {}", out.len())));
            }
            unshuffle_into(&tmp, size, out);
        }
        Codec::ExpRans => {
            let kind = elem.float.ok_or_else(|| corrupt("exp-rans", "tensor is not a float dtype".into()))?;
            atse_nf::exact::decode_block(kind, stored, out).map_err(|e| corrupt("exp-rans", e.to_string()))?;
        }
    }
    Ok(())
}

/// Codec selection policy used by the writer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CodecPolicy {
    /// Always store raw (zero-copy reads).
    Raw,
    /// Always use this codec.
    Fixed(Codec),
    /// Try `codec` per block; keep it only if it saves at least
    /// `min_saving` (fraction, e.g. 0.05 = 5%), otherwise store raw.
    Adaptive { codec: Codec, min_saving: f64 },
}

impl CodecPolicy {
    /// Compress one block according to the policy; returns the codec actually
    /// used and the stored bytes (`None` = store `raw` unchanged).
    pub fn apply(&self, raw: &[u8], elem: Elem, zstd_level: i32) -> Result<(Codec, Option<Vec<u8>>)> {
        // Codecs that need a property the data lacks fall back to plain zstd.
        let codec_for = |c: Codec| match c {
            Codec::ShuffleZstd if elem.size < 2 => Codec::Zstd,
            Codec::ExpRans if elem.float.is_none() => Codec::Zstd,
            c => c,
        };
        match *self {
            CodecPolicy::Raw | CodecPolicy::Fixed(Codec::Raw) => Ok((Codec::Raw, None)),
            CodecPolicy::Fixed(c) => {
                let c = codec_for(c);
                Ok((c, Some(compress(c, raw, elem, zstd_level)?)))
            }
            CodecPolicy::Adaptive { codec, min_saving } => {
                let c = codec_for(codec);
                if c == Codec::Raw {
                    return Ok((Codec::Raw, None));
                }
                let enc = compress(c, raw, elem, zstd_level)?;
                if (enc.len() as f64) <= raw.len() as f64 * (1.0 - min_saving) {
                    Ok((c, Some(enc)))
                } else {
                    Ok((Codec::Raw, None))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F2: Elem = Elem { size: 2, float: Some(FloatKind::Bf16) };

    fn bf16_like(n: usize) -> Vec<u8> {
        // Small-magnitude values: high bytes (sign/exponent) are very redundant.
        let mut x = 12345u32;
        (0..n)
            .flat_map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                [(x >> 24) as u8, 0x3C | ((x >> 7) & 1) as u8]
            })
            .collect()
    }

    #[test]
    fn all_codecs_roundtrip() {
        let data = bf16_like(10_000);
        for c in [Codec::Raw, Codec::Zstd, Codec::Lz4, Codec::ShuffleZstd, Codec::ExpRans] {
            let enc = compress(c, &data, F2, 3).unwrap();
            let mut out = vec![0u8; data.len()];
            decompress_into(c, &enc, F2, &mut out).unwrap();
            assert_eq!(out, data, "{c:?}");
        }
        assert_eq!(shuffle(&[1, 2, 3, 4, 5, 6], 2), [1, 3, 5, 2, 4, 6]);
    }

    #[test]
    fn shuffle_helps_on_float_like_data() {
        let data = bf16_like(100_000);
        let z = compress(Codec::Zstd, &data, F2, 3).unwrap().len();
        let sz = compress(Codec::ShuffleZstd, &data, F2, 3).unwrap().len();
        assert!(sz < z, "shuffle {sz} should beat plain {z}");
    }

    #[test]
    fn corruption_and_size_mismatch_detected() {
        let data = bf16_like(4096);
        for c in [Codec::Zstd, Codec::Lz4, Codec::ShuffleZstd, Codec::ExpRans] {
            let mut enc = compress(c, &data, F2, 3).unwrap();
            let mut short = vec![0u8; data.len() - 2];
            assert!(decompress_into(c, &enc, F2, &mut short).is_err(), "{c:?} wrong size accepted");
            let mid = enc.len() / 2;
            enc[mid] ^= 0xFF;
            enc.truncate(enc.len() - 3);
            let mut out = vec![0u8; data.len()];
            let r = decompress_into(c, &enc, F2, &mut out);
            assert!(r.is_err() || out != data, "{c:?} corruption silently produced original data");
        }
    }

    #[test]
    fn adaptive_policy_falls_back_to_raw() {
        let mut x = 1u64;
        let noise: Vec<u8> = (0..65536).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
        let p = CodecPolicy::Adaptive { codec: Codec::ShuffleZstd, min_saving: 0.05 };
        assert_eq!(p.apply(&noise, F2, 3).unwrap().0, Codec::Raw);
        assert_eq!(p.apply(&vec![0u8; 65536], F2, 3).unwrap().0, Codec::ShuffleZstd);
        assert_eq!(p.apply(&vec![0u8; 65536], Elem::BYTES, 3).unwrap().0, Codec::Zstd, "u8 tensors cannot shuffle");
    }
}
