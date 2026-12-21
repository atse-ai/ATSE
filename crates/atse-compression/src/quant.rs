//! Group-wise affine round-to-nearest (RTN) quantization.
//!
//! Layout and reconstruction formulas: `atse_format::quant` / FORMAT_SPEC §4.5.
//! This is the well-known baseline used by GGUF `Q8_0`/`Q4_1`-style and
//! GPTQ/AWQ "RTN g128" schemes; calibration-based methods (GPTQ, AWQ) can be
//! added later as alternative *producers* of the same payload layout.
//!
//! Quantization is lossy. [`quantize`] always returns [`ErrorStats`] so
//! callers can record the numerical error per tensor.

use atse_core::DType;
use atse_format::{QuantLayout, QuantParams};
use half::{bf16, f16};

use crate::{default_threads, CompressionError, Result};

/// Numerical error of a reconstruction against the original values.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ErrorStats {
    pub numel: u64,
    pub mse: f64,
    pub max_abs: f64,
    /// ‖x̂ − x‖ / ‖x‖ (0 for an all-zero tensor reconstructed exactly).
    pub rel_l2: f64,
    /// cos(x, x̂); 1 for identical directions.
    pub cosine: f64,
}

#[derive(Default, Clone, Copy)]
struct Acc {
    n: u64,
    se: f64,
    max: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}

impl Acc {
    fn add(&mut self, x: f32, y: f32) {
        let (x, y) = (x as f64, y as f64);
        let e = y - x;
        self.n += 1;
        self.se += e * e;
        self.max = self.max.max(e.abs());
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }
    fn merge(&mut self, o: &Acc) {
        self.n += o.n;
        self.se += o.se;
        self.max = self.max.max(o.max);
        self.xx += o.xx;
        self.yy += o.yy;
        self.xy += o.xy;
    }
    fn finish(&self) -> ErrorStats {
        let rel = if self.xx > 0.0 { (self.se / self.xx).sqrt() } else if self.se == 0.0 { 0.0 } else { f64::INFINITY };
        let cos = if self.xx > 0.0 && self.yy > 0.0 { (self.xy / (self.xx.sqrt() * self.yy.sqrt())).clamp(-1.0, 1.0) } else if self.se == 0.0 { 1.0 } else { 0.0 };
        ErrorStats { numel: self.n, mse: if self.n > 0 { self.se / self.n as f64 } else { 0.0 }, max_abs: self.max, rel_l2: rel, cosine: cos }
    }
}

/// Decode little-endian float elements of `dtype` into f32.
pub fn to_f32(dtype: DType, raw: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        DType::F32 => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        DType::F16 => raw.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        DType::BF16 => raw.as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes(*c).to_f32()).collect(),
        d => return Err(CompressionError::Unsupported(format!("dtype {d} is not a float type"))),
    })
}

/// Encode f32 values as little-endian `dtype` bytes (round-to-nearest-even).
pub fn from_f32(dtype: DType, v: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(v.len() * dtype.size_bytes());
    match dtype {
        DType::F32 => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        DType::F16 => v.iter().for_each(|x| out.extend_from_slice(&f16::from_f32(*x).to_le_bytes())),
        DType::BF16 => v.iter().for_each(|x| out.extend_from_slice(&bf16::from_f32(*x).to_le_bytes())),
        d => return Err(CompressionError::Unsupported(format!("dtype {d} is not a float type"))),
    }
    Ok(out)
}

/// Quantize one group; returns (scale, min) as stored (f16) and writes codes.
#[inline]
fn quant_group(x: &[f32], bits: u8, symmetric: bool, codes: &mut [u8]) -> (f16, f16) {
    let qmax_u = ((1u32 << bits) - 1) as f32; // 255 or 15
    if symmetric {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let levels = match bits { 8 => 127.0, 6 => 31.0, 5 => 15.0, _ => 7.0 };
        let s16 = f16::from_f32(amax / levels);
        let s = s16.to_f32();
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (c, &v) in codes.iter_mut().zip(x) {
            let q = (v * inv).round().clamp(-levels, levels);
            *c = match bits { 8 => (q as i8) as u8, 6 => (q as i32 + 32) as u8, 5 => (q as i32 + 16) as u8, _ => (q as i32 + 8) as u8 };
        }
        (s16, f16::ZERO)
    } else {
        let (mn, mx) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let m16 = f16::from_f32(mn);
        let m = m16.to_f32();
        // Cover [m, mx] even after rounding the minimum to f16.
        let s16 = f16::from_f32((mx - m).max(0.0) / qmax_u);
        let s = s16.to_f32();
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (c, &v) in codes.iter_mut().zip(x) {
            *c = ((v - m) * inv).round().clamp(0.0, qmax_u) as u8;
        }
        (s16, m16)
    }
}

#[inline]
fn dequant_code(c: u8, bits: u8, symmetric: bool, s: f32, m: f32) -> f32 {
    match (bits, symmetric) {
        (8, true) => (c as i8) as f32 * s,
        (4, true) => (c as i32 - 8) as f32 * s,
        (6, true) => (c as i32 - 32) as f32 * s,
        (5, true) => (c as i32 - 16) as f32 * s,
        _ => c as f32 * s + m,
    }
}

/// Result of quantizing one tensor.
pub struct Quantized {
    pub params: QuantParams,
    pub layout: QuantLayout,
    pub payload: Vec<u8>,
    pub error: ErrorStats,
}

/// Quantize a dense float tensor. Fails (so callers can keep it dense) if the
/// shape does not fit the group size, the dtype is not float, or values are
/// non-finite / exceed the f16 scale range.
pub fn quantize(dtype: DType, shape: &[u64], raw: &[u8], params: QuantParams) -> Result<Quantized> {
    let layout = params.layout(shape).map_err(|e| CompressionError::Quantize(e.to_string()))?;
    let x = to_f32(dtype, raw)?;
    if x.len() as u64 != layout.rows * layout.cols {
        return Err(CompressionError::Quantize(format!("{} values for shape {shape:?}", x.len())));
    }
    if let Some(bad) = x.iter().find(|v| !v.is_finite()) {
        return Err(CompressionError::Quantize(format!("non-finite value {bad}")));
    }
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if amax / 7.0 > f16::MAX.to_f32() || amax > f16::MAX.to_f32() {
        return Err(CompressionError::Quantize(format!("magnitude {amax} exceeds f16 scale range")));
    }

    let (rows, cols, g, gpr) = (layout.rows as usize, layout.cols as usize, layout.group as usize, layout.groups_per_row as usize);
    let bits = params.bits;
    let sym = params.symmetric;
    let q_row = match bits { 8 => cols, 6 => cols / 4 * 3, 5 => cols / 8 * 5, _ => cols / 2 };
    let mut q = vec![0u8; layout.q_bytes as usize];
    let mut scales = vec![f16::ZERO; rows * gpr];
    let mut mins = vec![f16::ZERO; rows * gpr];

    let threads = default_threads().min(rows).max(1);
    let rows_per = rows.div_ceil(threads);
    let mut accs = vec![Acc::default(); threads];
    std::thread::scope(|scope| {
        let q_chunks = q.chunks_mut(rows_per * q_row);
        let s_chunks = scales.chunks_mut(rows_per * gpr);
        let m_chunks = mins.chunks_mut(rows_per * gpr);
        let x_chunks = x.chunks(rows_per * cols);
        for ((((qc, sc), mc), xc), acc) in q_chunks.zip(s_chunks).zip(m_chunks).zip(x_chunks).zip(accs.iter_mut()) {
            scope.spawn(move || {
                let mut codes = vec![0u8; g];
                for (r, xr) in xc.chunks_exact(cols).enumerate() {
                    for gi in 0..gpr {
                        let xs = &xr[gi * g..(gi + 1) * g];
                        let (s16, m16) = quant_group(xs, bits, sym, &mut codes);
                        sc[r * gpr + gi] = s16;
                        mc[r * gpr + gi] = m16;
                        let (s, m) = (s16.to_f32(), m16.to_f32());
                        for (c, &v) in codes.iter().zip(xs) {
                            acc.add(v, dequant_code(*c, bits, sym, s, m));
                        }
                        let qrow = &mut qc[r * q_row..(r + 1) * q_row];
                        if bits == 8 {
                            qrow[gi * g..(gi + 1) * g].copy_from_slice(&codes);
                        } else if bits == 6 {
                            for (j, c4) in codes.as_chunks::<4>().0.iter().enumerate() {
                                let v = c4[0] as u32 | (c4[1] as u32) << 6 | (c4[2] as u32) << 12 | (c4[3] as u32) << 18;
                                qrow[(gi * g / 4 + j) * 3..(gi * g / 4 + j) * 3 + 3].copy_from_slice(&v.to_le_bytes()[..3]);
                            }
                        } else if bits == 5 {
                            for (j, c32) in codes.as_chunks::<32>().0.iter().enumerate() {
                                let o = (gi * g / 32 + j) * 20;
                                let mut hi = 0u32;
                                for i in 0..16 {
                                    qrow[o + i] = (c32[i] & 15) | (c32[i + 16] & 15) << 4;
                                }
                                for (i, c) in c32.iter().enumerate() {
                                    hi |= ((*c as u32) >> 4) << i;
                                }
                                qrow[o + 16..o + 20].copy_from_slice(&hi.to_le_bytes());
                            }
                        } else {
                            for (j, pair) in codes.as_chunks::<2>().0.iter().enumerate() {
                                qrow[gi * g / 2 + j] = pair[0] | (pair[1] << 4);
                            }
                        }
                    }
                }
            });
        }
    });
    let mut total = Acc::default();
    accs.iter().for_each(|a| total.merge(a));

    let mut payload = q;
    payload.reserve((layout.scale_bytes + layout.min_bytes) as usize);
    scales.iter().for_each(|s| payload.extend_from_slice(&s.to_le_bytes()));
    if !sym {
        mins.iter().for_each(|m| payload.extend_from_slice(&m.to_le_bytes()));
    }
    debug_assert_eq!(payload.len() as u64, layout.total);
    Ok(Quantized { params, layout, payload, error: total.finish() })
}

/// Reconstruct f32 values from a quantized payload.
pub fn dequantize_f32(shape: &[u64], params: QuantParams, payload: &[u8]) -> Result<Vec<f32>> {
    if params.sub6 {
        let p = params.expand_sub6(shape, payload).map_err(|e| CompressionError::Corrupt { codec: "quant", detail: e.to_string() })?;
        return dequantize_f32(shape, params.plain(), &p);
    }
    let layout = params.layout(shape).map_err(|e| CompressionError::Quantize(e.to_string()))?;
    if payload.len() as u64 != layout.total {
        return Err(CompressionError::Corrupt { codec: "quant", detail: format!("payload {} bytes, expected {}", payload.len(), layout.total) });
    }
    let (rows, cols, g, gpr) = (layout.rows as usize, layout.cols as usize, layout.group as usize, layout.groups_per_row as usize);
    let (bits, sym) = (params.bits, params.symmetric);
    let q_row = match bits { 8 => cols, 6 => cols / 4 * 3, 5 => cols / 8 * 5, _ => cols / 2 };
    let q = &payload[..layout.q_bytes as usize];
    let read_f16 = |b: &[u8], i: usize| f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32();
    let sbytes = &payload[layout.q_bytes as usize..(layout.q_bytes + layout.scale_bytes) as usize];
    let mbytes = &payload[(layout.q_bytes + layout.scale_bytes) as usize..];

    let mut out = vec![0f32; rows * cols];
    let threads = default_threads().min(rows).max(1);
    let rows_per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ci, oc) in out.chunks_mut(rows_per * cols).enumerate() {
            scope.spawn(move || {
                for (rr, orow) in oc.chunks_exact_mut(cols).enumerate() {
                    let r = ci * rows_per + rr;
                    let qrow = &q[r * q_row..(r + 1) * q_row];
                    for gi in 0..gpr {
                        let s = read_f16(sbytes, r * gpr + gi);
                        if params.uneven {   // 12-21: sign + index of a level (atse_format::UNEVEN5)
                            for j in gi * g..(gi + 1) * g {
                                let (b, i) = (&qrow[(j / 32) * 20..(j / 32) * 20 + 20], j % 32);
                                let v = f32::from(atse_format::UNEVEN5[usize::from((b[i / 2] >> (4 * (i % 2))) & 15)]) * s;
                                orow[j] = if (b[16 + i / 8] >> (i % 8)) & 1 == 1 { -v } else { v };
                            }
                            continue;
                        }
                        let m = if sym { 0.0 } else { read_f16(mbytes, r * gpr + gi) };
                        for j in gi * g..(gi + 1) * g {
                            let c = match bits {
                                8 => qrow[j],
                                6 => {
                                    let b = &qrow[(j / 4) * 3..(j / 4) * 3 + 3];
                                    (((b[0] as u32 | (b[1] as u32) << 8 | (b[2] as u32) << 16) >> (6 * (j % 4))) & 63) as u8
                                }
                                5 => {
                                    let b = &qrow[(j / 32) * 20..(j / 32) * 20 + 20];
                                    let i = j % 32;
                                    let hi = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
                                    ((b[i % 16] >> (4 * (i / 16))) & 15) | (((hi >> i) & 1) as u8) << 4
                                }
                                _ => (qrow[j / 2] >> ((j & 1) * 4)) & 0x0F,
                            };
                            orow[j] = dequant_code(c, bits, sym, s, m);
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

/// Reconstruct the tensor in its logical dtype (little-endian bytes).
pub fn dequantize(dtype: DType, shape: &[u64], params: QuantParams, payload: &[u8]) -> Result<Vec<u8>> {
    from_f32(dtype, &dequantize_f32(shape, params, payload)?)
}

/// Error statistics of `approx` against `orig` (both f32).
pub fn error_stats(orig: &[f32], approx: &[f32]) -> ErrorStats {
    let mut a = Acc::default();
    orig.iter().zip(approx).for_each(|(&x, &y)| a.add(x, y));
    a.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize, seed: u32) -> Vec<f32> {
        // Roughly Gaussian (sum of uniforms) with a few outliers, like LLM weights.
        let mut x = seed.wrapping_mul(2654435761) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) - 0.5
        };
        (0..n).map(|i| { let v = (next() + next() + next() + next()) * 0.05; if i % 997 == 0 { v * 20.0 } else { v } }).collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        from_f32(DType::BF16, v).unwrap()
    }

    #[test]
    fn schemes_roundtrip_with_expected_error_ordering() {
        let shape = [64u64, 256];
        let w = weights(64 * 256, 7);
        let raw = bf16_bytes(&w);
        let orig = to_f32(DType::BF16, &raw).unwrap();
        let mut errs = vec![];
        for (bits, sym, g) in [(8, true, 0), (8, true, 64), (4, false, 64), (4, true, 64), (4, false, 0), (6, true, 64)] {
            let p = QuantParams { bits, symmetric: sym, group_size: g, sub6: false, uneven: false };
            let qz = quantize(DType::BF16, &shape, &raw, p).unwrap();
            assert_eq!(qz.payload.len() as u64, qz.layout.total);
            let back = dequantize_f32(&shape, p, &qz.payload).unwrap();
            let e = error_stats(&orig, &back);
            // Stats computed during quantization must equal an independent recomputation.
            assert!((e.mse - qz.error.mse).abs() <= 1e-12 + 1e-9 * e.mse, "{p:?}");
            assert!((e.max_abs - qz.error.max_abs).abs() < 1e-9);
            errs.push((p, e));
        }
        let rel = |i: usize| errs[i].1.rel_l2;
        assert!(rel(0) < 0.03, "int8 per-channel rel err {}", rel(0));
        assert!(rel(1) <= rel(0), "smaller groups should not be worse");
        assert!(rel(2) < 0.12, "int4 g64 asym rel err {}", rel(2));
        assert!(rel(1) < rel(2), "int8 must beat int4");
        assert!(rel(2) < rel(4), "int4 g64 must beat int4 per-channel with outliers");
        // Measured on this synthetic data (with 20x outliers): int8 ~1-2%, int4 ~11-20% rel. error.
        assert!(errs.iter().all(|(_, e)| e.cosine > 0.98));
    }

    #[test]
    fn int8_symmetric_is_exact_on_representable_values() {
        let shape = [2u64, 4];
        let w = [127.0f32, -127.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p = QuantParams { bits: 8, symmetric: true, group_size: 4, sub6: false, uneven: false };
        let qz = quantize(DType::F32, &shape, &from_f32(DType::F32, &w).unwrap(), p).unwrap();
        assert_eq!(dequantize_f32(&shape, p, &qz.payload).unwrap(), w);
        assert_eq!(qz.error.mse, 0.0);
        assert_eq!(qz.error.cosine, 1.0);
    }

    #[test]
    fn five_bit_layout_and_error() {
        // Q3 (2026-12-15): every code 0..31 at every position of a 32-block reconstructs exactly
        let shape = [1u64, 128];
        let w: Vec<f32> = (0..128).map(|i| ((i * 7 + i / 32) % 31) as f32 - 15.0).collect();
        let p = QuantParams { bits: 5, symmetric: true, group_size: 128, sub6: false, uneven: false };
        let qz = quantize(DType::F32, &shape, &from_f32(DType::F32, &w).unwrap(), p).unwrap();
        assert_eq!(qz.payload.len(), 128 * 5 / 8 + 2);
        assert_eq!(dequantize_f32(&shape, p, &qz.payload).unwrap(), w);
        // error between 4-bit and 6-bit
        let shape = [64u64, 256];
        let raw = bf16_bytes(&weights(64 * 256, 3));
        let rel = |bits| {
            let p = QuantParams { bits, symmetric: true, group_size: 128, sub6: false, uneven: false };
            let qz = quantize(DType::BF16, &shape, &raw, p).unwrap();
            assert_eq!(dequantize_f32(&shape, p, &qz.payload).unwrap().len(), 64 * 256);
            qz.error.rel_l2
        };
        let (r4, r5, r6) = (rel(4), rel(5), rel(6));
        assert!(r6 < r5 && r5 < r4, "{r4} {r5} {r6}");
        assert!(QuantParams { bits: 5, symmetric: true, group_size: 16, sub6: false, uneven: false }.layout(&[1, 64]).is_err());
        assert!(QuantParams { bits: 5, symmetric: false, group_size: 32, sub6: false, uneven: false }.layout(&[1, 64]).is_err());
    }

    #[test]
    fn rejects_bad_inputs() {
        let p = QuantParams { bits: 4, symmetric: false, group_size: 32, sub6: false, uneven: false };
        assert!(quantize(DType::F32, &[4, 30], &vec![0u8; 480], p).is_err(), "indivisible");
        assert!(quantize(DType::I32, &[1, 32], &[0u8; 128], p).is_err(), "int dtype");
        let nan = from_f32(DType::F32, &[f32::NAN; 32]).unwrap();
        assert!(quantize(DType::F32, &[1, 32], &nan, p).is_err(), "nan");
        let huge = from_f32(DType::F32, &[1e30; 32]).unwrap();
        assert!(quantize(DType::F32, &[1, 32], &huge, p).is_err(), "f16 overflow");
        assert!(dequantize_f32(&[1, 32], p, &[0u8; 3]).is_err());
    }

    #[test]
    fn dtype_conversions() {
        let v = [1.5f32, -2.25, 0.0, 65504.0];
        for d in [DType::F32, DType::F16, DType::BF16] {
            let back = to_f32(d, &from_f32(d, &v).unwrap()).unwrap();
            assert_eq!(back[..3], v[..3], "{d}");
        }
    }
}
