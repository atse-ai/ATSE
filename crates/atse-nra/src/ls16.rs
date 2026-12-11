//! LS16: `value(u) = 2^((u - 32768) / 1024)` for u ≥ 1, `value(0) = 0`
//! (MATHEMATICAL_SPEC §2.1). Encoding rounds `1024·log2(s)` half-to-even.

pub const BIAS: f64 = 32768.0;
pub const RES: f64 = 1024.0;

/// Decoded value (f64, then rounded to f32 by callers that need f32: same as the reference).
#[inline]
pub fn decode_f64(u: u16) -> f64 {
    if u == 0 {
        0.0
    } else {
        ((u as f64 - BIAS) / RES).exp2()
    }
}

#[inline]
pub fn decode(u: u16) -> f32 {
    decode_f64(u) as f32
}

/// Nearest code of a non-negative scale (0 and non-positive / NaN map to 0).
pub fn encode(s: f64) -> u16 {
    if s.is_nan() || s <= 0.0 {
        return 0;
    }
    let v = (s.max(2f64.powi(-32)).log2() * RES).round_ties_even() + BIAS;
    v.clamp(1.0, 65535.0) as u16
}

pub fn decode_all(codes: &[u16]) -> Vec<f32> {
    codes.iter().map(|&u| decode(u)).collect()
}

/// SSF-G modifier for a 4-bit code e: the f32 nearest to 2^((e - 8) / 4).
pub fn modifier(e: u8) -> f32 {
    ((e as f64 - 8.0) / 4.0).exp2() as f32
}
