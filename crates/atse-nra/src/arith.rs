//! Native CPU arithmetic (MATHEMATICAL_SPEC §6): `y = Ŵ x` computed from the
//! stored states without building Ŵ. f32 accumulation; results equal the dense
//! product of the reconstruction up to f32 rounding (different summation order).
//!
//! - SSF/SSFG — symmetric bucket accumulation: one signed add of `x'_j = c_j x_j`
//!   per weight into one of L/2 buckets, then L/2 multiplies per row (per group for SSFG).
//! - SBE — 8-wide sign-sum tables shared by all rows: K/8 lookups+adds per weight.
//! - ECSQ — decode one row block of integer states (rANS), then an integer-state dot product.
//!
//! Rows are split across `threads` OS threads (0 = available parallelism).

use std::thread;

use atse_format::NraKind;

use crate::pack::{self, words_per_row};
use crate::tensor::{Fields, NraTensor};
use crate::{invalid, ls16, Result};

/// Operation counts of one matrix–vector product (cost model; MATHEMATICAL_SPEC §6).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpCount {
    pub adds: u64,
    pub mults: u64,
    pub lookups: u64,
    pub decoded_symbols: u64,
}

pub fn op_count(t: &NraTensor) -> OpCount {
    let (n, k) = (t.rows as u64, t.cols as u64);
    match (&t.fields, t.params.kind) {
        (Fields::Ssf { .. }, kind) => {
            let half = (t.params.levels() / 2) as u64;
            let groups = if kind == NraKind::SsfGroup { k / t.params.group as u64 } else { 1 };
            OpCount { adds: n * k + n * groups * half, mults: k + n * groups * half + n * groups + n, ..Default::default() }
        }
        (Fields::Sbe { .. }, _) => {
            let kp = t.params.bits as u64;
            OpCount { adds: 256 * (k / 8) + kp * n * (k / 8), lookups: kp * n * (k / 8), mults: k + kp * n, ..Default::default() }
        }
        (Fields::Ecsq { .. }, _) => OpCount { adds: n * k, mults: n * k + k + 2 * n, decoded_symbols: n * k, ..Default::default() },
    }
}

fn threads_for(n: usize, threads: usize) -> usize {
    let t = if threads == 0 { thread::available_parallelism().map(|v| v.get()).unwrap_or(1) } else { threads };
    t.clamp(1, n.max(1))
}

/// y[m, n] = x[m, k] · Ŵᵀ.
pub fn matmul(t: &NraTensor, x: &[f32], m: usize, y: &mut [f32], threads: usize) -> Result<()> {
    let (n, k) = (t.rows, t.cols);
    if x.len() != m * k || y.len() != m * n {
        return invalid("matmul: x / y sizes do not match");
    }
    for tok in 0..m {
        matvec(t, &x[tok * k..(tok + 1) * k], &mut y[tok * n..(tok + 1) * n], threads)?;
    }
    Ok(())
}

/// y[n] = Ŵ x[k].
pub fn matvec(t: &NraTensor, x: &[f32], y: &mut [f32], threads: usize) -> Result<()> {
    let (n, k) = (t.rows, t.cols);
    if x.len() != k || y.len() != n {
        return invalid("matvec: x / y sizes do not match");
    }
    if t.params.is_dot() {
        return invalid("matvec: the dot trellis has no table arithmetic; use decode_f32");
    }
    let nt = threads_for(n, threads);
    match &t.fields {
        Fields::Ssf { codes, mods, r, c, table } => {
            let xs: Vec<f32> = (0..k).map(|j| ls16::decode(c[j]) * x[j]).collect();
            let b = t.params.bits as u32;
            let half = t.params.levels() / 2;
            let wpr = words_per_row(k, b);
            let g = if t.params.kind == NraKind::SsfGroup { t.params.group as usize } else { k };
            let mpr = if t.params.kind == NraKind::SsfGroup { words_per_row(k / g, 4) } else { 0 };
            let mags: Vec<f32> = (0..half).map(|s| table.magnitude(s)).collect();
            let rows_per = n.div_ceil(nt);
            thread::scope(|s| {
                for (ci, ych) in y.chunks_mut(rows_per).enumerate() {
                    let (xs, mags) = (&xs, &mags);
                    s.spawn(move || {
                        let mut bk = vec![0f32; half];
                        for (li, yi) in ych.iter_mut().enumerate() {
                            let i = ci * rows_per + li;
                            let row = &codes[i * wpr..(i + 1) * wpr];
                            let mut acc = 0f32;
                            for g0 in (0..k).step_by(g) {
                                bk.fill(0.0);
                                for (j, &xj) in xs.iter().enumerate().skip(g0).take(g) {
                                    let q = pack::get(row, j, b) as usize;
                                    if q >= half { bk[q - half] += xj } else { bk[half - 1 - q] -= xj }
                                }
                                let part: f32 = bk.iter().zip(mags.iter()).map(|(u, v)| u * v).sum();
                                acc += if mpr > 0 {
                                    part * ls16::modifier(pack::get(&mods[i * mpr..(i + 1) * mpr], g0 / g, 4) as u8)
                                } else {
                                    part
                                };
                            }
                            *yi = ls16::decode(r[i]) * acc;
                        }
                    });
                }
            });
        }
        Fields::Sbe { planes, alpha, c } => {
            if k % 8 != 0 {
                return invalid("SBE matvec needs cols % 8 == 0");
            }
            let kp = t.params.bits as usize;
            let xs: Vec<f32> = (0..k).map(|j| ls16::decode(c[j]) * x[j]).collect();
            let chunks = k / 8;
            // T[ch][b] = Σ_u (bit u of b ? +x'_{8ch+u} : -x'_{8ch+u}), built incrementally (256 adds per chunk).
            let mut tab = vec![0f32; chunks * 256];
            for ch in 0..chunks {
                let xv = &xs[ch * 8..ch * 8 + 8];
                let tb = &mut tab[ch * 256..(ch + 1) * 256];
                tb[0] = -xv.iter().sum::<f32>();
                for bb in 1..256usize {
                    let low = bb.trailing_zeros() as usize;
                    tb[bb] = tb[bb & (bb - 1)] + 2.0 * xv[low];
                }
            }
            let wpr = k / 32;
            let rows_per = n.div_ceil(nt);
            thread::scope(|s| {
                for (ci, ych) in y.chunks_mut(rows_per).enumerate() {
                    let tab = &tab;
                    s.spawn(move || {
                        for (li, yi) in ych.iter_mut().enumerate() {
                            let i = ci * rows_per + li;
                            let mut out = 0f32;
                            for tp in 0..kp {
                                let words = &planes[(tp * n + i) * wpr..(tp * n + i + 1) * wpr];
                                let mut p = 0f32;
                                for (wi, &wv) in words.iter().enumerate() {
                                    for byte in 0..4 {
                                        let ch = wi * 4 + byte;
                                        p += tab[ch * 256 + ((wv >> (8 * byte)) & 0xff) as usize];
                                    }
                                }
                                out += ls16::decode(alpha[i * kp + tp]) * p;
                            }
                            *yi = out;
                        }
                    });
                }
            });
        }
        Fields::Ecsq { delta, r, c, .. } => {
            let xs: Vec<f32> = (0..k).map(|j| ls16::decode(c[j]) * x[j]).collect();
            let d = ls16::decode(*delta);
            let rb = t.params.row_block as usize;
            let nb = n.div_ceil(rb);
            let blocks_per = nb.div_ceil(nt);
            let mut err = Ok(());
            thread::scope(|s| {
                let mut hs = Vec::new();
                for (ci, ych) in y.chunks_mut(blocks_per * rb).enumerate() {
                    let xs = &xs;
                    hs.push(s.spawn(move || -> Result<()> {
                        let mut q = Vec::new();
                        let b0 = ci * blocks_per;
                        for b in b0..(b0 + blocks_per).min(nb) {
                            let (r0, r1) = t.ecsq_block(b, &mut q)?;
                            for i in r0..r1 {
                                let row = &q[(i - r0) * k..(i - r0 + 1) * k];
                                let dot: f32 = row.iter().zip(xs.iter()).map(|(&qv, &xv)| qv as f32 * xv).sum();
                                ych[i - b0 * rb] = ls16::decode(r[i]) * d * dot;
                            }
                        }
                        Ok(())
                    }));
                }
                for h in hs {
                    if let Ok(Err(e)) = h.join() {
                        err = Err(e);
                    }
                }
            });
            err?;
        }
    }
    Ok(())
}
