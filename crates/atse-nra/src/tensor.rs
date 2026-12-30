//! NRA tensor payloads (BINARY_FORMAT v0.1): build, serialize, parse, validate,
//! reconstruct. Reconstruction follows the canonical f32 evaluation order of
//! MATHEMATICAL_SPEC §3, so every implementation produces identical values:
//!
//! - SSF:  `w = (r_i · c_j) · φ[q]`;  SSFG: `w = ((r_i · c_j) · m) · φ[q]`
//! - SBE:  `ℓ = Σ_{t=0..K-1} (±α_it)` summed in order t = 0, 1, …;  `w = c_j · ℓ`
//! - ECSQ: `w = (q · (r_i · c_j)) · Δ`

use atse_format::{ecsq_header_bytes, NraKind, NraParams};
use atse_nf::rans;

use crate::pack::{self, bytes_to_u16s, bytes_to_words, u16s_to_bytes, words_per_row, words_to_bytes};
use crate::states::StateMap;
use crate::{ecsq_il, invalid, ls16, NraError, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Fields {
    /// SSF / SSFG. `mods` is empty for SSF.
    Ssf { codes: Vec<u32>, mods: Vec<u32>, r: Vec<u16>, c: Vec<u16>, table: StateMap },
    /// K sign planes, plane-major `[K][rows][cols/32]`; `alpha` row-major `[rows][K]`.
    Sbe { planes: Vec<u32>, alpha: Vec<u16>, c: Vec<u16> },
    /// Entropy-coded integer states; `offsets` into `streams`, one stream per row block.
    /// `il`: the shared model + slot table of the interleaved-lane layout (params version 2),
    /// None for the v1 layout (one self-contained stream per row block).
    Ecsq { delta: u16, r: Vec<u16>, c: Vec<u16>, offsets: Vec<u64>, streams: Vec<u8>, il: Option<(Box<ecsq_il::Model>, Vec<u8>)> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct NraTensor {
    pub params: NraParams,
    pub rows: usize,
    pub cols: usize,
    pub fields: Fields,
}

/// Level of column j of a dot-trellis row of 4- or 5-bit codes (see [`atse_format::TABLE_DOT`]).
pub fn dot_level(row: &[u32], j: usize, bits: u32) -> f32 {
    let (block, e) = (j / 32 * 32, j % 32);
    let code = |e: usize| pack::get(row, block + (e & 31), bits);
    let own = code(e);
    let window = (own & 15) | (code(e + 1) & 15) << 4 | (code(e + 2) & 15) << 8 | (own >> 4) << 12;
    let p = window.wrapping_mul(if bits == 5 { 0xde8fd157 } else { 0x8fee93dd });
    p.to_le_bytes().iter().map(|&v| v as i8 as i32).sum::<i32>() as f32 / 128.0
}

fn shape2(params: &NraParams, shape: &[u64]) -> Result<(usize, usize)> {
    let l = params.layout(shape).map_err(|e| NraError::Invalid(e.to_string()))?;
    Ok((l.rows as usize, l.cols as usize))
}

impl NraTensor {
    // ------------------------------------------------------------------ construction
    /// SSF / SSFG from unpacked codes (`rows × cols`, each < 2^bits) and 4-bit
    /// modifier codes (`rows × cols/group`, SSFG only). `table_half` is required
    /// when `params.table == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn ssf(params: NraParams, rows: usize, cols: usize, codes: &[u8], mods: Option<&[u8]>, r: Vec<u16>, c: Vec<u16>,
               table_half: Option<Vec<u16>>) -> Result<NraTensor> {
        shape2(&params, &[rows as u64, cols as u64])?;
        if !matches!(params.kind, NraKind::Ssf | NraKind::SsfGroup) {
            return invalid("not an SSF kind");
        }
        if codes.len() != rows * cols || r.len() != rows || c.len() != cols {
            return invalid("SSF field sizes do not match the shape");
        }
        let lv = params.levels();
        if codes.iter().any(|&q| q as usize >= lv) {
            return invalid("SSF code exceeds the number of states");
        }
        let table = match (params.table, table_half) {
            (0, Some(h)) if h.len() == lv / 2 => StateMap::from_half(&h)?,
            _ if params.is_dot() => StateMap::none(lv),
            (0, _) => return invalid("per-tensor table of 2^(bits-1) codes required"),
            (t, _) => StateMap::fixed(t, lv)?,
        };
        let mods_w = if params.kind == NraKind::SsfGroup {
            let g = cols / params.group as usize;
            let m = mods.ok_or_else(|| NraError::Invalid("SSFG needs modifiers".into()))?;
            if m.len() != rows * g || m.iter().any(|&e| e > 15) {
                return invalid("SSFG modifiers: wrong size or code > 15");
            }
            pack::pack_matrix(m, rows, g, 4)
        } else {
            Vec::new()
        };
        Ok(NraTensor { params, rows, cols, fields: Fields::Ssf {
            codes: pack::pack_matrix(codes, rows, cols, params.bits as u32), mods: mods_w, r, c, table } })
    }

    /// SBE from unpacked signs `[K][rows][cols]` (true = +1).
    pub fn sbe(params: NraParams, rows: usize, cols: usize, signs: &[bool], alpha: Vec<u16>, c: Vec<u16>) -> Result<NraTensor> {
        shape2(&params, &[rows as u64, cols as u64])?;
        let k = params.bits as usize;
        if params.kind != NraKind::Sbe || signs.len() != k * rows * cols || alpha.len() != rows * k || c.len() != cols {
            return invalid("SBE field sizes do not match the shape");
        }
        let wpr = cols / 32;
        let mut planes = vec![0u32; k * rows * wpr];
        for (i, &s) in signs.iter().enumerate() {
            if s {
                let (pr, j) = (i / cols, i % cols);
                planes[pr * wpr + j / 32] |= 1 << (j % 32);
            }
        }
        Ok(NraTensor { params, rows, cols, fields: Fields::Sbe { planes, alpha, c } })
    }

    /// ECSQ from integer states `rows × cols` (|q| ≤ 127).
    pub fn ecsq(params: NraParams, rows: usize, cols: usize, q: &[i8], delta: u16, r: Vec<u16>, c: Vec<u16>) -> Result<NraTensor> {
        shape2(&params, &[rows as u64, cols as u64])?;
        if params.kind != NraKind::Ecsq || q.len() != rows * cols || r.len() != rows || c.len() != cols {
            return invalid("ECSQ field sizes do not match the shape");
        }
        if q.contains(&i8::MIN) {
            return invalid("ECSQ state -128 is not representable (|q| <= 127)");
        }
        let rb = params.row_block as usize;
        let nb = rows.div_ceil(rb);
        let mut offsets = Vec::with_capacity(nb + 1);
        let mut streams = Vec::new();
        offsets.push(0u64);
        let il = if params.lanes != 0 {
            let all: Vec<u8> = q.iter().map(|&v| (v as i16 + 128) as u8).collect();
            let m = ecsq_il::Model::from_symbols(&all);
            let slots = m.slots();
            Some((Box::new(m), slots))
        } else {
            None
        };
        for b in 0..nb {
            let lo = b * rb * cols;
            let hi = ((b + 1) * rb).min(rows) * cols;
            let sym: Vec<u8> = q[lo..hi].iter().map(|&v| (v as i16 + 128) as u8).collect();
            match &il {
                Some((m, _)) => ecsq_il::encode_block(m, &sym, &mut streams),
                None => rans::encode(&sym, &mut streams),
            }
            offsets.push(streams.len() as u64);
        }
        Ok(NraTensor { params, rows, cols, fields: Fields::Ecsq { delta, r, c, offsets, streams, il } })
    }

    // ------------------------------------------------------------------ serialization
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match &self.fields {
            Fields::Ssf { codes, mods, r, c, table } => {
                words_to_bytes(codes, &mut out);
                words_to_bytes(mods, &mut out);
                u16s_to_bytes(r, &mut out);
                u16s_to_bytes(c, &mut out);
                if self.params.table == 0 {
                    u16s_to_bytes(&table.half_codes, &mut out);
                }
            }
            Fields::Sbe { planes, alpha, c } => {
                words_to_bytes(planes, &mut out);
                u16s_to_bytes(alpha, &mut out);
                u16s_to_bytes(c, &mut out);
            }
            Fields::Ecsq { delta, r, c, offsets, streams, il } => {
                out.extend_from_slice(&((offsets.len() - 1) as u32).to_le_bytes());
                out.extend_from_slice(&delta.to_le_bytes());
                match il {
                    None => out.extend_from_slice(&0u16.to_le_bytes()),
                    Some((m, _)) => {
                        // ECSQ-IL: shared table right after the 8-byte header, padded to 4
                        out.extend_from_slice(&(m.table.len() as u16).to_le_bytes());
                        for &(s, f) in &m.table {
                            out.push(s);
                            out.extend_from_slice(&f.to_le_bytes());
                        }
                        while out.len() % 4 != 0 {
                            out.push(0);
                        }
                    }
                }
                for o in offsets {
                    out.extend_from_slice(&o.to_le_bytes());
                }
                u16s_to_bytes(r, &mut out);
                u16s_to_bytes(c, &mut out);
                while out.len() % 8 != 0 {
                    out.push(0);
                }
                out.extend_from_slice(streams);
                return out;
            }
        }
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out
    }

    /// Parse and structurally validate a payload. ECSQ streams are checked by
    /// [`NraTensor::validate_streams`] (full decode).
    pub fn parse(params: NraParams, shape: &[u64], payload: &[u8]) -> Result<NraTensor> {
        let l = params.layout(shape).map_err(|e| NraError::Invalid(e.to_string()))?;
        let (rows, cols) = (l.rows as usize, l.cols as usize);
        let fixed = params.kind.fixed_rate();
        if (fixed && payload.len() as u64 != l.total) || (!fixed && (payload.len() as u64) < l.total) {
            return invalid(format!("payload {} bytes, layout needs {}", payload.len(), l.total));
        }
        let mut p = 0usize;
        let mut take = |n: usize| -> &[u8] {
            let s = &payload[p..p + n];
            p += n;
            s
        };
        let fields = match params.kind {
            NraKind::Ssf | NraKind::SsfGroup => {
                let codes = bytes_to_words(take(l.code_bytes as usize));
                let mods = bytes_to_words(take(l.mod_bytes as usize));
                let r = bytes_to_u16s(take(2 * rows));
                let c = bytes_to_u16s(take(2 * cols));
                let table = if params.table == 0 {
                    StateMap::from_half(&bytes_to_u16s(take(l.table_bytes as usize)))?
                } else if params.is_dot() {
                    StateMap::none(params.levels())
                } else {
                    StateMap::fixed(params.table, params.levels())?
                };
                Fields::Ssf { codes, mods, r, c, table }
            }
            NraKind::Sbe => {
                let planes = bytes_to_words(take(l.code_bytes as usize));
                let alpha = bytes_to_u16s(take(2 * rows * params.bits as usize));
                let c = bytes_to_u16s(take(2 * cols));
                Fields::Sbe { planes, alpha, c }
            }
            NraKind::Ecsq => {
                let nb = u32::from_le_bytes(take(4).try_into().unwrap()) as u64;
                if nb != params.ecsq_blocks(rows as u64) {
                    return invalid(format!("ECSQ: {nb} blocks, expected {}", params.ecsq_blocks(rows as u64)));
                }
                let delta = u16::from_le_bytes(take(2).try_into().unwrap());
                let tn = u16::from_le_bytes(take(2).try_into().unwrap()) as usize;
                let mut il = None;
                let mut extra = 0usize;
                if params.lanes != 0 {
                    let tb = (3 * tn).div_ceil(4) * 4;
                    if 8 + tb + (8 * (nb as usize + 1)) + 2 * (rows + cols) > payload.len() {
                        return invalid("ECSQ-IL: payload too short for its table");
                    }
                    let raw = take(tb);
                    let table: Vec<(u8, u16)> = (0..tn).map(|i| (raw[3 * i], u16::from_le_bytes([raw[3 * i + 1], raw[3 * i + 2]]))).collect();
                    let m = ecsq_il::Model::from_table(table)?;
                    let slots = m.slots();
                    il = Some((Box::new(m), slots));
                    extra = tb;
                } else if tn != 0 {
                    return invalid("ECSQ v1: reserved field must be zero");
                }
                let hdr = ecsq_header_bytes(nb) as usize;
                let offsets: Vec<u64> = take(hdr - 8).as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
                let r = bytes_to_u16s(take(2 * rows));
                let c = bytes_to_u16s(take(2 * cols));
                let start = (l.total as usize + extra).div_ceil(8) * 8;
                if start > payload.len() {
                    return invalid("ECSQ: payload shorter than its fixed part");
                }
                let streams = payload[start..].to_vec();
                if offsets[0] != 0 || !offsets.windows(2).all(|w| w[0] <= w[1]) || *offsets.last().unwrap() != streams.len() as u64 {
                    return invalid("ECSQ: stream offsets are not monotone / do not cover the streams");
                }
                Fields::Ecsq { delta, r, c, offsets, streams, il }
            }
        };
        Ok(NraTensor { params, rows, cols, fields })
    }

    /// Lossless change of the ECSQ stream layout (v1 <-> ECSQ-IL): decode every state and
    /// re-encode with `lanes` (0 or 32). The reconstruction is unchanged by construction.
    pub fn ecsq_relayout(&self, lanes: u8) -> Result<NraTensor> {
        self.ecsq_relayout_rb(lanes, self.params.row_block)
    }

    /// As `ecsq_relayout`, also changing the rows per block (a layout choice; states unchanged).
    pub fn ecsq_relayout_rb(&self, lanes: u8, row_block: u32) -> Result<NraTensor> {
        let Fields::Ecsq { delta, r, c, .. } = &self.fields else {
            return Err(NraError::Unsupported("relayout applies to ECSQ tensors only".into()));
        };
        let mut q = Vec::with_capacity(self.numel());
        let mut blk = Vec::new();
        for b in 0..self.params.ecsq_blocks(self.rows as u64) as usize {
            self.ecsq_block(b, &mut blk)?;
            q.extend_from_slice(&blk);
        }
        let p = NraParams { lanes, row_block, ..self.params };
        NraTensor::ecsq(p, self.rows, self.cols, &q, *delta, r.clone(), c.clone())
    }

    pub fn validate_streams(&self) -> Result<()> {
        if let Fields::Ecsq { .. } = &self.fields {
            let mut buf = Vec::new();
            for b in 0..self.params.ecsq_blocks(self.rows as u64) as usize {
                self.ecsq_block(b, &mut buf)?;
            }
        }
        Ok(())
    }

    /// Decode the integer states of ECSQ row block `b` into `out` (symbols − 128).
    pub fn ecsq_block(&self, b: usize, out: &mut Vec<i8>) -> Result<(usize, usize)> {
        let Fields::Ecsq { offsets, streams, il, .. } = &self.fields else {
            return Err(NraError::Unsupported("not ECSQ".into()));
        };
        let rb = self.params.row_block as usize;
        let r0 = b * rb;
        let r1 = ((b + 1) * rb).min(self.rows);
        let n = (r1 - r0) * self.cols;
        let mut sym = vec![0u8; n];
        let s = &streams[offsets[b] as usize..offsets[b + 1] as usize];
        if let Some((m, slots)) = il {
            ecsq_il::decode_block(m, slots, s, n, &mut sym).map_err(|e| NraError::Invalid(format!("ECSQ block {b}: {e}")))?;
        } else {
            let used = rans::decode(s, &mut sym).map_err(|e| NraError::Invalid(format!("ECSQ block {b}: {e}")))?;
            if used != s.len() {
                return invalid(format!("ECSQ block {b}: {} trailing bytes", s.len() - used));
            }
        }
        if sym.contains(&0) {
            return invalid(format!("ECSQ block {b}: symbol 0 (state -128) is not allowed"));
        }
        out.clear();
        out.extend(sym.iter().map(|&v| (v as i16 - 128) as i8));
        Ok((r0, r1))
    }

    // ------------------------------------------------------------------ reconstruction
    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    /// Effective storage cost including every field (payload bits / weights).
    pub fn effective_bits(&self) -> f64 {
        self.to_payload().len() as f64 * 8.0 / self.numel() as f64
    }

    /// Reconstructed matrix (row-major f32), canonical evaluation order.
    pub fn decode_f32(&self) -> Result<Vec<f32>> {
        let (n, k) = (self.rows, self.cols);
        let mut out = vec![0f32; n * k];
        match &self.fields {
            Fields::Ssf { codes, mods, r, c, table } => {
                let b = self.params.bits as u32;
                let wpr = words_per_row(k, b);
                let cf = ls16::decode_all(c);
                let group = (self.params.group > 0).then_some(self.params.group as usize);
                let mpr = group.map_or(0, |g| words_per_row(k / g, 4));
                for i in 0..n {
                    let ri = ls16::decode(r[i]);
                    let row = &codes[i * wpr..(i + 1) * wpr];
                    let dot = self.params.is_dot();
                    for j in 0..k {
                        let q = if dot { 0 } else { pack::get(row, j, b) as usize };
                        let mut s = ri * cf[j];
                        if let Some(g) = group {
                            s *= ls16::modifier(pack::get(&mods[i * mpr..(i + 1) * mpr], j / g, 4) as u8);
                        }
                        out[i * k + j] = s * if dot { dot_level(row, j, b) } else { table.values[q] };
                    }
                }
            }
            Fields::Sbe { planes, alpha, c } => {
                let kp = self.params.bits as usize;
                let wpr = k / 32;
                let cf = ls16::decode_all(c);
                for i in 0..n {
                    let a: Vec<f32> = (0..kp).map(|t| ls16::decode(alpha[i * kp + t])).collect();
                    for j in 0..k {
                        let mut lv = 0f32;
                        for (t, &at) in a.iter().enumerate() {
                            let bit = planes[(t * n + i) * wpr + j / 32] >> (j % 32) & 1;
                            lv += if bit == 1 { at } else { -at };
                        }
                        out[i * k + j] = cf[j] * lv;
                    }
                }
            }
            Fields::Ecsq { delta, r, c, .. } => {
                let d = ls16::decode(*delta);
                let cf = ls16::decode_all(c);
                let mut q = Vec::new();
                for b in 0..self.params.ecsq_blocks(n as u64) as usize {
                    let (r0, r1) = self.ecsq_block(b, &mut q)?;
                    for i in r0..r1 {
                        let ri = ls16::decode(r[i]);
                        for j in 0..k {
                            out[i * k + j] = (q[(i - r0) * k + j] as f32 * (ri * cf[j])) * d;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
