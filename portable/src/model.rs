//! Weight loading: `.atse` tensors to GPU buffers in the formats of [`WFmt`], without the CUDA backend.
//!
//! | stored encoding | on the GPU |
//! |---|---|
//! | Dense (bf16 / f16 / f32) | bf16 (bf16 stored: unchanged) |
//! | Quant (RTN int8 / int4, groups multiple of 32) | the stored codes, f32 (scale, min) per group |
//! | NRA SSF / SSFG (1..8 bits) | the stored code and modifier words, f32 r / c / state table |
//! | NRA ECSQ | the entropy-coded states decoded once at load to 8-bit codes (the CUDA engine keeps the streams) |
//! | NRA SBE, VQ, other RTN shapes | reconstructed on the CPU (the reference decoder), uploaded as bf16 |
//!
//! Large matrices are split by rows into shards that each fit one storage binding of the GPU.

use atse_core::DType;
use atse_format::{Encoding, NraKind, QuantParams};
use atse_nra::{ls16, Fields, NraTensor};
use atse_shards::ShardedModel;

use crate::gpu::{grid, Buf, Gpu, Kernel, Params, Step};
use crate::shaders::WFmt;
use crate::{Error, Result};

/// Rows `row0 .. row0 + rows` of a matrix.
pub struct Shard {
    pub row0: usize,
    pub rows: usize,
    pub wq: Buf,
    pub aux: Option<Buf>,
    pub mods: Option<Buf>,
    /// Format fields u8..u11 of the matrix kernels' parameter block.
    pub extra: [u32; 4],
    pub f0: f32,
}

pub struct Linear {
    pub fmt: WFmt,
    pub n: usize,
    pub k: usize,
    pub shards: Vec<Shard>,
    /// How it was loaded (for `info`): e.g. "nra4", "bf16 (from SBE)".
    pub how: String,
}

impl Linear {
    pub fn bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.wq.size + s.aux.as_ref().map_or(0, |b| b.size) + s.mods.as_ref().map_or(0, |b| b.size))
            .sum()
    }
}

pub fn to_f32(dtype: DType, raw: &[u8]) -> Result<Vec<f32>> {
    atse_compression::quant::to_f32(dtype, raw).map_err(|e| Error::msg(e.to_string()))
}

fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    atse_compression::quant::from_f32(DType::BF16, v).expect("bf16 conversion")
}

/// Host staging piece of streamed tensors (bytes).
const STREAM_PIECE: u64 = 16 << 20;

pub struct Loader<'a> {
    pub model: &'a ShardedModel,
    pub gpu: &'a Gpu,
    /// Bytes streamed since the last working-set trim.
    pub streamed: std::cell::Cell<u64>,
}

impl Loader<'_> {
    pub fn entry(&self, name: &str) -> Result<atse_format::TensorEntry> {
        let f = self.model.shard_of(name).ok_or_else(|| Error::msg(format!("missing tensor '{name}'")))?;
        Ok(f.tensor(name).expect("listed tensor").clone())
    }

    pub fn has(&self, name: &str) -> bool {
        self.model.shard_of(name).is_some()
    }

    /// Logical (reconstructed) contents in the tensor's dtype.
    pub fn dense(&self, name: &str) -> Result<(DType, Vec<u8>)> {
        let f = self.model.shard_of(name).ok_or_else(|| Error::msg(format!("missing tensor '{name}'")))?;
        let t = f.tensor(name).expect("listed tensor");
        let data = f.dense_data(name).map_err(|e| Error::msg(format!("{name}: {e}")))?;
        Ok((t.dtype, data.into_owned()))
    }

    pub fn f32s(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (dt, raw) = self.dense(name)?;
        let v = to_f32(dt, &raw)?;
        if v.len() != len {
            return Err(Error::msg(format!("{name}: {} values, expected {len}", v.len())));
        }
        Ok(v)
    }

    pub fn vector(&self, name: &str, len: usize) -> Result<Buf> {
        self.gpu.upload_f32(&self.f32s(name, len)?, name)
    }

    /// Zero-centered RMSNorm weight (hybrid): uploaded as `1 + w`, the factor the reference applies.
    pub fn vector_plus1(&self, name: &str, len: usize) -> Result<Buf> {
        let v: Vec<f32> = self.f32s(name, len)?.iter().map(|w| 1.0 + w).collect();
        self.gpu.upload_f32(&v, name)
    }

    /// Rows per shard so that a shard's largest buffer fits one binding.
    fn rows_per_shard(&self, n: usize, row_bytes: &[u64]) -> usize {
        let max = self.gpu.max_binding();
        let per = row_bytes.iter().map(|&b| (max / b.max(1)) as usize).min().unwrap_or(n);
        per.clamp(1, n)
    }

    fn bf16(&self, name: &str, n: usize, k: usize, raw: Vec<u8>, how: String) -> Result<Linear> {
        let row = (k * 2) as u64;
        let per = self.rows_per_shard(n, &[row]);
        let mut shards = Vec::new();
        for r0 in (0..n).step_by(per) {
            let rows = per.min(n - r0);
            let wq = self.gpu.upload(&raw[r0 * k * 2..(r0 + rows) * k * 2], name)?;
            shards.push(Shard { row0: r0, rows, wq, aux: None, mods: None, extra: [0; 4], f0: 0.0 });
        }
        Ok(Linear { fmt: WFmt::Bf16, n, k, shards, how })
    }

    /// Copy `len` bytes of tensor `name` from byte `off` into `dst` at `dst_off`, in pieces of [`STREAM_PIECE`]
    /// (host memory stays at one piece; `edit` may change each piece before upload).
    fn stream(&self, name: &str, off: u64, len: u64, dst: &Buf, dst_off: u64, edit: Option<&dyn Fn(&mut [u8])>) -> Result<()> {
        let f = self.model.shard_of(name).expect("listed");
        let mut done = 0u64;
        while done < len {
            let n = STREAM_PIECE.min(len - done);
            let piece = f.read_range(name, off + done, n).map_err(|e| Error::msg(format!("{name}: {e}")))?;
            match edit {
                Some(e) => {
                    let mut v = piece.into_owned();
                    e(&mut v);
                    self.gpu.write(dst, dst_off + done, &v);
                }
                None => self.gpu.write(dst, dst_off + done, &piece),
            }
            done += n;
            // copied pieces of the mapped file need not stay resident in this process
            let t = self.streamed.get() + n;
            if t >= 512 << 20 {
                crate::gpu::trim_working_set();
                self.streamed.set(0);
            } else {
                self.streamed.set(t);
            }
        }
        Ok(())
    }

    fn dense_as_bf16(&self, name: &str, n: usize, k: usize, why: &str) -> Result<Linear> {
        let t = self.entry(name)?;
        if t.encoding == Encoding::Dense && t.dtype == DType::BF16 {
            // stored bf16: streamed straight to the GPU
            let per = self.rows_per_shard(n, &[(k * 2) as u64]);
            let mut shards = Vec::new();
            for r0 in (0..n).step_by(per) {
                let rows = per.min(n - r0);
                let wq = self.gpu.alloc((rows * k * 2) as u64, name)?;
                self.stream(name, (r0 * k * 2) as u64, (rows * k * 2) as u64, &wq, 0, None)?;
                shards.push(Shard { row0: r0, rows, wq, aux: None, mods: None, extra: [0; 4], f0: 0.0 });
            }
            return Ok(Linear { fmt: WFmt::Bf16, n, k, shards, how: format!("bf16{why}") });
        }
        let (dt, raw) = self.dense(name)?;
        let raw = if dt == DType::BF16 { raw } else { f32_to_bf16_bytes(&to_f32(dt, &raw)?) };
        if raw.len() != n * k * 2 {
            return Err(Error::msg(format!("{name}: {} bytes, expected {}", raw.len(), n * k * 2)));
        }
        self.bf16(name, n, k, raw, format!("bf16{why}"))
    }

    pub fn linear(&self, name: &str, n: usize, k: usize) -> Result<Linear> {
        let lin = self.linear_inner(name, n, k)?;
        // pages of the mapped file read for this tensor need not stay resident in this process
        let t = self.streamed.get() + self.entry(name)?.raw_size;
        if t >= 512 << 20 {
            crate::gpu::trim_working_set();
            self.streamed.set(0);
        } else {
            self.streamed.set(t);
        }
        Ok(lin)
    }

    fn linear_inner(&self, name: &str, n: usize, k: usize) -> Result<Linear> {
        let t = self.entry(name)?;
        if t.shape != [n as u64, k as u64] {
            return Err(Error::msg(format!("{name}: shape {:?}, expected [{n}, {k}]", t.shape)));
        }
        if !k.is_multiple_of(32) {
            return Err(Error::msg(format!("{name}: input width {k} is not a multiple of 32")));
        }
        match t.encoding {
            Encoding::Dense => self.dense_as_bf16(name, n, k, ""),
            Encoding::Vq => self.dense_as_bf16(name, n, k, " (from VQ)"),
            Encoding::Quant => {
                let p = QuantParams::decode(&t.encoding_params).map_err(|e| Error::msg(e.to_string()))?;
                let group = if p.group_size == 0 { k } else { p.group_size as usize };
                if !(p.bits == 4 || p.bits == 8) || !group.is_multiple_of(32) {
                    return self.dense_as_bf16(name, n, k, &format!(" (from int{} g{group})", p.bits));
                }
                self.rtn(name, n, k, p, group)
            }
            Encoding::Nra => {
                let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| Error::msg(e.to_string()))?;
                let f = self.model.shard_of(name).expect("listed");
                let payload = f.tensor_data(name).map_err(|e| Error::msg(format!("{name}: {e}")))?;
                let nt = NraTensor::parse(p, &t.shape, &payload).map_err(|e| Error::msg(format!("{name}: {e}")))?;
                match p.kind {
                    _ if p.is_dot() => {
                        let v = nt.decode_f32().map_err(|e| Error::msg(format!("{name}: {e}")))?;
                        self.bf16(name, n, k, f32_to_bf16_bytes(&v), "bf16 (from the dot trellis)".into())
                    }
                    NraKind::Ssf | NraKind::SsfGroup | NraKind::Ecsq => self.nra(name, &nt),
                    NraKind::Sbe => {
                        let v = nt.decode_f32().map_err(|e| Error::msg(format!("{name}: {e}")))?;
                        self.bf16(name, n, k, f32_to_bf16_bytes(&v), "bf16 (from NRA SBE)".into())
                    }
                }
            }
        }
    }

    /// RTN int4 / int8: codes streamed to the GPU unchanged (int8 symmetric: offset binary), the stored f16 scale and
    /// min packed per group.
    fn rtn(&self, name: &str, n: usize, k: usize, p: QuantParams, group: usize) -> Result<Linear> {
        let l = p.layout(&[n as u64, k as u64]).map_err(|e| Error::msg(e.to_string()))?;
        let f = self.model.shard_of(name).expect("listed");
        let gpr = k / group;
        let row_q = k * p.bits as usize / 8;
        let off = match (p.bits, p.symmetric) {
            (8, true) => -128.0,
            (4, true) => -8.0,
            _ => 0.0,
        };
        let flip = |v: &mut [u8]| v.iter_mut().for_each(|c| *c ^= 0x80);
        let per = self.rows_per_shard(n, &[row_q as u64, (gpr * 4) as u64]);
        let mut shards = Vec::new();
        for r0 in (0..n).step_by(per) {
            let rows = per.min(n - r0);
            let wq = self.gpu.alloc((rows * row_q) as u64, name)?;
            let edit: Option<&dyn Fn(&mut [u8])> = if p.bits == 8 && p.symmetric { Some(&flip) } else { None };
            self.stream(name, (r0 * row_q) as u64, (rows * row_q) as u64, &wq, 0, edit)?;
            let ng = (rows * gpr) as u64;
            let rd = |base: u64| f.read_range(name, base + (r0 * gpr * 2) as u64, ng * 2)
                .map_err(|e| Error::msg(format!("{name}: {e}")));
            let sc = rd(l.q_bytes)?;
            let mn = if p.symmetric { None } else { Some(rd(l.q_bytes + l.scale_bytes)?) };
            // the stored f16 scale and min, two halves of one word (exact; the kernel unpacks them to f32)
            let h16 = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32;
            let aux: Vec<u32> = (0..ng as usize).map(|g| h16(&sc, g) | mn.as_ref().map_or(0, |m| h16(m, g) << 16)).collect();
            shards.push(Shard {
                row0: r0,
                rows,
                wq,
                aux: Some(self.gpu.upload_u32(&aux, name)?),
                mods: None,
                extra: [gpr as u32, group as u32, 0, 0],
                f0: off,
            });
        }
        let how = format!("int{}{} g{group}", p.bits, if p.symmetric { "" } else { " asym" });
        Ok(Linear { fmt: WFmt::Rtn { bits: p.bits as u32 }, n, k, shards, how })
    }

    fn nra(&self, name: &str, nt: &NraTensor) -> Result<Linear> {
        let (n, k) = (nt.rows, nt.cols);
        // (bits, row-aligned code words, modifier words, mpr, group, r, c, phi, post)
        let (bits, words, mods, mpr, group, r, c, phi, post, how) = match &nt.fields {
            Fields::Ssf { codes, mods, r, c, table } => {
                let b = nt.params.bits as u32;
                let group = if nt.params.kind == NraKind::SsfGroup { nt.params.group as usize } else { 0 };
                let mpr = k.checked_div(group).map_or(0, |g| atse_nra::pack::words_per_row(g, 4));
                let kind = if group > 0 { format!("SSFG g{group}") } else { "SSF".into() };
                (b, codes.clone(), mods.clone(), mpr, group, ls16::decode_all(r), ls16::decode_all(c), table.values.clone(), 1.0f32,
                 format!("nra{b} ({kind})"))
            }
            Fields::Ecsq { delta, r, c, .. } => {
                let mut words = Vec::with_capacity(n * k / 4);
                let mut blk = Vec::new();
                for b in 0..nt.params.ecsq_blocks(n as u64) as usize {
                    nt.ecsq_block(b, &mut blk).map_err(|e| Error::msg(format!("{name}: {e}")))?;
                    for ch in blk.as_chunks::<4>().0 {
                        let u = |i: usize| ((ch[i] as i16 + 128) as u32) << (8 * i);
                        words.push(u(0) | u(1) | u(2) | u(3));
                    }
                }
                let phi: Vec<f32> = (0..256).map(|u| (u - 128) as f32).collect();
                (8, words, Vec::new(), 0, 0, ls16::decode_all(r), ls16::decode_all(c), phi, ls16::decode(*delta),
                 "nra8 (ECSQ states, decoded at load)".into())
            }
            Fields::Sbe { .. } => unreachable!("SBE is reconstructed by the caller"),
        };
        if group > 0 && !group.is_multiple_of(8) {
            return Err(Error::msg(format!("{name}: SSFG group {group} is not a multiple of 8")));
        }
        let wpr = atse_nra::pack::words_per_row(k, bits);
        let mods16: Vec<f32> = (0..16u8).map(ls16::modifier).collect();
        let per = self.rows_per_shard(n, &[(wpr * 4) as u64, (mpr * 4) as u64]);
        let mut shards = Vec::new();
        for r0 in (0..n).step_by(per) {
            let rows = per.min(n - r0);
            let mut aux = Vec::with_capacity(rows + k + phi.len() + 17);
            aux.extend_from_slice(&r[r0..r0 + rows]);
            aux.extend_from_slice(&c);
            aux.extend_from_slice(&phi);
            aux.extend_from_slice(&mods16);
            aux.push(post);
            let ms = if mpr > 0 { Some(self.gpu.upload_u32(&mods[r0 * mpr..(r0 + rows) * mpr], name)?) } else { None };
            shards.push(Shard {
                row0: r0,
                rows,
                wq: self.gpu.upload_u32(&words[r0 * wpr..(r0 + rows) * wpr], name)?,
                aux: Some(self.gpu.upload_f32(&aux, name)?),
                mods: ms,
                extra: [phi.len() as u32, mpr as u32, group as u32, 0],
                f0: 0.0,
            });
        }
        Ok(Linear { fmt: WFmt::Nra { bits }, n, k, shards, how })
    }
}

/// Record `y[t, yoff + r] (+)= sum_j W[r, j] x[xoff + t * ldx + j]` for t < m (gemv kernels for m <= 8, else gemm).
#[allow(clippy::too_many_arguments)]
pub fn record_matmul<'a>(st: &mut Step<'a>, lin: &'a Linear, dummy: &'a Buf, x: &'a Buf, xoff: usize, ldx: usize, y: &'a Buf,
                         ldy: usize, yoff: usize, m: usize, acc: bool) {
    let gemm = m > 8;
    for sh in &lin.shards {
        let mut p = Params::default();
        p.u[..8].copy_from_slice(&[sh.rows as u32, lin.k as u32, m as u32, ldy as u32, (yoff + sh.row0) as u32, acc as u32,
                                    xoff as u32, ldx as u32]);
        p.u[8..12].copy_from_slice(&sh.extra);
        p.f[0] = sh.f0;
        let mut bufs = vec![x, y, &sh.wq];
        match lin.fmt {
            WFmt::Bf16 => {}
            WFmt::Rtn { .. } => bufs.push(sh.aux.as_ref().expect("rtn aux")),
            WFmt::Nra { .. } => {
                bufs.push(sh.aux.as_ref().expect("nra aux"));
                bufs.push(sh.mods.as_ref().unwrap_or(dummy));
            }
        }
        let groups = if gemm {
            ((sh.rows as u32).div_ceil(64), (m as u32).div_ceil(64), 1)
        } else {
            let (gx, gy) = grid((sh.rows as u32).div_ceil(8));
            (gx, gy, 1)
        };
        let mt = if gemm { 0 } else { (m as u32).next_power_of_two() };
        st.push(Kernel::MatMul { f: lin.fmt, gemm, mt }, bufs, p, groups);
    }
}
