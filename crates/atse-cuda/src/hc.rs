//! Hyper-connection hybrid models (kernels/hc.cu, 2026-12-24): several residual streams per token, a hashed n-gram
//! memory and block-selecting attention. Every buffer is f32 unless noted; C = streams * hidden.

use super::{bad, i32c, Context, DView, Result, F32, I32};

/// Rows of the n-gram memory's conv history; a rollback may drop up to [`HC_BACK`] of them.
pub const HC_HIST: usize = 25;
pub const HC_BACK: usize = 16;
/// Raw index keys kept per layer (rows of 128, row = position % HC_RING).
pub const HC_RING: usize = 64;
/// Blocks kept per query, tokens per block, index head width, index query heads.
pub const HC_SEL: usize = 512;
pub const HC_BLK: usize = 4;
pub const HC_IDX: usize = 128;
pub const HC_QH: usize = 4;

impl Context {
    /// True when the backend has the hyper-connection kernels.
    pub fn has_hc(&self) -> bool {
        let a = self.api();
        a.hc_spread.is_some() && a.hc_norm.is_some() && a.hc_act.is_some() && a.hc_mix.is_some() && a.hc_add.is_some()
            && a.hc_ple.is_some() && a.hc_ple_back.is_some() && a.hc_gated_norm.is_some() && a.hc_qsa_index.is_some()
            && a.hc_qsa_attn.is_some()
    }

    /// The single-step kernels ([`Self::hc_mix1`], [`Self::hc_qsa_step`]) are in this backend build.
    pub fn has_hc_step(&self) -> bool {
        self.api().hc_mix1.is_some() && self.api().hc_qsa_step.is_some()
    }

    /// Scratch bytes of [`Self::hc_mix1`].
    pub fn hc_mix1_bytes(t: usize, streams: usize, hidden: usize, rank: usize) -> u64 {
        (t * (streams * hidden / 128) * (rank + 1 + streams)) as u64 * F32
    }

    /// Scratch bytes of [`Self::hc_qsa_step`]: 17 blocks of 128 rows per head, [2 + 256] each.
    pub fn hc_qsa_step_bytes(t: usize, heads: usize) -> u64 {
        (t * heads * 17 * 258) as u64 * F32
    }

    /// A whole mixing block for a few rows: `mixed` [t][hidden] and, with `inj`, the inject weights, as [`Self::hc_norm`],
    /// both low-rank products (symmetric int8 tensors with their groups), [`Self::hc_act`] and [`Self::hc_mix`] in turn.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix1(&self, x: DView, norm: DView, down: (DView, usize), up: (DView, usize), inj: Option<(DView, DView)>, part: DView,
                   mixed: DView, t: usize, streams: usize, hidden: usize, rank: usize, eps: f32) -> Result<()> {
        let f = self.api().hc_mix1.ok_or_else(|| bad("hc_mix1: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64;
        let q = |g: usize, k: u64, n: u64| n * k + n * (k / g.max(1) as u64) * 2;
        x.need(t as u64 * c * F32, "hc_mix1 x")?;
        norm.need(c * F32, "hc_mix1 norm")?;
        down.0.need(q(down.1, c, rank as u64), "hc_mix1 down")?;
        up.0.need(q(up.1, rank as u64, c), "hc_mix1 up")?;
        part.need(Self::hc_mix1_bytes(t, streams, hidden, rank), "hc_mix1 part")?;
        mixed.need((t * hidden) as u64 * F32, "hc_mix1 mixed")?;
        let (w, o) = match inj {
            Some((w, o)) => {
                w.need(streams as u64 * c * F32, "hc_mix1 inj")?;
                o.need((t * streams) as u64 * F32, "hc_mix1 inject")?;
                (w.ptr, o.ptr)
            }
            None => (0, 0),
        };
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), x.ptr, norm.ptr, down.0.ptr, i32c(down.1)?, up.0.ptr, i32c(up.1)?, w, part.ptr, mixed.ptr, o, i32c(t)?,
              i32c(streams)?, i32c(hidden)?, i32c(rank)?, eps)
        })
    }

    /// [`Self::hc_qsa_attn`] for a few rows, every head split over the card; `part` = [`Self::hc_qsa_step_bytes`].
    #[allow(clippy::too_many_arguments)]
    pub fn hc_qsa_step(&self, qk: DView, keys: DView, q: DView, kc: DView, vc: DView, positions: DView, score: DView, sel: DView,
                       part: DView, out: DView, t: usize, heads: usize, kv_heads: usize, stride: usize, max_blocks: usize,
                       kv8: bool) -> Result<()> {
        let f = self.api().hc_qsa_step.ok_or_else(|| bad("hc_qsa_step: not in this CUDA backend build"))?;
        qk.need((t * (HC_QH + 1) * HC_IDX) as u64 * F32, "hc_qsa_step qk")?;
        keys.need((max_blocks * HC_IDX * 2) as u64, "hc_qsa_step keys")?;
        q.need((t * heads * 256) as u64 * F32, "hc_qsa_step q")?;
        out.need((t * heads * 256) as u64 * F32, "hc_qsa_step out")?;
        let (kb, vb) = if kv8 {
            (Self::hyb_kv8_k_bytes(kv_heads, stride), Self::hyb_kv8_v_bytes(kv_heads, stride))
        } else {
            ((kv_heads * stride * 256 * 2) as u64, (kv_heads * stride * 256 * 2) as u64)
        };
        kc.need(kb, "hc_qsa_step kc")?;
        vc.need(vb, "hc_qsa_step vc")?;
        positions.need(t as u64 * I32, "hc_qsa_step positions")?;
        score.need((t * max_blocks) as u64 * I32, "hc_qsa_step score")?;
        sel.need((t * (HC_SEL + 2)) as u64 * I32, "hc_qsa_step sel")?;
        part.need(Self::hc_qsa_step_bytes(t, heads), "hc_qsa_step part")?;
        if max_blocks * HC_BLK > stride {
            return Err(bad("hc_qsa_step: more index blocks than cache rows"));
        }
        // SAFETY: sizes checked above; the caller keeps every position < stride.
        self.check(unsafe {
            f(self.raw(), qk.ptr, keys.ptr, q.ptr, kc.ptr, vc.ptr, positions.ptr, score.ptr, sel.ptr, part.ptr, out.ptr, i32c(t)?,
              i32c(heads)?, i32c(kv_heads)?, i32c(stride)?, i32c(max_blocks)?, kv8 as i32)
        })
    }

    /// Bytes per query of the selection mask ([`Self::hc_qsa_mask`]).
    pub fn hc_mask_stride(max_blocks: usize) -> usize {
        (max_blocks + 1).div_ceil(32) * 4
    }

    /// The selected blocks of `t` queries as bits: `mask` [t][stride] bytes, bit b of byte i = block 8 i + b (the incomplete
    /// last block included). `score` and `sel` are scratch as in [`Self::hc_qsa_attn`].
    #[allow(clippy::too_many_arguments)]
    pub fn hc_qsa_mask(&self, qk: DView, keys: DView, positions: DView, score: DView, sel: DView, mask: DView, t: usize,
                       max_blocks: usize) -> Result<()> {
        let f = self.api().hc_qsa_mask.ok_or_else(|| bad("hc_qsa_mask: not in this CUDA backend build"))?;
        let stride = Self::hc_mask_stride(max_blocks);
        qk.need((t * (HC_QH + 1) * HC_IDX) as u64 * F32, "hc_qsa_mask qk")?;
        keys.need((max_blocks * HC_IDX * 2) as u64, "hc_qsa_mask keys")?;
        positions.need(t as u64 * I32, "hc_qsa_mask positions")?;
        score.need((t * max_blocks) as u64 * I32, "hc_qsa_mask score")?;
        sel.need((t * (HC_SEL + 2)) as u64 * I32, "hc_qsa_mask sel")?;
        mask.need((t * stride) as u64, "hc_qsa_mask mask")?;
        // SAFETY: sizes checked above.
        self.check(unsafe {
            f(self.raw(), qk.ptr, keys.ptr, positions.ptr, score.ptr, sel.ptr, mask.ptr, i32c(stride)?, i32c(t)?, i32c(max_blocks)?)
        })
    }

    /// [`Self::hc_qsa_mask`] and the masked tensor-core prompt attention are there and run on this device.
    pub fn has_hc_mask(&self, heads: usize, kv_heads: usize) -> bool {
        self.api().hc_qsa_mask.is_some() && self.api().hyb_attn_prefill_mask.is_some() && self.has_hyb_attn_prefill(heads, kv_heads)
    }

    /// Prompt attention (consecutive positions, already stored; f16 caches of `rows` rows) over the masked positions only.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_attn_prefill_mask(&self, q: DView, k: DView, v: DView, positions: DView, out: DView, mask: DView, stride: usize,
                                 t: usize, heads: usize, kv_heads: usize, rows: usize, last: usize) -> Result<()> {
        let f = self.api().hyb_attn_prefill_mask.ok_or_else(|| bad("hyb_attn_prefill_mask: not in this CUDA backend build"))?;
        q.need((t * heads * 256) as u64 * F32, "hyb_attn_prefill_mask q")?;
        out.need((t * heads * 256) as u64 * F32, "hyb_attn_prefill_mask out")?;
        k.need((kv_heads * rows * 256 * 2) as u64, "hyb_attn_prefill_mask k")?;
        v.need((kv_heads * rows * 256 * 2) as u64, "hyb_attn_prefill_mask v")?;
        positions.need(t as u64 * I32, "hyb_attn_prefill_mask positions")?;
        mask.need((t * stride) as u64, "hyb_attn_prefill_mask mask")?;
        if last >= rows || last / 32 >= stride {
            return Err(bad("hyb_attn_prefill_mask: position past the caches or the mask"));
        }
        // SAFETY: sizes checked above; the library validates the shape, the alignment and the device.
        self.check(unsafe {
            f(self.raw(), q.ptr, k.ptr, v.ptr, positions.ptr, out.ptr, mask.ptr, i32c(stride)?, i32c(t)?, i32c(heads)?,
              i32c(kv_heads)?, i32c(rows)?)
        })
    }

    /// Block-selecting attention can read the hybrid 8-bit cache.
    pub fn has_hc_kv8(&self) -> bool {
        self.has_hyb_kv8() && self.api().hc_qsa_attn8.is_some()
    }

    /// `x` [t][streams][hidden] = `streams` copies of the rows of `e` [t][hidden].
    pub fn hc_spread(&self, e: DView, x: DView, t: usize, streams: usize, hidden: usize) -> Result<()> {
        let f = self.api().hc_spread.ok_or_else(|| bad("hc_spread: not in this CUDA backend build"))?;
        e.need((t * hidden) as u64 * F32, "hc_spread e")?;
        x.need((t * streams * hidden) as u64 * F32, "hc_spread x")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), e.ptr, x.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?) })
    }

    /// Bytes of one stored row of a 4-bit n-gram table: the codes, then an f16 scale per `group` values.
    pub fn hc_ngram_row_bytes(dim: usize, group: usize) -> usize {
        dim / 2 + 2 * (dim / group)
    }

    pub fn has_hc_ngram_rows(&self) -> bool {
        self.api().hc_ngram_rows.is_some()
    }

    /// `rows` stored rows of a 4-bit n-gram table as f32 `e` [rows][dim].
    pub fn hc_ngram_rows(&self, raw: DView, e: DView, rows: usize, dim: usize, group: usize) -> Result<()> {
        let f = self.api().hc_ngram_rows.ok_or_else(|| bad("hc_ngram_rows: not in this CUDA backend build"))?;
        raw.need((rows * Self::hc_ngram_row_bytes(dim, group)) as u64, "hc_ngram_rows raw")?;
        e.need((rows * dim) as u64 * F32, "hc_ngram_rows e")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), raw.ptr, e.ptr, i32c(rows)?, i32c(dim)?, i32c(group)?) })
    }

    /// RMSNorm of every stream on its own; `w` [C] already holds 1 + w.
    pub fn hc_norm(&self, x: DView, w: DView, y: DView, t: usize, streams: usize, hidden: usize, eps: f32) -> Result<()> {
        let f = self.api().hc_norm.ok_or_else(|| bad("hc_norm: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64 * F32;
        x.need(t as u64 * c, "hc_norm x")?;
        y.need(t as u64 * c, "hc_norm y")?;
        w.need(c, "hc_norm w")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, y.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?, eps) })
    }

    /// 12-29: a mixing block of a prompt piece whose normalized streams `a` and gates `b` are half-size numbers; both low-rank products
    /// are symmetric int8 matrices (payload, group). `sc`: scratch of [`Self::q8_i8_gemm_tc`]; `lo` [t][rank].
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_in_half(&self, x: DView, norm: DView, down: (DView, usize), up: (DView, usize), inj: Option<(DView, DView)>, sc: DView,
                          (a, b, lo): (DView, DView, DView), mixed: DView, t: usize, streams: usize, hidden: usize, rank: usize, eps: f32) -> Result<()> {
        let api = self.api();
        let miss = || bad("hc_mix_in_half: not in this CUDA backend build");
        let (fnorm, fmix, fq) = (api.hc_norm_half.ok_or_else(miss)?, api.hc_mix_half.ok_or_else(miss)?, api.q8_i8_gemm_tc_half.ok_or_else(miss)?);
        let c = streams * hidden;
        let q = |g: usize, k: usize, n: usize| (n * k + n * (k / g.max(1)) * 2) as u64;
        x.need((t * c) as u64 * F32, "hc_mix_in_half x")?;
        norm.need(c as u64 * F32, "hc_mix_in_half norm")?;
        down.0.need(q(down.1, c, rank), "hc_mix_in_half down")?;
        up.0.need(q(up.1, rank, c), "hc_mix_in_half up")?;
        sc.need((t * (c + c / 8).max(rank + rank / 8)) as u64, "hc_mix_in_half scratch")?;
        a.need((t * c * 2) as u64, "hc_mix_in_half a")?;
        b.need((t * c * 2) as u64, "hc_mix_in_half b")?;
        lo.need((t * rank) as u64 * F32, "hc_mix_in_half lo")?;
        mixed.need((t * hidden) as u64 * F32, "hc_mix_in_half mixed")?;
        let (w, o) = match inj {
            Some((w, o)) => {
                w.need((streams * c) as u64 * F32, "hc_mix_in_half inj")?;
                o.need((t * streams) as u64 * F32, "hc_mix_in_half inject")?;
                (w.ptr, o.ptr)
            }
            None => (0, 0),
        };
        let (ti, si, hi, ci, ri) = (i32c(t)?, i32c(streams)?, i32c(hidden)?, i32c(c)?, i32c(rank)?);
        // SAFETY: sizes checked above; the library checks the rest.
        self.check(unsafe { fnorm(self.raw(), x.ptr, norm.ptr, a.ptr, ti, si, hi, eps) })?;
        self.check(unsafe { fq(self.raw(), a.ptr, sc.ptr, down.0.ptr, lo.ptr, ri, ci, i32c(down.1)?, ti, 1) })?;
        self.hc_act(lo, t, rank, streams)?;
        self.check(unsafe { fq(self.raw(), lo.ptr, sc.ptr, up.0.ptr, b.ptr, ci, ri, i32c(up.1)?, ti, 2) })?;
        self.check(unsafe { fmix(self.raw(), a.ptr, b.ptr, w, mixed.ptr, o, ti, si, hi) })
    }

    pub fn has_hc_half(&self) -> bool {
        let a = self.api();
        self.has_q8_tc() && a.hc_norm_half.is_some() && a.hc_mix_half.is_some() && a.q8_i8_gemm_tc_half.is_some()
    }

    /// `lo` [t][rank] = silu(lo / streams), in place.
    pub fn hc_act(&self, lo: DView, t: usize, rank: usize, streams: usize) -> Result<()> {
        let f = self.api().hc_act.ok_or_else(|| bad("hc_act: not in this CUDA backend build"))?;
        lo.need((t * rank) as u64 * F32, "hc_act lo")?;
        // SAFETY: size checked above.
        self.check(unsafe { f(self.raw(), lo.ptr, i32c(t)?, i32c(rank)?, i32c(streams)?) })
    }

    /// `mixed` [t][hidden] = mean over the streams of xn * sigmoid(up); with `inj` = (weight [streams][C], out
    /// [t][streams]) also out = 2 sigmoid(weight . xn / streams).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix(&self, xn: DView, up: DView, inj: Option<(DView, DView)>, mixed: DView, t: usize, streams: usize,
                  hidden: usize) -> Result<()> {
        let f = self.api().hc_mix.ok_or_else(|| bad("hc_mix: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64 * F32;
        xn.need(t as u64 * c, "hc_mix xn")?;
        up.need(t as u64 * c, "hc_mix up")?;
        mixed.need((t * hidden) as u64 * F32, "hc_mix mixed")?;
        let (w, o) = match inj {
            Some((w, o)) => {
                w.need(streams as u64 * c, "hc_mix inj")?;
                o.need((t * streams) as u64 * F32, "hc_mix inject")?;
                (w.ptr, o.ptr)
            }
            None => (0, 0),
        };
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), xn.ptr, up.ptr, w, mixed.ptr, o, i32c(t)?, i32c(streams)?, i32c(hidden)?) })
    }

    /// `x` [t][streams][hidden] += `o` [t][hidden] * `inject` [t][streams].
    pub fn hc_add(&self, x: DView, o: DView, inject: DView, t: usize, streams: usize, hidden: usize) -> Result<()> {
        let f = self.api().hc_add.ok_or_else(|| bad("hc_add: not in this CUDA backend build"))?;
        x.need((t * streams * hidden) as u64 * F32, "hc_add x")?;
        o.need((t * hidden) as u64 * F32, "hc_add o")?;
        inject.need((t * streams) as u64 * F32, "hc_add inject")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, o.ptr, inject.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?) })
    }

    /// 12-28: [`Self::hc_add_norm`] and [`Self::hc_mix_inject`] are in this backend build and take this shape.
    pub fn has_hc_fused(&self, streams: usize, hidden: usize) -> bool {
        self.api().hc_add_norm.is_some() && self.api().hc_mix_inject.is_some() && streams == 4 && hidden % 256 == 0 && hidden <= 2048
    }

    /// [`Self::hc_add`] then [`Self::hc_norm`] in one pass, with the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_add_norm(&self, x: DView, o: DView, inject: DView, w: DView, y: DView, t: usize, streams: usize, hidden: usize,
                       eps: f32) -> Result<()> {
        let f = self.api().hc_add_norm.ok_or_else(|| bad("hc_add_norm: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64 * F32;
        x.need(t as u64 * c, "hc_add_norm x")?;
        y.need(t as u64 * c, "hc_add_norm y")?;
        w.need(c, "hc_add_norm w")?;
        o.need((t * hidden) as u64 * F32, "hc_add_norm o")?;
        inject.need((t * streams) as u64 * F32, "hc_add_norm inject")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, o.ptr, inject.ptr, w.ptr, y.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?, eps) })
    }

    /// [`Self::hc_mix`] with its inject weights in one pass, with the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_inject(&self, xn: DView, up: DView, inj: DView, mixed: DView, inject: DView, t: usize, streams: usize,
                         hidden: usize) -> Result<()> {
        let f = self.api().hc_mix_inject.ok_or_else(|| bad("hc_mix_inject: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64 * F32;
        xn.need(t as u64 * c, "hc_mix_inject xn")?;
        up.need(t as u64 * c, "hc_mix_inject up")?;
        inj.need(streams as u64 * c, "hc_mix_inject inj")?;
        mixed.need((t * hidden) as u64 * F32, "hc_mix_inject mixed")?;
        inject.need((t * streams) as u64 * F32, "hc_mix_inject inject")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), xn.ptr, up.ptr, inj.ptr, mixed.ptr, inject.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?) })
    }

    /// The n-gram memory's contribution, added to `x`: `key` [t][C] (overwritten) and `val` [t][hidden] are the
    /// projections of the looked-up rows; `norms` = key, query, conv norm weights [C] (1 + w); `conv` [C][4];
    /// `scratch` [t][C]; `hist` [HC_HIST][C] is the sequence's state.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_ple(&self, x: DView, key: DView, val: DView, norms: [DView; 3], conv: DView, scratch: DView, hist: DView,
                  t: usize, streams: usize, hidden: usize, eps: f32) -> Result<()> {
        let f = self.api().hc_ple.ok_or_else(|| bad("hc_ple: not in this CUDA backend build"))?;
        let c = (streams * hidden) as u64 * F32;
        x.need(t as u64 * c, "hc_ple x")?;
        key.need(t as u64 * c, "hc_ple key")?;
        scratch.need(t as u64 * c, "hc_ple scratch")?;
        val.need((t * hidden) as u64 * F32, "hc_ple val")?;
        for n in &norms {
            n.need(c, "hc_ple norm")?;
        }
        conv.need(4 * c, "hc_ple conv")?;
        hist.need(HC_HIST as u64 * c, "hc_ple hist")?;
        // SAFETY: sizes checked above.
        self.check(unsafe {
            f(self.raw(), x.ptr, key.ptr, val.ptr, norms[0].ptr, norms[1].ptr, norms[2].ptr, conv.ptr, scratch.ptr,
              hist.ptr, i32c(t)?, i32c(streams)?, i32c(hidden)?, eps)
        })
    }

    /// Drop the last `n` (<= HC_BACK) positions of the conv history.
    pub fn hc_ple_back(&self, hist: DView, n: usize, channels: usize) -> Result<()> {
        let f = self.api().hc_ple_back.ok_or_else(|| bad("hc_ple_back: not in this CUDA backend build"))?;
        hist.need((HC_HIST * channels) as u64 * F32, "hc_ple_back hist")?;
        // SAFETY: size checked above.
        self.check(unsafe { f(self.raw(), hist.ptr, i32c(n)?, i32c(channels)?) })
    }

    /// [`Self::hyb_gated_norm`] with a sigmoid gate (value heads of 128).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_gated_norm(&self, o: DView, z: DView, w: DView, t: usize, v_heads: usize, stride: usize, eps: f32) -> Result<()> {
        let f = self.api().hc_gated_norm.ok_or_else(|| bad("hc_gated_norm: not in this CUDA backend build"))?;
        if t == 0 {
            return Err(bad("hc_gated_norm: no tokens"));
        }
        let n = ((t - 1) * stride + v_heads * 128) as u64 * F32;
        o.need(n, "hc_gated_norm o")?;
        z.need(n, "hc_gated_norm z")?;
        w.need(128 * F32, "hc_gated_norm w")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), o.ptr, z.ptr, w.ptr, i32c(t)?, i32c(v_heads)?, i32c(stride)?, eps) })
    }

    /// Block index of a chunk: `qk` [t][(HC_QH + 1) * 128] = index queries | raw keys; the queries are normalized and
    /// roped in place, the keys of the blocks the chunk completes go to `keys` (f16 [max_blocks][128]), the last raw
    /// keys to `ring` [HC_RING][128]. The chunk's positions must be consecutive.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_qsa_index(&self, qk: DView, wq: DView, wk: DView, positions: DView, keys: DView, ring: DView, t: usize,
                        rot: usize, max_blocks: usize, theta: f32, eps: f32) -> Result<()> {
        let f = self.api().hc_qsa_index.ok_or_else(|| bad("hc_qsa_index: not in this CUDA backend build"))?;
        qk.need((t * (HC_QH + 1) * HC_IDX) as u64 * F32, "hc_qsa_index qk")?;
        wq.need(HC_IDX as u64 * F32, "hc_qsa_index wq")?;
        wk.need(HC_IDX as u64 * F32, "hc_qsa_index wk")?;
        positions.need(t as u64 * I32, "hc_qsa_index positions")?;
        keys.need((max_blocks * HC_IDX * 2) as u64, "hc_qsa_index keys")?;
        ring.need((HC_RING * HC_IDX) as u64 * F32, "hc_qsa_index ring")?;
        // SAFETY: sizes checked above; blocks past max_blocks are skipped by the kernel.
        self.check(unsafe {
            f(self.raw(), qk.ptr, wq.ptr, wk.ptr, positions.ptr, keys.ptr, ring.ptr, i32c(t)?, i32c(rot)?,
              i32c(max_blocks)?, theta, eps)
        })
    }

    /// Attention of `q` [t][heads][256] over each query's HC_SEL best blocks and its incomplete last block (half caches
    /// [kv_heads][stride][256], or the 8-bit cache of `stride` rows with `kv8` = tokens of the whole step and its last
    /// position + 1); `score` u32 [t][max_blocks] and `sel` i32 [t][HC_SEL + 2] are scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_qsa_attn(&self, qk: DView, keys: DView, q: DView, kc: DView, vc: DView, positions: DView, score: DView,
                       sel: DView, out: DView, t: usize, heads: usize, kv_heads: usize, stride: usize, max_blocks: usize,
                       kv8: Option<(usize, usize)>) -> Result<()> {
        qk.need((t * (HC_QH + 1) * HC_IDX) as u64 * F32, "hc_qsa_attn qk")?;
        keys.need((max_blocks * HC_IDX * 2) as u64, "hc_qsa_attn keys")?;
        q.need((t * heads * 256) as u64 * F32, "hc_qsa_attn q")?;
        out.need((t * heads * 256) as u64 * F32, "hc_qsa_attn out")?;
        let (kb, vb) = match kv8 {
            Some(_) => (Self::hyb_kv8_k_bytes(kv_heads, stride), Self::hyb_kv8_v_bytes(kv_heads, stride)),
            None => ((kv_heads * stride * 256 * 2) as u64, (kv_heads * stride * 256 * 2) as u64),
        };
        kc.need(kb, "hc_qsa_attn kc")?;
        vc.need(vb, "hc_qsa_attn vc")?;
        positions.need(t as u64 * I32, "hc_qsa_attn positions")?;
        score.need((t * max_blocks) as u64 * I32, "hc_qsa_attn score")?;
        sel.need((t * (HC_SEL + 2)) as u64 * I32, "hc_qsa_attn sel")?;
        if max_blocks * HC_BLK > stride {
            return Err(bad("hc_qsa_attn: more index blocks than cache rows"));
        }
        if let Some((step, end)) = kv8 {
            let f = self.api().hc_qsa_attn8.ok_or_else(|| bad("hc_qsa_attn8: not in this CUDA backend build"))?;
            // SAFETY: sizes checked above; the caller keeps every position < stride.
            return self.check(unsafe {
                f(self.raw(), qk.ptr, keys.ptr, q.ptr, kc.ptr, vc.ptr, positions.ptr, score.ptr, sel.ptr, out.ptr, i32c(t)?,
                  i32c(heads)?, i32c(kv_heads)?, i32c(stride)?, i32c(max_blocks)?, if step > 128 { i32c(end)? } else { 0 })
            });
        }
        let f = self.api().hc_qsa_attn.ok_or_else(|| bad("hc_qsa_attn: not in this CUDA backend build"))?;
        // SAFETY: sizes checked above; the caller keeps every position < stride.
        self.check(unsafe {
            f(self.raw(), qk.ptr, keys.ptr, q.ptr, kc.ptr, vc.ptr, positions.ptr, score.ptr, sel.ptr, out.ptr, i32c(t)?,
              i32c(heads)?, i32c(kv_heads)?, i32c(stride)?, i32c(max_blocks)?)
        })
    }
}
