//! Picture network (kernels/vision.cu, 2026-12-24) and the three-axis rotary positions its tokens need. n patches of width c;
//! weights and intermediate rows bf16, sums f32.

use super::{bad, i32c, Context, DView, Result, BF16, F32, I32};

/// Width of a head in the attention buffers of the picture network (heads of up to this many values, zeros after them).
pub const VIS_PAD: usize = 80;

impl Context {
    /// True when the backend can run pictures.
    pub fn has_vision(&self) -> bool {
        let a = self.api();
        a.vis_norm.is_some() && a.vis_act.is_some() && a.vis_add.is_some() && a.vis_qkv.is_some() && a.vis_attn.is_some()
            && a.vis_put.is_some() && a.hyb_rope_rows.is_some()
    }

    /// y (bf16) = layer norm of the rows of x (f32), scaled by w and shifted by b.
    pub fn vis_norm(&self, x: DView, w: DView, b: DView, y: DView, n: usize, c: usize, eps: f32) -> Result<()> {
        let f = self.api().vis_norm.ok_or_else(|| bad("vis_norm: not in this CUDA backend build"))?;
        x.need((n * c) as u64 * F32, "vis_norm x")?;
        y.need((n * c) as u64 * BF16, "vis_norm y")?;
        w.need(c as u64 * BF16, "vis_norm w")?;
        b.need(c as u64 * BF16, "vis_norm b")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, b.ptr, y.ptr, i32c(n)?, i32c(c)?, eps) })
    }

    /// out (bf16) = act(y + bias): 0 none, 1 GELU (tanh), 2 GELU (erf).
    pub fn vis_act(&self, y: DView, bias: DView, out: DView, n: usize, c: usize, act: i32) -> Result<()> {
        let f = self.api().vis_act.ok_or_else(|| bad("vis_act: not in this CUDA backend build"))?;
        y.need((n * c) as u64 * F32, "vis_act y")?;
        out.need((n * c) as u64 * BF16, "vis_act out")?;
        bias.need(c as u64 * BF16, "vis_act bias")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), y.ptr, bias.ptr, out.ptr, i32c(n)?, i32c(c)?, act) })
    }

    /// x += y + bias (f32).
    pub fn vis_add(&self, x: DView, y: DView, bias: DView, n: usize, c: usize) -> Result<()> {
        let f = self.api().vis_add.ok_or_else(|| bad("vis_add: not in this CUDA backend build"))?;
        x.need((n * c) as u64 * F32, "vis_add x")?;
        y.need((n * c) as u64 * F32, "vis_add y")?;
        bias.need(c as u64 * BF16, "vis_add bias")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, y.ptr, bias.ptr, i32c(n)?, i32c(c)?) })
    }

    /// Heads h0 .. h0 + nh of the projection, y (f32) [3][n][nh][hd] + bias [3 * c] -> rotated queries q (f32) [n][nh][pad], keys and
    /// values k, v (f16) [nh][n][pad]; `hw` [n][2] i32: the patches' rows and columns.
    #[allow(clippy::too_many_arguments)]
    pub fn vis_qkv(&self, y: DView, bias: DView, hw: DView, q: DView, k: DView, v: DView, n: usize, c: usize, (h0, nh): (usize, usize),
                   hd: usize, theta: f32) -> Result<()> {
        let f = self.api().vis_qkv.ok_or_else(|| bad("vis_qkv: not in this CUDA backend build"))?;
        y.need((3 * n * nh * hd) as u64 * F32, "vis_qkv y")?;
        bias.need(3 * c as u64 * BF16, "vis_qkv bias")?;
        hw.need(2 * n as u64 * I32, "vis_qkv hw")?;
        q.need((n * nh * VIS_PAD) as u64 * F32, "vis_qkv q")?;
        k.need((n * nh * VIS_PAD) as u64 * BF16, "vis_qkv k")?;
        v.need((n * nh * VIS_PAD) as u64 * BF16, "vis_qkv v")?;
        // SAFETY: sizes checked above; the library checks the heads against c.
        self.check(unsafe {
            f(self.raw(), y.ptr, bias.ptr, hw.ptr, q.ptr, k.ptr, v.ptr, i32c(n)?, i32c(c)?, i32c(h0)?, i32c(nh)?, i32c(hd)?, VIS_PAD as i32, theta)
        })
    }

    /// Attention of every row over all `n` rows (tensor cores), on the buffers of [`Self::vis_qkv`]; out (f32) [n][nh][pad]; `ends`:
    /// n i32 of scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn vis_attn(&self, q: DView, k: DView, v: DView, ends: DView, out: DView, n: usize, nh: usize, hd: usize) -> Result<()> {
        let f = self.api().vis_attn.ok_or_else(|| bad("vis_attn: not in this CUDA backend build"))?;
        let e = (n * nh * VIS_PAD) as u64;
        q.need(e * F32, "vis_attn q")?;
        k.need(e * BF16, "vis_attn k")?;
        v.need(e * BF16, "vis_attn v")?;
        out.need(e * F32, "vis_attn out")?;
        ends.need(n as u64 * I32, "vis_attn ends")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), q.ptr, k.ptr, v.ptr, ends.ptr, out.ptr, i32c(n)?, i32c(nh)?, i32c(hd)?) })
    }

    /// Outputs y (f32) [n][nh][pad] of heads h0 .. into their columns of out (bf16) [n][c].
    #[allow(clippy::too_many_arguments)]
    pub fn vis_put(&self, y: DView, out: DView, n: usize, c: usize, (h0, nh): (usize, usize), hd: usize) -> Result<()> {
        let f = self.api().vis_put.ok_or_else(|| bad("vis_put: not in this CUDA backend build"))?;
        y.need((n * nh * VIS_PAD) as u64 * F32, "vis_put y")?;
        out.need((n * c) as u64 * BF16, "vis_put out")?;
        // SAFETY: sizes checked above; the library checks the heads against c.
        self.check(unsafe { f(self.raw(), y.ptr, out.ptr, i32c(n)?, i32c(c)?, i32c(h0)?, i32c(nh)?, i32c(hd)?, VIS_PAD as i32) })
    }

    /// While set, the attention of the hybrid models takes the rotary positions of the row whose slot number is at `pos` + i from
    /// `rows` [..][3] (time, row, column; i32); `section` = angles per axis. None: position = slot.
    pub fn hyb_rope_rows(&self, rows: Option<(DView, DView)>, section: [usize; 3]) -> Result<()> {
        let Some(f) = self.api().hyb_rope_rows else {
            return if rows.is_none() { Ok(()) } else { Err(bad("hyb_rope_rows: not in this CUDA backend build")) };
        };
        let (p, r) = match rows {
            Some((p, r)) => {
                r.need(p.bytes * 3, "hyb_rope_rows rows")?;
                (p.ptr, r.ptr)
            }
            None => (0, 0),
        };
        // SAFETY: both buffers outlive their use (the engine's work buffers); sizes checked above.
        self.check(unsafe { f(self.raw(), p, r, i32c(section[1])?, i32c(section[2])?) })
    }
}
