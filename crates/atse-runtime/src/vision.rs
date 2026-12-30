//! Pictures for the hybrid models (2026-12-24): decode, resize, cut into patches, and run the picture network that turns each
//! 2 x 2 group of 16 x 16 patches into one input row of the language model.
//!
//! The network (~0.9 GB) stays in the file: every block is sent to the card when it is needed (30 MB, about a millisecond) and
//! overwritten by the next, so pictures cost no standing card memory. Reference: transformers `Qwen3_5VisionModel` and its fast
//! image processor.

use std::{path::Path, sync::Arc};

use atse_cuda::{vision::VIS_PAD, Context, DView, DeviceBuffer, PinnedBuffer};
use atse_shards::ShardedModel;
use serde_json::Value;

use crate::{Result, RuntimeError};

/// Pixels a picture is scaled to at least / at most (1,024 pixels = one input row).
pub const MIN_PIXELS: usize = 65_536;
pub const MAX_PIXELS: usize = 2_097_152;
/// Rows per product with a large result; heads per attention call.
const TILE: usize = 1024;
const HEADS: usize = 4;

fn bad(m: impl Into<String>) -> RuntimeError {
    RuntimeError::Input(m.into())
}

/// An 8-bit RGB picture.
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// PNG, JPEG, WebP, GIF (first frame) or BMP; transparent parts become white.
pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    let mut rd = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| bad(format!("picture: {e}")))?;
    let mut lim = image::Limits::default();
    (lim.max_image_width, lim.max_image_height, lim.max_alloc) = (Some(20_000), Some(20_000), Some(512 << 20));
    rd.limits(lim);
    let img = rd.decode().map_err(|e| bad(format!("picture: {e}")))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = if img.color().has_alpha() {
        img.to_rgba8().pixels().flat_map(|p| {
            let a = p[3] as u32;
            [0, 1, 2].map(|c| ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8)
        }).collect()
    } else {
        img.to_rgb8().into_raw()
    };
    Ok(Rgb { w, h, px })
}

/// Size a picture is scaled to: multiples of `f`, shape kept, pixels within the limits.
pub fn fit(h: usize, w: usize, f: usize, min: usize, max: usize) -> Result<(usize, usize)> {
    if h == 0 || w == 0 || h.max(w) as f64 / h.min(w) as f64 > 200.0 {
        return Err(bad(format!("picture of {w} x {h}: sides may differ 200 times at most")));
    }
    let (hf, wf, ff) = (h as f64, w as f64, f as f64);
    let near = |x: f64| ((x / ff).round_ties_even() * ff) as usize;
    let (mut a, mut b) = (near(hf).max(f), near(wf).max(f));
    if a * b > max {
        let s = (hf * wf / max as f64).sqrt();
        a = f.max((hf / s / ff).floor() as usize * f);
        b = f.max((wf / s / ff).floor() as usize * f);
    } else if a * b < min {
        let s = (min as f64 / (hf * wf)).sqrt();
        a = (hf * s / ff).ceil() as usize * f;
        b = (wf * s / ff).ceil() as usize * f;
    }
    Ok((a, b))
}

/// Per output pixel: first input pixel and weights of the bicubic filter (a = -0.5), widened when shrinking.
fn cubic(n: usize, out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n as f64 / out as f64;
    let fs = scale.max(1.0);
    let k = |x: f64| {
        let x = x.abs();
        if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 }
    };
    (0..out).map(|i| {
        let c = (i as f64 + 0.5) * scale;
        let lo = ((c - 2.0 * fs + 0.5) as isize).max(0) as usize;
        let hi = ((c + 2.0 * fs + 0.5) as usize).min(n);
        let w: Vec<f64> = (lo..hi).map(|j| k((j as f64 + 0.5 - c) / fs)).collect();
        let s: f64 = w.iter().sum();
        (lo, w.iter().map(|v| (v / s) as f32).collect())
    }).collect()
}

fn resize(img: &Rgb, h: usize, w: usize) -> Rgb {
    if (img.h, img.w) == (h, w) {
        return Rgb { w, h, px: img.px.clone() };
    }
    let u8r = |v: f32| (v + 0.5).clamp(0.0, 255.0) as u8;
    let cx = cubic(img.w, w);
    let mut mid = vec![0u8; img.h * w * 3];
    for (row, src) in mid.chunks_exact_mut(w * 3).zip(img.px.chunks_exact(img.w * 3)) {
        for (o, (lo, k)) in row.chunks_exact_mut(3).zip(&cx) {
            let mut s = [0f32; 3];
            for (p, v) in src[lo * 3..].chunks_exact(3).zip(k) {
                for c in 0..3 { s[c] += p[c] as f32 * v; }
            }
            for c in 0..3 { o[c] = u8r(s[c]); }
        }
    }
    let mut px = vec![0u8; h * w * 3];
    let mut sum = vec![0f32; w * 3];
    for (row, (lo, k)) in px.chunks_exact_mut(w * 3).zip(cubic(img.h, h)) {
        sum.fill(0.0);
        for (src, v) in mid[lo * w * 3..].chunks_exact(w * 3).zip(&k) {
            for (s, p) in sum.iter_mut().zip(src) { *s += *p as f32 * v; }
        }
        for (o, s) in row.iter_mut().zip(&sum) { *o = u8r(*s); }
    }
    Rgb { w, h, px }
}

/// What the picture network makes of one picture: `rows` = (grid_h / 2) * (grid_w / 2) input rows (f32) for the language model.
pub struct Embedded {
    pub h: usize,
    pub w: usize,
    pub rows: Vec<f32>,
}

pub struct Vision {
    model: Arc<ShardedModel>,
    prefix: String,
    depth: usize,
    c: usize,
    heads: usize,
    inter: usize,
    out: usize,
    patch: usize,
    merge: usize,
    tpatch: usize,
    side: usize,
    pos: Vec<f32>,
    pub max_pixels: usize,
}

/// bf16 tensors of one block, one after the other on the card.
struct Block {
    buf: DeviceBuffer,
    at: Vec<(u64, u64)>,
}

impl Block {
    fn get(&self, i: usize) -> Result<DView> {
        Ok(self.buf.view().slice(self.at[i].0, self.at[i].1)?)
    }
}

impl Vision {
    /// The picture network in the model's own file, or in `<model name>-vision.atse` next to it; None when neither has one.
    pub fn open(model: &Arc<ShardedModel>, path: &Path, cfg: &str) -> Result<Option<Vision>> {
        let top: Value = serde_json::from_str(cfg).map_err(|e| RuntimeError::Unsupported(format!("config.json: {e}")))?;
        let Some(vc) = top.get("vision_config").filter(|v| v.is_object()) else { return Ok(None) };
        const FIRST: &str = "patch_embed.proj.weight";
        let find = |m: &ShardedModel| m.tensor_names().find_map(|n| n.strip_suffix(FIRST).map(str::to_string));
        let (model, prefix) = match find(model) {
            Some(p) => (model.clone(), p),
            None => {
                let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let side = path.with_file_name(format!("{stem}-vision.atse"));
                if !side.is_file() {
                    return Ok(None);
                }
                let m = Arc::new(ShardedModel::open(&side)?);
                match find(&m) {
                    Some(p) => (m, p),
                    None => return Err(RuntimeError::Unsupported(format!("{}: no picture network inside", side.display()))),
                }
            }
        };
        let n = |k: &str, d: usize| vc.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        if vc.get("deepstack_visual_indexes").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
            return Err(RuntimeError::Unsupported("picture network with inputs to deeper layers".into()));
        }
        let mut s = Vision {
            model, prefix, depth: n("depth", 27), c: n("hidden_size", 1152), heads: n("num_heads", 16), inter: n("intermediate_size", 4304),
            out: n("out_hidden_size", 0), patch: n("patch_size", 16), merge: n("spatial_merge_size", 2), tpatch: n("temporal_patch_size", 2),
            side: (n("num_position_embeddings", 2304) as f64).sqrt() as usize, pos: Vec::new(), max_pixels: MAX_PIXELS,
        };
        if s.merge != 2 || s.heads == 0 || s.c / s.heads > VIS_PAD || s.c % s.heads != 0 || s.side < 2 {
            return Err(RuntimeError::Unsupported("picture network of another shape".into()));
        }
        s.pos = s.raw("pos_embed.weight", s.side * s.side * s.c)?.chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        Ok(Some(s))
    }

    fn raw(&self, name: &str, n: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
        let full = format!("{}{name}", self.prefix);
        let f = self.model.shard_of(&full).ok_or_else(|| RuntimeError::Unsupported(format!("picture network without {full}")))?;
        let b = f.tensor_data(&full)?;
        if b.len() != n * 2 {
            return Err(RuntimeError::Unsupported(format!("{full}: {} bytes, expected {} (bf16)", b.len(), n * 2)));
        }
        Ok(b)
    }

    /// Where the named tensors (values each) go in a block, and the block's bytes.
    fn layout(names: &[(String, usize)]) -> (Vec<(u64, u64)>, usize) {
        let mut end = 0usize;
        let at = names.iter().map(|(_, n)| {
            let a = end.next_multiple_of(256);
            end = a + n * 2;
            (a as u64, (n * 2) as u64)
        }).collect();
        (at, end)
    }

    fn fill(&self, names: &[(String, usize)], into: &mut [u8]) -> Result<()> {
        for ((name, n), (a, b)) in names.iter().zip(Self::layout(names).0) {
            into[a as usize..(a + b) as usize].copy_from_slice(&self.raw(name, *n)?);
        }
        Ok(())
    }

    /// The named tensors on the card; `into` is reused when large enough.
    fn block(&self, ctx: &Context, names: &[(String, usize)], into: Option<Block>) -> Result<Block> {
        let (at, len) = Self::layout(names);
        let mut all = vec![0u8; len];
        self.fill(names, &mut all)?;
        let buf = match into {
            Some(b) if b.buf.bytes() >= all.len() as u64 => b.buf,
            _ => ctx.alloc(all.len() as u64)?,
        };
        buf.upload(&all)?;
        Ok(Block { buf, at })
    }

    /// Input rows a picture of h x w pixels becomes: (rows down, rows across).
    pub fn grid(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        let f = self.patch * self.merge;
        let (a, b) = fit(h, w, f, MIN_PIXELS.min(self.max_pixels), self.max_pixels)?;
        Ok((a / f, b / f))
    }

    /// Patches in the network's order (groups of 2 x 2), each [3][time][16][16] in -1 .. 1, as bf16.
    fn patches(&self, img: &Rgb) -> Vec<u8> {
        let (p, w) = (self.patch, img.w);
        let lut: Vec<[u8; 2]> = (0..256).map(|v| half::bf16::from_f32((v as f32 / 255.0 - 0.5) / 0.5).to_le_bytes()).collect();
        let mut out = Vec::with_capacity(img.px.len() * self.tpatch * 2);
        self.each_patch(img.h / p, img.w / p, |y, x| {
            for c in 0..3 {
                for _ in 0..self.tpatch {
                    for r in 0..p {
                        let o = ((y * p + r) * w + x * p) * 3 + c;
                        for v in img.px[o..].iter().step_by(3).take(p) { out.extend(lut[*v as usize]); }
                    }
                }
            }
        });
        out
    }

    fn each_patch(&self, gh: usize, gw: usize, mut f: impl FnMut(usize, usize)) {
        let m = self.merge;
        for y in (0..gh).step_by(m) {
            for x in (0..gw).step_by(m) {
                for a in 0..m {
                    for b in 0..m { f(y + a, x + b); }
                }
            }
        }
    }

    /// The learned position grid stretched over the picture's patches (bilinear, corners on corners).
    fn positions(&self, gh: usize, gw: usize) -> Vec<f32> {
        let c = self.c;
        let at = |i: usize, n: usize| {
            let v = if n > 1 { i as f32 * (self.side - 1) as f32 / (n - 1) as f32 } else { 0.0 };
            let lo = v.floor() as usize;
            (lo, (lo + 1).min(self.side - 1), v - lo as f32)
        };
        let mut out = Vec::with_capacity(gh * gw * c);
        self.each_patch(gh, gw, |y, x| {
            let ((y0, y1, fy), (x0, x1, fx)) = (at(y, gh), at(x, gw));
            let row = |a: usize, b: usize| &self.pos[(a * self.side + b) * c..][..c];
            let (r00, r01, r10, r11) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            out.extend((0..c).map(|i| (1.0 - fy) * ((1.0 - fx) * r00[i] + fx * r01[i]) + fy * ((1.0 - fx) * r10[i] + fx * r11[i])));
        });
        out
    }

    /// Run the network over one picture.
    pub fn embed(&self, ctx: &Context, img: &Rgb) -> Result<Embedded> {
        if !ctx.has_vision() {
            return Err(RuntimeError::Unsupported("this CUDA backend build has no picture kernels".into()));
        }
        let (h, w) = self.grid(img.h, img.w)?;
        let f = self.patch * self.merge;
        let img = resize(img, h * f, w * f);
        let (gh, gw) = (h * self.merge, w * self.merge);
        let (n, c, heads) = (gh * gw, self.c, self.heads);
        let hd = c / heads;
        let (fl, bf) = (|v: usize| ctx.alloc((v * 4) as u64), |v: usize| ctx.alloc((v * 2) as u64));
        let cut = |b: &DeviceBuffer, r: usize, m: usize, wide: usize, sz: usize| b.view().slice((r * wide * sz) as u64, (m * wide * sz) as u64);
        let names = |l: &[(&str, usize)], pre: &str| l.iter().map(|(a, b)| (format!("{pre}{a}"), *b)).collect::<Vec<_>>();

        // patches -> rows, plus their positions
        let pd = 3 * self.tpatch * self.patch * self.patch;
        let x = ctx.upload_f32(&self.positions(gh, gw))?;
        let nh = HEADS.min(heads);
        let y = fl((n * 3 * nh * hd).max(n * c).max(TILE.min(n) * self.inter))?;
        {
            let px = ctx.upload(&self.patches(&img))?;
            let b = self.block(ctx, &names(&[("weight", c * pd), ("bias", c)], "patch_embed.proj."), None)?;
            ctx.gemm_bf16(px.view(), b.get(0)?, y.view(), n, c, pd, 0.0)?;
            ctx.vis_add(x.view(), y.view(), b.get(1)?, n, c)?;
            ctx.synchronize()?;
        }
        let mut hw = Vec::with_capacity(n * 2);
        self.each_patch(gh, gw, |a, b| hw.extend([a as i32, b as i32]));
        let hw = ctx.upload_i32(&hw)?;
        let (xn, mixed, mid) = (bf(n * c)?, bf(n * c)?, bf(TILE.min(n) * self.inter)?);
        let wide = n * nh * VIS_PAD;
        let (q, k, v, o, ends) = (fl(wide)?, bf(wide)?, bf(wide)?, fl(wide)?, fl(n)?);
        let of = |l: usize| names(&[
            ("norm1.weight", c), ("norm1.bias", c), ("attn.qkv.weight", 3 * c * c), ("attn.qkv.bias", 3 * c), ("attn.proj.weight", c * c),
            ("attn.proj.bias", c), ("norm2.weight", c), ("norm2.bias", c), ("mlp.linear_fc1.weight", self.inter * c),
            ("mlp.linear_fc1.bias", self.inter), ("mlp.linear_fc2.weight", self.inter * c), ("mlp.linear_fc2.bias", c)], &format!("blocks.{l}."));
        let (at, len) = Self::layout(&of(0));
        let b = Block { buf: ctx.alloc(len as u64)?, at };
        // a second thread copies the next block out of the file while the card works on this one
        let mut spare = vec![ctx.pinned(len)?, ctx.pinned(len)?];
        std::thread::scope(|sc| -> Result<()> {
            let (full, next) = std::sync::mpsc::sync_channel::<Result<PinnedBuffer>>(1);
            let (back, empty) = std::sync::mpsc::channel::<PinnedBuffer>();
            for p in spare.drain(..) { let _ = back.send(p); }
            let of = &of;
            sc.spawn(move || {
                for l in 0..self.depth {
                    let Ok(mut p) = empty.recv() else { return };
                    let r = p.as_mut_slice().map_err(RuntimeError::from).and_then(|d| self.fill(&of(l), d)).map(|()| p);
                    if full.send(r).is_err() { return; }
                }
            });
            for _ in 0..self.depth {
                let mut page = next.recv().map_err(|_| RuntimeError::Input("picture network: the reader stopped".into()))??;
                b.buf.upload(page.as_mut_slice()?)?;
                let _ = back.send(page);
                ctx.vis_norm(x.view(), b.get(0)?, b.get(1)?, xn.view(), n, c, 1e-6)?;
                for h0 in (0..heads).step_by(nh) {
                    let (m, w) = (nh.min(heads - h0), nh.min(heads - h0) * hd);
                    for part in 0..3 {
                        ctx.gemm_bf16(xn.view(), b.get(2)?.slice(((part * c + h0 * hd) * c * 2) as u64, (w * c * 2) as u64)?,
                                      cut(&y, part * n, n, w, 4)?, n, w, c, 0.0)?;
                    }
                    ctx.vis_qkv(y.view(), b.get(3)?, hw.view(), q.view(), k.view(), v.view(), n, c, (h0, m), hd, 10_000.0)?;
                    ctx.vis_attn(q.view(), k.view(), v.view(), ends.view(), o.view(), n, m, hd)?;
                    ctx.vis_put(o.view(), mixed.view(), n, c, (h0, m), hd)?;
                }
                ctx.gemm_bf16(mixed.view(), b.get(4)?, y.view(), n, c, c, 0.0)?;
                ctx.vis_add(x.view(), y.view(), b.get(5)?, n, c)?;
                ctx.vis_norm(x.view(), b.get(6)?, b.get(7)?, xn.view(), n, c, 1e-6)?;
                for r in (0..n).step_by(TILE) {
                    let m = TILE.min(n - r);
                    ctx.gemm_bf16(cut(&xn, r, m, c, 2)?, b.get(8)?, y.view(), m, self.inter, c, 0.0)?;
                    ctx.vis_act(y.view(), b.get(9)?, mid.view(), m, self.inter, 1)?;
                    ctx.gemm_bf16(mid.view(), b.get(10)?, y.view(), m, c, self.inter, 0.0)?;
                    ctx.vis_add(cut(&x, r, m, c, 4)?, y.view(), b.get(11)?, m, c)?;
                }
                ctx.synchronize()?;   // the block's memory is about to be overwritten
            }
            Ok(())
        })?;
        // 2 x 2 patches side by side -> one row of the language model
        let (g, m4) = (n / 4, 4 * c);
        let b = self.block(ctx, &names(&[("norm.weight", c), ("norm.bias", c), ("linear_fc1.weight", m4 * m4), ("linear_fc1.bias", m4),
                                         ("linear_fc2.weight", self.out * m4), ("linear_fc2.bias", self.out)], "merger."), Some(b))?;
        ctx.vis_norm(x.view(), b.get(0)?, b.get(1)?, xn.view(), n, c, 1e-6)?;
        ctx.gemm_bf16(xn.view(), b.get(2)?, y.view(), g, m4, m4, 0.0)?;
        ctx.vis_act(y.view(), b.get(3)?, xn.view(), g, m4, 2)?;
        let rows = ctx.upload_f32(&vec![0f32; g * self.out])?;
        ctx.gemm_bf16(xn.view(), b.get(4)?, y.view(), g, self.out, m4, 0.0)?;
        ctx.vis_add(rows.view(), y.view(), b.get(5)?, g, self.out)?;
        let rows = ctx.download_f32(rows.view(), g * self.out)?;
        Ok(Embedded { h, w, rows })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_sizes_follow_the_reference() {
        // smart_resize(h, w, 32, 65536, 16777216) of transformers
        for ((h, w), want) in [((480, 640), (480, 640)), ((100, 100), (256, 256)), ((1080, 1920), (1088, 1920)), ((10, 1000), (32, 2560))] {
            assert_eq!(fit(h, w, 32, 65_536, 16_777_216).unwrap(), want, "{h} x {w}");
        }
        assert!(fit(1, 500, 32, 65_536, 16_777_216).is_err());
        let (a, b) = fit(6000, 4000, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert!(a * b <= MAX_PIXELS && a % 32 == 0 && b % 32 == 0);
    }

    #[test]
    fn a_flat_picture_stays_flat() {
        let img = Rgb { w: 70, h: 50, px: vec![200; 70 * 50 * 3] };
        assert!(resize(&img, 96, 32).px.iter().all(|&v| v == 200));
    }
}
