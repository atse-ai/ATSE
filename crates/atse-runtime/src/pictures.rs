//! Pictures inside a conversation (2026-12-24).
//!
//! A picture takes `h * w` places in the text. Each place has its own token id, above every vocabulary: one bit that says
//! "picture", the picture's number and the row. The same picture (same bytes) always gets the same ids, so everything that
//! compares or replays tokens (kept prompts, going back, parked users) works on pictures without knowing about them. The rows
//! themselves stay in RAM (bf16) and replace the embedding of those ids in the step that reads them.
//!
//! Rotary positions have three axes: a picture's rows share the time of its first place and count rows and columns from there;
//! the text after it goes on `max(h, w)` later, not `h * w`.

use std::{cell::RefCell, collections::HashMap, path::Path, sync::Arc};

use atse_cuda::{Context, DView, DeviceBuffer};
use atse_shards::ShardedModel;
use half::{bf16, slice::HalfFloatSliceExt};
use serde_json::Value;

use crate::{vision, Result, RuntimeError};

const FLAG: u32 = 1 << 31;
const ROW_BITS: u32 = 14;
/// Rows of pictures kept in RAM (bytes); the longest unused go first and are made again when a request brings them back.
const KEEP: usize = 512 << 20;
/// Positions before a step whose rotary positions are uploaded with it (see [`Pictures::rope`]).
pub(crate) const LEAD: usize = 3;

/// A picture's place in one sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    start: usize,
    h: usize,
    w: usize,
}

/// Time, row and column of position `p` in a sequence with these pictures (in order).
pub(crate) fn rope_at(spans: &[Span], p: usize) -> [i32; 3] {
    let mut less = 0;
    for s in spans.iter().take_while(|s| s.start <= p) {
        let (t, r) = (s.start - less, p - s.start);
        if r < s.h * s.w {
            return [t as i32, (t + r / s.w) as i32, (t + r % s.w) as i32];
        }
        less += s.h * s.w - s.h.max(s.w);
    }
    [(p - less) as i32; 3]
}

struct Pic {
    h: usize,
    w: usize,
    rows: Option<Vec<bf16>>,
    tick: u64,
}

/// `n` places of a step, from its row `at`: rows `first`.. of picture `pic`.
struct Put {
    at: usize,
    pic: usize,
    first: usize,
    n: usize,
}

pub(crate) struct Pictures {
    net: vision::Vision,
    /// the vocabulary's stand-in for a picture row: what the embedding looks up before the row replaces it
    pad: i32,
    hidden: usize,
    /// time, row and column of every row of the step (int32), next to the engine's positions; before them the [`LEAD`] positions
    /// before the step (the hyper-connection models' block index takes a block's position from its first token)
    rope: DeviceBuffer,
    pics: Vec<Pic>,
    seen: HashMap<[u8; 32], usize>,
    tick: u64,
    put: RefCell<Vec<Put>>,
}

fn bad(m: impl Into<String>) -> RuntimeError {
    RuntimeError::Input(m.into())
}

pub(crate) fn is_picture(id: u32) -> bool {
    id & FLAG != 0
}

fn split(id: u32) -> (usize, usize) {
    (((id & !FLAG) >> ROW_BITS) as usize, (id & ((1 << ROW_BITS) - 1)) as usize)
}

impl Pictures {
    /// The model's picture network, when it has one; `pos` is the engine's position buffer (`rows` of them).
    pub fn open(ctx: &Context, model: &Arc<ShardedModel>, path: &Path, cfg: &str, hidden: usize, pos: DView, rows: usize)
        -> Result<Option<Pictures>> {
        if !ctx.has_vision() || std::env::var("ATSE_PICTURES").is_ok_and(|v| v.trim() == "0") {
            return Ok(None);
        }
        let Some(net) = vision::Vision::open(model, path, cfg)? else { return Ok(None) };
        let top: Value = serde_json::from_str(cfg).map_err(|e| RuntimeError::Unsupported(format!("config.json: {e}")))?;
        let text = top.get("text_config").unwrap_or(&top);
        let pad = top.get("image_token_id").and_then(Value::as_i64)
            .ok_or_else(|| RuntimeError::Unsupported("config.json without image_token_id".into()))? as i32;
        let rp = text.get("rope_parameters").or_else(|| text.get("rope_scaling"));
        let sec: Vec<usize> = rp.and_then(|r| r.get("mrope_section")).and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        let &[a, b, c] = sec.as_slice() else {
            return Err(RuntimeError::Unsupported("picture model without mrope_section".into()));
        };
        let rope = ctx.alloc(((rows + LEAD) * 12) as u64)?;
        ctx.hyb_rope_rows(Some((pos.slice(0, (rows * 4) as u64)?, rope.view().slice(LEAD as u64 * 12, (rows * 12) as u64)?)), [a, b, c])?;
        Ok(Some(Pictures { net, pad, hidden, rope, pics: Vec::new(), seen: HashMap::new(), tick: 0, put: RefCell::new(Vec::new()) }))
    }

    /// Ids of a picture (file bytes): h * w of them, and the grid.
    pub fn add(&mut self, ctx: &Context, file: &[u8]) -> Result<(Vec<u32>, usize, usize)> {
        let key = *blake3::hash(file).as_bytes();
        self.tick += 1;
        let known = self.seen.get(&key).copied();
        let i = match known {
            Some(i) if self.pics[i].rows.is_some() => i,
            _ => {
                let e = self.net.embed(ctx, &vision::decode(file)?)?;
                if e.rows.len() != e.h * e.w * self.hidden || e.h * e.w > 1 << ROW_BITS {
                    return Err(RuntimeError::Unsupported(format!("picture of {} x {} rows for a model of width {}", e.h, e.w, self.hidden)));
                }
                let i = known.unwrap_or(self.pics.len());
                if i >= 1 << (31 - ROW_BITS) {
                    return Err(bad("too many different pictures since the model was loaded"));
                }
                let mut rows = vec![bf16::ZERO; e.rows.len()];
                rows.convert_from_f32_slice(&e.rows);
                let p = Pic { h: e.h, w: e.w, rows: Some(rows), tick: 0 };
                if known.is_some() { self.pics[i] = p } else { self.pics.push(p) }
                self.seen.insert(key, i);
                i
            }
        };
        self.pics[i].tick = self.tick;
        loop {
            let held: usize = self.pics.iter().filter_map(|p| p.rows.as_ref()).map(|r| r.len() * 2).sum();
            let old = (0..self.pics.len()).filter(|&j| j != i && self.pics[j].rows.is_some()).min_by_key(|&j| self.pics[j].tick);
            match old {
                Some(j) if held > KEEP => self.pics[j].rows = None,
                _ => break,
            }
        }
        let p = &self.pics[i];
        Ok(((0..(p.h * p.w) as u32).map(|r| FLAG | (i as u32) << ROW_BITS | r).collect(), p.h, p.w))
    }

    /// A picture id whose rows are here.
    pub fn check(&self, id: u32) -> Result<()> {
        let (i, r) = split(id);
        match self.pics.get(i) {
            Some(Pic { h, w, rows: Some(_), .. }) if r < h * w => Ok(()),
            Some(Pic { rows: None, .. }) => Err(bad("a picture of this conversation was dropped from memory: send the request again")),
            _ => Err(bad(format!("token id {id}: no such picture"))),
        }
    }

    /// Before a step of `tokens` at `at`: the sequence's pictures, without those past `at` and with those that start here.
    pub fn note(&self, spans: &mut Vec<Span>, at: usize, tokens: &[u32]) {
        spans.retain(|s| s.start < at);
        for (k, &t) in tokens.iter().enumerate().filter(|(_, &t)| is_picture(t)) {
            let (i, r) = split(t);
            if r == 0 {
                spans.push(Span { start: at + k, h: self.pics[i].h, w: self.pics[i].w });
            }
        }
    }

    /// A step's ids for the embedding; its picture rows are remembered for [`Pictures::put`].
    pub fn ids(&self, tokens: impl Iterator<Item = u32>) -> Vec<i32> {
        let mut put = self.put.borrow_mut();
        put.clear();
        tokens.enumerate().map(|(at, t)| {
            if !is_picture(t) {
                return t as i32;
            }
            let (pic, r) = split(t);
            match put.last_mut() {
                Some(p) if p.pic == pic && p.at + p.n == at && p.first + p.n == r => p.n += 1,
                _ => put.push(Put { at, pic, first: r, n: 1 }),
            }
            self.pad
        }).collect()
    }

    /// The ids as words, for what reads the text itself (the n-gram memory).
    pub fn words(&self, tokens: &[u32]) -> Vec<u32> {
        tokens.iter().map(|&t| if is_picture(t) { self.pad as u32 } else { t }).collect()
    }

    pub fn waiting(&self) -> bool {
        !self.put.borrow().is_empty()
    }

    /// After the embedding of the step: the picture rows into `x` (f32).
    pub fn put(&self, ctx: &Context, x: DView) -> Result<()> {
        let put = self.put.borrow();
        if put.is_empty() {
            return Ok(());
        }
        ctx.synchronize()?;      // uploads do not wait for the embedding kernel
        let h = self.hidden;
        for p in put.iter() {
            let rows = self.pics[p.pic].rows.as_ref().ok_or_else(|| bad("a picture of this conversation was dropped from memory"))?;
            let bytes: Vec<u8> = rows[p.first * h..(p.first + p.n) * h].iter().flat_map(|v| v.to_f32().to_le_bytes()).collect();
            ctx.upload_into(x.slice((p.at * h * 4) as u64, bytes.len() as u64)?, &bytes)?;
        }
        Ok(())
    }

    /// The three positions of the [`LEAD`] rows before a step (any numbers where there are none), then of its own rows.
    pub fn rope(&self, before: [[i32; 3]; LEAD], rows: impl Iterator<Item = [i32; 3]>) -> Result<()> {
        let b: Vec<u8> = before.into_iter().chain(rows).flatten().flat_map(|x| x.to_le_bytes()).collect();
        Ok(self.rope.upload(&b)?)
    }

    /// Where [`Self::rope`] puts its rows, for a caller that copies them itself.
    pub fn rope_view(&self) -> atse_cuda::DView {
        self.rope.view()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_goes_on_after_the_longer_side() {
        // 3 words, a picture of 2 x 4, a word, a picture of 3 x 1 right after, a word (transformers get_rope_index)
        let s = [Span { start: 3, h: 2, w: 4 }, Span { start: 12, h: 3, w: 1 }];
        let got: Vec<[i32; 3]> = (0..17).map(|p| rope_at(&s, p)).collect();
        let want = [[0; 3], [1; 3], [2; 3], [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 3, 6], [3, 4, 3], [3, 4, 4], [3, 4, 5], [3, 4, 6],
                    [7; 3], [8, 8, 8], [8, 9, 8], [8, 10, 8], [11; 3], [12; 3]];
        assert_eq!(got, want);
        assert_eq!(rope_at(&[], 9), [9; 3]);
    }
}
