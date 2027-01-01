//! Hyper-connection hybrid models (2026-12-24): several residual streams per token with learned mixing before every
//! block, a hashed n-gram memory whose table stays in the model file (16 short rows per token are read), and
//! block-selecting attention (each query attends to the best blocks of 4 tokens once the context passes the budget).
//! A child of the engine module: it works on the engine's private buffers.

use std::cell::RefCell;

use atse_core::DType;
use atse_cuda::hc::{HC_BLK, HC_HIST, HC_IDX, HC_QH, HC_RING, HC_SEL};
use atse_cuda::{Context, DView, DeviceBuffer};
use atse_format::{Encoding, QuantParams};

use super::{v, Engine, Linear, Loader, SeqState};
use crate::config::{HyperCfg, ModelConfig, NgramCfg};
use crate::pictures::{rope_at, LEAD};
use crate::row_file::{Job, Part, RowFile};
use crate::{Result, RuntimeError};

/// Below this many tokens every complete block is selected: plain attention gives the same result.
const DENSE_TOKENS: usize = HC_SEL * HC_BLK + HC_BLK - 1;

/// One mixing block: the streams are normalized, a low-rank gate weighs every channel, their mean is the block's input;
/// `inj` scales the block's output per stream (None: the final mixer).
pub(super) struct HcMix {
    norm: DeviceBuffer,
    down: Linear,
    up: Linear,
    inj: Option<DeviceBuffer>,
}

impl HcMix {
    fn load(ld: &Loader<'_>, h: &HyperCfg, hidden: usize, base: &str, inj: bool) -> Result<HcMix> {
        let c = h.streams * hidden;
        let p = |s: &str| format!("{base}{s}");
        Ok(HcMix {
            norm: ld.norm_plus1(&p("hc_norm.weight"), c)?,
            down: ld.linear(&p("input_mix_weight_down.weight"), h.rank, c)?,
            up: ld.linear(&p("input_mix_weight_up.weight"), c, h.rank)?,
            inj: if inj { Some(ld.norm(&p("block_inject_weight.weight"), h.streams * c)?) } else { None },
        })
    }
}

/// Block index of one full-attention layer.
pub(super) struct Qsa {
    proj: Linear,
    wq: DeviceBuffer,
    wk: DeviceBuffer,
    /// f16 [max_blocks][128]
    keys: DeviceBuffer,
    /// f32 [HC_RING][128]: the raw keys of the last positions (a block may complete in a later step)
    ring: DeviceBuffer,
}

/// The parts of one decoder layer that only these models have.
pub(super) struct HcLayer {
    attn: HcMix,
    mlp: HcMix,
    qsa: Option<Qsa>,
}

impl HcLayer {
    pub(super) fn load(ld: &Loader<'_>, c: &ModelConfig, h: &HyperCfg, base: &str, full: bool, max_tokens: usize) -> Result<HcLayer> {
        let p = |s: &str| format!("{base}{s}");
        let qsa = if full && h.index {
            let blocks = (max_tokens / HC_BLK).max(1);
            Some(Qsa {
                proj: ld.linear(&p("self_attn.indexer.index_qk_proj.weight"), (HC_QH + 1) * HC_IDX, c.hidden)?,
                wq: ld.norm_plus1(&p("self_attn.indexer.q_layernorm.weight"), HC_IDX)?,
                wk: ld.norm_plus1(&p("self_attn.indexer.k_layernorm.weight"), HC_IDX)?,
                keys: ld.ctx.alloc((blocks * HC_IDX * 2) as u64)?,
                ring: ld.ctx.alloc((HC_RING * HC_IDX * 4) as u64)?,
            })
        } else {
            None
        };
        Ok(HcLayer {
            attn: HcMix::load(ld, h, c.hidden, &p("attn_hyper_connection."), true)?,
            mlp: HcMix::load(ld, h, c.hidden, &p("mlp_hyper_connection."), true)?,
            qsa,
        })
    }

    pub(super) fn linears(&self) -> Vec<&Linear> {
        let mut l = vec![&self.attn.down, &self.attn.up, &self.mlp.down, &self.mlp.up];
        l.extend(self.qsa.as_ref().map(|q| &q.proj));
        l
    }
}

/// Hash of the n-gram memory: which rows of the table a token reads.
pub(super) struct NgramHash {
    mult: Vec<u64>,
    sizes: Vec<u64>,
    offs: Vec<u64>,
    per: usize,
    eos: u32,
}

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(n: u64) -> bool {
    n >= 2 && (n == 2 || n % 2 == 1) && (3..).step_by(2).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

impl NgramHash {
    /// `index` = which of the model's memory layers this is (their tables use different primes and multipliers).
    pub(super) fn new(g: &NgramCfg, vocab: usize, index: usize) -> NgramHash {
        let heads = (g.size - 1) * g.per;
        let half = ((i64::MAX as u64 / vocab.max(1) as u64) / 2).max(1);
        let base = g.seed.wrapping_add(10007 * index as u64);
        let mult = (0..g.size as u64)
            .map(|i| 2 * (splitmix64(base.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1))) % half) + 1).collect();
        let (mut sizes, mut offs, mut total, mut p) = (Vec::new(), Vec::new(), 0u64, g.base as u64 - 1);
        for k in 0..(index + 1) * heads {
            p += 1;
            while !is_prime(p) {
                p += 1;
            }
            if k >= index * heads {
                sizes.push(p);
                offs.push(total);
                total += p;
            }
        }
        NgramHash { mult, sizes, offs, per: g.per, eos: g.eos }
    }

    pub(super) fn rows(&self) -> u64 {
        self.offs.last().zip(self.sizes.last()).map_or(0, |(o, s)| o + s)
    }

    pub(super) fn heads(&self) -> usize {
        self.sizes.len()
    }

    /// Rows of token `toks[p]`: an n-gram never reaches over an end-of-text token (it reads that token instead).
    pub(super) fn ids(&self, toks: &[u32], p: usize, out: &mut Vec<u64>) {
        let mut mix = (toks[p] as u64).wrapping_mul(self.mult[0]);
        let mut ended = false;
        for n in 1..self.mult.len() {
            let t = if ended || p < n { self.eos } else { toks[p - n] };
            ended |= t == self.eos;
            mix ^= (t as u64).wrapping_mul(self.mult[n]);
            let h = (n - 1) * self.per;
            out.extend((h..h + self.per).map(|k| mix % self.sizes[k] + self.offs[k]));
        }
    }
}

/// Where the rows of the n-gram table lie: `parts` tensors of `rows` rows each.
struct NgramTable {
    /// the mapped file (None: `direct`)
    model: Option<std::sync::Arc<atse_shards::ShardedModel>>,
    /// 12-24: rows stored whole (codes, then their scales) in a file of their own: one read each, past the file cache
    direct: Option<RowFile>,
    names: Vec<String>,
    rows: u64,
    dim: usize,
    fmt: RowFmt,
}

#[derive(Clone, Copy)]
enum RowFmt {
    Bf16,
    /// a row's 4-bit codes (zero = 8), then an f16 scale per `group` values
    Whole { group: usize },
    /// RTN codes: bits, values per scale, bytes of all codes / scales of one part, symmetric
    Rtn { bits: u32, group: usize, codes: u64, scales: u64, sym: bool },
}

impl NgramTable {
    /// The table is in the model file, or in a file of its own next to it that several files of one model share:
    /// `<model name>.ngram.atse`, else the only `*.ngram.atse` of the folder.
    fn open(model: &std::sync::Arc<atse_shards::ShardedModel>, path: &std::path::Path, base: &str, dim: usize, need: u64)
            -> Result<NgramTable> {
        let bad = |m: String| RuntimeError::Unsupported(format!("{base}: {m}"));
        let names_in = |m: &atse_shards::ShardedModel| {
            let mut names: Vec<String> = Vec::new();
            while m.shard_of(&format!("{base}shard_{}.weight", names.len())).is_some() {
                names.push(format!("{base}shard_{}.weight", names.len()));
            }
            if names.is_empty() && m.shard_of(&format!("{base}weight")).is_some() {
                names.push(format!("{base}weight"));
            }
            names
        };
        let mut model = model.clone();
        let mut names = names_in(&model);
        if names.is_empty() {
            let own = path.with_extension("ngram.atse");
            let side = if own.is_file() {
                Some(own)
            } else {
                let mut all: Vec<_> = path.parent().and_then(|d| std::fs::read_dir(d).ok()).into_iter().flatten().flatten()
                    .map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(".ngram.atse")).collect();
                if all.len() == 1 { all.pop() } else { None }
            };
            let side = side.ok_or_else(|| bad(format!(
                "this model needs its n-gram table: put the .ngram.atse file next to {}", path.display())))?;
            model = std::sync::Arc::new(atse_shards::ShardedModel::open(&side)?);
            names = names_in(&model);
            if names.is_empty() {
                return Err(bad(format!("{} does not hold this model's n-gram table", side.display())));
            }
        }
        let entry = |n: &String| model.shard_of(n).and_then(|f| f.tensor(n).cloned()).ok_or_else(|| bad(format!("missing '{n}'")));
        let t0 = entry(&names[0])?;
        let row = t0.shape.get(1).map_or(0, |&b| b as usize);
        let whole = t0.shape.len() == 2 && t0.dtype == DType::U8 && t0.encoding == Encoding::Dense
            && row > dim / 2 && (2 * dim).is_multiple_of(row - dim / 2);
        if !whole && (t0.shape.len() != 2 || row != dim) {
            return Err(bad(format!("n-gram table shape {:?}", t0.shape)));
        }
        for n in &names {
            let t = entry(n)?;
            if t.shape != t0.shape || t.encoding != t0.encoding || t.encoding_params != t0.encoding_params {
                return Err(bad("the parts of the n-gram table differ".into()));
            }
        }
        let rows = t0.shape[0];
        if rows * (names.len() as u64) < need {
            return Err(bad(format!("n-gram table of {} rows, {need} needed", rows * names.len() as u64)));
        }
        let fmt = match t0.encoding {
            Encoding::Dense if whole => RowFmt::Whole { group: 2 * dim / (row - dim / 2) },
            Encoding::Dense if t0.dtype == DType::BF16 => RowFmt::Bf16,
            Encoding::Quant => {
                let p = QuantParams::decode(&t0.encoding_params).map_err(|e| bad(e.to_string()))?;
                let l = p.layout(&t0.shape).map_err(|e| bad(e.to_string()))?;
                if !(p.bits == 4 || p.bits == 8) || p.sub6 {
                    return Err(bad(format!("{}-bit n-gram table (4 and 8 are read)", p.bits)));
                }
                let group = if p.group_size == 0 { dim } else { p.group_size as usize };
                RowFmt::Rtn { bits: p.bits as u32, group, codes: l.q_bytes, scales: l.scale_bytes, sym: p.symmetric }
            }
            _ => return Err(bad("the n-gram table must be bf16, 4-bit or 8-bit".into())),
        };
        if whole {
            let parts = names.iter().map(|n| {
                let (f, t) = (model.shard_of(n).expect("checked above"), entry(n)?);
                let mut end = t.blocks.first().map_or(0, |b| b.offset);
                let offset = end;
                for b in &t.blocks {
                    if b.codec != atse_format::Codec::Raw || b.offset != end {
                        return Err(bad("the n-gram table must be stored in one piece, not compressed".into()));
                    }
                    end += b.stored_size;
                }
                Ok(Part { path: f.path().to_path_buf(), offset })
            }).collect::<Result<Vec<_>>>()?;
            // the mapping goes first (direct reads crawl while the file is mapped)
            drop(model);
            let direct = RowFile::open(&parts, rows, row).map_err(|e| bad(format!("n-gram table: {e}")))?;
            return Ok(NgramTable { model: None, direct: Some(direct), names, rows, dim, fmt });
        }
        Ok(NgramTable { model: Some(model), direct: None, names, rows, dim, fmt })
    }

    /// Row `id` of a mapped table as f32 into `out` [dim].
    fn read(&self, id: u64, out: &mut [f32]) -> Result<()> {
        let name = &self.names[(id / self.rows) as usize];
        let r = id % self.rows;
        let f = self.model.as_ref().and_then(|m| m.shard_of(name)).expect("checked at load");
        let h16 = |b: &[u8], i: usize| half::f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32();
        let d = self.dim;
        match self.fmt {
            RowFmt::Whole { .. } => unreachable!("read by `direct`"),
            RowFmt::Bf16 => {
                let b = f.read_range(name, r * 2 * d as u64, 2 * d as u64)?;
                for (o, x) in out.iter_mut().zip(b.chunks_exact(2)) {
                    *o = half::bf16::from_le_bytes([x[0], x[1]]).to_f32();
                }
            }
            RowFmt::Rtn { bits, group, codes, scales, sym } => {
                let rb = (d * bits as usize / 8) as u64;
                let g = (d / group) as u64;
                let q = f.read_range(name, r * rb, rb)?;
                let s = f.read_range(name, codes + r * g * 2, g * 2)?;
                let m = if sym { None } else { Some(f.read_range(name, codes + scales + r * g * 2, g * 2)?) };
                for (j, o) in out.iter_mut().enumerate() {
                    let c = if bits == 8 { q[j] } else { (q[j / 2] >> ((j & 1) * 4)) & 15 };
                    let k = j / group;
                    let x = match (sym, bits) {
                        (true, 8) => (c as i8) as f32,
                        (true, _) => c as f32 - 8.0,
                        _ => c as f32,
                    };
                    *o = x * h16(&s, k) + m.as_ref().map_or(0.0, |m| h16(m, k));
                }
            }
        }
        Ok(())
    }
}

/// Threads that read table rows for a prompt piece (each miss waits for the disk, so more than the cores is fine).
const READERS: usize = 32;

/// The n-gram memory of one layer.
struct Ple {
    layer: usize,
    hash: NgramHash,
    table: NgramTable,
    key: Linear,
    val: Linear,
    norms: [DeviceBuffer; 3],
    conv: DeviceBuffer,
    /// [HC_HIST][streams * hidden]: the sequence's conv inputs
    hist: DeviceBuffer,
    /// [chunk][embed dim]: the rows of this step's tokens
    emb: DeviceBuffer,
    /// tokens of the active sequence (the hash reads the two before each token)
    toks: RefCell<Vec<u32>>,
    /// the tokens that will follow this step's (a prompt's next piece): their rows are read while it runs
    next: RefCell<Vec<u32>>,
    ahead: RefCell<Vec<Ahead>>,
    /// 12-29: this prompt piece's rows, taken when their layer is next (hyper_rows): the layers before it run while the drive
    /// reads them and the processor sorts them
    late: RefCell<Option<Vec<u64>>>,
}

/// Rows read for steps to come.
struct Ahead {
    rows: Vec<u64>,
    /// rows taken so far
    at: usize,
    job: std::sync::Arc<Job>,
}

/// Prompts whose next piece may wait at a time.
const AHEAD: usize = 4;

impl Ple {
    /// Stored rows `rows` of this step, from the reads started earlier if they are there; then the reads for `next`.
    fn stored(&self, f: &RowFile, rows: &[u64], out: &mut Vec<u8>) -> Result<()> {
        let io = |e: std::io::Error| RuntimeError::Input(format!("reading the n-gram table: {e}"));
        let mut ahead = self.ahead.borrow_mut();
        let Some(i) = ahead.iter().position(|a| a.rows[a.at..].starts_with(rows)) else {
            return f.take(&f.read(rows, true), rows, out).map_err(io);
        };
        ahead[i].at += rows.len();
        let r = f.take(&ahead[i].job, rows, out).map_err(io);
        if r.is_err() || ahead[i].at == ahead[i].rows.len() {
            ahead.remove(i);
        }
        r
    }

    /// `toks`: the sequence up to and with this step.
    fn read_next(&self, f: &RowFile, toks: &[u32]) {
        let next = self.next.take();
        if next.is_empty() {
            return;
        }
        // the hash looks back fewer tokens than this
        let mut t = toks[toks.len().saturating_sub(8)..].to_vec();
        let at = t.len();
        t.extend(next);
        let mut rows = Vec::with_capacity((t.len() - at) * self.hash.heads());
        (at..t.len()).for_each(|p| self.hash.ids(&t, p, &mut rows));
        let mut ahead = self.ahead.borrow_mut();
        if ahead.iter().any(|a| a.rows[a.at..].starts_with(&rows)) {
            return;
        }
        if ahead.len() >= AHEAD {
            ahead.remove(0).job.cancel();
        }
        ahead.push(Ahead { job: f.read(&rows, false), at: 0, rows });
    }
}

/// Rows of a step (one token, or a verify step) that take the single-step kernels.
const STEP: usize = 8;

/// ATSE_HC_STEP=0: the prompt kernels for single steps too (comparison).
fn step_kernels() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HC_STEP").map_or(true, |v| v.trim() != "0"))
}

/// 12-29: prompt pieces keep the normalized streams and the gates as half-size numbers, so a pass of the same buffers holds twice the
/// tokens: Qwen4 at 12K 6,600 -> 6,975 words/s, same loss. ATSE_HC_HALF=0: full size.
fn half_streams() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HC_HALF").map_or(true, |v| v.trim() != "0"))
}

/// ATSE_LATE_ROWS=0: a prompt's first piece waits for its table rows before its first layer (comparison).
fn late_rows() -> bool {
    std::env::var("ATSE_LATE_ROWS").map_or(true, |v| v.trim() != "0")
}

/// Tokens per pass of a stream mixer or the n-gram memory (12-24): their work rows, 32 KB a token, are written and read back
/// inside the pass, so a pass that fits the card's cache spares its memory; the two work buffers hold one pass.
fn mix_tile() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HC_TILE").ok().and_then(|v| v.trim().parse().ok()).map_or(512, |v: usize| v.max(STEP).next_multiple_of(64)))
}

/// `f(first row, rows)` for every pass over `t` rows.
fn passes(t: usize, f: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    passes_of(mix_tile(), t, f)
}

fn passes_of(n: usize, t: usize, mut f: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    (0..t).step_by(n).try_for_each(|r| f(r, n.min(t - r)))
}

/// Rows r .. r + n of `x`, `b` bytes each.
fn part(x: DView, r: usize, n: usize, b: usize) -> Result<DView> {
    Ok(x.slice((r * b) as u64, (n * b) as u64)?)
}

/// Payload and group of a symmetric int8 matrix.
fn int8(l: &Linear) -> Option<(DView, usize)> {
    match &l.w {
        super::Weights::Quant { p, group, bits: 8, sym: true, .. } => Some((p.view(), if *group == 0 { l.k } else { *group })),
        _ => None,
    }
}

/// Offset of the split attention's parts in the score buffer: after the scores of STEP rows.
fn step_part(max_tokens: usize) -> u64 {
    (STEP * blocks(max_tokens) * 4).next_multiple_of(256) as u64
}

fn blocks(max_tokens: usize) -> usize {
    (max_tokens / HC_BLK).max(1)
}

/// Longest context plain attention (and its score buffer) sees: past the budget the selecting kernels take over.
pub(super) fn plain_ctx(c: &ModelConfig, max_tokens: usize) -> usize {
    if c.hyper.as_ref().is_some_and(|h| h.index) { max_tokens.min(DENSE_TOKENS + 1) } else { max_tokens }
}

/// Rows of the f16 copy of the 8-bit cache that prompt pieces attend over. The masked tensor-core kernel reads every position
/// so far; above this context the copy costs more than gathering the selected rows, and the gathering kernel stays.
const MASK_CTX: usize = 32768;

pub(super) fn copy_ctx(c: &ModelConfig, max_tokens: usize) -> usize {
    if max_tokens <= MASK_CTX { max_tokens } else { plain_ctx(c, max_tokens) }
}

/// Sizes of the buffers that are live only inside one stage of a layer (12-24, the shared work block).
pub(super) struct HcShared {
    /// a mixing block or the n-gram memory: normalized streams, gate, its low-rank input, the n-gram value
    pub(super) mix: [(&'static str, u64); 4],
    /// block index of the queries (live with them)
    pub(super) qk: u64,
    /// block scores; the selected blocks, as numbers and then as bits (live while the attention runs)
    pub(super) select: (u64, u64),
    /// queries per selecting launch
    tile: usize,
}

impl HcShared {
    pub(super) fn plan(c: &ModelConfig, h: &HyperCfg, chunk: usize, max_tokens: usize) -> HcShared {
        let f = |n: usize| (n * 4) as u64;
        let cc = h.streams * c.hidden;
        // up to 32 MiB of scores, or one query's
        let tile = if max_tokens > DENSE_TOKENS && h.index { ((8 << 20) / blocks(max_tokens)).clamp(1, chunk) } else { 0 };
        let pass = chunk.min(mix_tile());
        HcShared {
            mix: [("hc_a", f(pass * cc)), ("hc_b", f(pass * cc)), ("hc_lo", f(2 * pass * h.rank)), ("hc_val", f(pass * c.hidden))],
            qk: f(chunk * (HC_QH + 1) * HC_IDX),
            // single steps: the scores of up to STEP rows, then the split attention's parts
            select: (if tile > 0 { f(tile * blocks(max_tokens)).max(step_part(max_tokens) + Context::hc_qsa_step_bytes(STEP, c.heads)) } else { 0 },
                     f(tile.max(if tile > 0 { STEP } else { 0 }) * (HC_SEL + 2))
                         + (tile * Context::hc_mask_stride(blocks(max_tokens))) as u64),
            tile,
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.mix.iter().map(|m| m.1).sum::<u64>() + self.qk + self.select.0 + self.select.1
    }
}

/// Buffers and parts of a hyper-connection model that are not per layer.
pub(super) struct Hyper {
    pub(super) streams: usize,
    rank: usize,
    fin: HcMix,
    ple: Option<Ple>,
    max_blocks: usize,
    /// residual streams [chunk][C]
    xs: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    lo: DeviceBuffer,
    inj: DeviceBuffer,
    val: DeviceBuffer,
    qk: DeviceBuffer,
    score: DeviceBuffer,
    sel: DeviceBuffer,
    /// queries per selecting launch (bounds `score` and `sel`)
    tile: usize,
}

impl Hyper {
    pub(super) fn load(ld: &Loader<'_>, model: &std::sync::Arc<atse_shards::ShardedModel>, path: &std::path::Path,
                       c: &ModelConfig, h: &HyperCfg, pfx: &str, chunk: usize, max_tokens: usize, shared: bool) -> Result<Hyper> {
        let ctx = ld.ctx;
        let cc = h.streams * c.hidden;
        let f = |n: usize| ctx.alloc((n * 4) as u64);
        let ple = match &h.ngram {
            Some(g) => {
                let base = format!("{pfx}layers.{}.ple.", g.layer);
                let p = |s: &str| format!("{base}{s}");
                let hash = NgramHash::new(g, c.vocab, 0);
                let dim = g.dim / hash.heads();
                let table = NgramTable::open(model, path, &p("ple_embedding.ngram_embedding."), dim, hash.rows())?;
                Some(Ple {
                    layer: g.layer,
                    key: ld.linear(&p("key_proj.weight"), cc, g.dim)?,
                    val: ld.linear(&p("value_proj.weight"), c.hidden, g.dim)?,
                    norms: [ld.norm_plus1(&p("norm_key.weight"), cc)?, ld.norm_plus1(&p("norm_query.weight"), cc)?,
                            ld.norm_plus1(&p("norm_conv.weight"), cc)?],
                    conv: ld.norm(&p("conv1d.weight"), cc * 4)?,
                    hist: f(HC_HIST * cc)?,
                    emb: f(chunk * g.dim)?,
                    toks: RefCell::new(Vec::new()),
                    next: RefCell::new(Vec::new()),
                    ahead: RefCell::new(Vec::new()),
                    late: RefCell::new(None),
                    hash,
                    table,
                })
            }
            None => None,
        };
        let sp = HcShared::plan(c, h, chunk, max_tokens);
        // a part of the engine's shared work block comes later (`place`)
        let g = |b: u64| ctx.alloc(if shared { 4 } else { b.max(4) });
        let [a, b, lo, val] = sp.mix;
        Ok(Hyper {
            streams: h.streams,
            rank: h.rank,
            fin: HcMix::load(ld, h, c.hidden, &format!("{pfx}hyper_connection_mixer."), false)?,
            ple,
            max_blocks: blocks(max_tokens),
            xs: f(chunk * cc)?,
            a: g(a.1)?,
            b: g(b.1)?,
            lo: g(lo.1)?,
            inj: f(chunk * h.streams)?,
            val: g(val.1)?,
            qk: g(sp.qk)?,
            score: g(sp.select.0)?,
            sel: g(sp.select.1)?,
            tile: sp.tile,
        })
    }

    /// The buffers of [`HcShared`] from the engine's shared work block.
    pub(super) fn place(&mut self, get: impl Fn(&str) -> Result<DeviceBuffer>) -> Result<()> {
        for (name, b) in [("hc_a", &mut self.a), ("hc_b", &mut self.b), ("hc_lo", &mut self.lo), ("hc_val", &mut self.val),
                          ("hc_qk", &mut self.qk), ("hc_score", &mut self.score), ("hc_sel", &mut self.sel)] {
            *b = get(name)?;
        }
        Ok(())
    }

    pub(super) fn linears(&self) -> Vec<&Linear> {
        let mut l = vec![&self.fin.down, &self.fin.up];
        l.extend(self.ple.iter().flat_map(|p| [&p.key, &p.val]));
        l
    }

    /// Per-sequence buffers outside the layers.
    pub(super) fn state(&self) -> Option<&DeviceBuffer> {
        self.ple.as_ref().map(|p| &p.hist)
    }
}

/// The draft head's parts that only these models have: its hidden input is all the streams of the main model's output,
/// each projected on its own and added to the projected embedding of the next token.
pub(super) struct HcMtp {
    pub(super) fc: Linear,
    fin: HcMix,
}

impl HcMtp {
    pub(super) fn load(ld: &Loader<'_>, c: &ModelConfig, h: &HyperCfg) -> Result<HcMtp> {
        Ok(HcMtp {
            fc: ld.linear("mtp.fc_hidden.weight", c.hidden, c.hidden)?,
            fin: HcMix::load(ld, h, c.hidden, "mtp.hyper_connection_mixer.", false)?,
        })
    }

    pub(super) fn linears(&self) -> [&Linear; 3] {
        [&self.fc, &self.fin.down, &self.fin.up]
    }
}

/// One conversation's share of the buffers above (exchanged with the engine's when the conversation becomes active).
pub(super) struct HcSeq {
    /// (block keys, raw key ring) per full-attention layer, the draft head's last
    index: Vec<(DeviceBuffer, DeviceBuffer)>,
    hist: Option<DeviceBuffer>,
    toks: Vec<u32>,
}

/// Per-sequence buffer of a layer's block index that a rollback far back needs again.
pub(super) fn index_state(l: &Option<Box<HcLayer>>) -> Option<&DeviceBuffer> {
    l.as_ref().and_then(|x| x.qsa.as_ref()).map(|q| &q.ring)
}

impl Engine {
    fn hyper_indexes(&self) -> impl Iterator<Item = &Qsa> {
        self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).filter_map(|l| l.hc.as_ref()?.qsa.as_ref())
    }

    /// An empty conversation's buffers (None: not a hyper-connection model).
    pub(super) fn hyper_seq(&self) -> Result<Option<HcSeq>> {
        let Some(hy) = &self.hyper else { return Ok(None) };
        let like = |b: &DeviceBuffer| self.ctx.alloc(b.bytes());
        let index = self.hyper_indexes().map(|q| Ok((like(&q.keys)?, like(&q.ring)?))).collect::<Result<Vec<_>>>()?;
        Ok(Some(HcSeq { index, hist: hy.state().map(like).transpose()?, toks: Vec::new() }))
    }

    pub(super) fn hyper_swap(&mut self, s: &mut Option<HcSeq>) {
        let (Some(hy), Some(s)) = (self.hyper.as_mut(), s.as_mut()) else { return };
        let layers = self.layers.iter_mut().chain(self.mtp.as_mut().map(|m| &mut m.layer));
        for (q, (k, r)) in layers.filter_map(|l| l.hc.as_mut()?.qsa.as_mut()).zip(s.index.iter_mut()) {
            std::mem::swap(&mut q.keys, k);
            std::mem::swap(&mut q.ring, r);
        }
        if let (Some(p), Some(h)) = (hy.ple.as_mut(), s.hist.as_mut()) {
            std::mem::swap(&mut p.hist, h);
            std::mem::swap(p.toks.get_mut(), &mut s.toks);
        }
    }

    pub(super) fn hyper_copy(&self, src: &Option<HcSeq>, dst: &mut Option<HcSeq>) -> Result<()> {
        let (Some(a), Some(b)) = (src, dst) else { return Ok(()) };
        for ((ak, ar), (bk, br)) in a.index.iter().zip(&b.index) {
            self.ctx.copy(bk.view(), ak.view())?;
            self.ctx.copy(br.view(), ar.view())?;
        }
        if let (Some(x), Some(y)) = (&a.hist, &b.hist) {
            self.ctx.copy(y.view(), x.view())?;
        }
        b.toks.clone_from(&a.toks);
        Ok(())
    }

    /// Drop the last `n` tokens of a verify step (the state after them was kept per token): the n-gram memory's history.
    pub(super) fn hyper_back(&self, n: usize) -> Result<()> {
        match self.hyper.as_ref().and_then(|h| h.state()) {
            Some(b) if n > 0 => Ok(self.ctx.hc_ple_back(b.view(), n, self.hyper.as_ref().map_or(1, |h| h.streams) * self.config.hidden)?),
            _ => Ok(()),
        }
    }

    /// One plain token for every conversation, one conversation after the other (each has its own block index and n-gram
    /// history): logits of conversation i in row i, as the shared step leaves them.
    pub(super) fn hyper_batch_step(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32]) -> Result<()> {
        let row = (self.config.vocab * 4) as u64;
        for (i, (s, &t)) in seqs.iter_mut().zip(tokens).enumerate() {
            self.swap_seq(s)?;
            let r = self.step(&[t], None);
            self.swap_seq(s)?;
            r?;
            if tokens.len() > 1 {
                let spec = self.spec.as_ref().expect("allocated by the caller");
                self.ctx.copy(spec.logits.view().slice(i as u64 * row, row)?, self.work.logits.view().slice(0, row)?)?;
            }
        }
        Ok(())
    }

    /// The verify step of two or more conversations, one after the other. Each writes the front of the logits buffer (up
    /// to 8 rows, whatever its length), so finished rows wait past those and move down at the end. States are saved
    /// already.
    pub(super) fn hyper_batch_verify(&mut self, seqs: &mut [&mut SeqState], inputs: &[Vec<u32>]) -> Result<Vec<u32>> {
        let row = (self.config.vocab * 4) as u64;
        let total: usize = inputs.iter().map(Vec::len).sum();
        self.ensure_spec(total + 8)?;
        let mut row0 = 8u64;
        for (s, inp) in seqs.iter_mut().zip(inputs) {
            self.swap_seq(s)?;
            let r = if inp.len() > 1 { self.verify(inp).map(|_| ()) } else { self.step(inp, None) };
            if inp.len() == 1 && r.is_ok() {
                self.seq_len -= 1;           // the settle step advances it
            }
            self.swap_seq(s)?;
            r?;
            let n = inp.len() as u64;
            let lg = self.spec.as_ref().expect("allocated above").logits.view();
            let src = if n == 1 { self.work.logits.view() } else { lg };
            self.ctx.copy(lg.slice(row0 * row, n * row)?, src.slice(0, n * row)?)?;
            row0 += n;
        }
        let lg = self.spec.as_ref().expect("allocated above").logits.view();
        for j in 0..total as u64 {
            self.ctx.copy(lg.slice(j * row, row)?, lg.slice((j + 8) * row, row)?)?;
        }
        let spec = self.spec.as_ref().expect("allocated by the caller");
        self.ctx.argmax(spec.logits.view(), spec.argmax.view(), total, self.config.vocab)?;
        Ok(self.ctx.download_i32(spec.argmax.view(), total)?.into_iter().map(|x| x as u32).collect())
    }

    /// Settle a verify step (see [`Engine::spec_batch_settle`]). A single conversation gets up to `k` drafts from the
    /// step's stream rows; with more of them nobody drafts.
    pub(super) fn hyper_batch_settle(&mut self, seqs: &mut [&mut SeqState], inputs: &[Vec<u32>], keep: &[usize], next: &[u32],
                                     from: &[usize], k: usize) -> Result<Vec<Vec<u32>>> {
        let mut drafts = vec![Vec::new(); seqs.len()];
        if k > 0 && self.mtp.is_some() && seqs.len() == 1 && keep[0] > from[0] {
            let (a, j0, p0) = (keep[0], from[0], seqs[0].seq_len);
            let m = self.mtp.as_ref().expect("checked");
            let hid = m.hid.view().slice(0, ((a - j0) * m.hw * 4) as u64)?;
            self.ctx.copy(hid, self.hyper_streams(j0, a - j0)?)?;
            let ids: Vec<i32> = (j0..a).map(|j| if j + 1 < a { inputs[0][j + 1] } else { next[0] } as i32).collect();
            let pos: Vec<i32> = (j0..a).map(|j| (p0 + j) as i32).collect();
            self.swap_seq(seqs[0])?;
            let r = self.hyper_drafts(&ids, &pos, hid, k);
            self.swap_seq(seqs[0])?;
            drafts[0] = r?;
            seqs[0].mtp_len = p0 + a;
        }
        let chan = self.hyper.as_ref().map_or(1, |h| h.streams) * self.config.hidden;
        for (i, s) in seqs.iter_mut().enumerate() {
            let (n, kept) = (inputs[i].len(), keep[i]);
            if kept >= n {
                s.seq_len += n;
                continue;
            }
            let mut back = n;
            if self.batch_snap.get() && kept > 0 {
                for (li, l) in s.lin.iter().enumerate() {
                    if let Some((conv, st)) = l {
                        self.snap_back(li, conv.view(), st.view(), kept)?;
                    }
                }
                s.seq_len += kept;
                back -= kept;
            } else {
                self.seq_state_copy(s, false)?;
            }
            if let Some(h) = s.hc.as_ref().and_then(|h| h.hist.as_ref()) {
                self.ctx.hc_ple_back(h.view(), back, chan)?;
            }
        }
        Ok(drafts)
    }

    /// Up to `k` drafts of the active conversation: its head reads `ids` with the stream rows `hid`, then its own output.
    fn hyper_drafts(&self, ids: &[i32], pos: &[i32], hid: DView, k: usize) -> Result<Vec<u32>> {
        let m = self.mtp.as_ref().expect("checked by the caller");
        let seg = |rows| super::SegState { rows, kc: m.layer.kc.view(), vc: m.layer.vc.view(), lin: None, cap: m.cap };
        let pmin = super::draft_pmin(self.config.moe.is_some());
        let (mut out, mut sure) = (Vec::new(), 1.0);
        let rope = |a: usize, n: usize| self.rope_rows(std::iter::once((a..a + n, &self.spans[..])));
        rope(pos[0] as usize, pos.len())?;
        let mut d = self.mtp_pass(m, ids, pos, hid, &[seg(ids.len())], &[ids.len() - 1])?.first().copied();
        let mut p = pos[pos.len() - 1] as usize;
        while let Some(x) = d.filter(|&x| (x as usize) < self.config.vocab) {
            sure *= self.draft_p.get();
            if sure < pmin {
                break;
            }
            out.push(x);
            p += 1;
            if out.len() >= k || p + 1 >= m.cap.min(self.opts.max_tokens) {
                break;
            }
            let tmp = v(&m.hid_tmp, m.hw * 4)?;
            self.ctx.copy(tmp, m.oh.view())?;
            rope(p, 1)?;
            d = self.mtp_pass(m, &[x as i32], &[p as i32], tmp, &[seg(1)], &[0])?.first().copied();
        }
        Ok(out)
    }

    /// The streams after the last layer (what the draft head reads), rows r0 .. r0 + n.
    pub(super) fn hyper_streams(&self, r0: usize, n: usize) -> Result<DView> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let cb = (hy.streams * self.config.hidden * 4) as u64;
        Ok(hy.xs.view().slice(r0 as u64 * cb, n as u64 * cb)?)
    }

    /// Input of the draft head's layer into the streams: `x` [n][hidden] the next tokens' embeddings, `hid` [n][C].
    pub(super) fn hyper_draft_in(&self, m: &super::Mtp, x: DView, hid: DView, xn: DView, o: DView, n: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let hm = m.hc.as_ref().ok_or_else(|| RuntimeError::Unsupported("draft head without its stream parts".into()))?;
        let (h, s, eps) = (self.config.hidden, hy.streams, self.config.rms_eps);
        let (rb, xs) = (h * 4, v(&hy.xs, n * s * h * 4)?);
        let ctx = &self.ctx;
        ctx.rmsnorm(x, m.pre_e.view(), xn, n, h, eps, false)?;
        self.linear(&m.fc, xn, o, n)?;
        passes(n, |r, n| {
            let (a, b, xs) = (v(&hy.a, n * s * rb)?, v(&hy.b, n * s * rb)?, part(xs, r, n, s * rb)?);
            ctx.hc_norm(part(hid, r, n, s * rb)?, m.pre_h.view(), a, n, s, h, eps)?;
            self.linear(&hm.fc, a, xs, n * s)?;
            ctx.hc_spread(part(o, r, n, rb)?, b, n, s, h)?;
            Ok(ctx.add(xs, b, n * s * h)?)
        })
    }

    /// Output rows of the draft head: row `r` of the streams mixed into `out` [hidden].
    pub(super) fn hyper_draft_out(&self, m: &super::Mtp, r: usize, out: DView) -> Result<()> {
        let hm = m.hc.as_ref().expect("checked in hyper_draft_in");
        self.hyper_mix(&hm.fin, self.hyper_streams(r, 1)?, None, out, 1)
    }

    /// The tokens that follow the next step's: a model with an n-gram memory reads their rows while that step runs.
    pub fn tokens_ahead(&self, next: &[u32]) {
        if let Some(p) = self.hyper.as_ref().and_then(|h| h.ple.as_ref()).filter(|p| p.table.direct.is_some()) {
            *p.next.borrow_mut() = self.words(&next[..next.len().min(self.opts.prefill_chunk)]).into_owned();
        }
    }

    /// Append `tokens` in pieces; the caller may have named the tokens after them ([`Self::tokens_ahead`]).
    pub(super) fn read_pieces(&mut self, tokens: &[u32]) -> Result<()> {
        let n = self.opts.prefill_chunk;
        let after = self.hyper.as_ref().and_then(|h| h.ple.as_ref()).map_or(Vec::new(), |p| p.next.take());
        let mut group = self.layer_group();
        let mut at = 0;
        let mut back = false;
        if tokens.len() > n && group > n {
            back = self.layer_borrow(tokens.len().min(group))?;
            let row = self.layer_row();
            match &self.layer_keep {
                // all of it at once, or as many whole pieces as fit
                Some(b) if (b.bytes() as usize) < tokens.len().min(group) * row => group = b.bytes() as usize / row / n * n,
                Some(_) => {}
                // through system memory it pays only for small pieces (Qwen4 at 8 GB, 12K: 2,048 words 2,815 -> 3,568 words/s,
                // 4,096 words 4,105 -> 2,947)
                None if n > 2048 => group = n,
                None => {}
            }
        }
        let r = self.read_groups(tokens, &after, group, &mut at);
        if self.layer_keep.is_some() {
            let _ = self.ctx.synchronize();
            self.layer_keep = None;
            self.ctx.pool_trim()?;
        }
        if back && r.is_ok() {
            self.moe_loans_fill()?;
        }
        r
    }

    /// Card memory a word takes while a prompt is read layer by layer: its streams, the experts' input, the streams' scales.
    fn layer_row(&self) -> usize {
        self.hyper.as_ref().map_or(1, |y| (y.streams * self.config.hidden + self.config.hidden + y.streams) * 4)
    }

    /// Card memory for the streams of `total` words: the free memory above the low mark, then lent blocks. At least two pieces, else
    /// nothing is taken. True: blocks came back, to be lent again after the prompt.
    fn layer_borrow(&mut self, total: usize) -> Result<bool> {
        let (n, row) = (self.opts.prefill_chunk, self.layer_row());
        let low = self.moe_loan_lv.get().0;
        let room = |s: &Self| s.ctx.mem_free_now().map_or(0, |f| f.saturating_sub(low)) as usize;
        let lent = self.moe_loans_now().1 as usize;
        let mut free = room(self);
        let fit = total.min((free + lent) / row / n * n);
        if low == 0 || fit <= n {
            return Ok(false);
        }
        let mut back = false;
        while free < fit * row && self.moe_loan_return()? {
            back = true;
            free = room(self);
        }
        let fit = if fit <= free / row { fit } else { free / row / n * n };
        if fit > n {
            self.layer_keep = self.ctx.alloc((fit * row) as u64).ok();
        }
        if super::step_time_env() {
            eprintln!("[layers] {total} words want {} MiB: {} MiB lent, {} MiB taken", (total * row) >> 20, lent >> 20,
                      self.layer_keep.as_ref().map_or(0, |b| b.bytes() >> 20));
        }
        Ok(back)
    }

    fn read_groups(&mut self, tokens: &[u32], after: &[u32], group: usize, at: &mut usize) -> Result<()> {
        let n = self.opts.prefill_chunk;
        while *at < tokens.len() {
            let left = &tokens[*at..];
            if left.len() > n && group > n {
                let g = &left[..left.len().min(group)];
                let rest = &left[g.len()..];
                if self.read_layers(g, if rest.is_empty() { after } else { rest })? {
                    *at += g.len();
                    continue;
                }
            }
            let piece = &left[..left.len().min(n)];
            let rest = &left[piece.len()..];
            self.tokens_ahead(if rest.is_empty() { after } else { rest });
            self.step(piece, None)?;
            *at += piece.len();
        }
        Ok(())
    }

    /// 12-31: tokens of a prompt that go through one layer before the next layer starts, so that a layer's experts are copied to
    /// the card once and not once a piece. One piece: this model or setting reads piece by piece. ATSE_LAYER_READ=0: off;
    /// another number: the tokens.
    pub fn layer_group(&self) -> usize {
        let n = self.opts.prefill_chunk;
        let most = std::env::var("ATSE_LAYER_READ").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16384usize);
        let ok = self.hyper.is_some() && self.by_layer_ok() && n > STEP;
        if ok { (most / n * n).max(n) } else { n }
    }

    /// The pieces `tokens` at the active sequence's end, layer by layer; the result is that of [`Self::step`] on each piece in turn.
    /// False: no memory for the streams between the layers, nothing done.
    fn read_layers(&mut self, tokens: &[u32], after: &[u32]) -> Result<bool> {
        let (a, n, h) = (self.seq_len, self.opts.prefill_chunk, self.config.hidden);
        let total = tokens.len();
        self.seq_fits(total)?;
        let (row, ctx) = (self.hyper.as_ref().expect("checked by layer_group").streams * h * 4, self.ctx.clone());
        let pieces: Vec<(usize, usize)> = (0..total).step_by(n).map(|r| (r, n.min(total - r))).collect();
        // page-locked: positions, picture positions, then the streams if the card has no room for them
        let on_card = self.layer_keep.as_ref().is_some_and(|b| b.bytes() >= (total * row) as u64);
        let small = (total * 4 + (total + LEAD * pieces.len()) * 12).next_multiple_of(4096);
        let need = small + if on_card { 0 } else { total * row };
        if self.layer_host.as_ref().is_none_or(|b| b.len() < need) {
            self.layer_host = None;
            match ctx.pinned(need) {
                Ok(b) => self.layer_host = Some(b),
                Err(_) => return Ok(false),
            }
        } else {
            ctx.synchronize()?;   // the last prompt's copies
        }
        let ts = std::time::Instant::now();
        self.by_layer.set(true);
        self.layer_joined.set(usize::MAX);
        let r = self.read_layers_in(tokens, after, a, &pieces, on_card, small, row);
        self.by_layer.set(false);
        if r.is_err() {
            // copies may still use the page-locked rows
            let _ = ctx.synchronize();
            self.seq_len = a;
        }
        r?;
        if super::step_time_env() {
            eprintln!("[layers] {total} at {a}: {} pieces, queued in {:.1} ms", pieces.len(), ts.elapsed().as_secs_f64() * 1e3);
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_layers_in(&mut self, tokens: &[u32], after: &[u32], a: usize, pieces: &[(usize, usize)], on_card: bool, small: usize,
                      row: usize) -> Result<()> {
        let (h, total) = (self.config.hidden, tokens.len());
        let ctx = self.ctx.clone();
        let words = self.words(tokens).into_owned();
        let ids = self.input_ids(tokens.iter().copied());
        let pos: Vec<i32> = (a..a + total).map(|p| p as i32).collect();
        if a == 0 {
            self.zero_states()?;
        }
        self.cache_reopen()?;
        self.hyper_ahead(&words, a, pieces);
        // the words of every piece, and what goes back to the card before each piece of each layer
        let base = self.layer_host.as_ref().expect("allocated by read_layers").as_mut_ptr();
        for (i, &(r, t)) in pieces.iter().enumerate() {
            if let Some(p) = &self.pics {
                p.note(&mut self.spans, a + r, &tokens[r..r + t]);
            }
            let ids = &ids[r..r + t];
            self.gather_host_embed(ids)?;
            self.upload_host_embed(ids)?;
            self.work.ids.upload(&ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            let x = v(&self.work.x, t * h * 4)?;
            self.enqueue_words(ids, x)?;
            self.hyper_begin(x, t)?;
            self.layer_streams(base, on_card, small, row, r, t, true)?;
            let mut b: Vec<u8> = pos[r..r + t].iter().flat_map(|x| x.to_le_bytes()).collect();
            // SAFETY: rows r .. r + t of the positions, inside the first `small` bytes; no copy reads them yet
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), base.add(r * 4), b.len()) };
            if self.pics.is_some() {
                b.clear();
                (0..LEAD).map(|j| (a + r + j).checked_sub(LEAD).map_or([0; 3], |q| rope_at(&self.spans, q)))
                    .chain((a + r..a + r + t).map(|q| rope_at(&self.spans, q)))
                    .for_each(|x| x.iter().for_each(|y| b.extend_from_slice(&y.to_le_bytes())));
                // SAFETY: as above; this piece's part behind all positions
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), base.add(total * 4 + (r + LEAD * i) * 12), b.len()) };
            }
        }
        let aw = (self.config.heads * self.config.head_dim).max(self.config.hybrid.as_ref().map_or(0, |y| y.v_heads * y.v_dim));
        let ple = self.hyper.as_ref().and_then(|y| y.ple.as_ref()).map(|p| p.layer);
        let s = self.hyper.as_ref().map_or(1, |y| y.streams);
        // behind the streams: the experts' input and the scales their output is added with, of all pieces
        let keep = match &self.layer_keep {
            Some(b) if on_card && b.bytes() >= (total * self.layer_row()) as u64 => {
                let at = (total * row) as u64;
                Some([b.view().slice(at, (total * h * 4) as u64)?, b.view().slice(at + (total * h * 4) as u64, (total * s * 4) as u64)?])
            }
            _ => None,
        };
        // ATSE_STEP_TIME: waits for the card after every layer and prints what each took
        let timed = super::step_time_env();
        let mut tl = vec![std::time::Instant::now()];
        let mut lap = |ctx: &Context| -> Result<()> {
            if timed {
                ctx.synchronize()?;
                tl.push(std::time::Instant::now());
            }
            Ok(())
        };
        lap(&ctx)?;
        for (li, l) in self.layers.iter().enumerate() {
            let miss = || RuntimeError::Unsupported("layer by layer: not a stream model with experts".into());
            let (hc, m) = (l.hc.as_ref().ok_or_else(miss)?, l.moe.as_ref().ok_or_else(miss)?);
            if keep.is_some() {
                self.moe_stage_ahead(m, true)?;
            }
            for (i, &(r, t)) in pieces.iter().enumerate() {
                let w = &self.work;
                let (x, xn, o) = (v(&w.x, t * h * 4)?, v(&w.xn, t * h * 4)?, v(&w.o, t * h * 4)?);
                let (attn, posv) = (v(&w.attn, t * aw * 4)?, v(&w.pos, t * 4)?);
                if ple == Some(li) {
                    if i + 1 == pieces.len() {
                        self.tokens_ahead(after);
                    }
                    self.hyper_upload(&words[r..r + t], a + r)?;
                }
                self.layer_streams(base, on_card, small, row, r, t, false)?;
                // SAFETY: written above, unchanged until the next prompt, which waits for the card first
                unsafe {
                    ctx.upload_into_nowait(posv, std::slice::from_raw_parts(base.add(r * 4), t * 4))?;
                    if let Some(p) = &self.pics {
                        let b = (t + LEAD) * 12;
                        ctx.upload_into_nowait(p.rope_view().slice(0, b as u64)?,
                                               std::slice::from_raw_parts(base.add(total * 4 + (r + LEAD * i) * 12), b))?;
                    }
                }
                let seg = [super::SegState::active(l, t, self.kv_cap)];
                self.hyper_in(li, hc, false, None, xn, t)?;
                self.hyb_mixer(li, l, &seg, x, xn, attn, o, posv, &pos[r..r + t], t, None)?;
                self.hyper_in(li, hc, true, Some(o), xn, t)?;
                if let Some([kx, ki]) = keep {
                    // the experts of all pieces come after the mixers of all pieces: their copy runs meanwhile
                    self.layer_streams(base, on_card, small, row, r, t, true)?;
                    ctx.copy(kx.slice((r * h * 4) as u64, (t * h * 4) as u64)?, xn)?;
                    let inj = v(&self.hyper.as_ref().expect("a stream model").inj, t * s * 4)?;
                    ctx.copy(ki.slice((r * s * 4) as u64, (t * s * 4) as u64)?, inj)?;
                    continue;
                }
                self.moe_mlp(l, m, xn, o, t)?;
                self.hyper_add(o, t)?;
                self.layer_streams(base, on_card, small, row, r, t, true)?;
            }
            if let (Some([kx, ki]), Some(ks)) = (keep, &self.layer_keep) {
                self.moe_stage_ahead(m, false)?;
                for &(r, t) in pieces {
                    let o = v(&self.work.o, t * h * 4)?;
                    self.moe_mlp(l, m, kx.slice((r * h * 4) as u64, (t * h * 4) as u64)?, o, t)?;
                    let (xs, inj) = (ks.view().slice((r * row) as u64, (t * row) as u64)?, ki.slice((r * s * 4) as u64, (t * s * 4) as u64)?);
                    self.op("add", || Ok(ctx.hc_add(xs, o, inj, t, s, h)?))?;
                }
            }
            lap(&ctx)?;
        }
        // the draft layer reads the pieces in the same order as after single steps
        for &(r, t) in pieces {
            self.mtp_pre(&tokens[r..r + t])?;
            if r + t == total || self.mtp.as_ref().is_some_and(|m| m.track) {
                self.layer_streams(base, on_card, small, row, r, t, false)?;
            }
            self.mtp_post(t)?;
            super::kv8_note(&mut self.ring_from, self.seq_len, t);
            self.seq_len += t;
        }
        if self.kvc8 {
            self.kvc8_closed = self.seq_len / 128 * 128;
        }
        lap(&ctx)?;
        if timed {
            let ms: Vec<String> = tl.windows(2).map(|w| format!("{:.0}", (w[1] - w[0]).as_secs_f64() * 1e3)).collect();
            eprintln!("[layers] ms: words, every layer, drafts: {}", ms.join(" "));
        }
        let t = pieces.last().expect("at least two pieces").1;
        let xl = v(&self.work.xn, h * 4)?;
        self.hyper_out(t - 1, 1, xl)?;
        self.head_linear(xl, self.work.logits.view(), 1)
    }

    /// The streams of rows r .. r + t of a prompt read layer by layer: from the step's buffer to their place (`out`) or back.
    #[allow(clippy::too_many_arguments)]
    fn layer_streams(&self, base: *mut u8, on_card: bool, small: usize, row: usize, r: usize, t: usize, out: bool) -> Result<()> {
        let xs = self.hyper_streams(0, t)?;
        let (at, n) = (r * row, t * row);
        if on_card {
            let p = self.layer_keep.as_ref().expect("checked by read_layers").view().slice(at as u64, n as u64)?;
            return Ok(if out { self.ctx.copy(p, xs)? } else { self.ctx.copy(xs, p)? });
        }
        // SAFETY: read_layers made the buffer small + rows * row bytes long; only these copies touch the rows, in stream order
        unsafe {
            let p = base.add(small + at);
            if out {
                self.ctx.download_into_nowait(p, xs, n as u64)?;
            } else {
                self.ctx.upload_into_nowait(xs, std::slice::from_raw_parts(p, n))?;
            }
        }
        Ok(())
    }

    /// Start reading the n-gram rows of all pieces of a prompt.
    fn hyper_ahead(&self, words: &[u32], pos0: usize, pieces: &[(usize, usize)]) {
        let Some(p) = self.hyper.as_ref().and_then(|y| y.ple.as_ref()) else { return };
        let (Some(f), RowFmt::Whole { .. }) = (&p.table.direct, p.table.fmt) else { return };
        let toks = p.toks.borrow();
        if toks.len() < pos0 || !late_rows() {
            return;
        }
        // the hash looks back fewer tokens than this
        let mut all = toks[pos0.saturating_sub(8)..pos0].to_vec();
        let at = all.len();
        all.extend_from_slice(words);
        let mut ahead = p.ahead.borrow_mut();
        for &(r, t) in pieces {
            let mut rows = Vec::with_capacity(t * p.hash.heads());
            (at + r..at + r + t).for_each(|q| p.hash.ids(&all, q, &mut rows));
            if !ahead.iter().any(|x| x.rows[x.at..].starts_with(&rows)) {
                ahead.push(Ahead { job: f.read(&rows, true), at: 0, rows });
            }
        }
    }

    /// Rows of the n-gram table for the tokens at positions pos0.. of the active sequence, to the device.
    pub(super) fn hyper_upload(&self, ids: &[u32], pos0: usize) -> Result<()> {
        let Some(p) = self.hyper.as_ref().and_then(|h| h.ple.as_ref()) else { return Ok(()) };
        if pos0 == 0 {
            self.ctx.memset(p.hist.view(), 0)?;
        }
        let mut toks = p.toks.borrow_mut();
        if toks.len() < pos0 {
            return Err(RuntimeError::Input("n-gram memory: the tokens before this step are not known".into()));
        }
        toks.truncate(pos0);
        toks.extend_from_slice(ids);
        let (heads, d) = (p.hash.heads(), p.table.dim);
        let mut rows = Vec::with_capacity(ids.len() * heads);
        for i in 0..ids.len() {
            p.hash.ids(&toks, pos0 + i, &mut rows);
        }
        if let (Some(f), RowFmt::Whole { group }) = (&p.table.direct, p.table.fmt) {
            p.late.take();
            if ids.len() > STEP && p.layer > 0 && self.ctx.has_hc_ngram_rows() && late_rows() {
                let mut ahead = p.ahead.borrow_mut();
                if !ahead.iter().any(|a| a.rows[a.at..].starts_with(&rows)) {
                    ahead.push(Ahead { job: f.read(&rows, true), at: 0, rows: rows.clone() });
                }
                p.late.replace(Some(rows));
                return Ok(());
            }
            let mut raw = Vec::new();
            p.stored(f, &rows, &mut raw)?;
            p.read_next(f, &toks);
            if self.ctx.has_hc_ngram_rows() {
                // no layer runs yet: the stream mixers' buffer holds the stored rows
                let dev = v(&self.hyper.as_ref().expect("checked").a, raw.len())?;
                self.ctx.upload_into(dev, &raw)?;
                return Ok(self.ctx.hc_ngram_rows(dev, p.emb.view(), rows.len(), d, group)?);
            }
            let mut out = Vec::with_capacity(rows.len() * d * 4);
            for r in raw.chunks_exact(f.row_bytes()) {
                for j in 0..d {
                    let s = &r[d / 2 + j / group * 2..];
                    let s = half::f16::from_le_bytes([s[0], s[1]]).to_f32();
                    out.extend_from_slice(&((((r[j / 2] >> ((j & 1) * 4)) & 15) as f32 - 8.0) * s).to_le_bytes());
                }
            }
            return Ok(p.emb.upload(&out)?);
        }
        let mut out = vec![0f32; rows.len() * d];
        let per = rows.len().div_ceil(READERS).max(4);
        let table = &p.table;
        std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(per).zip(out.chunks_mut(per * d)).map(|(r, o)| {
                s.spawn(move || r.iter().zip(o.chunks_exact_mut(d)).try_for_each(|(&id, x)| table.read(id, x)))
            }).collect();
            hs.into_iter().try_for_each(|h| h.join().expect("n-gram reader"))
        })?;
        // SAFETY: f32 has no padding and u8 no alignment needs; the length is the same memory.
        let bytes = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), out.len() * 4) };
        Ok(p.emb.upload(bytes)?)
    }

    /// The rows hyper_upload left to the drive, now that their layer is next.
    fn hyper_rows(&self, p: &Ple) -> Result<()> {
        let (Some(rows), Some(f), RowFmt::Whole { group }) = (p.late.take(), &p.table.direct, p.table.fmt) else { return Ok(()) };
        let mut raw = Vec::new();
        p.stored(f, &rows, &mut raw)?;
        // between two layers nothing in the stream mixers' buffer is needed
        let dev = v(&self.hyper.as_ref().expect("hyper model").a, raw.len())?;
        self.ctx.upload_into(dev, &raw)?;
        Ok(self.ctx.hc_ngram_rows(dev, p.emb.view(), rows.len(), p.table.dim, group)?)
    }

    /// The streams of this step's rows: copies of the embedding `x` [t][hidden].
    pub(super) fn hyper_begin(&self, x: DView, t: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let h = self.config.hidden;
        self.op("streams", || Ok(self.ctx.hc_spread(x, v(&hy.xs, t * hy.streams * h * 4)?, t, hy.streams, h)?))
    }

    /// `add`: the previous block's output, still to be added to the streams (same pass: the rows are in the cache then).
    fn hyper_mix(&self, m: &HcMix, xs: DView, add: Option<DView>, out: DView, t: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let (h, s) = (self.config.hidden, hy.streams);
        let ctx = &self.ctx;
        let inj = match &m.inj {
            Some(w) => Some((w.view(), v(&hy.inj, t * s * 4)?)),
            None => None,
        };
        // 12-24: one token or a verify step: two launches instead of eight (int8 gates)
        if let (true, Some(d), Some(u)) = (t <= STEP && step_kernels() && ctx.has_hc_step(), int8(&m.down), int8(&m.up)) {
            if let Some(o) = add {
                self.hyper_add(o, t)?;
            }
            let part = v(&hy.a, Context::hc_mix1_bytes(t, s, h, hy.rank) as usize)?;
            return Ok(ctx.hc_mix1(xs, m.norm.view(), d, u, inj, part, out, t, s, h, hy.rank, self.config.rms_eps)?);
        }
        // half-size numbers: twice the tokens per pass in the same buffers
        let half = match (int8(&m.down), int8(&m.up)) {
            (Some(d), Some(u)) if t > STEP && half_streams() && ctx.has_hc_half() && d.1 % 32 == 0 && u.1 % 32 == 0
                && (t.min(2 * mix_tile()) * (s * h + s * h / 8)) as u64 <= self.work.xb.bytes() => Some((d, u)),
            _ => None,
        };
        if let Some((d, u)) = half {
            return passes_of(2 * mix_tile(), t, |r, t| {
                let cb = t * s * h * 2;
                let bufs = (v(&hy.a, cb)?, v(&hy.b, cb)?, v(&hy.lo, t * hy.rank * 4)?);
                let xs = part(xs, r, t, s * h * 4)?;
                if let Some(o) = add {
                    ctx.hc_add(xs, part(o, r, t, h * 4)?, part(hy.inj.view(), r, t, s * 4)?, t, s, h)?;
                }
                let inj = match inj {
                    Some((w, i)) => Some((w, part(i, r, t, s * 4)?)),
                    None => None,
                };
                let sc = v(&self.work.xb, t * (s * h + s * h / 8))?;
                Ok(ctx.hc_mix_in_half(xs, m.norm.view(), d, u, inj, sc, bufs, part(out, r, t, h * 4)?, t, s, h, hy.rank, self.config.rms_eps)?)
            });
        }
        passes(t, |r, t| {
            let cb = t * s * h * 4;
            let (a, b, lo) = (v(&hy.a, cb)?, v(&hy.b, cb)?, v(&hy.lo, t * hy.rank * 4)?);
            let inj = match inj {
                Some((w, i)) => Some((w, part(i, r, t, s * 4)?)),
                None => None,
            };
            let xs = part(xs, r, t, s * h * 4)?;
            match add {
                Some(o) => {
                    let (o, i) = (part(o, r, t, h * 4)?, part(hy.inj.view(), r, t, s * 4)?);
                    self.op("streams.add", || Ok(ctx.hc_add(xs, o, i, t, s, h)?))?;
                    self.op("streams.norm", || Ok(ctx.hc_norm(xs, m.norm.view(), a, t, s, h, self.config.rms_eps)?))?;
                }
                None => ctx.hc_norm(xs, m.norm.view(), a, t, s, h, self.config.rms_eps)?,
            }
            self.op("streams.down", || self.linear(&m.down, a, lo, t))?;
            ctx.hc_act(lo, t, hy.rank, s)?;
            self.op("streams.up", || self.linear(&m.up, lo, b, t))?;
            let out = part(out, r, t, h * 4)?;
            self.op("streams.mix", || Ok(ctx.hc_mix(a, b, inj, out, t, s, h)?))
        })
    }

    /// Input of layer `li`'s mixer (`mlp` false) or MLP into `xn` [t][hidden]; the n-gram memory comes before the former.
    /// `add`: the output of the block before, not added yet.
    pub(super) fn hyper_in(&self, li: usize, l: &HcLayer, mlp: bool, mut add: Option<DView>, xn: DView, t: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let (h, s) = (self.config.hidden, hy.streams);
        let xs = v(&hy.xs, t * s * h * 4)?;
        // the next piece's rows, once the card has a few layers of this one to do
        if let Some(p) = hy.ple.as_ref().filter(|p| p.layer + 2 == li && !mlp && t > STEP) {
            if let Some(f) = &p.table.direct {
                p.read_next(f, &p.toks.borrow());
            }
        }
        if let Some(p) = hy.ple.as_ref().filter(|p| p.layer == li && !mlp) {
            if let Some(o) = add.take() {
                self.hyper_add(o, t)?;
            }
            self.hyper_rows(p)?;
            self.op("ngram", || {
                let eb = p.table.dim * p.hash.heads() * 4;
                let emb = v(&p.emb, t * eb)?;
                passes(t, |r, t| {
                    let (key, scr, val) = (v(&hy.a, t * s * h * 4)?, v(&hy.b, t * s * h * 4)?, v(&hy.val, t * h * 4)?);
                    let emb = part(emb, r, t, eb)?;
                    self.linear(&p.key, emb, key, t)?;
                    self.linear(&p.val, emb, val, t)?;
                    Ok(self.ctx.hc_ple(part(xs, r, t, s * h * 4)?, key, val, [p.norms[0].view(), p.norms[1].view(), p.norms[2].view()],
                                       p.conv.view(), scr, p.hist.view(), t, s, h, self.config.rms_eps)?)
                })
            })?;
        }
        self.op("streams", || self.hyper_mix(if mlp { &l.mlp } else { &l.attn }, xs, add, xn, t))
    }

    /// Residual add of a block's output `o` [t][hidden], scaled per stream.
    pub(super) fn hyper_add(&self, o: DView, t: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let (h, s) = (self.config.hidden, hy.streams);
        self.op("add", || Ok(self.ctx.hc_add(v(&hy.xs, t * s * h * 4)?, o, v(&hy.inj, t * s * 4)?, t, s, h)?))
    }

    /// The model's output (what other models get from their final norm) of rows r0 .. r0 + n into `out` [n][hidden].
    pub(super) fn hyper_out(&self, r0: usize, n: usize, out: DView) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let cb = (hy.streams * self.config.hidden * 4) as u64;
        self.op("norm", || self.hyper_mix(&hy.fin, hy.xs.view().slice(r0 as u64 * cb, n as u64 * cb)?, None, out, n))
    }

    /// Block index of a full-attention layer for this chunk (needed only when the context can pass the budget).
    pub(super) fn hyper_index(&self, l: &HcLayer, xn: DView, posv: DView, t: usize) -> Result<()> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let Some(q) = l.qsa.as_ref().filter(|_| hy.tile > 0) else { return Ok(()) };
        let c = &self.config;
        self.op("index", || {
            let qk = v(&hy.qk, t * (HC_QH + 1) * HC_IDX * 4)?;
            self.linear(&q.proj, xn, qk, t)?;
            Ok(self.ctx.hc_qsa_index(qk, q.wq.view(), q.wk.view(), posv, q.keys.view(), q.ring.view(), t, c.rot_dim,
                                     hy.max_blocks, c.rope_theta, c.rms_eps)?)
        })
    }

    /// Attention over the selected blocks (`q` roped queries, f16 or 8-bit caches of `cap` rows). False: the context is within the
    /// budget and the caller's plain attention gives the same result.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hyper_attend(&self, l: &HcLayer, q: DView, kc: DView, vc: DView, posv: DView, out: DView, pos: &[i32],
                               t: usize, cap: usize, graph: bool, kv8: bool, copy: Option<(DView, DView)>) -> Result<bool> {
        let hy = self.hyper.as_ref().expect("hyper model");
        let Some(qs) = l.qsa.as_ref().filter(|_| hy.tile > 0) else { return Ok(false) };
        let step = t <= STEP && step_kernels() && self.ctx.has_hc_step();
        if !graph && !step && pos[t - 1] as usize + 1 <= DENSE_TOKENS {
            return Ok(false);
        }
        let c = &self.config;
        let qd = c.heads * c.head_dim;
        if step {
            let nb = hy.max_blocks.min(cap / HC_BLK);
            let part = hy.score.view().slice(step_part(self.opts.max_tokens), Context::hc_qsa_step_bytes(t, c.heads))?;
            self.op("attention", || {
                Ok(self.ctx.hc_qsa_step(hy.qk.view(), qs.keys.view(), q, kc, vc, posv, hy.score.view(), hy.sel.view(), part, out, t,
                                        c.heads, c.kv_heads, cap, nb, kv8)?)
            })?;
            return Ok(true);
        }
        // 12-24: prompt pieces: every position so far on the tensor cores, the ones outside the selection masked out
        let last = pos[t - 1] as usize;
        let src = if !kv8 { Some((kc, vc, cap)) } else { copy.map(|(k, v)| (k, v, copy_ctx(c, self.opts.max_tokens))) };
        if let Some((k, vv, rows)) = src.filter(|s| !graph && t >= 16 && hy.tile >= 16 && last < s.2 && last < MASK_CTX
                                                 && self.hyb_attn_tc && self.ctx.has_hc_mask(c.heads, c.kv_heads)) {
            let nb = hy.max_blocks.min(cap / HC_BLK);
            let stride = Context::hc_mask_stride(nb);
            let tile = hy.tile / 16 * 16;
            let sel_bytes = (tile * (HC_SEL + 2) * 4) as u64;
            self.op("attention", || {
                if kv8 {
                    self.ctx.hyb_kv8_dequant(kc, vc, k, vv, c.kv_heads, cap, rows, last + 1)?;
                }
                let mut r0 = 0;
                while r0 < t {
                    let n = tile.min(t - r0);
                    let part = |b: DView, w: usize| b.slice((r0 * w * 4) as u64, (n * w * 4) as u64);
                    let mask = hy.sel.view().slice(sel_bytes, (n * stride) as u64)?;
                    self.ctx.hc_qsa_mask(part(hy.qk.view(), (HC_QH + 1) * HC_IDX)?, qs.keys.view(), part(posv, 1)?,
                                         hy.score.view(), hy.sel.view(), mask, n, nb)?;
                    self.ctx.hyb_attn_prefill_mask(part(q, qd)?, k, vv, part(posv, 1)?, part(out, qd)?, mask, stride, n, c.heads,
                                                   c.kv_heads, rows, pos[r0 + n - 1] as usize)?;
                    r0 += n;
                }
                Ok(())
            })?;
            return Ok(true);
        }
        self.op("attention", || {
            let mut r0 = 0;
            while r0 < t {
                let n = hy.tile.min(t - r0);
                let rows = |b: DView, w: usize| b.slice((r0 * w * 4) as u64, (n * w * 4) as u64);
                self.ctx.hc_qsa_attn(rows(hy.qk.view(), (HC_QH + 1) * HC_IDX)?, qs.keys.view(), rows(q, qd)?, kc, vc,
                                     rows(posv, 1)?, hy.score.view(), hy.sel.view(), rows(out, qd)?, n, c.heads, c.kv_heads,
                                     cap, hy.max_blocks.min(cap / HC_BLK), kv8.then(|| (t, pos[t - 1] as usize + 1)))?;
                r0 += n;
            }
            Ok(())
        })?;
        Ok(true)
    }

    /// Gated RMSNorm of the linear-attention output, with the gate this model uses.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gated_norm(&self, o: DView, z: DView, w: DView, t: usize, v_heads: usize, v_dim: usize, stride: usize,
                             eps: f32) -> Result<()> {
        if self.config.hybrid.as_ref().is_some_and(|h| h.sigmoid_gate) {
            return Ok(self.ctx.hc_gated_norm(o, z, w, t, v_heads, stride, eps)?);
        }
        Ok(self.ctx.hyb_gated_norm(o, z, w, t, v_heads, v_dim, stride, eps)?)
    }
}

/// Bytes of the buffers [`Hyper::load`] and the layers allocate besides weights (for the memory plan).
pub(super) fn extra_bytes(c: &ModelConfig, h: &HyperCfg, chunk: usize, max_tokens: usize) -> u64 {
    let cc = h.streams * c.hidden;
    let full = c.hybrid.as_ref().map_or(0, |y| y.full.iter().filter(|&&f| f).count());
    let index = if h.index { full * (max_tokens / HC_BLK * HC_IDX * 2 + HC_RING * HC_IDX * 4) } else { 0 };
    // the shared stage buffers, streams, n-gram rows, inject weights; norms (f32, twice their file size is already
    // counted) and the mixers' small parts: ~0.3 MiB a layer
    HcShared::plan(c, h, chunk, max_tokens).bytes()
        + (4 * chunk * (cc + c.hidden + h.streams) + HC_HIST * cc * 4 + index + c.layers * (320 << 10)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the reference implementation (transformers qwen4_exp: _find_nth_prime_after, _build_layer_multipliers).
    #[test]
    fn hash_layout() {
        let g = NgramCfg { layer: 1, dim: 64, size: 3, per: 2, base: 1000, seed: 1234, eos: 1 };
        let h = NgramHash::new(&g, 512, 0);
        assert_eq!(h.sizes, vec![1009, 1013, 1019, 1021]);
        assert_eq!(h.offs, vec![0, 1009, 2022, 3041]);
        assert_eq!(h.rows(), 4062);
        assert!(h.mult.iter().all(|m| m % 2 == 1));
        // after an end-of-text token both earlier tokens read as end-of-text
        let (mut a, mut b) = (Vec::new(), Vec::new());
        h.ids(&[7, 9, 1, 5], 3, &mut a);
        h.ids(&[1, 1, 5], 2, &mut b);
        assert_eq!(a, b);
        a.clear();
        h.ids(&[5], 0, &mut a);
        assert_eq!(a, b);
    }
}
