//! Decoder-only transformers on any wgpu adapter: Llama / Mistral / Qwen3, and the hybrid models (hybrid Gated
//! DeltaNet linear attention + gated full attention).
//!
//! Same model math as the CUDA engine (`crates/atse-runtime`) for Llama / Qwen3: f32 activations and residual stream,
//! RMSNorm, per-head q / k RMSNorm (Qwen3), rotate-half RoPE (default or YaRN), grouped-query attention, SiLU-gated
//! MLP. Hybrid follows transformers `modeling_qwen3_5.py` (text model): zero-centered norms, partial RoPE, sigmoid
//! output gate on full attention, causal conv + gated delta rule with a recurrent state on linear-attention layers.
//! Differences, chosen for portability: the KV cache is f16 (as the CUDA engine's default half cache), attention
//! materializes the score rows (no flash kernel), and there are no CUDA graphs, fused projections or speculative
//! decoding.

use std::path::Path;
use std::time::Instant;

use atse_shards::ShardedModel;

use crate::config::{Arch, Hybrid, ModelConfig, Yarn};
use crate::gpu::{grid, Buf, Gpu, Kernel, Params, Step};
use crate::model::{record_matmul, Linear, Loader};
use crate::sample::{self, Sampling};
use crate::shaders::{ATTN_QB, AV_KB};
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct Options {
    /// KV-cache positions (context length).
    pub max_tokens: usize,
    /// Tokens per prefill submission.
    pub prefill_chunk: usize,
    /// wgpu backend: auto, vulkan, dx12, metal, gl.
    pub backend: Option<String>,
    /// Adapter index in the `devices` list (None: the best ranked).
    pub device: Option<usize>,
    /// YaRN scaling set at load (to run past the trained context); overrides the config's.
    pub rope_yarn: Option<Yarn>,
    /// Recurrent-state snapshots kept for chat reuse (hybrid models; 0 = off).
    pub snapshots: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { max_tokens: 4096, prefill_chunk: 256, backend: None, device: None, rope_yarn: None, snapshots: 0 }
    }
}

/// Full (softmax) attention of one layer.
struct Attn {
    q_norm: Option<Buf>,
    k_norm: Option<Buf>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    kc: Buf,
    vc: Buf,
}

/// Gated DeltaNet linear attention of one layer (hybrid).
struct Lin {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    out: Linear,
    /// conv1d weight [C][4] f32
    conv: Buf,
    a_log: Buf,
    dt_bias: Buf,
    norm: Buf,
    /// last 3 conv inputs [3][C]
    conv_state: Buf,
    /// recurrent state [nv][dk][dv]
    state: Buf,
}

struct Layer {
    ln1: Buf,
    ln2: Buf,
    attn: Option<Attn>,
    lin: Option<Lin>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn linears(&self) -> Vec<&Linear> {
        let mut v = vec![&self.gate, &self.up, &self.down];
        if let Some(a) = &self.attn {
            v.extend([&a.q, &a.k, &a.v, &a.o]);
        }
        if let Some(l) = &self.lin {
            v.extend([&l.qkv, &l.z, &l.b, &l.a, &l.out]);
        }
        v
    }
}

struct Work {
    x: Buf,
    xn: Buf,
    /// full attention: q (with gate), k, v rows of `ldq` floats, then the compact roped q at `qc_base`
    qkv: Buf,
    qc_base: usize,
    attn: Buf,
    gu: Buf,
    act: Buf,
    scores: Buf,
    /// floats in `scores`
    scores_cap: usize,
    /// split-key attention partials (few-query steps)
    av_part: Buf,
    pos: Buf,
    /// token ids of the chunk (embedding lookup on the GPU)
    ids: Buf,
    logits: Buf,
    argmax: Buf,
    targets: Buf,
    nll: Buf,
    /// linear attention: in_proj_qkv output, conv output, z, (b, a), (g, beta), delta-rule output
    lqkv: Buf,
    lconv: Buf,
    lz: Buf,
    lab: Buf,
    lgb: Buf,
    lout: Buf,
}

/// Recurrent state of every linear-attention layer at position `pos`: what lets a hybrid model go back there.
struct Snap {
    pos: usize,
    tick: u64,
    bufs: Vec<Buf>,
}

/// Bounds a thinking block (as the CUDA engine's): after `budget` tokens inside it, `force` is appended.
#[derive(Debug, Clone, Default)]
pub struct Think {
    pub start: Option<u32>,
    pub end: u32,
    pub budget: Option<usize>,
    pub force: Vec<u32>,
    pub open: bool,
}

/// Longest time one prompt submission should keep the GPU busy. Windows resets a GPU that does not answer for 2 s, and
/// the desktop does not redraw meanwhile on a computer whose only GPU this is.
const CHUNK_SECONDS: f64 = 0.4;

/// Split-key attention is used while (queries x heads) stays at or below this; more rows have enough parallelism.
const SPLIT_MAX_ROWS: usize = 256;

/// Rows of logits per scoring block.
const SCORE_ROWS: usize = 16;

pub struct Engine {
    pub gpu: Gpu,
    pub config: ModelConfig,
    pub opts: Options,
    /// Embedded auxiliary files (tokenizer, config, ...); the model file itself is closed after loading.
    files: std::collections::HashMap<String, Vec<u8>>,
    layers: Vec<Layer>,
    final_norm: Buf,
    head: Linear,
    /// Input embedding table on the GPU in its stored format; None when tied to the output head (`head` is used).
    embed: Option<Linear>,
    rope: Buf,
    work: Work,
    dummy: Buf,
    seq: usize,
    /// The work buffer `logits` holds the last token's logits.
    logits_ready: bool,
    snaps: Vec<Snap>,
    snap_tick: u64,
    /// Prompt tokens per submission on this GPU: `opts.prefill_chunk` or less ([`CHUNK_SECONDS`], measured at load).
    chunk: usize,
    pub load_seconds: f64,
}

#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub prefill_tokens_per_s: f64,
    pub decode_tokens_per_s: f64,
    pub stopped: bool,
}

/// What [`Engine::continue_generate`] did (names as in the CUDA engine).
#[derive(Debug, Clone, Default)]
pub struct ContinueStats {
    pub reused_tokens: usize,
    pub prompt_tokens: usize,
    pub think_tokens: usize,
    pub think_forced: bool,
    pub time_to_first_token_s: f64,
    pub decode_s: f64,
    pub stopped_on_eos: bool,
    pub cancelled: bool,
    pub seq_len: usize,
}

/// Floats of the q projection output per token: heads * d, doubled with the hybrid output gate.
fn q_rows(c: &ModelConfig) -> usize {
    c.heads * c.head_dim * if c.arch == Arch::Hybrid { 2 } else { 1 }
}

/// Linear-attention widths: (key_dim = nk * dk, value_dim = nv * dv, conv channels C = 2 key_dim + value_dim).
fn lin_dims(hy: &Hybrid) -> (usize, usize, usize) {
    let kd = hy.k_heads * hy.k_dim;
    let vd = hy.v_heads * hy.v_dim;
    (kd, vd, 2 * kd + vd)
}

impl Engine {
    pub fn load(path: &Path, opts: Options) -> Result<Engine> {
        let t0 = Instant::now();
        let model = ShardedModel::open(path).map_err(|e| Error::msg(format!("{}: {e}", path.display())))?;
        let cfg_text = embedded_file(&model, "config.json")?.ok_or_else(|| Error::msg("model has no embedded config.json"))?;
        let c = ModelConfig::from_json(std::str::from_utf8(&cfg_text).map_err(|_| Error::msg("config.json not UTF-8"))?)?;
        if opts.max_tokens == 0 || opts.prefill_chunk == 0 {
            return Err(Error::msg("max_tokens and prefill_chunk must be > 0"));
        }
        if c.head_dim > 256 || c.head_dim % 2 != 0 || c.kv_heads == 0 || c.heads % c.kv_heads != 0
            || c.rot_dim % 2 != 0 || c.rot_dim > c.head_dim
        {
            return Err(Error::msg(format!("unsupported attention shape: head_dim {}, heads {} / kv {}", c.head_dim, c.heads, c.kv_heads)));
        }
        if let Some(hy) = &c.hybrid {
            if hy.k_dim != 128 || hy.v_dim % 32 != 0 || hy.v_dim > 128 || hy.conv_kernel != 4 || hy.v_heads % hy.k_heads != 0 {
                return Err(Error::msg(format!(
                    "linear attention shape not implemented: dk {}, dv {}, conv {}, heads {} / {}",
                    hy.k_dim, hy.v_dim, hy.conv_kernel, hy.v_heads, hy.k_heads
                )));
            }
        }
        let gpu = Gpu::open(opts.backend.as_deref(), opts.device)?;
        let ld = Loader { model: &model, gpu: &gpu, streamed: Default::default() };
        // Hybrid checkpoints of the multimodal wrapper keep the text model under model.language_model.
        let pfx = if ld.has("model.language_model.embed_tokens.weight") { "model.language_model." } else { "model." };
        let zc = c.arch == Arch::Hybrid;
        let norm_vec = |name: &str, len: usize| if zc { ld.vector_plus1(name, len) } else { ld.vector(name, len) };
        let (h, d, qd, kvd, im) = (c.hidden, c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.intermediate);
        let qr = q_rows(&c);
        let mut layers = Vec::with_capacity(c.layers);
        let kv_words = (c.kv_heads * opts.max_tokens * d / 2) as u64 * 4;
        for li in 0..c.layers {
            let p = |s: &str| format!("{pfx}layers.{li}.{s}");
            let full = c.hybrid.as_ref().is_none_or(|hy| hy.full[li]);
            let attn = if full {
                let qn = p("self_attn.q_norm.weight");
                let kn = p("self_attn.k_norm.weight");
                let (q_norm, k_norm) = if ld.has(&qn) && ld.has(&kn) {
                    (Some(norm_vec(&qn, d)?), Some(norm_vec(&kn, d)?))
                } else {
                    (None, None)
                };
                Some(Attn {
                    q_norm,
                    k_norm,
                    q: ld.linear(&p("self_attn.q_proj.weight"), qr, h)?,
                    k: ld.linear(&p("self_attn.k_proj.weight"), kvd, h)?,
                    v: ld.linear(&p("self_attn.v_proj.weight"), kvd, h)?,
                    o: ld.linear(&p("self_attn.o_proj.weight"), h, qd)?,
                    kc: gpu.alloc(kv_words, "k cache")?,
                    vc: gpu.alloc(kv_words, "v cache")?,
                })
            } else {
                None
            };
            let lin = match (&c.hybrid, full) {
                (Some(hy), false) => {
                    let (_, vd, cc) = lin_dims(hy);
                    let nv = hy.v_heads;
                    let conv = ld.f32s(&p("linear_attn.conv1d.weight"), cc * 4)?;
                    let conv_state = gpu.alloc((3 * cc * 4) as u64, "conv state")?;
                    let state = gpu.alloc((nv * hy.k_dim * hy.v_dim * 4) as u64, "delta state")?;
                    Some(Lin {
                        qkv: ld.linear(&p("linear_attn.in_proj_qkv.weight"), cc, h)?,
                        z: ld.linear(&p("linear_attn.in_proj_z.weight"), vd, h)?,
                        b: ld.linear(&p("linear_attn.in_proj_b.weight"), nv, h)?,
                        a: ld.linear(&p("linear_attn.in_proj_a.weight"), nv, h)?,
                        out: ld.linear(&p("linear_attn.out_proj.weight"), h, vd)?,
                        conv: gpu.upload_f32(&conv, "conv1d")?,
                        a_log: ld.vector(&p("linear_attn.A_log"), nv)?,
                        dt_bias: ld.vector(&p("linear_attn.dt_bias"), nv)?,
                        norm: ld.vector(&p("linear_attn.norm.weight"), hy.v_dim)?,
                        conv_state,
                        state,
                    })
                }
                _ => None,
            };
            layers.push(Layer {
                ln1: norm_vec(&p("input_layernorm.weight"), h)?,
                ln2: norm_vec(&p("post_attention_layernorm.weight"), h)?,
                attn,
                lin,
                gate: ld.linear(&p("mlp.gate_proj.weight"), im, h)?,
                up: ld.linear(&p("mlp.up_proj.weight"), im, h)?,
                down: ld.linear(&p("mlp.down_proj.weight"), h, im)?,
            });
        }
        let final_norm = norm_vec(&format!("{pfx}norm.weight"), h)?;
        let embed_name = format!("{pfx}embed_tokens.weight");
        let head_name = if ld.has("lm_head.weight") { "lm_head.weight".to_string() } else { embed_name.clone() };
        let head = ld.linear(&head_name, c.vocab, h)?;
        let embed = if head_name == embed_name { None } else { Some(ld.linear(&embed_name, c.vocab, h)?) };
        // RoPE table (pos, pair) -> (cos, sin) over the rotated dimensions, angles in f32 as the CUDA kernel computes
        // them, cos / sin in f64
        let yarn = opts.rope_yarn.clone().or_else(|| c.rope_yarn.clone());
        let rd = c.rot_dim;
        let half = rd / 2;
        let (inv, ms): (Vec<f32>, f32) = match &yarn {
            Some(y) => y.table(rd, c.rope_theta as f64),
            None => ((0..half).map(|i| 1.0f32 / c.rope_theta.powf((2.0 * i as f32) / rd as f32)).collect(), 1.0),
        };
        let mut rope = Vec::with_capacity(opts.max_tokens * half * 2);
        for pos in 0..opts.max_tokens {
            for &f in &inv {
                let ang = (pos as f32 * f) as f64;
                rope.push((ang.cos() as f32) * ms);
                rope.push((ang.sin() as f32) * ms);
            }
        }
        let rope = gpu.upload_f32(&rope, "rope")?;
        let ch = opts.prefill_chunk;
        let ldq = qr + 2 * kvd;
        // attention score rows: at least one query against the whole context
        let scores_cap = (8usize << 20).max(c.heads * opts.max_tokens);
        let (lcc, lvd, lnv) = match &c.hybrid {
            Some(hy) => { let (_, vd, cc) = lin_dims(hy); (cc, vd, hy.v_heads) }
            None => (1, 1, 1),
        };
        let work = Work {
            x: gpu.alloc((ch * h * 4) as u64, "x")?,
            xn: gpu.alloc((ch * h * 4) as u64, "xn")?,
            qkv: gpu.alloc((ch * (ldq + qd) * 4) as u64, "qkv")?,
            qc_base: ch * ldq,
            attn: gpu.alloc((ch * qd * 4) as u64, "attn")?,
            gu: gpu.alloc((ch * 2 * im * 4) as u64, "gate_up")?,
            act: gpu.alloc((ch * im * 4) as u64, "act")?,
            scores: gpu.alloc((scores_cap * 4) as u64, "scores")?,
            scores_cap,
            av_part: gpu.alloc((SPLIT_MAX_ROWS * opts.max_tokens.div_ceil(AV_KB as usize) * d * 4) as u64, "attention partials")?,
            pos: gpu.alloc((ch * 4) as u64, "pos")?,
            ids: gpu.alloc((ch * 4) as u64, "ids")?,
            logits: gpu.alloc((SCORE_ROWS * c.vocab * 4) as u64, "logits")?,
            argmax: gpu.alloc(4, "argmax")?,
            targets: gpu.alloc((ch * 4) as u64, "targets")?,
            nll: gpu.alloc((ch * 4) as u64, "nll")?,
            lqkv: gpu.alloc((ch * lcc * 4) as u64, "lin qkv")?,
            lconv: gpu.alloc((ch * lcc * 4) as u64, "lin conv")?,
            lz: gpu.alloc((ch * lvd * 4) as u64, "lin z")?,
            lab: gpu.alloc((ch * 2 * lnv * 4) as u64, "lin ab")?,
            lgb: gpu.alloc((ch * 2 * lnv * 4) as u64, "lin g beta")?,
            lout: gpu.alloc((ch * lvd * 4) as u64, "lin out")?,
        };
        let dummy = gpu.alloc(16, "dummy")?;
        // keep the small embedded files, then close the model file (no mapping left once the weights are on the GPU)
        let mut files = std::collections::HashMap::new();
        for name in model.tensor_names() {
            if let Some(f) = name.strip_prefix("atse.file/") {
                if let Some(b) = embedded_file(&model, f)? {
                    files.insert(f.to_string(), b);
                }
            }
        }
        drop(ld);
        drop(model);
        crate::gpu::trim_working_set();
        let chunk = opts.prefill_chunk;
        let mut e = Engine {
            gpu,
            config: c,
            opts,
            files,
            layers,
            final_norm,
            head,
            embed,
            rope,
            work,
            dummy,
            seq: 0,
            logits_ready: false,
            snaps: Vec::new(),
            snap_tick: 0,
            chunk,
            load_seconds: 0.0,
        };
        // compile every kernel now (first-use compilation would otherwise land in the first prefill)
        e.warm_up()?;
        e.load_seconds = t0.elapsed().as_secs_f64();
        Ok(e)
    }

    fn warm_up(&mut self) -> Result<()> {
        // 9 tokens: the gemm (prefill) kernels; one step: the gemv (decode) kernels
        let n = 9.min(self.opts.max_tokens.saturating_sub(1));
        if n > 0 {
            self.prefill(&vec![0; n])?;
            let t = self.next_token(&Sampling::greedy(), &mut 1)?;
            self.step(t, &Sampling::greedy(), &mut 1)?;
        }
        // the prompt speed of this GPU decides how many tokens one submission may hold
        let n = 32.min(self.opts.prefill_chunk).min(self.opts.max_tokens);
        let mut best = f64::MAX;
        for _ in 0..2 {
            self.reset();
            self.gpu.wait()?;
            let t = Instant::now();
            self.prefill(&vec![0; n])?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        let fits = (n as f64 * CHUNK_SECONDS / best.max(1e-6)) as usize;
        self.chunk = (fits / 8 * 8).clamp(8, self.opts.prefill_chunk.max(8)).min(self.opts.prefill_chunk);
        self.reset();
        Ok(())
    }

    /// Prompt tokens per submission (chosen at load for this GPU).
    pub fn prompt_chunk(&self) -> usize {
        self.chunk
    }

    /// A file embedded in the model (`atse.file/<name>`).
    pub fn file(&self, name: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.files.get(name).cloned())
    }

    /// Start a new sequence (the KV cache is overwritten by position; recurrent states are zeroed).
    pub fn reset(&mut self) {
        self.seq = 0;
        self.logits_ready = false;
        self.snaps.clear();
        for l in &self.layers {
            if let Some(lin) = &l.lin {
                self.gpu.clear(&lin.conv_state);
                self.gpu.clear(&lin.state);
            }
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq
    }

    /// Longest prefix that can be kept for a request sharing `common` tokens with the current sequence: `common` for
    /// models without recurrent state, else the largest of 0, a snapshot position and the whole sequence.
    pub fn rewind_target(&self, common: usize) -> usize {
        let common = common.min(self.seq);
        if self.config.hybrid.is_none() || common == self.seq {
            return common;
        }
        self.snaps.iter().map(|x| x.pos).filter(|&p| p <= common).max().unwrap_or(0)
    }

    /// The recurrent-state buffers of every linear-attention layer.
    fn state_bufs(&self) -> Vec<&Buf> {
        self.layers.iter().filter_map(|l| l.lin.as_ref()).flat_map(|l| [&l.conv_state, &l.state]).collect()
    }

    /// Keep the first `keep` tokens of the current sequence; `keep` must be a [`Engine::rewind_target`].
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        if keep == self.seq {
            return Ok(());
        }
        if self.rewind_target(keep) != keep || keep > self.seq {
            return Err(Error::msg(format!("cannot go back to {keep} tokens (sequence of {})", self.seq)));
        }
        if keep == 0 {
            self.reset();
            return Ok(());
        }
        // what lies after `keep` is replaced: its snapshots no longer describe the sequence
        self.snaps.retain(|x| x.pos <= keep);
        if self.config.hybrid.is_some() {
            self.snap_tick += 1;
            let tick = self.snap_tick;
            let i = self.snaps.iter().position(|x| x.pos == keep).expect("rewind_target");
            self.snaps[i].tick = tick;
            let st = self.state_bufs();
            let pairs: Vec<(&Buf, &Buf)> = self.snaps[i].bufs.iter().zip(st).collect();
            self.gpu.copy_all(&pairs);
        }
        self.seq = keep;
        self.logits_ready = false;
        Ok(())
    }

    /// Save the recurrent state at the current position (hybrid models with `opts.snapshots` > 0). Returns whether a
    /// snapshot exists here afterwards; a GPU without room for one is not an error.
    pub fn snapshot(&mut self) -> Result<bool> {
        if self.config.hybrid.is_none() || self.opts.snapshots == 0 || self.seq == 0 {
            return Ok(false);
        }
        self.snap_tick += 1;
        let (tick, pos) = (self.snap_tick, self.seq);
        if let Some(x) = self.snaps.iter_mut().find(|x| x.pos == pos) {
            x.tick = tick;
            return Ok(true);
        }
        let bufs = if self.snaps.len() >= self.opts.snapshots {
            let i = (0..self.snaps.len()).min_by_key(|&i| self.snaps[i].tick).expect("snapshots > 0");
            self.snaps.swap_remove(i).bufs
        } else {
            let sizes: Vec<u64> = self.state_bufs().iter().map(|b| b.size).collect();
            match sizes.iter().map(|&n| self.gpu.alloc(n, "state snapshot")).collect::<Result<Vec<_>>>() {
                Ok(b) => b,
                Err(_) => return Ok(false),
            }
        };
        let pairs: Vec<(&Buf, &Buf)> = self.state_bufs().into_iter().zip(&bufs).collect();
        self.gpu.copy_all(&pairs);
        self.snaps.push(Snap { pos, tick, bufs });
        Ok(true)
    }

    /// Bytes of GPU buffers: (weights, KV cache and recurrent states, work buffers).
    pub fn memory(&self) -> (u64, u64, u64) {
        let lw = |l: &Layer| {
            l.linears().iter().map(|x| x.bytes()).sum::<u64>() + l.ln1.size + l.ln2.size
                + l.attn.as_ref().map_or(0, |a| a.q_norm.as_ref().map_or(0, |b| b.size) + a.k_norm.as_ref().map_or(0, |b| b.size))
                + l.lin.as_ref().map_or(0, |x| x.conv.size + x.a_log.size + x.dt_bias.size + x.norm.size)
        };
        let weights = self.layers.iter().map(lw).sum::<u64>() + self.head.bytes() + self.final_norm.size
            + self.embed.as_ref().map_or(0, Linear::bytes);
        let kv = self.layers.iter().map(|l| {
            l.attn.as_ref().map_or(0, |a| a.kc.size + a.vc.size) + l.lin.as_ref().map_or(0, |x| x.conv_state.size + x.state.size)
        }).sum();
        let total = *self.gpu.allocated.borrow();
        (weights, kv, total.saturating_sub(weights + kv))
    }

    /// Weight formats as loaded: (format description, number of matrices).
    pub fn formats(&self) -> Vec<(String, usize)> {
        let mut m = std::collections::BTreeMap::new();
        for l in &self.layers {
            for x in l.linears() {
                *m.entry(x.how.clone()).or_insert(0) += 1;
            }
        }
        *m.entry(format!("{} (lm_head)", self.head.how)).or_insert(0) += 1;
        match &self.embed {
            Some(e) => *m.entry(format!("{} (embedding)", e.how)).or_insert(0) += 1,
            None => *m.entry("embedding tied to lm_head".to_string()).or_insert(0) += 1,
        }
        m.into_iter().collect()
    }

    // ---------------------------------------------------------------- recording

    #[allow(clippy::too_many_arguments)]
    fn mm<'a>(&'a self, st: &mut Step<'a>, lin: &'a Linear, x: &'a Buf, xoff: usize, ldx: usize, y: &'a Buf, ldy: usize,
              yoff: usize, m: usize, acc: bool) {
        record_matmul(st, lin, &self.dummy, x, xoff, ldx, y, ldy, yoff, m, acc);
    }

    fn norm<'a>(&'a self, st: &mut Step<'a>, x: &'a Buf, xrow0: usize, w: &'a Buf, out: &'a Buf, rows: usize) {
        let c = &self.config;
        let mut p = Params::default();
        p.u[..4].copy_from_slice(&[rows as u32, c.hidden as u32, xrow0 as u32, 0]);
        p.f[0] = c.rms_eps;
        st.push(Kernel::RmsNorm, vec![x, w, out], p, (rows as u32, 1, 1));
    }

    /// Full attention of one layer: x += o_proj(attention(norm(x))).
    fn record_attn<'a>(&'a self, st: &mut Step<'a>, a: &'a Attn, t: usize, pos0: usize) {
        let c = &self.config;
        let w = &self.work;
        let (h, d, qd, kvd) = (c.hidden, c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let qr = q_rows(c);
        let ldq = qr + 2 * kvd;
        let nctx = pos0 + t;
        let qblock = (w.scores_cap / (c.heads * nctx)).clamp(1, t);
        let gated = c.arch == Arch::Hybrid;
        self.mm(st, &a.q, &w.xn, 0, h, &w.qkv, ldq, 0, t, false);
        self.mm(st, &a.k, &w.xn, 0, h, &w.qkv, ldq, qr, t, false);
        self.mm(st, &a.v, &w.xn, 0, h, &w.qkv, ldq, qr + kvd, t, false);
        let mut p = Params::default();
        p.u.copy_from_slice(&[c.heads as u32, c.kv_heads as u32, d as u32, ldq as u32, self.opts.max_tokens as u32,
                              0, qr as u32, (qr + kvd) as u32, a.q_norm.is_some() as u32,
                              (if gated { 2 * d } else { d }) as u32, (c.rot_dim / 2) as u32, w.qc_base as u32]);
        p.f[0] = c.rms_eps;
        let qn = a.q_norm.as_ref().unwrap_or(&self.dummy);
        let kn = a.k_norm.as_ref().unwrap_or(&self.dummy);
        st.push(Kernel::QkRopeStore, vec![&w.qkv, qn, kn, &self.rope, &w.pos, &a.kc, &a.vc], p,
                ((c.heads + c.kv_heads) as u32, t as u32, 1));
        for s0 in (0..t).step_by(qblock) {
            let nq = qblock.min(t - s0);
            let mut p = Params::default();
            p.u[..10].copy_from_slice(&[c.heads as u32, c.kv_heads as u32, d as u32, qd as u32,
                                         self.opts.max_tokens as u32, nctx as u32, s0 as u32, nq as u32, 0,
                                         w.qc_base as u32]);
            p.f[0] = 1.0 / (d as f32).sqrt();
            let qb = if nq == 1 { 1 } else { ATTN_QB };
            st.push(Kernel::AttnScores { qb }, vec![&w.qkv, &a.kc, &w.pos, &w.scores], p,
                    ((nctx as u32).div_ceil(64), c.heads as u32, (nq as u32).div_ceil(qb)));
            st.push(Kernel::AttnSoftmax, vec![&w.scores, &w.pos], p, (c.heads as u32, nq as u32, 1));
            if nq * c.heads <= SPLIT_MAX_ROWS {
                // few queries (decode): split the keys over workgroups, then add the blocks
                let nkb = (nctx as u32).div_ceil(AV_KB);
                let mut p2 = p;
                p2.u[8] = nkb;
                st.push(Kernel::AttnAvPart, vec![&w.scores, &a.vc, &w.pos, &w.av_part], p2, (c.heads as u32, nq as u32, nkb));
                st.push(Kernel::AttnAvSum, vec![&w.av_part, &w.attn], p2, (c.heads as u32, nq as u32, 1));
            } else {
                st.push(Kernel::AttnAv { qb }, vec![&w.scores, &a.vc, &w.pos, &w.attn], p,
                        (c.heads as u32, (nq as u32).div_ceil(qb), 1));
            }
        }
        if gated {
            let mut p = Params::default();
            p.u[..4].copy_from_slice(&[c.heads as u32, 0, d as u32, ldq as u32]);
            st.push(Kernel::AttnGate, vec![&w.qkv, &w.attn], p, (c.heads as u32, t as u32, 1));
        }
        self.mm(st, &a.o, &w.attn, 0, qd, &w.x, h, 0, t, true);
    }

    /// Gated DeltaNet of one layer: x += out_proj(gated_norm(delta_rule(conv(in_proj_qkv(norm(x)))), z)).
    fn record_lin<'a>(&'a self, st: &mut Step<'a>, l: &'a Lin, hy: &Hybrid, t: usize) {
        let c = &self.config;
        let w = &self.work;
        let h = c.hidden;
        let (kd, vd, cc) = lin_dims(hy);
        let nv = hy.v_heads;
        self.mm(st, &l.qkv, &w.xn, 0, h, &w.lqkv, cc, 0, t, false);
        self.mm(st, &l.z, &w.xn, 0, h, &w.lz, vd, 0, t, false);
        self.mm(st, &l.b, &w.xn, 0, h, &w.lab, 2 * nv, 0, t, false);
        self.mm(st, &l.a, &w.xn, 0, h, &w.lab, 2 * nv, nv, t, false);
        let mut p = Params::default();
        p.u[..2].copy_from_slice(&[t as u32, cc as u32]);
        let (gx, gy) = grid((cc as u32).div_ceil(256));
        st.push(Kernel::ConvSilu, vec![&w.lqkv, &l.conv, &l.conv_state, &w.lconv], p, (gx, gy, 1));
        let mut p = Params::default();
        p.u[..3].copy_from_slice(&[hy.k_heads as u32, hy.k_dim as u32, cc as u32]);
        st.push(Kernel::L2NormQk, vec![&w.lconv], p, ((2 * hy.k_heads) as u32, t as u32, 1));
        let mut p = Params::default();
        p.u[..2].copy_from_slice(&[t as u32, nv as u32]);
        st.push(Kernel::GBeta, vec![&w.lab, &l.a_log, &l.dt_bias, &w.lgb], p, ((nv as u32).div_ceil(64), t as u32, 1));
        let mut p = Params::default();
        p.u[..8].copy_from_slice(&[t as u32, nv as u32, (nv / hy.k_heads) as u32, cc as u32, kd as u32, (2 * kd) as u32,
                                    vd as u32, hy.v_dim as u32]);
        st.push(Kernel::DeltaRule, vec![&w.lconv, &w.lgb, &l.state, &w.lout], p, (nv as u32, (hy.v_dim / 32) as u32, 1));
        let mut p = Params::default();
        p.u[..3].copy_from_slice(&[nv as u32, hy.v_dim as u32, vd as u32]);
        p.f[0] = c.rms_eps;
        st.push(Kernel::GatedNorm, vec![&w.lout, &w.lz, &l.norm], p, (nv as u32, t as u32, 1));
        self.mm(st, &l.out, &w.lout, 0, vd, &w.x, h, 0, t, true);
    }

    /// Every layer for `t` tokens at positions `pos0 ..` (token ids in `ids`, positions in `pos`); starts with the
    /// embedding lookup into `x`.
    fn record_layers<'a>(&'a self, st: &mut Step<'a>, t: usize, pos0: usize) {
        let c = &self.config;
        let w = &self.work;
        let (h, im) = (c.hidden, c.intermediate);
        let table = self.embed.as_ref().unwrap_or(&self.head);
        for sh in &table.shards {
            let mut p = Params::default();
            p.u[..5].copy_from_slice(&[sh.rows as u32, h as u32, 0, 0, sh.row0 as u32]);
            p.u[8..12].copy_from_slice(&sh.extra);
            p.f[0] = sh.f0;
            let mut bufs = vec![&w.ids, &w.x, &sh.wq];
            if let Some(a) = &sh.aux {
                bufs.push(a);
            }
            if matches!(table.fmt, crate::shaders::WFmt::Nra { .. }) {
                bufs.push(sh.mods.as_ref().unwrap_or(&self.dummy));
            }
            st.push(Kernel::Embed { f: table.fmt }, bufs, p, ((h as u32).div_ceil(512), t as u32, 1));
        }
        for l in &self.layers {
            self.norm(st, &w.x, 0, &l.ln1, &w.xn, t);
            if let Some(a) = &l.attn {
                self.record_attn(st, a, t, pos0);
            }
            if let (Some(lin), Some(hy)) = (&l.lin, &c.hybrid) {
                self.record_lin(st, lin, hy, t);
            }
            self.norm(st, &w.x, 0, &l.ln2, &w.xn, t);
            self.mm(st, &l.gate, &w.xn, 0, h, &w.gu, 2 * im, 0, t, false);
            self.mm(st, &l.up, &w.xn, 0, h, &w.gu, 2 * im, im, t, false);
            let mut p = Params::default();
            p.u[..2].copy_from_slice(&[t as u32, im as u32]);
            st.push(Kernel::SiluMul, vec![&w.gu, &w.act], p, ((im as u32).div_ceil(256), t as u32, 1));
            self.mm(st, &l.down, &w.act, 0, im, &w.x, h, 0, t, true);
        }
    }

    fn upload_inputs(&self, ids: &[u32], pos0: usize) -> Result<()> {
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.config.vocab) {
            return Err(Error::msg(format!("token id {id} >= vocab {}", self.config.vocab)));
        }
        self.gpu.write(&self.work.ids, 0, bytemuck::cast_slice(ids));
        let pos: Vec<u32> = (pos0..pos0 + ids.len()).map(|p| p as u32).collect();
        self.gpu.write(&self.work.pos, 0, bytemuck::cast_slice(&pos));
        Ok(())
    }

    fn check_room(&self, n: usize) -> Result<()> {
        if self.seq + n > self.opts.max_tokens {
            return Err(Error::msg(format!(
                "context full: {} + {n} tokens > max_tokens {} (raise --ctx)",
                self.seq, self.opts.max_tokens
            )));
        }
        Ok(())
    }

    /// Run `tokens` through the model; the last one's logits are left in the `logits` buffer (and its argmax
    /// computed when `argmax`). Submits without waiting.
    fn forward(&mut self, tokens: &[u32], argmax: bool) -> Result<()> {
        self.check_room(tokens.len())?;
        let chunks: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        for (ci, ch) in chunks.iter().enumerate() {
            let last = ci + 1 == chunks.len();
            let t = ch.len();
            self.upload_inputs(ch, self.seq)?;
            let prof = std::env::var("ATSE_ANYGPU_PROFILE").is_ok();
            let tp = Instant::now();
            {
                let mut st = Step::default();
                self.record_layers(&mut st, t, self.seq);
                if last {
                    let w = &self.work;
                    self.norm(&mut st, &w.x, t - 1, &self.final_norm, &w.xn, 1);
                    self.mm(&mut st, &self.head, &w.xn, 0, self.config.hidden, &w.logits, self.config.vocab, 0, 1, false);
                    if argmax {
                        let mut p = Params::default();
                        p.u[0] = self.config.vocab as u32;
                        st.push(Kernel::Argmax, vec![&w.logits, &w.argmax], p, (1, 1, 1));
                    }
                }
                let tr = tp.elapsed();
                self.gpu.run(&st)?;
                if prof {
                    let ts = tp.elapsed();
                    self.gpu.wait()?;
                    eprintln!("[profile] {t} tokens, {} dispatches: record {:.2} ms, encode+submit {:.2} ms, GPU wait {:.2} ms",
                              st.ops.len(), tr.as_secs_f64() * 1e3, (ts - tr).as_secs_f64() * 1e3,
                              (tp.elapsed() - ts).as_secs_f64() * 1e3);
                }
            }
            self.seq += t;
            if !last {
                self.gpu.wait()?;      // one chunk at a time on the GPU: a queue of them would add up to one long stall
            }
        }
        self.logits_ready = true;
        Ok(())
    }

    /// Append tokens (prompt or a new turn); logits of the last one become current.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.forward(tokens, false)?;
        self.gpu.wait()
    }

    /// Logits of the last token appended.
    pub fn logits(&self) -> Result<Vec<f32>> {
        if !self.logits_ready {
            return Err(Error::msg("no logits: append tokens first"));
        }
        self.gpu.download_f32(&self.work.logits, 0, self.config.vocab)
    }

    /// Choose the next token from the current logits.
    pub fn next_token(&mut self, s: &Sampling, rng: &mut u64) -> Result<u32> {
        if !self.logits_ready {
            return Err(Error::msg("no logits: append tokens first"));
        }
        if s.is_greedy() {
            let mut st = Step::default();
            let mut p = Params::default();
            p.u[0] = self.config.vocab as u32;
            st.push(Kernel::Argmax, vec![&self.work.logits, &self.work.argmax], p, (1, 1, 1));
            self.gpu.run(&st)?;
            return Ok(self.gpu.download_u32(&self.work.argmax, 0, 1)?[0]);
        }
        Ok(sample::sample(&self.logits()?, s, rng))
    }

    /// Append one token and choose the following one (one submission, one small read for greedy decoding).
    pub fn step(&mut self, token: u32, s: &Sampling, rng: &mut u64) -> Result<u32> {
        if s.is_greedy() {
            self.forward(&[token], true)?;
            return Ok(self.gpu.download_u32(&self.work.argmax, 0, 1)?[0]);
        }
        self.forward(&[token], false)?;
        Ok(sample::sample(&self.logits()?, s, rng))
    }

    /// Generate after `prompt` (appended to the current sequence). `on_token` sees every new token and may stop early
    /// by returning false. Stop tokens end generation and are not appended.
    pub fn generate(&mut self, prompt: &[u32], max_new: usize, s: &Sampling, stop: &[u32],
                    mut on_token: impl FnMut(u32) -> bool) -> Result<(Vec<u32>, GenerateStats)> {
        let mut rng = s.seed.max(1);
        let t0 = Instant::now();
        self.prefill(prompt)?;
        let mut out = Vec::new();
        let mut stats = GenerateStats { prompt_tokens: prompt.len(), ..Default::default() };
        if max_new == 0 {
            stats.prefill_s = t0.elapsed().as_secs_f64();
            return Ok((out, stats));
        }
        let mut tok = self.next_token(s, &mut rng)?;
        stats.prefill_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        loop {
            if stop.contains(&tok) {
                stats.stopped = true;
                break;
            }
            out.push(tok);
            if !on_token(tok) || out.len() >= max_new || self.seq + 1 > self.opts.max_tokens {
                // the last token is not appended to the cache (no logits needed after it)
                break;
            }
            tok = self.step(tok, s, &mut rng)?;
        }
        stats.new_tokens = out.len();
        stats.decode_s = t1.elapsed().as_secs_f64();
        stats.prefill_tokens_per_s = prompt.len() as f64 / stats.prefill_s.max(1e-9);
        stats.decode_tokens_per_s = (out.len().saturating_sub(1)) as f64 / stats.decode_s.max(1e-9);
        Ok((out, stats))
    }

    /// Continue the current sequence with the contract of the CUDA engine's `continue_generate`: keep its first `keep`
    /// tokens, append `tokens`, generate up to `max_new`. `on_token(token, forced)` sees every returned token, a stop
    /// token included; returning false ends the answer. Afterwards the cache holds `seq_len` tokens: the kept and fed
    /// ones and every returned token but the last. `presence_penalty` lowers tokens already generated in this call.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_generate(&mut self, keep: usize, tokens: &[u32], max_new: usize, s: &Sampling, presence_penalty: f32,
                             stop: &[u32], think: Option<&Think>, on_token: &mut dyn FnMut(u32, bool) -> bool)
                             -> Result<(Vec<u32>, ContinueStats)> {
        if tokens.is_empty() {
            return Err(Error::msg("no tokens to feed"));
        }
        let force_len = think.map_or(0, |t| t.force.len());
        if keep + tokens.len() + max_new.saturating_sub(1) + force_len > self.opts.max_tokens {
            return Err(Error::msg(format!("{keep} kept + {} fed + {max_new} new (+{force_len} forced) exceeds the context of {}",
                                          tokens.len(), self.opts.max_tokens)));
        }
        let t0 = Instant::now();
        self.rewind(keep)?;
        let mut st = ContinueStats { reused_tokens: keep, prompt_tokens: tokens.len(), ..Default::default() };
        self.prefill(tokens)?;
        let mut out: Vec<u32> = Vec::new();
        if max_new == 0 {
            st.time_to_first_token_s = t0.elapsed().as_secs_f64();
            st.seq_len = self.seq;
            return Ok((out, st));
        }
        let mut rng = s.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
        let mut seen = std::collections::HashSet::new();
        let penalty = presence_penalty != 0.0;
        let (mut in_think, mut think_done) = (think.is_some_and(|t| t.open), false);
        let mut tok = self.next_token(s, &mut rng)?;
        st.time_to_first_token_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut pending = Vec::with_capacity(force_len + 1);
        loop {
            out.push(tok);
            seen.insert(tok);
            pending.clear();
            pending.push(tok);
            let is_stop = stop.contains(&tok);
            let mut forced = false;
            if let Some(tb) = think {
                if in_think {
                    if tok == tb.end {
                        (in_think, think_done) = (false, true);
                    } else {
                        st.think_tokens += 1;
                    }
                } else if !think_done && tb.start == Some(tok) {
                    in_think = true;
                    st.think_tokens += 1;
                }
                if in_think && tb.budget.is_some_and(|b| st.think_tokens >= b) && !is_stop && out.len() < max_new {
                    forced = true;
                    (in_think, think_done) = (false, true);
                    st.think_forced = true;
                }
            }
            if !on_token(tok, false) {
                st.cancelled = true;
                break;
            }
            if is_stop {
                st.stopped_on_eos = true;
                break;
            }
            if forced {
                for &f in think.map_or(&[][..], |t| &t.force).iter().take(max_new - out.len()) {
                    out.push(f);
                    seen.insert(f);
                    pending.push(f);
                    on_token(f, true);
                }
            }
            if out.len() >= max_new {
                break;
            }
            let greedy = s.is_greedy() && !penalty;
            self.forward(&pending, greedy)?;
            tok = if greedy {
                self.gpu.download_u32(&self.work.argmax, 0, 1)?[0]
            } else {
                let mut l = self.logits()?;
                if penalty {
                    seen.iter().for_each(|&t| l[t as usize] -= presence_penalty);
                }
                sample::sample(&l, s, &mut rng)
            };
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        st.seq_len = self.seq;
        Ok((out, st))
    }

    /// Negative log-likelihood of tokens[1..] given the preceding ones (natural log), scoring from an empty
    /// sequence; the cache is left holding `tokens`.
    pub fn score(&mut self, tokens: &[u32]) -> Result<Vec<f64>> {
        self.reset();
        self.check_room(tokens.len())?;
        let c = self.config.clone();
        let mut out = Vec::with_capacity(tokens.len().saturating_sub(1));
        for ch0 in (0..tokens.len()).step_by(self.chunk) {
            let ch = &tokens[ch0..(ch0 + self.chunk).min(tokens.len())];
            let t = ch.len();
            // targets: the next token of each position (the last position of the sequence has none)
            let n_scored = if ch0 + t == tokens.len() { t - 1 } else { t };
            let targets: Vec<u32> = (0..n_scored).map(|i| tokens[ch0 + i + 1]).collect();
            self.upload_inputs(ch, self.seq)?;
            self.gpu.write(&self.work.targets, 0, bytemuck::cast_slice(&targets));
            {
                let w = &self.work;
                let mut st = Step::default();
                self.record_layers(&mut st, t, self.seq);
                self.norm(&mut st, &w.x, 0, &self.final_norm, &w.xn, t);
                for r0 in (0..n_scored).step_by(SCORE_ROWS) {
                    let nr = SCORE_ROWS.min(n_scored - r0);
                    self.mm(&mut st, &self.head, &w.xn, r0 * c.hidden, c.hidden, &w.logits, c.vocab, 0, nr, false);
                    let mut p = Params::default();
                    p.u[..2].copy_from_slice(&[c.vocab as u32, r0 as u32]);
                    st.push(Kernel::Nll, vec![&w.logits, &w.targets, &w.nll], p, (nr as u32, 1, 1));
                }
                self.gpu.run(&st)?;
            }
            self.seq += t;
            if n_scored > 0 {
                out.extend(self.gpu.download_f32(&self.work.nll, 0, n_scored)?.iter().map(|&v| v as f64));
            }
        }
        self.logits_ready = false;
        Ok(out)
    }
}

fn embedded_file(model: &ShardedModel, name: &str) -> Result<Option<Vec<u8>>> {
    let full = format!("atse.file/{name}");
    match model.shard_of(&full) {
        Some(f) => Ok(Some(f.tensor_data(&full).map_err(|e| Error::msg(format!("{full}: {e}")))?.into_owned())),
        None => Ok(None),
    }
}
