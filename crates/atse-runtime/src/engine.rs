//! Single-device decoder inference engine.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use atse_compression::quant::{from_f32, to_f32};
use atse_core::DType;
use atse_cuda::{Context, Cuda, DView, DeviceBuffer, EcsqFused, Graph, KvFakeQuant, KvFqK};
use atse_format::{Encoding, QuantParams};
use atse_shards::ShardedModel;

use crate::config::{Arch, ModelConfig, Yarn};
use crate::pictures::{is_picture, rope_at, Pictures, Span, LEAD};
use crate::{Result, RuntimeError};

#[path = "hyper.rs"]
mod hyper;

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub device: i32,
    /// KV-cache capacity in tokens (prompt + generated).
    pub max_tokens: usize,
    /// Tokens per prefill step (bounds activation memory).
    pub prefill_chunk: usize,
    /// Queries per attention launch inside a prefill chunk. Bounds the
    /// attention scratch (heads × block × 2·max_tokens f32) independently of
    /// `prefill_chunk`.
    pub attention_block: usize,
    /// Use the fused quantized GEMV when a step has at most this many tokens.
    pub fused_max_m: usize,
    /// Replay single-token decode steps from a captured CUDA graph.
    pub cuda_graphs: bool,
    /// Store the KV cache in f16 (half the memory of f32; math stays f32).
    pub kv_half: bool,
    /// Upper bound (bytes) of the BF16 scratch used to dequantize quantized /
    /// VQ weights for multi-token steps (also bounds the tile output buffer).
    /// Larger matrices are processed in row tiles, so VRAM no longer grows
    /// with the largest matrix (a 151936 × 4096 head would need 1.24 GB).
    pub dequant_scratch_bytes: usize,
    /// Keep the input embedding table in host memory (memory-mapped) and
    /// upload only the rows each step needs. Saves vocab × hidden × 2 bytes
    /// of VRAM for models with an untied output head; ignored when the head
    /// is tied to the embedding (the table is then needed on the GPU anyway).
    pub embedding_on_host: bool,
    /// Hash every data block (BLAKE3) before loading and refuse a corrupt file. Off by default: loading maps
    /// the file zero-copy and only checks the header CRC and index hash; a full check reads the whole model
    /// (measured 2026-11-23: 0.55 s at 0.6B, ~6 s for a 3.3 GiB 8B file read cold from NVMe).
    pub verify: bool,
    /// How ECSQ linears are executed (Phase 3; see [`EcsqExec`]).
    pub ecsq_exec: EcsqExec,
    /// Run unfused ECSQ-IL projections that share their input (q / k / v, gate / up) as one
    /// grouped fused launch when the fused GEMV is used (Phase 3; results are bit-identical).
    pub ecsq_group: bool,
    /// YaRN RoPE scaling applied at load time, overriding config.json's: runs the model past its trained context
    /// (e.g. Qwen3 factor 4 over 32768 = 131072 positions). None = config.json's scaling (usually none).
    pub rope_yarn: Option<Yarn>,
    /// M1 (2026-12-16) multi-GPU "overflow": a second CUDA device that holds the best-ranked cold experts of a split
    /// MoE file (the ones that would otherwise run on the CPU); decode steps run them there while the CPU runs the
    /// rest. None = off (ATSE_MOE_PEER=<device> sets it when the caller does not).
    pub moe_peer_device: Option<i32>,
}

/// Execution strategy of ECSQ linears (ATSE-NRA Phase 3, PHASE_3_ECSQ_FUSED_EXECUTION.md).
/// All strategies use the same stored streams and produce the same states; `Tile`,
/// `TileFast`, `Fused` and `Cached` give bit-identical GEMV and bf16 tiles for ECSQ-IL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcsqExec {
    /// Phase 2: decode row blocks into an int8 tile, then `ecsq_gemv_i8` / `ecsq_i8_to_bf16`.
    Tile,
    /// Decode-to-tile with the packed one-load-per-symbol decoder (ECSQ-IL only; v1 uses `Tile`).
    TileFast,
    /// Fused decode + GEMV for decode steps (each symbol consumed inside the decode loop) and
    /// fused decode -> bf16 tiles for prefill; no int8 tile (ECSQ-IL only; v1 streams use `Tile`).
    Fused,
    /// As `Fused`, but each row is decoded into shared memory first (an on-chip row tile),
    /// then a separate dot-product loop runs (ECSQ-IL only).
    FusedRows,
    /// Decode every ECSQ matrix once at load into a persistent int8 copy in VRAM
    /// (+8 bits/weight). An upper-bound reference, not a compressed execution mode.
    Cached,
    /// Per step (deterministic, from the Phase 3 end-to-end measurements on both GPUs):
    /// prefill -> fused bf16 tiles; single-token decode (m == 1) -> `Fused`; 2 <= m <= 4 ->
    /// `TileFast` (the fused GEMV re-runs the serial rANS loop with 4x the arithmetic per
    /// symbol, and decode-to-tile + int8 GEMV was faster at m = 4 in the kernel benchmark).
    /// A first rule that also sent m == 1 to `TileFast` above a lane depth of 192 was slower
    /// end to end (0.6B 96.5 vs 99.0, 1.7B 45.8 vs 51.5 tok/s) and was dropped.
    Auto,
}

impl EcsqExec {
    pub fn parse(s: &str) -> Option<EcsqExec> {
        Some(match s {
            "tile" => EcsqExec::Tile,
            "tile_fast" => EcsqExec::TileFast,
            "fused" => EcsqExec::Fused,
            "fused_rows" => EcsqExec::FusedRows,
            "cached" => EcsqExec::Cached,
            "auto" => EcsqExec::Auto,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            EcsqExec::Tile => "tile",
            EcsqExec::TileFast => "tile_fast",
            EcsqExec::Fused => "fused",
            EcsqExec::FusedRows => "fused_rows",
            EcsqExec::Cached => "cached",
            EcsqExec::Auto => "auto",
        }
    }
}

/// `ATSE_GEMM_LDC=1`: tiled prefill GEMMs write y in place (A/B switch, read once per process).
fn gemm_ldc() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_GEMM_LDC").map_or(false, |v| v == "1"))
}

/// Prompt attention of the hybrid models (head_dim 256) on the tensor cores; ATSE_HYB_ATTN_TC=0 turns it off.
fn hyb_attn_tc_on(ctx: &Context, c: &ModelConfig) -> bool {
    c.head_dim == 256 && std::env::var("ATSE_HYB_ATTN_TC").map_or(true, |v| v.trim() != "0")
                && ctx.has_hyb_attn_prefill(c.heads, c.kv_heads)
}

/// Prefill A/B (opt-in, default off): ATSE_PREFILL=mmq runs multi-token SSF / SSFG b4 linears through the
/// MMQ-style int8 tensor-core path (int8 activations per 32-block of x · c; docs/nra/PREFILL_MMQ_DESIGN.md) instead
/// of bf16 dequant + cuBLAS. Approximate; needs a backend built with the optional nra_mmq symbols, else ignored.
/// Written 2026-11-24, not yet run or tested.
/// VRAM plan step 1 (2026-11-30): ATSE_MLP_TILE=<tokens> (>= 64) runs the prefill MLP in token tiles. Read at each
/// load (not cached).
fn mlp_tile_env() -> Option<usize> {
    std::env::var("ATSE_MLP_TILE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64)
}

fn prefill_mmq() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_PREFILL").map_or(false, |v| v == "mmq"))
}

/// Gen 1 Track 3.2 (2026-11-27, opt-in, UNTESTED): ATSE_PREFILL=fp8 runs multi-token NRA linears through the FP8 path
/// (atse_cuda_nra_fp8_linear: E4M3 activations per token, E4M3 weight row tiles, cuBLASLt FP8 GEMM).
fn prefill_fp8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_PREFILL").map_or(false, |v| v == "fp8"))
}

/// Track 3.2: weight rows per FP8 tile (bf16 + E4M3 tile: 3 bytes per weight; 1,024 x 12,288 = 36 MiB).
const FP8_TILE_ROWS: usize = 1024;

/// Gen 1 (2026-11-26): with the opt-in flash prefill attention (ATSE_PREFILL_ATTN=flash, read by the backend too),
/// the backend's k_attn_flash needs no scratch, so the engine launches it once for all queries of a chunk instead
/// of once per `attention_block` queries (each block re-read the KV cache). Same per-query arithmetic.
fn prefill_attn_flash() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // "fb" (A/B only): the backend still runs flash (it checks the first letter), the engine keeps the per-block launches
    *V.get_or_init(|| std::env::var("ATSE_PREFILL_ATTN").map_or(false, |v| v.starts_with('f') && v != "fb"))
}

/// 8-bit KV cache with per-channel K scales over 128-position groups (2026-11-29; cuda/kernels/kvc8.cu; the emulated
/// arm kc8 of data_1129). Needs the half cache and head_dim 128; replaces the KV store, runs single-token attention on
/// the packed cache and multi-token attention on an f16 copy of one layer (work scratch).
/// `ATSE_KVC8=1` on (load fails if unsupported), `=0` off; unset = DEFAULT since 2026-11-29 (user decision): on when
/// max_tokens >= KVC8_AUTO_MIN and everything it needs is there (D.1: from 4K it decodes faster than f16 and uses less
/// VRAM; quality within +0.03% at 8B), else the f16 cache.
fn kvc8_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("ATSE_KVC8").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    })
}

/// 2026-11-30 (opt-in, default off): ATSE_TC_KVC8=1 runs multi-token kvc8 attention through the tc kernel reading the
/// packed cache directly (atse_cuda_attention_flash_tc_kvc8; bit-identical, no f16 scratch: -131 MiB at 32K on 8B,
/// but 16.7 s vs 12.3 s for a 32K prompt, rule P.1 failed: the tile dequant repeats per query block and head).
/// VRAM plan step 2 (2026-11-30, opt-in): ATSE_KVC8_V=4 stores V of the kvc8 cache in 4 bits (32-dim groups, f16
/// lo / s: 80 bytes per row instead of 136; kvc8.cu). Only with the kvc8 cache; the direct tc read (ATSE_TC_KVC8) is
/// not used with it (it reads the 8-bit V layout). Process-wide in the backend (atse_cuda_kvc8_v_bits), set at load.
fn kvc8_v4_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_KVC8_V").is_ok_and(|v| v == "4"))
}

fn tc_kvc8_direct() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_TC_KVC8").is_ok_and(|v| v == "1"))
}

/// Debugging (2026-11-30, Track 2): ATSE_DEBUG_LAYERS=n runs only the first n layers (default: all).
/// Timing experiments only (wrong output): ATSE_DEBUG_SKIP=lin skips the single-sequence linear-attention kernels,
/// =norm the norms, =add the residual adds, =head the output head.
fn debug_skip(what: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("ATSE_DEBUG_SKIP").unwrap_or_default()).split(',').any(|w| w == what)
}

fn debug_layers() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DEBUG_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

/// Contexts (max_tokens) from which the 8-bit cache is the default (D.1, 2026-11-29: crossover <= 4K).
pub const KVC8_AUTO_MIN: usize = 4096;

/// 12-29: ATSE_DRAFT_KV_ONLY=0 / ATSE_GUESTS_LATE=0: the two savings before an answer's first word off (comparison).
fn draft_kv_only_env() -> bool {
    std::env::var("ATSE_DRAFT_KV_ONLY").map_or(true, |v| v.trim() != "0")
}

fn guests_late_env() -> bool {
    std::env::var("ATSE_GUESTS_LATE").map_or(true, |v| v.trim() != "0")
}

/// Words whose streams the load leaves room for on a card of 8 GB and more.
const LAYER_WORDS: usize = 12_288;

/// Whether a prompt read layer by layer is faster than piece by piece: `cold` bytes of experts in RAM over `layers`, pieces of `t` words.
/// Qwen4, 12K prompt, pieces of 4,096 (words/s, pieces / layers): 390 MiB a layer 4,892 / 6,414, 344: 5,798 / 6,435, 294: 6,870 / 6,479,
/// 193: 7,126 / 6,747. Smaller pieces copy the experts more often.
fn layer_pays(cold: u64, layers: usize, t: usize) -> bool {
    cold / layers.max(1) as u64 * 4096 / t.max(1) as u64 >= 320 << 20
}

/// ATSE_LAYER_KEEP_MIB: card memory the load leaves for a prompt's streams between two layers (32 KB a word on Qwen4: 400 MiB
/// hold 12,800 words). Between prompts it is lent to experts (moe_loans_fill). 0: none.
fn layer_keep_env() -> Option<u64> {
    std::env::var("ATSE_LAYER_KEEP_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|v| v << 20)
}

/// ATSE_MOE_GUESS: experts of the next layer the processor reads ahead at most (default 12; 0: off).
fn moe_guess_most() -> usize {
    std::env::var("ATSE_MOE_GUESS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12)
}

fn step_time_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_STEP_TIME").is_ok())
}

/// Tensor-core flash prefill (2026-11-29; atse_cuda_attention_flash_tc; f16 mma, not bit-identical to the other
/// paths): `ATSE_PREFILL_ATTN=tc` on (load fails if unsupported); any other value (flash, fb, gemm, ...) off; unset =
/// DEFAULT since 2026-11-29 (user decision): on with an f16 cache, head_dim 128 and a backend that has it (C.7 / D.2:
/// faster at every prompt length, ppl within +-0.02%).
fn prefill_tc_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_PREFILL_ATTN").ok().map(|v| v == "tc"))
}

/// Decode A/B (opt-in, default off; Gen 1 D2): ATSE_DECODE=q8 runs single-token SSF / SSFG b4 linears through the
/// int8 GEMV (nra_mmq_quant with m = 1: int8 x · c per 32-block, then nra_q8_gemv: 128-bit code loads, dp4a) instead
/// of v6. Approximate (as MMQ); needs a backend with the optional nra_mmq and nra_q8 symbols, else ignored.
/// ATSE_DECODE_Q8_R = 1 | 2 | 4 (rows per warp) is read by the backend.
/// A3 (2026-12-12): CUDA graphs of the batched decode step per batch size (default on; ATSE_BATCH_GRAPHS=0 off).
fn batch_graphs_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_BATCH_GRAPHS").map(|v| v != "0").unwrap_or(true))
}

/// A3 (2026-12-12): batched hybrid conv / delta-rule kernels over a pointer table (default on; ATSE_HYB_BATCH=0 off).
fn hyb_batch_kernels() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HYB_BATCH").map(|v| v != "0").unwrap_or(true))
}

/// A3 (2026-12-12): quantized linears of 5..8 rows as chunked fused GEMVs (default on; ATSE_CHUNK_SMALL_M=0 off).
fn chunk_small_m() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_CHUNK_SMALL_M").map(|v| v != "0").unwrap_or(true))
}

/// M1 (2026-12-12): batched decode steps of up to this many rows run their linears through the multi-token q8 GEMVs
/// of the verify step (weights read once per 8 rows) instead of the MMQ / dequant paths (ATSE_BATCH_MT, default 8;
/// 0 = off). Measured on a 9B hybrid b4 model (ms per step): 2 users 17.0 -> 10.0, 8 users 22.0 -> 15.8.
fn batch_mt_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_BATCH_MT").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// P2 (2026-12-13): batched decode NRA b4 linears of 2 up to this many rows take the tensor-core small-batch GEMM
/// (atse_cuda_nra_tc_small, after vLLM's Marlin idea) instead of the multi-token dp4a GEMV / MMQ (ATSE_NRA_TC,
/// default 8 since the 12-13 run, at most 16; 0 = off). Never the verify step (not bit-identical to the single-token GEMV).
fn nra_tc_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_NRA_TC").ok().and_then(|v| v.parse().ok()).unwrap_or(8).min(16))
}

/// P2 run (2026-12-13, hybrid 9B-class b4 model, RTX 5070 Ti): the tensor-core kernel costs a flat ~10-11 ms per step at 2-8 users (its
/// 4-byte weight loads are latency-bound), the dp4a GEMV 8.0 / 8.7 / 10.5 / 11.7 ms at 2 / 4 / 6 / 8: it takes over
/// from this many rows (ATSE_NRA_TC_MIN, default 8). At 12-16 rows MMQ is as fast or ~3% faster (profile 12.2 vs 12.7 ms,
/// scheduler 1..64 users twice), so ATSE_NRA_TC defaults to 8: the kernel runs for 8-row steps only (+9-16% at 8 users).
fn nra_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_NRA_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(2))
}

/// M1 (2026-12-12): batched decode int8 linears (the head) of at least this many rows take the tensor-core int8 GEMM
/// (ATSE_Q8_TC_MIN, default 9; 0 = off).
/// S3.4: rows from which an int4 linear of a batched decode step takes the tensor-core GEMM (an int4 head; small
/// int4 matrices keep their old path: 2026-12-12, the 32-row linear_attn.in_proj_a / b made 16-64 users 13-22% slower).
const Q4_TC_MIN_ROWS: usize = 16384;

fn q8_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_Q8_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(9))
}

/// X8 (opt-in, ATSE_Q8_TC_PREFILL=1): int8 matrices in prompt chunks through the int8 tensor-core GEMM. Off by default:
/// no speed gain measured on the 35B MoE, and the int8 activations put a small test model's logits 2.8% off (limit 2%).
/// 12-27: on for hyper-connection models (`hyper`): Qwen4 at 12K 5,201 -> 5,562 tok/s, prompt scores level with the bf16 path (rms
/// 0.271 against 0.275 from the original's); ATSE_Q8_TC_PREFILL=0: off for them too.
fn q8_tc_prefill(hyper: bool) -> bool {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("ATSE_Q8_TC_PREFILL").ok().map(|v| v.trim() == "1")).unwrap_or(hyper)
}

fn decode_q8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE").map_or(false, |v| v == "q8"))
}

/// Decode A/B (opt-in, default off; Gen 1 D3): with ATSE_DECODE=q8, ATSE_DECODE_FUSE=1 runs the NRA projections that
/// share an input (q/k/v, gate/up) as one activation-quantization launch and one GEMV launch (nra_q8_gemv_parts).
/// Each output is identical to the separate q8 launches.
/// Gen 1 (opt-in, with ATSE_DECODE=q8): ATSE_B5_PLANAR=1 re-lays SSF / SSFG b5 tensors out at load into the planar
/// layout (atse_cuda::nra_b5_planar; lossless, same bytes) and runs them with the planar q8 kernel.
fn b5_planar() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_B5_PLANAR").map_or(false, |v| v == "1"))
}

/// Gen 1 (diagnostic, with ATSE_DECODE=q8): ATSE_DECODE_Q8_SKIP = comma list of roles (q, k, v, o, gate, up, down,
/// head) that keep the f32-activation kernels (v6 / v3 / qgemv), to locate the quality cost of the int8 activations.
fn q8_skipped(name: &str) -> bool {
    static V: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let roles = V.get_or_init(|| {
        std::env::var("ATSE_DECODE_Q8_SKIP").map_or(Vec::new(), |v| v.split(',').map(|r| r.trim().to_owned()).collect())
    });
    let role = [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o"), ("gate_proj", "gate"), ("up_proj", "up"),
                ("down_proj", "down"), ("lm_head", "head")]
        .iter()
        .find(|(pat, _)| name.contains(pat))
        .map(|(_, r)| *r);
    role.is_some_and(|r| roles.iter().any(|x| x == r))
}

/// Gen 1 (opt-in, with ATSE_DECODE=q8 and ATSE_DECODE_Q8_RES): ATSE_DECODE_Q8_RES_ROLES = comma list of roles (q, k,
/// v, o, gate, up, down, head) that get the residual level; the others run with level 0 (set per call through
/// atse_cuda_q8_res_override). Unset: every q8 linear uses ATSE_DECODE_Q8_RES (no override).
fn q8_res_roles() -> Option<&'static Vec<String>> {
    static V: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("ATSE_DECODE_Q8_RES_ROLES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.split(',').map(|r| r.trim().to_owned()).collect())
    })
        .as_ref()
}

fn role_of(name: &str) -> Option<&'static str> {
    [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o"), ("gate_proj", "gate"), ("up_proj", "up"),
     ("down_proj", "down"), ("lm_head", "head")]
        .iter()
        .find(|(pat, _)| name.contains(pat))
        .map(|(_, r)| *r)
}

fn q8_res_role(name: &str) -> bool {
    match q8_res_roles() {
        None => true,
        Some(roles) => role_of(name).is_some_and(|r| roles.iter().any(|x| x == r)),
    }
}

/// Gen 1 (2026-11-26, opt-in, with ATSE_PREFILL=mmq and ATSE_MMQ_RES): ATSE_MMQ_RES_ROLES = comma list of roles
/// (q, k, v, o, gate, up, down) whose MMQ prefill launches get the residual level table; the others run without it
/// (set per call through atse_cuda_mmq_res_override). Unset: ATSE_MMQ_RES applies to every MMQ linear.
fn mmq_res_roles() -> Option<&'static Vec<String>> {
    static V: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("ATSE_MMQ_RES_ROLES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.split(',').map(|r| r.trim().to_owned()).collect())
    })
        .as_ref()
}

fn mmq_res_role(name: &str) -> bool {
    match mmq_res_roles() {
        None => true,
        Some(roles) => role_of(name).is_some_and(|r| roles.iter().any(|x| x == r)),
    }
}

/// Gen 1 (2026-11-27, opt-in, with ATSE_PREFILL=mmq and ATSE_MMQ_ACTRES): ATSE_MMQ_ACTRES_ROLES = comma list of roles
/// whose MMQ prefill launches get residual int8 activations (set per call through atse_cuda_mmq_actres_override).
/// Unset: ATSE_MMQ_ACTRES applies to every MMQ linear.
fn mmq_actres_roles() -> Option<&'static Vec<String>> {
    static V: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("ATSE_MMQ_ACTRES_ROLES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.split(',').map(|r| r.trim().to_owned()).collect())
    })
        .as_ref()
}

fn mmq_actres_role(name: &str) -> bool {
    let role_ok = match mmq_actres_roles() {
        None => true,
        Some(roles) => role_of(name).is_some_and(|r| roles.iter().any(|x| x == r)),
    };
    role_ok && mmq_actres_layers().is_none_or(|ls| layer_of(name).is_some_and(|l| ls.contains(&l)))
}

/// Decoder layer index of a tensor name ("...layers.<i>...."), if any.
fn layer_of(name: &str) -> Option<usize> {
    let rest = &name[name.find("layers.")? + 7..];
    rest[..rest.find('.').unwrap_or(rest.len())].parse().ok()
}

/// Gen 1 (2026-11-27, opt-in, with ATSE_MMQ_ACTRES): ATSE_MMQ_ACTRES_LAYERS = comma list of decoder layer indices or
/// ranges (e.g. "0-3,30,34-35") that get residual activations (combined with ATSE_MMQ_ACTRES_ROLES). Unset: all layers.
fn mmq_actres_layers() -> Option<&'static Vec<usize>> {
    static V: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let v = std::env::var("ATSE_MMQ_ACTRES_LAYERS").ok().filter(|v| !v.trim().is_empty())?;
        let mut out = Vec::new();
        for part in v.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            let (a, b): (usize, usize) = (a.trim().parse().expect("ATSE_MMQ_ACTRES_LAYERS"), b.trim().parse().expect("ATSE_MMQ_ACTRES_LAYERS"));
            out.extend(a..=b);
        }
        Some(out)
    })
        .as_ref()
}

fn q8_res_level() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE_Q8_RES").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Gen 1 (2026-11-27, opt-in, with ATSE_DECODE_FUSE=1): ATSE_DECODE_FUSE_MIXED=1 also fuses projections whose parts
/// differ in code width (b4 and planar b5, as in the mixed models), through nra_q8_gemv_parts_mixed.
/// Gen 1 (2026-11-27, opt-in): ATSE_DECODE_QKR=1 runs the Qwen3 q / k norms, RoPE and the KV store as one launch
/// (atse_cuda_qk_norm_rope_kv; bit-identical), at every token count.
/// KV compression emulation (2026-11-28, opt-in, default off): `ATSE_KV_FQ=<scheme>` (see
/// [`atse_cuda::KvFakeQuant::parse`], e.g. `k=chan:4:128,v=4:64,r=128,asym=1` or `row8`) quantizes and dequantizes
/// every stored K / V row in place in the f16 cache, so attention reads what a compressed cache would return. For
/// quality measurements of a scheme before its packed kernels exist; the cache size and speed do not change.
fn kv_fq() -> Result<Option<KvFakeQuant>> {
    static V: std::sync::OnceLock<std::result::Result<Option<KvFakeQuant>, String>> = std::sync::OnceLock::new();
    V.get_or_init(|| match std::env::var("ATSE_KV_FQ") {
        Ok(s) if !s.trim().is_empty() => KvFakeQuant::parse(&s).map(Some),
        _ => Ok(None),
    })
    .clone()
    .map_err(RuntimeError::Unsupported)
}

fn decode_qkr() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE_QKR").is_ok_and(|v| v == "1"))
}

/// Gen 1 (2026-11-27, Track 1.1, opt-in, with ATSE_DECODE=q8): ATSE_DECODE_ANQ=1 fuses, in single-token decode, the
/// residual add + RMSNorm + q8 quantization in front of q/k/v and gate/up (one launch each), and SiLU-mul + q8
/// quantization in front of down; bit-identical to the separate launches. Off with residual activations.
fn decode_anq() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE_ANQ").is_ok_and(|v| v == "1"))
}

fn decode_fuse_mixed() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE_FUSE_MIXED").is_ok_and(|v| v == "1"))
}

fn decode_fuse() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DECODE_FUSE").map_or(false, |v| v == "1"))
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            device: 0,
            max_tokens: 4096,
            prefill_chunk: 512,
            attention_block: 64,
            fused_max_m: 4,
            cuda_graphs: true,
            kv_half: true,
            embedding_on_host: false,
            dequant_scratch_bytes: 64 << 20,
            ecsq_exec: EcsqExec::Auto,
            ecsq_group: true,
            verify: false,
            rope_yarn: None,
            moe_peer_device: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    Greedy,
    /// Temperature + top-k (k = 0 means full vocabulary).
    TopK { temperature: f32, k: usize, seed: u64 },
    /// Temperature, then top-k (0 = off), min-p (drop tokens below min_p x the top probability; 0 = off) and top-p
    /// (nucleus; 1 = off); `presence_penalty` is subtracted from the logits of tokens already generated in this call.
    /// temperature <= 0 is greedy (with the penalty, if any).
    Nucleus { temperature: f32, top_k: usize, top_p: f32, min_p: f32, presence_penalty: f32, seed: u64 },
}

impl Sampling {
    fn seed(&self) -> u64 {
        match *self {
            Sampling::Greedy => 1,
            Sampling::TopK { seed, .. } => seed | 1,
            // splitmix64: distinct seeds give distinct (non-zero) xorshift states (seed | 1 maps 2 and 3 together)
            Sampling::Nucleus { seed, .. } => {
                let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (z ^ (z >> 31)) | 1
            }
        }
    }

    /// True when the next token is the GPU argmax of the logits (no host download).
    fn on_gpu(&self) -> bool {
        match *self {
            Sampling::Greedy => true,
            Sampling::TopK { .. } => false,
            Sampling::Nucleus { temperature, presence_penalty, .. } => temperature <= 0.0 && presence_penalty == 0.0,
        }
    }
}

/// Thinking budget of [`Engine::continue_generate`] (reasoning models with `<think> ... </think>` blocks).
#[derive(Debug, Clone, PartialEq)]
pub struct ThinkBudget {
    /// Token opening a thinking block (e.g. `<think>`); None = the block is already open (`open`).
    pub start: Option<u32>,
    /// Token closing it (e.g. `</think>`).
    pub end: u32,
    /// Most tokens inside the block (the opening token included); then `force` is appended (it must close the block)
    /// and generation continues with the answer. usize::MAX = no limit.
    pub budget: usize,
    pub force: Vec<u32>,
    /// The fed tokens already opened the block (generation starts inside it).
    pub open: bool,
}

/// 2026-12-09: anti-loop settings of the generate calls ([`Engine::set_anti_loop`]; the default is all off).
///
/// DRY ("don't repeat yourself"): when the tokens generated so far end with a sequence that occurred earlier
/// followed by token t, t's logit drops by `dry_multiplier * dry_base^(len - dry_allowed_length)` for a match of
/// `len >= dry_allowed_length` tokens (the longest match per token counts). Matches never span a `dry_breakers` token
/// and breakers are never penalized. Only tokens of the current call count, the last `dry_range` of them (0 = all).
///
/// Loop detector (continue_generate and its speculative form): a loop is the tail of the output repeating itself at
/// least 3 times back to back (period p, the periodic tail >= `detect_len` tokens), or the last `detect_long` tokens
/// occurring earlier verbatim. Inside a thinking block with a force text the block is closed (the answer follows);
/// outside it the DRY multiplier is raised (x `boost`, at least `boost` when DRY was off) and at loop number
/// `max_strikes` generation stops (`ContinueStats::loop_stopped`; 0 = never). Only output after the last loop counts.
#[derive(Debug, Clone, PartialEq)]
pub struct AntiLoop {
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_range: usize,
    pub dry_breakers: Vec<u32>,
    /// 0 = detector off.
    pub detect_len: usize,
    /// 0 = no verbatim long-repeat test.
    pub detect_long: usize,
    pub boost: f32,
    pub max_strikes: usize,
}

impl Default for AntiLoop {
    fn default() -> AntiLoop {
        AntiLoop { dry_multiplier: 0.0, dry_base: 1.75, dry_allowed_length: 2, dry_range: 0, dry_breakers: Vec::new(),
                   detect_len: 0, detect_long: 0, boost: 2.0, max_strikes: 0 }
    }
}

/// Z-array: z[i] = longest common prefix of `s` and `s[i..]` (z[0] = len).
fn z_array(s: &[u32]) -> Vec<usize> {
    let n = s.len();
    let mut z = vec![0usize; n];
    if n == 0 {
        return z;
    }
    z[0] = n;
    let (mut l, mut r) = (0usize, 0usize);
    for i in 1..n {
        let mut k = if i < r { z[i - l].min(r - i) } else { 0 };
        while i + k < n && s[k] == s[i + k] {
            k += 1;
        }
        z[i] = k;
        if i + k > r {
            l = i;
            r = i + k;
        }
    }
    z
}

/// 2026-12-09: DRY penalties for `hist` (the tokens generated so far): (token, logit penalty) pairs (see [`AntiLoop`]).
pub fn dry_penalties(hist: &[u32], a: &AntiLoop) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = Vec::new();
    if a.dry_multiplier <= 0.0 {
        return out;
    }
    let h = if a.dry_range > 0 && hist.len() > a.dry_range { &hist[hist.len() - a.dry_range..] } else { hist };
    let n = h.len();
    if n < 2 {
        return out;
    }
    // a match cannot reach back past the last breaker of the tail
    let lim = h.iter().rev().take_while(|t| !a.dry_breakers.contains(t)).count();
    let allowed = a.dry_allowed_length.max(1);
    if lim < allowed {
        return out;
    }
    let r: Vec<u32> = h.iter().rev().copied().collect();
    let z = z_array(&r);
    let mut best: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for k in 1..n {
        // the tail matches the `z[k]` tokens ending at n-1-k; the token after them is h[n-k]
        let l = z[k].min(lim);
        if l >= allowed {
            let c = h[n - k];
            if !a.dry_breakers.contains(&c) {
                let e = best.entry(c).or_insert(0);
                *e = (*e).max(l);
            }
        }
    }
    for (t, l) in best {
        let p = a.dry_multiplier * a.dry_base.powi(((l - allowed) as i32).min(40));
        out.push((t, p.min(1e4)));
    }
    out
}

/// 2026-12-09: the loop detector of [`AntiLoop`] over one call's output (only tokens after the last hit count).
struct LoopGuard {
    detect_len: usize,
    detect_long: usize,
    since: usize,
    strikes: usize,
}

impl LoopGuard {
    fn new(a: &AntiLoop) -> LoopGuard {
        LoopGuard { detect_len: a.detect_len, detect_long: a.detect_long, since: 0, strikes: 0 }
    }

    /// True when `out` now ends in a loop; checking restarts after it.
    fn hit(&mut self, out: &[u32]) -> bool {
        if self.detect_len == 0 || out.len() < self.since + self.detect_len.min(self.detect_long.max(1)) {
            return false;
        }
        const WIN: usize = 4096;
        let lo = self.since.max(out.len().saturating_sub(WIN));
        let h = &out[lo..];
        let n = h.len();
        let r: Vec<u32> = h.iter().rev().copied().collect();
        let z = z_array(&r);
        let mut found = false;
        for p in 1..n {
            // tail is p-periodic over z[p] + p tokens: >= 3 copies and >= detect_len tokens
            if z[p] >= 2 * p && z[p] + p >= self.detect_len {
                found = true;
                break;
            }
            if self.detect_long > 0 && z[p] >= self.detect_long {
                found = true;
                break;
            }
        }
        if found {
            self.since = out.len();
            self.strikes += 1;
        }
        found
    }
}

/// Statistics of [`Engine::continue_generate`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContinueStats {
    /// Tokens kept from the previous sequence (KV cache reused, not recomputed).
    pub reused_tokens: usize,
    /// Tokens fed (prefilled) before generation.
    pub prompt_tokens: usize,
    /// Tokens returned (sampled + forced).
    pub generated_tokens: usize,
    /// Tokens generated inside the thinking block (the opening token included, the closing one not).
    pub think_tokens: usize,
    /// The thinking budget ran out and the closing text was forced.
    pub think_forced: bool,
    /// 2026-12-09 ([`AntiLoop`]): loops detected; the thinking block was closed at a loop; generation was stopped at a
    /// loop (after `max_strikes` loops outside thinking).
    pub loops: usize,
    pub loop_closed_think: bool,
    pub loop_stopped: bool,
    pub time_to_first_token_s: f64,
    pub decode_s: f64,
    pub decode_tokens_per_s: f64,
    pub stopped_on_eos: bool,
    /// The token callback asked to stop.
    pub cancelled: bool,
    /// Speculative decoding ([`Engine::continue_generate_spec`]; 0 otherwise): verify steps, drafted and kept drafts,
    /// plain decode steps (rounds without drafts).
    pub verify_calls: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub plain_steps: usize,
    /// S2.3: verify rounds whose drafts came from earlier text (MTP drafter with ATSE_SPEC_LOOKUP)
    pub lookup_rounds: usize,
    /// 12-28: verify rounds whose drafts were the only text the answer's format allows (a JSON schema's names and marks)
    pub format_rounds: usize,
    /// Tokens in the KV cache afterwards (everything returned except the last token, unless it was fed).
    pub seq_len: usize,
}

/// Per-phase timing breakdown from [`Engine::profile`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileReport {
    pub prompt_tokens: usize,
    pub prefill_wall_ms: f64,
    /// GPU milliseconds per op category during one prefill (ops serialized).
    pub prefill_ops_ms: Vec<(String, f64)>,
    pub decode_steps: usize,
    /// Wall-clock per decode step including sampling (normal mode).
    pub decode_wall_ms: f64,
    /// CPU time to enqueue one decode step (normal mode).
    pub decode_enqueue_ms: f64,
    /// Gen 1: GPU time per decode step between CUDA events recorded before the input upload and after the step
    /// (graph replay), measured in a second normal-mode pass; wall − this = host-side time per token
    /// (sampling, downloads, launch gaps not covered by the events).
    pub decode_gpu_ms: f64,
    /// GPU milliseconds per op category per decode step (ops serialized).
    pub decode_ops_ms: Vec<(String, f64)>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    /// Prefill + first sampled token.
    pub time_to_first_token_s: f64,
    /// Time for tokens 2..n (one forward step each).
    pub decode_s: f64,
    pub decode_tokens_per_s: f64,
    pub stopped_on_eos: bool,
}

enum Weights {
    Bf16(DeviceBuffer),
    /// sub6 (12-19): 5- / 6-bit expert matrices whose two-level scales stay as stored (only the MoE kernels read them)
    Quant { p: DeviceBuffer, group: usize, bits: u8, sym: bool, fused_ok: bool, sub6: bool, uneven: bool },
    /// Vector codebook (FORMAT_SPEC §4.5.3), executed without decompression
    /// at decode when `fused_ok` (dim 4 / 8, 8-bit indices, 1..4 residual stages).
    Vq { p: DeviceBuffer, q: atse_cuda::VqSpec, fused_ok: bool },
    /// ATSE-NRA (docs/formats/NRA_EXECUTION.md): `words` = stored bit fields, `aux` = f32
    /// fields decoded from LS16 at load. Decode evaluates each weight from its state
    /// in registers (`nra_gemv`); prefill dequantizes row tiles.
    Nra { words: DeviceBuffer, aux: DeviceBuffer, q: atse_cuda::NraSpec },
    /// ATSE-NRA ECSQ (docs/formats/ECSQ_GPU.md): the stored rANS streams stay in VRAM;
    /// row blocks are decoded on the GPU into an int8 scratch tile per use.
    /// `tbl`: shared model of the interleaved-lane layout (ECSQ-IL), None for v1 streams.
    /// `cache`: persistent int8 states ([`EcsqExec::Cached`] only).
    Ecsq {
        streams: DeviceBuffer,
        offsets: DeviceBuffer,
        aux: DeviceBuffer,
        rb: usize,
        tbl: Option<DeviceBuffer>,
        cache: Option<DeviceBuffer>,
    },
}

/// A linear layer; `parts` > 1 when several projections sharing the same
/// input (q/k/v, gate/up) are stored as one row-concatenated matrix.
struct Linear {
    w: Weights,
    n: usize,
    k: usize,
    /// Output rows of each fused part, in order (sums to `n`).
    parts: Vec<usize>,
    /// Gen 1: false when ATSE_DECODE_Q8_SKIP names this linear's role: it keeps the f32-activation kernels.
    q8_ok: bool,
    /// Gen 1: with ATSE_DECODE_Q8_RES_ROLES set, whether this linear's role gets the residual level
    /// (ATSE_DECODE_Q8_RES); the others run with level 0.
    res_on: bool,
    /// Gen 1: with ATSE_MMQ_RES_ROLES set, whether this linear's MMQ prefill gets the residual level table.
    mmq_res_on: bool,
    /// Gen 1: with ATSE_MMQ_ACTRES_ROLES set, whether this linear's MMQ prefill gets residual int8 activations.
    mmq_actres_on: bool,
    /// 2026-11-29: NRA level table on the int8 grid of the q8 / MMQ kernels (g8 files): the residual level table
    /// (ATSE_MMQ_RES) has nothing to correct and is skipped for this linear.
    table_exact: bool,
}

impl Linear {
    fn bytes(&self) -> u64 {
        match &self.w {
            Weights::Bf16(b) => b.bytes(),
            Weights::Quant { p, .. } => p.bytes(),
            Weights::Vq { p, .. } => p.bytes(),
            Weights::Nra { words, aux, .. } => words.bytes() + aux.bytes(),
            Weights::Ecsq { streams, offsets, aux, tbl, cache, .. } => {
                streams.bytes()
                    + offsets.bytes()
                    + aux.bytes()
                    + tbl.as_ref().map_or(0, DeviceBuffer::bytes)
                    + cache.as_ref().map_or(0, DeviceBuffer::bytes)
            }
        }
    }
}

struct Layer {
    ln1: DeviceBuffer,
    ln2: DeviceBuffer,
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    /// q, k, v projections: one row-concatenated matrix when they share an
    /// encoding, else three separate matrices.
    qkv: Vec<Linear>,
    o: Linear,
    /// gate, up projections (fused or separate, as for `qkv`).
    gate_up: Vec<Linear>,
    down: Linear,
    kc: DeviceBuffer,
    vc: DeviceBuffer,
    /// Hybrid linear-attention layer (its output projection is `o`; `qkv` is empty).
    lin: Option<LinLayer>,
    /// q, k, v projection biases (f32; GLM-4.5).
    bias: Option<[DeviceBuffer; 3]>,
    /// Routed MoE MLP (GLM-4.5 layers >= first_k_dense_replace); `gate_up` / `down` then hold the shared expert.
    moe: Option<MoeLayer>,
    /// Stream mixers and block index of a hyper-connection model (`ln1` / `ln2` are then unused).
    hc: Option<Box<hyper::HcLayer>>,
}

/// A7 (2026-12-12): the multi-token-prediction head of a hybrid checkpoint (mtp.*): from the main model's last hidden
/// state at position p and the embedding of token p + 1 it predicts token p + 2 (a draft for speculative decoding).
/// fc(cat[norm_e(embed(token)), norm_h(hidden)]) -> one gated full-attention decoder layer (its own KV cache, `layer.kc
/// / vc`, per sequence) -> norm -> the model's head.
struct Mtp {
    fc: Linear,
    pre_e: DeviceBuffer,
    pre_h: DeviceBuffer,
    layer: Layer,
    norm: DeviceBuffer,
    /// [prefill_chunk, 2 hidden] f32: the concatenated fc input
    cat: DeviceBuffer,
    /// ring of MTP_RING rows [hidden] f32: the main model's final-normed hidden state per position (row = pos % ring)
    hid: DeviceBuffer,
    ring: usize,
    /// positions the MTP cache in `layer` holds (its stride; swapped with a SeqState's own MTP cache)
    cap: usize,
    /// [hidden] f32: the MTP output (after its norm) of the last row it ran, the hidden input of a chained draft
    oh: DeviceBuffer,
    /// [rows, vocab] f32 logits (MTP_LOGIT_ROWS rows, grown when more users draft at once) and [MAX_BATCH] i32 argmax
    logits: RefCell<DeviceBuffer>,
    am: DeviceBuffer,
    /// tokens per position (same ring)
    tok: Vec<u32>,
    /// positions [lo, hi) of `hid` hold the main model's rows of the active sequence
    lo: usize,
    hi: usize,
    /// the MTP cache holds positions [0, len) (from real hidden rows)
    len: usize,
    /// on while a speculative call drafts with the head (every step / verify step then keeps its hidden rows)
    track: bool,
    /// drafted / accepted counters
    pub drafted: usize,
    /// hyper-connection models: `fc` then reads the embedding only; hidden rows are [streams * hidden]
    hc: Option<hyper::HcMtp>,
    /// floats per hidden row (`hid`, `oh`)
    hw: usize,
    /// [hw] scratch of a chained draft
    hid_tmp: DeviceBuffer,
}

/// One routed expert: gate / up (fused when they share an encoding) and down, in any weight format.
struct Expert {
    gate_up: Vec<Linear>,
    down: Linear,
}

/// X5 (2026-12-14): a routed expert in VRAM, or a cold one in system RAM run by the CPU (decode) / staged to the
/// GPU (prefill); `names` = its gate / up / down tensor names (role switches of the staged linears).
enum ExpertW {
    Gpu(Expert),
    Host(Box<(crate::moe_cpu::HostExpert, [String; 3])>),
}

/// Routed experts of one layer (docs/MOE_PLAN.md). The router runs on the GPU; top-k selection runs on the host
/// (the logits are copied back once per layer), which is also where an expert's tier (GPU / host) gets decided.
struct MoeLayer {
    router: Linear,
    /// e_score_correction_bias: added to the sigmoid scores for choosing the experts only.
    corr: Vec<f32>,
    experts: Vec<ExpertW>,
    /// X5: experts of this layer in system RAM
    n_host: usize,
    /// X5: MoE layer index (decoder layer - first_dense), for the personal usage statistics
    layer: usize,
    /// hybrid MoE: `mlp.shared_expert_gate` [1][hidden]; the shared expert's output is scaled by sigmoid(x . w)
    sgate: Option<Linear>,
    /// MoE step X2: device expert table (6 u64 addresses per expert) and the experts' common NRA spec, when every
    /// expert is b4 SSF / SSFG with separate gate / up (see [`moe_dev_table`])
    dev: Option<(DeviceBuffer, atse_cuda::NraSpec)>,
    /// Q1 pruning test (ATSE_MOE_PRUNE): f32 [experts], -1e30 for blocked experts, added to the router logits
    mask: Option<DeviceBuffer>,
    /// X5c: the device expert table with every cold expert pointing at its slot of the engine's staging arena
    /// (prompt chunks upload the cold experts they route to and run on the GPU), and each expert's slot offset
    /// (u64::MAX: a GPU expert)
    stab: Option<DeviceBuffer>,
    soff: Vec<u64>,
    /// X5c: the cold experts in one page-locked block laid out as the arena slots (prompt chunks copy it whole on the
    /// side stream while the previous layer runs), and which of the two arenas the layer stages into
    pin: Option<atse_cuda::PinnedBuffer>,
    spar: usize,
    /// M1 (2026-12-16): this layer's experts on the overflow GPU: their device parts (one buffer) and an expert table
    /// on that GPU listing only them (zero entries are skipped by the kernels); `on_peer[e]` marks them
    peer: Option<(DeviceBuffer, DeviceBuffer)>,
    on_peer: Vec<bool>,
    /// 12-20: cold experts that live in the staging arenas between prompts (moe_guest_build); the CPU skips them
    guest: Vec<std::cell::Cell<bool>>,
    /// 12-20: cold experts lent a place in VRAM that no user's cache needs now (Engine::moe_loans_fill)
    loan: Vec<std::cell::Cell<bool>>,
}

/// 12-20: one block of lent VRAM and the cold experts (layer, expert) in it.
struct MoeLoan {
    buf: DeviceBuffer,
    ex: Vec<MoePlace>,
}

/// 12-20: a place in VRAM (in a lent block or a staging arena) and the cold expert in it: layer, expert, byte offset, room.
#[derive(Clone, Copy)]
struct MoePlace {
    l: usize,
    e: usize,
    off: u64,
    cap: u64,
}

/// 12-20: tokens of use a conversation starts with (the model's routing statistics), so a short prompt does not decide alone.
const MOE_FOLLOW_PRIOR: f64 = 100.0;
/// Tokens of a staged prompt chunk whose routing is kept for Engine::moe_follow.
const MOE_FOLLOW_T: usize = 1024;

/// A cold expert's device table entry for its copy at address `to`: the staged entry with its addresses moved, the
/// format word as is.
fn moe_place_entry(staged: &[u8], e: usize, from: u64, to: u64) -> [u8; 56] {
    let mut out = [0u8; 56];
    out.copy_from_slice(&staged[e * 56..(e + 1) * 56]);
    for w in out[..48].chunks_exact_mut(8) {
        let x = u64::from_le_bytes((&*w).try_into().expect("8 bytes"));
        w.copy_from_slice(&(x - from + to).to_le_bytes());
    }
    out
}

/// 12-29: experts move during an answer too ([`Engine::moe_shift`]). Every SHIFT_EVERY tokens, the same with and
/// without drafts. ATSE_MOE_SHIFT=0: off.
fn moe_shift_env() -> bool {
    std::env::var("ATSE_MOE_SHIFT").map_or(true, |v| v.trim() != "0")
}

/// Per token a score keeps this share; an expert moves in when its score is this much higher; weight of the model's
/// statistics; most moves at a time. Places change only when the answer passes a multiple of SHIFT_EVERY tokens and no verify step
/// crosses one, so drafts and plain decoding see every expert in the same place at every token: same text (route_sim2.py: 16 tokens).
const SHIFT_EVERY: usize = 32;
const SHIFT_KEEP: f64 = 0.98;
const SHIFT_MARGIN: f64 = 1.5;
const SHIFT_PRIOR: f64 = 0.3;
const SHIFT_MAX: usize = 96;

/// What [`Engine::moe_shift`] remembers.
#[derive(Default)]
struct MoeShift {
    /// score per (MoE layer, expert) in units of `unit`, which grows instead of every score shrinking
    heat: Vec<f64>,
    unit: f64,
    /// (MoE layer, expert) used by the last step's kept tokens
    used: Vec<usize>,
    /// host copy of the staged expert tables, per decoder layer
    stab: BTreeMap<usize, Vec<u8>>,
    /// places being filled beside the running step: (lent block or usize::MAX for the arenas, index in it)
    coming: Vec<(usize, usize)>,
    moved: usize,
    /// trace: seconds in moe_shift, steps
    t: (f64, usize),
    /// the switch, read when a request starts; tokens between two changes (ATSE_MOE_SHIFT_EVERY); the last stretch looked at
    on: bool,
    every: usize,
    stretch: usize,
}

/// Share of its layer's use per (MoE layer, expert), from the model's routing statistics and, once it covers 2,000 tokens,
/// this user's own (ATSE_MOE_USER_MIX, as moe_split_plan); None without statistics.
fn moe_use_prior(path: &Path, nl: usize, ne: usize) -> Option<Vec<f64>> {
    let route = std::env::var("ATSE_MOE_ROUTE").ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from)
        .or_else(|| Some(path.with_extension("route.json")).filter(|p| p.is_file()))
        .or_else(|| path.parent().map(|d| d.join("route.json")).filter(|p| p.is_file()))?;
    let share = |c: Vec<u64>| -> Vec<f64> {
        c.chunks_exact(ne).flat_map(|r| {
            let t = (r.iter().sum::<u64>() as f64).max(1.0);
            r.iter().map(move |&x| x as f64 / t).collect::<Vec<_>>()
        }).collect()
    };
    let mut pr = share(read_route(&route, nl, ne)?.1);
    let mix: f64 = std::env::var("ATSE_MOE_USER_MIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
    if mix > 0.0 {
        if let Some((_, c, _)) = read_route(&user_route_path(path), nl, ne).filter(|u| u.2 >= 2000 * nl as u64) {
            pr.iter_mut().zip(share(c)).for_each(|(a, b)| *a = (1.0 - mix) * *a + mix * b);
        }
    }
    Some(pr)
}

/// A lent block's size: ~35 experts of the 35B model, ~3 ms to copy.
const MOE_LOAN_BLOCK: u64 = 64 << 20;
/// Free VRAM kept above the margin when blocks are lent (graphs, logits and other buffers without a VRAM check).
const MOE_LOAN_SLACK: u64 = 160 << 20;

/// M1 (2026-12-16): the overflow GPU of a split MoE engine: its context and decode scratch for up to `PEER_T` tokens
/// (input rows, expert ids and weights in; routed sum out), with page-locked host staging for both directions.
struct MoePeer {
    ctx: Context,
    x: DeviceBuffer,
    idx: DeviceBuffer,
    w: DeviceBuffer,
    out: DeviceBuffer,
    scratch: DeviceBuffer,
    /// [PEER_T * hidden] f32 rows, then [PEER_T * top_k] i32 ids, then [PEER_T * top_k] f32 weights
    hin: atse_cuda::PinnedBuffer,
    /// [PEER_T * hidden] f32
    hout: atse_cuda::PinnedBuffer,
}

/// M1: most tokens of a step the overflow GPU takes (decode, verify steps, small batches); longer steps keep the CPU /
/// staging paths for every cold expert.
const PEER_T: usize = 16;

/// M1: upload the selected cold experts of every split layer to the overflow GPU and build its per-layer tables and
/// scratch. A layer that cannot be described (no device table) keeps the CPU for all its cold experts. None when no
/// expert was selected or the GPU refuses the buffers (the CPU runs every cold expert, as without the option).
fn moe_peer_build(pc: Context, layers: &mut [Layer], sel: &[Vec<bool>], experts: usize, h: usize, inter: usize, k: usize)
                  -> Result<Option<MoePeer>> {
    let mut placed = (0usize, 0u64);
    for (li, l) in layers.iter_mut().enumerate() {
        let Some(m) = l.moe.as_mut().filter(|m| m.n_host > 0 && m.dev.is_some()) else { continue };
        let Some(row) = sel.get(li).filter(|r| r.iter().any(|&x| x)) else { continue };
        let Some((_, spec)) = m.dev.as_ref() else { continue };
        let (skind, sgroup) = (spec.kind, spec.group);
        let mut offs = vec![u64::MAX; m.experts.len()];
        let mut total = 0u64;
        for (e, ex) in m.experts.iter().enumerate() {
            if let (ExpertW::Host(hx), true) = (ex, row.get(e).copied().unwrap_or(false)) {
                offs[e] = total;
                total += moe_stage_bytes(&hx.0);
            }
        }
        if total == 0 {
            continue;
        }
        let buf = match pc.alloc(total) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[atse] MoE overflow GPU: layer {} experts ({:.0} MiB) refused ({e}): they stay on the CPU",
                          m.layer, total as f64 / 1048576.0);
                continue;
            }
        };
        let base = buf.view().ptr();
        let mut t = vec![0u64; experts * 7];
        let mut on = vec![false; m.experts.len()];
        let mut ok = true;
        for (e, ex) in m.experts.iter().enumerate() {
            let ExpertW::Host(hx) = ex else { continue };
            if offs[e] == u64::MAX {
                continue;
            }
            let mats = [&hx.0.g, &hx.0.u, &hx.0.d];
            // as the staging table: one kernel spec per layer (kind, group) and gate/up at one width
            if mats.iter().any(|mm| mm.as_nra().is_some_and(|q| q.kind != skind || q.group_size() != sgroup)) {
                ok = false;
                break;
            }
            let (fg, fu, fd) = (mats[0].dev_bits(), mats[1].dev_bits(), mats[2].dev_bits());
            if fg != fu {
                ok = false;
                break;
            }
            let mut p = offs[e];
            for (i, mm) in mats.iter().enumerate() {
                let parts = mm.dev_bytes();
                let [a, b] = mm.dev_parts().map(|x| (x as u64 + 255) & !255);
                pc.upload_into(buf.view().slice(p, parts[0].len() as u64)?, parts[0])?;
                if !parts[1].is_empty() {   // R: bf16 matrices have no scale part
                    pc.upload_into(buf.view().slice(p + a, parts[1].len() as u64)?, parts[1])?;
                }
                t[e * 7 + 2 * i] = base + p;
                t[e * 7 + 2 * i + 1] = base + p + a;
                p += a + b;
            }
            let (gg, gu_, gd) = (mats[0].dev_gcode(), mats[1].dev_gcode(), mats[2].dev_gcode());
            if gg != gu_ {
                ok = false;
            }
            t[e * 7 + 6] = fg as u64 | if fd != fg { (fd as u64) << 8 } else { 0 } | gg << 16 | gd << 24;
            on[e] = true;
        }
        if !ok {
            continue;
        }
        let bytes: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tab = pc.upload(&bytes)?;
        placed = (placed.0 + on.iter().filter(|&&x| x).count(), placed.1 + total);
        m.peer = Some((buf, tab));
        m.on_peer = on;
    }
    if placed.0 == 0 {
        return Ok(None);
    }
    let f = |n: usize| pc.alloc((n * 4) as u64);
    let peer = MoePeer {
        x: f(PEER_T * h)?,
        idx: f(PEER_T * k)?,
        w: f(PEER_T * k)?,
        out: f(PEER_T * h)?,
        scratch: pc.alloc(pc.moe_b4_scratch(PEER_T, k, h, inter)?)?,
        hin: pc.pinned(PEER_T * (h + 2 * k) * 4)?,
        hout: pc.pinned(PEER_T * h * 4)?,
        ctx: pc,
    };
    eprintln!("[atse] MoE overflow GPU {}: {} experts resident ({:.0} MiB); decode steps run them there", peer.ctx.device(),
              placed.0, placed.1 as f64 / 1048576.0);
    Ok(Some(peer))
}

/// MoE scratch, sized for `prefill_chunk` tokens.
struct MoeWork {
    /// rows routed to one expert [t][hidden], and that expert's output [t][hidden]
    mx: DeviceBuffer,
    mo: DeviceBuffer,
    /// router logits [t][experts]
    logits: DeviceBuffer,
    /// shared-expert gate logits [t] (hybrid MoE), and their sigmoid (device routing)
    glog: DeviceBuffer,
    sg: DeviceBuffer,
    /// device-routed MoE scratch for MOE_DEV_MAX tokens (None: no device routing)
    dev_scratch: Option<DeviceBuffer>,
    /// token index (i32) and weight (f32) of each (token, expert) pair, grouped by expert [t * top_k], then the t
    /// (token, gate) pairs of the gated shared expert
    idx: DeviceBuffer,
    w: DeviceBuffer,
}

/// Q4b: batched rows of a 6-bit matrix through the multi-token qgemv up to this many rows (beyond: dequant + GEMM).
const Q6_MT_MAX: usize = 16;

/// Most sequences one batched decode step takes ([`Engine::decode_batch`]; also bounded by `prefill_chunk`).
pub const MAX_BATCH: usize = 128;
/// 12-19: rows of the draft head's logits at load (MAX_BATCH rows were 121 MiB on a 248K vocabulary).
const MTP_LOGIT_ROWS: usize = 4;

/// S2: tokens of a verify step whose following states are kept for rollback (verify steps of up to TOK_SNAP + 1
/// tokens: 7 drafts; S2.3 lookup drafts are up to 7 long). 9B hybrid model: ~224 MB, allocated on the first verify step.
const TOK_SNAP: usize = 7;

/// 12-19: snapshot rows per linear-attention layer: the 3 drafts MTP uses at most on a MoE model (each row is 1 MiB of
/// state per layer, memory its experts need; longer n-gram drafts save and re-run), 7 otherwise. ATSE_TOK_SNAP sets it.
fn tok_snap_n(c: &ModelConfig) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("ATSE_TOK_SNAP").ok().and_then(|v| v.trim().parse().ok()))
        .unwrap_or(if c.tok_snap > 0 { c.tok_snap } else if c.moe.is_some() { 3 } else { TOK_SNAP }).clamp(1, TOK_SNAP)
}

/// 12-19: index of linear-attention layer `li` among the linear-attention layers (its snapshot rows).
fn lin_ord(hy: &crate::config::Hybrid, li: usize) -> usize {
    hy.full[..li].iter().filter(|&&f| !f).count()
}

/// 12-19: one block for work buffers that are never live together (a MoE model split between GPU and RAM: every MiB
/// holds experts). Every step runs its layers' stages in order on one stream: a full-attention mixer (q, qc, k, v, the
/// attention scores), a linear-attention mixer (lqkv..lgb), the routed experts' scratch, the draft head's input. The
/// dequant tiles are live with a linear's input / output of any of them, but never with the attention scores.
struct WorkShare {
    parts: Vec<(&'static str, u64, u64)>,
    total: u64,
    /// bytes of the same buffers allocated one by one (with the caller's attention block)
    apart: u64,
}

/// Attention rows per block with the shared work block (64 -> 32 costs ~1% of prompt speed, saves 129 MiB at 32K).
const SHARE_ATTN_BLOCK: usize = 32;

/// Hyper-connection models: plain attention stops at 2,051 tokens, its scores are small (64 rows: 9 MiB).
fn share_attn_block(c: &ModelConfig) -> usize {
    if c.hyper.is_some() { usize::MAX } else { SHARE_ATTN_BLOCK }
}

/// 12-26: the cache copy may share the draft states' memory on a full card (ATSE_SNAP_SHARE=0: never, 2: always).
fn snap_share_env() -> bool {
    std::env::var("ATSE_SNAP_SHARE").map_or(true, |v| v.trim() != "0")
}

/// 12-26: a tied 6 / 8-bit word table stays packed on the GPU (ATSE_TIED_PACKED=0: a bf16 copy, as before).
fn tied_packed_env() -> bool {
    std::env::var("ATSE_TIED_PACKED").map_or(true, |v| v.trim() != "0")
}

fn work_share_env() -> bool {
    std::env::var("ATSE_WORK_SHARE").map_or(true, |v| v.trim() != "0")
}

/// 12-25: conversion scratch of a dense hybrid model whose matrices all have prompt kernels (scoring and the rows of a
/// host embedding still use it).
fn lean_deq(opts: &EngineOptions, hidden: usize) -> usize {
    opts.dequant_scratch_bytes.min((16 << 20).max(opts.prefill_chunk * hidden * 5 / 4 + (64 << 10)))
}

impl WorkShare {
    /// `lean`: every matrix of the (dense) model has a prompt kernel. `kv8`: 8-bit cache.
    fn plan(ctx: &Context, c: &ModelConfig, opts: &EngineOptions, mtp: bool, lean: bool, kv8: bool) -> Option<WorkShare> {
        let hy = c.hybrid.as_ref()?;
        let (t, d) = (opts.prefill_chunk, c.head_dim);
        let (qd, kvd) = (c.heads * d, c.kv_heads * d);
        let (kd, vd) = (hy.k_heads * hy.k_dim, hy.v_heads * hy.v_dim);
        let cc = 2 * kd + vd;
        let f = |n: usize| (t * n * 4) as u64;
        let scores = |b: usize| Context::attention_scratch_bytes(t.min(b.max(1)), c.heads, d, hyper::plain_ctx(c, opts.max_tokens));
        // hyper-connection models: the mixers' buffers are a stage of their own; the block index lives with q .. v and the
        // block scores with the attention scores
        let hc = c.hyper.as_ref().map(|y| hyper::HcShared::plan(c, y, t, opts.max_tokens));
        let cap = if moe_dev_prefill() { moe_piece(ctx) } else { MOE_DEV_MAX };
        // the MLP stage: a MoE model's expert scratch; a dense model's gate / up outputs (12-24, the largest pair: 285 MB
        // for a 27B at 2,048 tokens)
        let mlp = match c.moe.as_ref() {
            Some(m) => vec![("moe", ctx.moe_b4_scratch(t.min(cap), m.top_k, c.hidden, m.inter).ok()?)],
            None => vec![("g", f(c.intermediate)), ("u", f(c.intermediate))],
        };
        let deq = if lean { lean_deq(opts, c.hidden) } else { opts.dequant_scratch_bytes }.max(4096) as u64;
        // 12-25: a dense model's f16 copy of one layer of the 8-bit cache (prompt attention reads it beside q)
        let copy = if kv8 && c.moe.is_none() && c.hyper.is_none() {
            Context::kv_cache_bytes(c.kv_heads, hyper::copy_ctx(c, opts.max_tokens), d, true)
        } else { 0 };
        // buffers live at the same time follow each other, the groups start at 0
        let groups: [Vec<(&'static str, u64)>; 5] = [
            vec![("q", f(2 * qd)), ("qc", f(qd)), ("k", f(kvd)), ("v", f(kvd)), ("kvk", copy), ("kvv", copy), ("hc_qk", hc.as_ref().map_or(0, |y| y.qk))],
            vec![("lqkv", f(cc)), ("lconv", f(cc)), ("lz", f(vd)), ("lb", f(hy.v_heads)), ("la", f(hy.v_heads)), ("lgb", f(2 * hy.v_heads))],
            mlp,
            if mtp { vec![("cat", (t.max(MAX_BATCH) * 2 * c.hidden * 4) as u64)] } else { Vec::new() },
            hc.as_ref().map_or(Vec::new(), |y| y.mix.to_vec()),
        ];
        let up = |x: u64| x.div_ceil(4096) * 4096;
        let (mut parts, mut base, mut apart) = (Vec::new(), 0u64, 0u64);
        for g in &groups {
            let mut off = 0;
            for &(n, b) in g {
                parts.push((n, off, b));
                off += up(b);
                apart += b;
            }
            base = base.max(off);
        }
        // 12-25: prompts attend on the tensor cores without scores; only steps of 2 .. 15 tokens use them, in small blocks
        let sc = if lean && hyb_attn_tc_on(ctx, c) {
            scores(2).max(ctx.hyb_attn_decode_scratch_bytes(c.heads, opts.max_tokens).unwrap_or(0))
        } else { scores(opts.attention_block.min(share_attn_block(c))) };
        parts.push(("scores", base, sc));
        parts.push(("deq", base, deq));
        parts.push(("ytile", base + up(deq), deq));
        let (hs, hl) = hc.as_ref().map_or((0, 0), |y| y.select);
        parts.push(("hc_score", base, hs));
        parts.push(("hc_sel", base + up(hs), hl));
        Some(WorkShare { parts, total: base + sc.max(up(deq) + deq).max(up(hs) + hl),
                         apart: apart + scores(opts.attention_block) + 2 * deq + hs + hl })
    }

    /// 12-24: device memory a dense hybrid model takes past its weights and caches at this chunk size: the shared block,
    /// the per-token buffers outside it (x xn o hid, attn, xb), logits, and the runtime (graphs, kernels: `RUNTIME`).
    fn dense_need(&self, c: &ModelConfig, opts: &EngineOptions, mtp: bool) -> u64 {
        const RUNTIME: u64 = 128 << 20;
        let t = opts.prefill_chunk;
        let wide = c.hybrid.as_ref().map_or(0, |hy| hy.v_heads * hy.v_dim).max(c.heads * c.head_dim);
        let rows = 4 * ((if mtp { 4 } else { 3 }) * c.hidden + wide);
        let logits = (if mtp { 16 + MTP_LOGIT_ROWS + 1 } else { 1 }) * c.vocab * 4;
        self.total + (t * rows) as u64 + Context::nra_mmq_scratch_bytes(t, c.intermediate.max(wide)).max((t * c.intermediate * 2) as u64)
            + logits as u64 + RUNTIME
    }

    /// 12-31: the stretches of the block (offset, bytes) that a step of `small`'s few rows leaves alone: every part is used from its
    /// front. Everything from the scores on counts as used.
    fn idle(&self, small: &WorkShare) -> Vec<(u64, u64)> {
        const ROOM: u64 = 64 << 10;   // rounding inside the kernels' own layouts
        const LEAST: u64 = 4 << 20;
        let end = self.parts.iter().find(|p| p.0 == "scores").map_or(0, |p| p.1);
        let mut used: Vec<(u64, u64)> = self.parts.iter().filter(|p| p.1 < end).map(|&(n, off, len)| {
            let need = small.parts.iter().find(|q| q.0 == n).map_or(len, |q| q.2);
            (off, off + (need + ROOM).min(len))
        }).collect();
        used.push((end, end));
        used.sort_unstable();
        let (mut at, mut out) = (0u64, Vec::new());
        for (a, b) in used {
            if a > at && a - at >= LEAST {
                out.push((at, a - at));
            }
            at = at.max(b.div_ceil(4096) * 4096);
        }
        out
    }

    fn get(&self, whole: &std::sync::Arc<DeviceBuffer>, name: &str) -> Result<DeviceBuffer> {
        let &(_, off, len) = self.parts.iter().find(|p| p.0 == name).expect("a planned part");
        Ok(DeviceBuffer::part(whole, off, len)?)
    }
}

/// S2 / T1 (2026-12-16): bytes of the per-token snapshot buffers (conv, delta state) for `layers` layers: the size the
/// split plan reserves and `ensure_tok_snap` allocates (35B-A3B: 26 + 280 MiB).
fn tok_snap_bytes(c: &ModelConfig, hy: &crate::config::Hybrid) -> (u64, u64) {
    // 12-19: rows only for the linear-attention layers (full attention rolls back by length)
    let layers = hy.full.iter().filter(|&&f| !f).count();
    let cc = 2 * hy.k_heads * hy.k_dim + hy.v_heads * hy.v_dim;
    let n = layers as u64 * tok_snap_n(c) as u64;
    let sb = Context::hyb_state_bytes(hy.v_heads, hy.v_dim);
    (n * (3 * cc * 4) as u64, if snap_replay_env() { layers as u64 * snap_slot(c, hy).2 } else { n * sb })
}

/// 12-27: the delta-rule states of a verify step are kept as one copy from before the step and the step's inputs; a rejected draft
/// replays the kept tokens (same kernel, same rounding after every token: the same bits as the per-token copies, a seventh of the
/// memory: 27B 504 -> 87 MiB). ATSE_SPEC_REPLAY=0: a copy after every token.
fn snap_replay_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_SPEC_REPLAY").map_or(true, |v| v.trim() != "0"))
}

/// A layer's slot with replay, [state][x rows][g | beta rows]: offsets of the two inputs, size of the slot.
fn snap_slot(c: &ModelConfig, hy: &crate::config::Hybrid) -> (u64, u64, u64) {
    let (n, cc) = (tok_snap_n(c) as u64, (2 * hy.k_heads * hy.k_dim + hy.v_heads * hy.v_dim) as u64);
    let x = Context::hyb_state_bytes(hy.v_heads, hy.v_dim).div_ceil(256) * 256;
    let gb = x + n * cc * 4;
    (x, gb, (gb + n * 2 * hy.v_heads as u64 * 4).div_ceil(256) * 256)
}

/// T1: ATSE_MTP_MEM=1 prints free GPU memory at each lazy speculative-decoding allocation (what the split plan must
/// keep free for MTP).
fn mtp_mem_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MTP_MEM").is_ok_and(|v| v == "1"))
}

/// S2: verify-step state snapshots (ATSE_SPEC_SNAP, default on; 0 = save before the step and re-run on rejection).
fn spec_snap_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_SPEC_SNAP").map_or(true, |v| v != "0"))
}

/// S2.3: with the MTP drafter, a round first looks for the last `n` tokens earlier in the text (prompt + reply); when
/// they occurred before and at least two tokens followed, up to `k` of those are the drafts instead of the head's
/// (repeated code, quotes, lists). With `gate` (default) only when the head's first drafts agree with the lookup's
/// first tokens (a short match inside ordinary prose often continues differently). ATSE_SPEC_LOOKUP = "n,k,gate"
/// (default 3,7,1; 0 = off). Drafts depend only on past tokens: output unchanged.
/// S2.3: head drafts that must equal the lookup's first tokens (ATSE_SPEC_LOOKUP_AGREE, default 2: measured best)
fn spec_lookup_agree() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_SPEC_LOOKUP_AGREE").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// 12-24: token ids the drafter scores (ATSE_DRAFT_WORDS, default 98,304: the first ids, 99.8% of English and code; 0 = all). Read per
/// call (A/B runs in one process); drafts only, so the output is unchanged.
fn draft_words(vocab: usize) -> Option<usize> {
    let n = std::env::var("ATSE_DRAFT_WORDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(98_304usize) / 4 * 4;
    (n > 0 && n < vocab).then_some(n)
}

/// 12-24: drafting stops once the chance that every draft so far is right falls below this (ATSE_DRAFT_PMIN).
/// 12-29: 0.7 for models with experts, where every row of a check costs time on the processor too (Qwen4 at 16 GB: explanations +13 %,
/// code +5 %); a dense model is fastest at 0.2 (9B).
fn draft_pmin(moe: bool) -> f32 {
    std::env::var("ATSE_DRAFT_PMIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if moe { 0.7 } else { 0.2 })
}

fn spec_lookup_env() -> Option<(usize, usize, bool)> {
    static V: std::sync::OnceLock<Option<(usize, usize, bool)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let s = std::env::var("ATSE_SPEC_LOOKUP").unwrap_or_else(|_| "3,7,1".into());
        let mut it = s.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
        let n = it.next().unwrap_or(0);
        let k = it.next().unwrap_or(7).min(7);
        let g = it.next().unwrap_or(1) != 0;
        (n > 0 && k >= 2).then_some((n, k, g))
    })
}

/// Host top-k routing of a sigmoid router with a selection bias (transformers `Glm4MoeTopkRouter`, n_group = 1):
/// s = sigmoid(logit); the k largest s + corr are chosen; their weights are s, divided by their sum when `norm`
/// (+ 1e-20), times `scale`. Returns, per expert, the (token, weight) pairs routed to it.
/// Host top-k routing of a softmax router (transformers `Qwen3_5MoeTopKRouter`): p = softmax(logits) in f32, the k
/// largest p chosen (ties: lower index), their weights p, divided by their sum when `norm`. Returns, per expert, the
/// (token, weight) pairs routed to it.
/// X4 (12-13): ATSE_MOE_STATS=<file> (host routing, ATSE_MOE_DEV=0): per MoE layer and expert, the number of tokens
/// routed and the summed routing weight, as JSON {"layers", "experts", "count": [[..]], "weight": [[..]]}, rewritten
/// after every last MoE layer. The layer is the call number modulo the MoE layer count (layers run in order).
/// X4 (12-13): ATSE_MOE_DUMP=<dir> (host routing, ATSE_MOE_DEV=0): every MoE layer appends its normalized input rows
/// (f16, hidden wide) to <dir>/layer_NN.f16 (calibration activations for a GPTQ-style quantizer). The layer is the
/// call number modulo the MoE layer count, as for ATSE_MOE_STATS.
fn moe_dump_dir() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| std::env::var("ATSE_MOE_DUMP").ok().filter(|s| !s.is_empty())).as_deref()
}

fn moe_dump_add(dir: &str, nl: usize, x: &[f32]) {
    use std::io::Write;
    static N: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut g = N.lock().unwrap_or_else(|e| e.into_inner());
    let layer = *g % nl;
    *g += 1;
    let bytes: Vec<u8> = x.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    let path = std::path::Path::new(dir).join(format!("layer_{layer:02}.f16"));
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(&bytes);
    }
}

/// Q1 (2026-12-13): ATSE_MOE_PRUNE=FILE.json {"<MoE layer index>": [expert ids to block], ...}: those experts never
/// win the top-k (their router logits get -1e30; softmax top-k renormalizes over the rest). Pruning test only.
fn moe_prune() -> Option<&'static serde_json::Value> {
    static P: std::sync::OnceLock<Option<serde_json::Value>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let path = std::env::var("ATSE_MOE_PRUNE").ok().filter(|s| !s.is_empty())?;
        let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("ATSE_MOE_PRUNE {path}: {e}"));
        Some(serde_json::from_str(&txt).unwrap_or_else(|e| panic!("ATSE_MOE_PRUNE {path}: {e}")))
    })
    .as_ref()
}

fn moe_stats_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| std::env::var("ATSE_MOE_STATS").ok().filter(|s| !s.is_empty())).as_deref()
}

fn moe_stats_add(path: &str, nl: usize, ne: usize, per: &[Vec<(i32, f32)>]) {
    static S: std::sync::Mutex<(usize, Vec<u64>, Vec<f64>)> = std::sync::Mutex::new((0, Vec::new(), Vec::new()));
    let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
    if g.1.len() != nl * ne {
        *g = (0, vec![0; nl * ne], vec![0.0; nl * ne]);
    }
    let layer = g.0 % nl;
    for (e, pairs) in per.iter().enumerate() {
        g.1[layer * ne + e] += pairs.len() as u64;
        g.2[layer * ne + e] += pairs.iter().map(|p| p.1 as f64).sum::<f64>();
    }
    g.0 += 1;
    if layer == nl - 1 {
        let rows = |f: &dyn Fn(usize) -> String| -> String {
            (0..nl).map(|l| format!("[{}]", (0..ne).map(|e| f(l * ne + e)).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(",")
        };
        let js = format!(
            "{{\"layers\":{nl},\"experts\":{ne},\"calls\":{},\"count\":[{}],\"weight\":[{}]}}",
            g.0,
            rows(&|i| g.1[i].to_string()),
            rows(&|i| format!("{:.4}", g.2[i]))
        );
        let _ = std::fs::write(path, js);
    }
}

fn route_softmax(logits: &[f32], e: usize, t: usize, k: usize, norm: bool) -> Vec<Vec<(i32, f32)>> {
    let mut per: Vec<Vec<(i32, f32)>> = vec![Vec::new(); e];
    let mut order: Vec<usize> = (0..e).collect();
    for tok in 0..t {
        let row = &logits[tok * e..(tok + 1) * e];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = row.iter().map(|&l| (l - mx).exp()).collect();
        let z: f32 = ex.iter().sum();
        order.sort_unstable_by(|&a, &b| ex[b].total_cmp(&ex[a]).then(a.cmp(&b)));
        let top = &order[..k];
        let sum: f32 = top.iter().map(|&j| ex[j] / z).sum();
        for &j in top {
            let p = ex[j] / z;
            per[j].push((tok as i32, if norm { p / sum } else { p }));
        }
    }
    per
}

fn route_sigmoid(logits: &[f32], corr: &[f32], t: usize, k: usize, norm: bool, scale: f32) -> Vec<Vec<(i32, f32)>> {
    let e = corr.len();
    let mut per: Vec<Vec<(i32, f32)>> = vec![Vec::new(); e];
    let mut order: Vec<usize> = (0..e).collect();
    for tok in 0..t {
        let row = &logits[tok * e..(tok + 1) * e];
        let s: Vec<f32> = row.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
        let choice: Vec<f32> = s.iter().zip(corr).map(|(a, b)| a + b).collect();
        order.sort_unstable_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
        let top = &order[..k];
        let sum: f32 = top.iter().map(|&j| s[j]).sum();
        for &j in top {
            let w = if norm { s[j] / (sum + 1e-20) } else { s[j] };
            per[j].push((tok as i32, w * scale));
        }
    }
    per
}

/// X5: (layer, expert) of a routed expert tensor "...layers.<l>.mlp.experts.<e>...." (not the MTP layer's).
fn expert_of(name: &str) -> Option<(usize, usize)> {
    if name.starts_with("mtp.") {
        return None;
    }
    let i = name.find("layers.")? + 7;
    let rest = &name[i..];
    let dot = rest.find('.')?;
    let l: usize = rest[..dot].parse().ok()?;
    let rest = rest[dot..].strip_prefix(".mlp.experts.")?;
    let dot = rest.find('.')?;
    Some((l, rest[..dot].parse().ok()?))
}

/// X5 (2026-12-14): which routed experts stay in VRAM. ATSE_MOE_GPU_EXPERTS = "all" (every expert on the GPU, as
/// before), N (the N best-ranked experts), or unset / "auto": every expert when the model fits in free VRAM, else as
/// many as fit next to the rest of the model, the KV cache and the work allowance (`margin`); the rest are kept in
/// system RAM and run by the CPU. Ranking: share of their layer's routing weight in a routing statistics file
/// (the JSON ATSE_MOE_STATS writes: per layer routing counts and weights) from ATSE_MOE_ROUTE, else <model>.route.json or
/// route.json next to the model; without one, the same count per layer in index order. Returns (arena bytes of the
/// GPU experts, cold flags [layer][expert] or None when all stay on the GPU).
/// M1 (2026-12-16): `peer` = bytes free for experts on an overflow GPU; the returned peer flags [layer][expert] mark the
/// best-ranked cold experts that fit there (they stay in RAM too: prompt chunks still stage / run them as before).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn moe_split_plan(c: &ModelConfig, path: &Path, exp: &[Vec<u64>], rest: u64, free: Option<u64>, margin: u64,
                  ok: bool, stage: Option<(f64, usize)>, peer: Option<u64>)
                  -> Result<(u64, Option<Vec<Vec<bool>>>, Option<usize>, Option<Vec<Vec<bool>>>, Vec<(usize, usize)>)> {
    let all: u64 = exp.iter().flatten().sum();
    let Some(m) = c.moe.as_ref().filter(|_| !exp.is_empty()) else { return Ok((all, None, None, None, Vec::new())) };
    let mode = std::env::var("ATSE_MOE_GPU_EXPERTS").unwrap_or_default().trim().to_ascii_lowercase();
    if mode == "all" || !ok {
        return Ok((all, None, None, None, Vec::new()));
    }
    let forced: Option<usize> = mode.parse().ok();
    let budget = match (forced, free) {
        (Some(_), _) => u64::MAX,
        (None, Some(f)) if rest + all + margin > f => f.saturating_sub(rest + margin),
        _ => return Ok((all, None, None, None, Vec::new())),
    };
    // ranking
    let route = std::env::var("ATSE_MOE_ROUTE").ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from)
        .or_else(|| Some(path.with_extension("route.json")).filter(|p| p.is_file()))
        .or_else(|| path.parent().map(|d| d.join("route.json")).filter(|p| p.is_file()));
    let nl = c.layers - m.first_dense;
    let mut score: Vec<(f64, usize, usize)> = Vec::new();
    let mut src = "no routing statistics: same count per layer";
    if let Some(rp) = &route {
        let txt = std::fs::read_to_string(rp).map_err(|e| RuntimeError::Unsupported(format!("{}: {e}", rp.display())))?;
        let js: serde_json::Value = serde_json::from_str(&txt).map_err(|e| RuntimeError::Unsupported(format!("{}: {e}", rp.display())))?;
        let w = js.get("weight").and_then(|v| v.as_array()).filter(|a| a.len() == nl)
            .ok_or_else(|| RuntimeError::Unsupported(format!("{}: no weight[{nl}][..] array", rp.display())))?;
        for (ml, row) in w.iter().enumerate() {
            let r: Vec<f64> = row.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
            if r.len() != m.experts {
                return Err(RuntimeError::Unsupported(format!("{}: layer {ml} has {} experts, not {}", rp.display(), r.len(), m.experts)));
            }
            let tot: f64 = r.iter().sum::<f64>().max(1e-30);
            score.extend(r.iter().enumerate().map(|(e, &x)| (x / tot, ml + m.first_dense, e)));
        }
        src = "routing statistics";
        // personal hot set: this user's statistics (>= 2,000 tokens) blended in, ATSE_MOE_USER_MIX (default 0.5)
        let mix: f64 = std::env::var("ATSE_MOE_USER_MIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
        if let Some((uw, _, calls)) = read_route(&user_route_path(path), nl, m.experts).filter(|u| u.2 >= 2000 * nl as u64) {
            if mix > 0.0 {
                for (i, sc) in score.iter_mut().enumerate() {
                    let (ml, e) = (i / m.experts, i % m.experts);
                    let row = &uw[ml * m.experts..(ml + 1) * m.experts];
                    let tot = row.iter().sum::<f64>().max(1e-30);
                    sc.0 = (1.0 - mix) * sc.0 + mix * uw[ml * m.experts + e] / tot;
                }
                src = if calls > 0 { "routing statistics + this user's own use" } else { src };
            }
        }
    } else {
        for l in m.first_dense..c.layers {
            score.extend((0..m.experts).map(|e| (-(e as f64), l, e)));
        }
    }
    score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let cap = forced.unwrap_or(usize::MAX);
    let assign = |budget: u64| {
        let mut cold = vec![vec![false; m.experts]; c.layers];
        for row in cold.iter_mut().skip(m.first_dense) {
            row.fill(true);
        }
        let (mut used, mut nhot, mut cover) = (0u64, 0usize, 0f64);
        for &(sc, l, e) in &score {
            let b = exp[l][e];
            if nhot >= cap || used + b > budget {
                if forced.is_some() || route.is_some() {
                    break;
                }
                continue;
            }
            used += b;
            nhot += 1;
            cover += sc.max(0.0);
            cold[l][e] = false;
        }
        // X5c: the staging arena holds the cold experts of the layer with the most (file bytes + alignment)
        let arena = (0..c.layers).map(|l| (0..m.experts).filter(|&e| cold[l][e]).map(|e| exp[l][e] + 6 * 256).sum::<u64>())
            .max().unwrap_or(0);
        (cold, used, nhot, cover, arena)
    };
    let (mut cold, mut used, mut nhot, mut cover, mut arena) = assign(budget);
    // X5c: staging pays when copying every cold expert (bytes / measured bandwidth) costs less than the CPU's share of
    // a chunk: ~6 ms per token per unit of routing weight left on the CPU with 11 threads (measured 12-29 on Qwen4: the two
    // routes meet at ~127 tokens on 8 GB and ~233 on 16 GB; 10.8 on 12-14, before the CPU kernels got faster), more with
    // fewer threads; the chunk's tokens must reach that point
    let nlf = nl as f64;
    let w_cold = |cold: &Vec<Vec<bool>>, cover: f64| if route.is_some() { (1.0 - cover / nlf).max(1e-3) } else {
        cold.iter().flatten().filter(|&&x| x).count() as f64 / (nlf * m.experts as f64)
    };
    let mut min_t = None;
    if let (Some((bw, chunk)), true) = (stage, arena > 0) {
        let tok_s: f64 = std::env::var("ATSE_MOE_CPU_TOK_MS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
            6.0 * 11.0 / crate::moe_cpu::pool().threads().max(1) as f64
        }) / 1e3;
        let t_star = ((all - used) as f64 / (bw * 1e9)) / (tok_s * w_cold(&cold, cover));
        let forced: Option<usize> = std::env::var("ATSE_MOE_STAGE_MIN_T").ok().and_then(|v| v.parse().ok());
        let mt = forced.unwrap_or((t_star * 1.05).ceil().max(32.0) as usize);
        eprintln!("[atse] MoE split: host-to-GPU copies {bw:.1} GB/s; staging cold experts pays from ~{t_star:.0} prompt \
                   tokens per chunk{}", if mt <= chunk { format!(" (on from {mt})") } else { format!(": off (chunks of {chunk})") });
        if mt <= chunk {
            // two arenas come out of the GPU experts' budget; fewer GPU experts grow them a little: plan again (+5%)
            // (a forced expert count is kept: the arenas are allocated if they fit)
            if budget != u64::MAX {
                let reserve = 2 * (arena + arena / 20);
                (cold, used, nhot, cover, arena) = assign(budget.saturating_sub(reserve));
            }
            let _ = arena;
            min_t = Some(mt);
        }
    }
    let total = nl * m.experts;
    if nhot == total {
        return Ok((all, None, None, None, Vec::new()));
    }
    let cold_b: u64 = all - used;
    eprintln!(
        "[atse] MoE split (X5): {nhot} of {total} experts on the GPU ({:.0} MiB), {} in system RAM ({:.0} MiB) run by \
         the CPU on {} threads; {src}{}",
        used as f64 / 1048576.0, total - nhot, cold_b as f64 / 1048576.0, crate::moe_cpu::pool().threads(),
        if route.is_some() { format!(", {:.1}% of the routing weight on the GPU", 100.0 * cover / nl as f64) } else { String::new() }
    );
    // M1: the next-ranked cold experts on the overflow GPU, as many as its budget holds (device layout: six 256-byte
    // aligned parts per expert)
    let mut peer_sel = None;
    if let Some(pb) = peer.filter(|&b| b > 0) {
        let mut sel = vec![vec![false; m.experts]; c.layers];
        let (mut pu, mut np, mut pc) = (0u64, 0usize, 0f64);
        for &(sc, l, e) in &score {
            if !cold[l][e] {
                continue;
            }
            let b = exp[l][e] + 6 * 256;
            if pu + b > pb {
                if route.is_some() {
                    break;
                }
                continue;
            }
            pu += b;
            np += 1;
            pc += sc.max(0.0);
            sel[l][e] = true;
        }
        if np > 0 {
            eprintln!("[atse] MoE overflow GPU (M1): {np} of the cold experts ({:.0} MiB){}; the CPU keeps {}", pu as f64 / 1048576.0,
                      if route.is_some() { format!(", {:.1}% of the routing weight", 100.0 * pc / nl as f64) } else { String::new() },
                      total - nhot - np);
            peer_sel = Some(sel);
        }
    }
    // 12-20: the cold experts, most used first (moe_guest_build)
    let rank = score.iter().filter(|x| cold[x.1][x.2]).map(|x| (x.1, x.2)).collect();
    Ok((used, Some(cold), min_t, peer_sel, rank))
}

/// The MLP of decoder layer `l` (`base` = "<prefix>layers.<l>."): dense gate / up / down, or for a routed MoE layer
/// the shared expert (as gate_up / down) plus the router and experts. GLM names the shared expert
/// `mlp.shared_experts.*`, the hybrid MoE `mlp.shared_expert.*` (with `mlp.shared_expert_gate.weight`).
fn load_mlp(ld: &Loader<'_>, c: &ModelConfig, base: &str, l: usize) -> Result<(Vec<Linear>, Linear, Option<MoeLayer>)> {
    let (h, i) = (c.hidden, c.intermediate);
    let p = |s: &str| format!("{base}{s}");
    match c.moe.as_ref().filter(|m| l >= m.first_dense) {
        Some(m) => {
            let si = m.shared_inter;
            if si == 0 || si > i || m.inter > i {
                return Err(RuntimeError::Unsupported(format!(
                    "MoE: shared expert width {si} / expert width {} must be > 0 and <= intermediate_size {i}",
                    m.inter
                )));
            }
            let sh = if ld.has(&p("mlp.shared_experts.down_proj.weight")) { "mlp.shared_experts" } else { "mlp.shared_expert" };
            let gu = ld.projection(&[(&p(&format!("{sh}.gate_proj.weight")), si),
                                     (&p(&format!("{sh}.up_proj.weight")), si)], h)?;
            let dn = ld.linear(&p(&format!("{sh}.down_proj.weight")), h, si)?;
            let mut experts = Vec::with_capacity(m.experts);
            let mut n_host = 0;
            for e in 0..m.experts {
                let q = |s: &str| p(&format!("mlp.experts.{e}.{s}"));
                if ld.cold.as_ref().is_some_and(|c| c.get(l).is_some_and(|r| r.get(e).copied().unwrap_or(false))) {
                    let names = [q("gate_proj.weight"), q("up_proj.weight"), q("down_proj.weight")];
                    let hx = crate::moe_cpu::HostExpert {
                        g: ld.host_mat(&names[0], m.inter, h)?,
                        u: ld.host_mat(&names[1], m.inter, h)?,
                        d: ld.host_mat(&names[2], h, m.inter)?,
                    };
                    experts.push(ExpertW::Host(Box::new((hx, names))));
                    n_host += 1;
                    continue;
                }
                experts.push(ExpertW::Gpu(Expert {
                    gate_up: ld.projection(&[(&q("gate_proj.weight"), m.inter), (&q("up_proj.weight"), m.inter)], h)?,
                    down: ld.linear(&q("down_proj.weight"), h, m.inter)?,
                }));
            }
            let cb = p("mlp.gate.e_score_correction_bias");
            let corr = if ld.has(&cb) { ld.f32_values(&cb, m.experts)? } else { vec![0.0; m.experts] };
            let router = ld.linear(&p("mlp.gate.weight"), m.experts, h)?;
            let sgate = if m.shared_gate { Some(ld.linear(&p("mlp.shared_expert_gate.weight"), 1, h)?) } else { None };
            let dev = if m.softmax && moe_dev_env() && ld.ctx.has_moe_dev() { moe_dev_table(ld.ctx, &experts, h, m.inter)? } else { None };
            let mask = match moe_prune().and_then(|j| j.get((l - m.first_dense).to_string())).and_then(|v| v.as_array()) {
                Some(ids) => {
                    let mut mk = vec![0f32; m.experts];
                    for id in ids.iter().filter_map(|x| x.as_u64()).filter(|&x| (x as usize) < m.experts) {
                        mk[id as usize] = -1e30;
                    }
                    let b: Vec<u8> = mk.iter().flat_map(|x| x.to_le_bytes()).collect();
                    Some(ld.ctx.upload(&b)?)
                }
                None => None,
            };
            if n_host > 0 && dev.is_none() {
                return Err(RuntimeError::Unsupported(format!(
                    "layer {l}: experts in system RAM need the device-routed MoE path (b3 / b4 SSF / SSFG, 5- / 6-bit or bf16 experts, \
                     hidden and expert width multiples of 128, ATSE_MOE_DEV on, a CUDA backend with moe_cold_skip)")));
            }
            Ok((gu, dn, Some(MoeLayer { router, corr, experts, n_host, layer: l - m.first_dense, sgate, dev, mask,
                                         stab: None, soff: Vec::new(), pin: None, spar: 0, peer: None,
                                         on_peer: Vec::new(), guest: Vec::new(), loan: Vec::new() })))
        }
        None => Ok((ld.projection(&[(&p("mlp.gate_proj.weight"), i), (&p("mlp.up_proj.weight"), i)], h)?,
                    ld.linear(&p("mlp.down_proj.weight"), h, i)?, None)),
    }
}

/// R (12-18): bf16 experts in the device expert table (format 16; the GPU / CPU split for the lossless files).
/// ATSE_MOE_BF16=0: bf16 experts keep the per-expert dense path (all on the GPU, as before 12-18).
fn moe_bf16_env() -> bool {
    std::env::var("ATSE_MOE_BF16").map_or(true, |v| v.trim() != "0")
}

/// 12-18: the expert table's scale-group code of a 5- / 6-bit matrix: 2 - log2(group / 32) (0 = 128, 1 = 64, 2 = 32;
/// NRA matrices and files before 12-18 have 0). The kernels read it as moe_gu_gsh / moe_down_gsh (nra.cu).
pub(crate) fn moe_gcode(group: usize) -> u64 {
    match group { 64 => 1, 32 => 2, _ => 0 }
}

/// 12-21: the expert table's format of 5-bit codes with uneven levels (5 + 16; 16 alone = bf16).
pub(crate) const MOE_FMT_Q5U: u8 = 21;
/// 12-27: ... of the 4-bit dot trellis (nra.cu MOE_DOT4).
pub(crate) const MOE_FMT_DOT4: u8 = 36;

/// An NRA matrix the expert kernels take: its format and, for the layer's kernel spec, the stored layout (the trellis: b4 SSFG of
/// groups of 32).
fn moe_nra(ctx: &Context, q: &atse_cuda::NraSpec) -> Option<(u8, atse_cuda::NraSpec)> {
    if q.kind == atse_cuda::KIND_DOT {
        return (q.bits == 4 && q.group == 32 && ctx.has_moe_dot4()).then_some((MOE_FMT_DOT4, atse_cuda::NraSpec { kind: 2, bits: 4, group: 32 }));
    }
    ((q.bits == 3 || q.bits == 4) && (q.kind == 1 || q.kind == 2)).then(|| (q.bits, q.clone()))
}

fn moe_fmt(bits: u8, uneven: bool) -> u8 {
    if uneven { MOE_FMT_Q5U } else { bits }
}

/// 12-19: as [`moe_gcode`] with two-level scales kept as stored (groups of 32): code 3.
fn moe_gcode2(group: usize, sub6: bool) -> u64 {
    if sub6 { 3 } else { moe_gcode(group) }
}

/// Scale bytes of a [n, k] 5- / 6-bit matrix in GPU memory.
fn moe_scale_bytes(n: usize, k: usize, group: usize, sub6: bool) -> u64 {
    (if sub6 { n * (k / 32) / 4 * 3 + n * (k / 256) * 2 } else { n * (k / group) * 2 }) as u64
}

/// 12-19: does this routed expert's matrix (5- / 6-bit, groups of 32) keep its two-level scales in GPU memory? Only the MoE
/// kernels read that layout; the other GPU paths refuse such a matrix (fused_ok = false, error in the dequantizing path).
/// ATSE_MOE_SUB6_DEV=0: expand at load.
fn keep_sub6(ctx: &Context, name: &str, p: &QuantParams) -> bool {
    p.sub6 && (p.bits == 5 || p.bits == 6) && p.group_size == 32 && expert_of(name).is_some() && ctx.has_moe_sub6()
        && std::env::var("ATSE_MOE_SUB6_DEV").map_or(true, |v| v.trim() != "0")
}

/// MoE step X2: the device expert table of one layer (gate words, gate aux, up words, up aux, down words, down aux
/// per expert), when every expert is NRA b4 SSF / SSFG of one spec with gate and up stored apart (NRA tensors are never
/// fused) and the shapes suit the kernels (hidden and expert width multiples of 128); otherwise None (host routing).
fn moe_dev_table(ctx: &Context, experts: &[ExpertW], h: usize, inter: usize) -> Result<Option<(DeviceBuffer, atse_cuda::NraSpec)>> {
    if h % 128 != 0 || inter % 128 != 0 {
        return Ok(None);
    }
    let mut spec: Option<atse_cuda::NraSpec> = None;
    // X4 (2026-12-13): 7 u64 per expert: gate / up / down words and aux, then the expert's bits (3 or 4; its three
    // matrices share it); every expert of the layer has one kind and group
    let mut tab: Vec<u64> = Vec::with_capacity(experts.len() * 7);
    for ex in experts {
        let ex = match ex {
            ExpertW::Gpu(x) => x,
            ExpertW::Host(hx) => {
                // X5: cold expert: no device addresses, bits 0 (skipped by the kernels; the CPU adds its output)
                if !ctx.has_moe_cold_skip() {
                    return Ok(None);
                }
                if let Some(g) = hx.0.g.as_nra() {
                    let hs = atse_cuda::NraSpec { kind: g.kind, bits: g.bits, group: g.group_size() };
                    match &spec {
                        Some(s) if s.kind != hs.kind || s.group != hs.group => return Ok(None),
                        Some(_) => {}
                        None => spec = Some(hs),
                    }
                }
                tab.extend([0u64; 7]);
                continue;
            }
        };
        // Q6d: two 6-bit gate / up matrices load fused ([gate codes | up codes][gate scales | up scales]); Q3: or 5-bit
        // 12-18: scale groups of 32 / 64 / 128 (bits 16-17 gate / up, 24-25 down: moe_gcode)
        let qcodes = |bits: u8, n: usize, k: usize| (n * k * bits as usize / 8) as u64;
        if let [gu] = ex.gate_up.as_slice() {
            if gu.n != 2 * inter || gu.k != h || gu.parts != [inter, inter] {
                return Ok(None);
            }
            // R (12-18): bf16 experts (the lossless files): table format 16, rows [gate | up] as stored, no scales
            let (gb, gcode_gu) = match &gu.w {
                Weights::Quant { p, group: gg @ (32 | 64 | 128), bits: gb @ (5 | 6), sym: true, sub6, uneven, .. } => {
                    let (cb, sb) = (qcodes(*gb, inter, h), moe_scale_bytes(inter, h, *gg, *sub6));
                    let cp = p.view().ptr();
                    tab.extend([cp, cp + 2 * cb, cp + cb, cp + 2 * cb + sb]);
                    (moe_fmt(*gb, *uneven), moe_gcode2(*gg, *sub6))
                }
                Weights::Bf16(p) if moe_bf16_env() => {
                    let cp = p.view().ptr();
                    let ub = cp + (inter * h * 2) as u64;
                    tab.extend([cp, cp, ub, ub]);
                    (16u8, 0)
                }
                _ => return Ok(None),
            };
            let gb = &gb;
            let d = &ex.down;
            if d.n != h || d.k != inter || d.parts.len() > 1 {
                return Ok(None);
            }
            let mut gcode_d = 0u64;
            let df = match &d.w {
                Weights::Quant { p, group: dg @ (32 | 64 | 128), bits: db @ (5 | 6), sym: true, sub6, uneven, .. } => {
                    tab.extend([p.view().ptr(), p.view().ptr() + qcodes(*db, h, inter)]);
                    gcode_d = moe_gcode2(*dg, *sub6);
                    moe_fmt(*db, *uneven) as u64
                }
                Weights::Bf16(p) if moe_bf16_env() => {
                    tab.extend([p.view().ptr(), p.view().ptr()]);
                    16
                }
                Weights::Nra { words, aux, q } => {
                    let Some((f, q)) = moe_nra(ctx, q) else { return Ok(None) };
                    match &spec {
                        Some(s) if s.kind != q.kind || s.group != q.group => return Ok(None),
                        Some(_) => {}
                        None => spec = Some(q),
                    }
                    tab.extend([words.view().ptr(), aux.view().ptr()]);
                    f as u64
                }
                _ => return Ok(None),
            };
            tab.push(*gb as u64 | if df != *gb as u64 { df << 8 } else { 0 } | gcode_gu << 16 | gcode_d << 24);
            continue;
        }
        let [g, u] = ex.gate_up.as_slice() else { return Ok(None) };
        // Q6d (2026-12-14): each matrix NRA b3 / b4 or symmetric 6-bit g128 (codes, f16 scales); gate and up share
        // one format (bits bits 0-7), the down matrix's goes in bits 8-15 when it differs
        let mut fmt = [0u8; 3];
        let mut gc = [0u64; 3];
        for (m, (l, n, k)) in [(g, inter, h), (u, inter, h), (&ex.down, h, inter)].into_iter().enumerate() {
            if l.n != n || l.k != k || l.parts.len() > 1 {
                return Ok(None);
            }
            match &l.w {
                Weights::Quant { p, group: qg @ (32 | 64 | 128), bits: qb @ (5 | 6), sym: true, sub6, uneven, .. } => {
                    let cp = p.view().ptr();
                    tab.push(cp);
                    tab.push(cp + qcodes(*qb, n, k));
                    fmt[m] = moe_fmt(*qb, *uneven);
                    gc[m] = moe_gcode2(*qg, *sub6);
                }
                Weights::Bf16(p) if moe_bf16_env() => {
                    tab.push(p.view().ptr());
                    tab.push(p.view().ptr());
                    fmt[m] = 16;
                }
                Weights::Nra { words, aux, q } => {
                    let Some((f, q)) = moe_nra(ctx, q) else { return Ok(None) };
                    match &spec {
                        Some(s) if s.kind != q.kind || s.group != q.group => return Ok(None),
                        Some(_) => {}
                        None => spec = Some(q),
                    }
                    tab.push(words.view().ptr());
                    tab.push(aux.view().ptr());
                    fmt[m] = f;
                }
                _ => return Ok(None),
            }
        }
        if fmt[0] != fmt[1] || gc[0] != gc[1] {
            return Ok(None);
        }
        tab.push(fmt[0] as u64 | if fmt[2] != fmt[0] { (fmt[2] as u64) << 8 } else { 0 } | gc[0] << 16 | gc[2] << 24);
    }
    // every matrix 6-bit: the NRA spec is unused
    let spec = spec.unwrap_or(atse_cuda::NraSpec { kind: 2, bits: 4, group: 128 });
    let bytes: Vec<u8> = tab.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(Some((ctx.upload(&bytes)?, spec)))
}

/// Gated DeltaNet linear attention of one hybrid layer (kernels/hybrid.cu).
struct LinLayer {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    /// conv1d weight [channels][4] f32
    conv: DeviceBuffer,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
    norm: DeviceBuffer,
    /// last 3 conv inputs [3][channels]
    conv_state: DeviceBuffer,
    /// delta-rule state [v_heads][v_dim][128]
    state: DeviceBuffer,
}

impl LinLayer {
    fn linears(&self) -> [&Linear; 4] {
        [&self.qkv, &self.z, &self.b, &self.a]
    }
}

/// Hybrid scratch, sized for `prefill_chunk` tokens.
struct HybWork {
    /// in_proj_qkv output and conv output [t][channels]
    lqkv: DeviceBuffer,
    lconv: DeviceBuffer,
    /// z [t][value_dim], b / a [t][v_heads], g | beta [t][2 v_heads]
    lz: DeviceBuffer,
    lb: DeviceBuffer,
    la: DeviceBuffer,
    lgb: DeviceBuffer,
    /// full attention: compact roped q [t][heads][d]
    qc: DeviceBuffer,
}

/// Device buffers of one `score` call.
struct Scoring {
    /// i32 [chunk]: next-token id per position (-1 = none).
    targets: DeviceBuffer,
    /// f32 [chunk, 3]: online log-sum-exp state.
    state: DeviceBuffer,
    /// f32 logits tile [m, tile_rows].
    tile: DeviceBuffer,
    /// [`Engine::teacher_scores`]: (k, best logits f32 [chunk, k], their ids i32 [chunk, k]).
    top: Option<(usize, DeviceBuffer, DeviceBuffer)>,
}

/// Activation buffers sized for `prefill_chunk` tokens.
struct Work {
    x: DeviceBuffer,
    xn: DeviceBuffer,
    xb: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn: DeviceBuffer,
    o: DeviceBuffer,
    g: DeviceBuffer,
    u: DeviceBuffer,
    /// Single-token outputs of the fused projections (contiguous parts).
    qkv1: DeviceBuffer,
    gu1: DeviceBuffer,
    ids: DeviceBuffer,
    pos: DeviceBuffer,
    scores: DeviceBuffer,
    deq: Option<DeviceBuffer>,
    /// f32 output of one row tile [m, tile_rows] (when a matrix is tiled).
    ytile: Option<DeviceBuffer>,
    logits: DeviceBuffer,
    argmax: DeviceBuffer,
    /// int8 state tile for ECSQ linears (decoded per use; never the whole model).
    ecsq_q: Option<DeviceBuffer>,
    /// 4-byte device flag set by the ECSQ decoder on an invalid stream.
    ecsq_err: DeviceBuffer,
    /// x * c scratch of the single-token NRA GEMV (largest NRA input width), if NRA layers exist.
    nra_xc: Option<DeviceBuffer>,
    /// Track 3.2: FP8 prefill scratch (ATSE_PREFILL=fp8 only).
    fp8: Option<DeviceBuffer>,
    /// ATSE_KVC8=1: f16 copies of one layer's K and V for multi-token attention.
    kvc8_deq: Option<(DeviceBuffer, DeviceBuffer)>,
    /// 12-25: the hybrid 8-bit cache's f16 copy of one layer lives in `g` / `u` (idle while attention runs)
    kv_copy_in_mlp: bool,
    /// Routed-MoE scratch (GLM-4.5).
    moe: Option<MoeWork>,
}

impl Work {
    /// Where prompt attention finds one layer's f16 copy of the 8-bit cache.
    fn kv_copy(&self) -> Option<(DView, DView)> {
        match &self.kvc8_deq {
            Some((k, v)) => Some((k.view(), v.view())),
            None if self.kv_copy_in_mlp => Some((self.g.view(), self.u.view())),
            None => None,
        }
    }
}

pub struct Engine {
    /// bytes of scoring's logits tile (the option before `lean_deq`: scores stay bit-identical)
    score_tile: usize,
    /// 12-19: the work buffers share one block (WorkShare; a split MoE model)
    work_shared: bool,
    ctx: Context,
    /// 2026-11-29: some linear has an int8-exact level table (g8): the MMQ residual table is skipped for those.
    any_table_exact: bool,
    /// 12-24: the picture network and the pictures shown so far; where they are in the active sequence
    pics: Option<Pictures>,
    spans: Vec<Span>,
    pub config: ModelConfig,
    opts: EngineOptions,
    /// Device embedding table (None when kept on the host).
    embed: Option<DeviceBuffer>,
    /// Host-resident embedding: (model, tensor name, dtype).
    host_embed: Option<(Arc<ShardedModel>, String, DType)>,
    /// 2026-12-09: quantized (RTN) input embedding kept in host RAM (embedding_on_host with a quantized table, e.g.
    /// Hybrid b4 files): each step's rows are dequantized on the CPU and uploaded into x (frees ~0.55 GB on a 4B hybrid model).
    host_embed_q: Option<HostEmbedQ>,
    /// Rule E.1 fast path for a bf16 host embedding (None: device table, or the old host path).
    host_fast: Option<HostEmbedFast>,
    final_norm: DeviceBuffer,
    head: Option<Linear>, // None = tied to `embed`
    layers: Vec<Layer>,
    work: Work,
    seq_len: usize,
    /// A4 paged KV (2026-12-12): positions the active sequence's full-attention caches hold (their stride);
    /// max_tokens except for a multi-user sequence made smaller by new_seq_cap.
    kv_cap: usize,
    /// Each user's cache capacity for the batched kernels ([MAX_BATCH] i32, uploaded every batched step).
    hyb_caps: Option<DeviceBuffer>,
    /// (K, V) bytes of each layer's own caches (max_tokens; placeholders for linear-attention layers).
    layer_kv_bytes: Vec<(u64, u64)>,
    /// Seconds spent loading + uploading weights.
    pub load_seconds: f64,
    /// Bytes of weights resident in VRAM.
    pub weight_bytes: u64,
    /// KV cache bytes in VRAM.
    pub kv_bytes: u64,
    prof: Option<RefCell<BTreeMap<&'static str, f64>>>,
    /// Captured single-token decode step (logits of the token -> work.logits).
    decode_graph: Option<Graph>,
    /// kvc8 cache: positions covered by quantized (closed) K groups.
    kvc8_closed: usize,
    /// first position whose exact K row is still in the hybrid 8-bit cache's ring (kv8_note)
    ring_from: usize,
    /// VRAM plan step 1 (2026-11-30, opt-in ATSE_MLP_TILE=<tokens>): the multi-token MLP runs in balanced token
    /// tiles of at most this many tokens inside a prefill chunk, so g / u (and the widest activation scratch) are
    /// sized for the tile, not the chunk. None = off, or the tile is not smaller than the chunk.
    mlp_tile: Option<usize>,
    /// The 8-bit per-channel-K cache is on (kvc8_env, decided at load).
    kvc8: bool,
    /// V format of the kvc8 cache (8, or 4 with ATSE_KVC8_V=4).
    kvc8_vbits: u32,
    /// Multi-token attention through the tensor-core flash kernel (prefill_tc_env, decided at load).
    attn_tc: bool,
    /// Why CUDA-graph capture was disabled, if it failed.
    pub graph_error: Option<String>,
    /// Track 2 (speculative decoding, UNTESTED): set while a verify step is enqueued (per-token decode numerics).
    verify: std::cell::Cell<bool>,
    /// Track 2: captured verify steps, one per token count t (2..8).
    verify_graphs: BTreeMap<usize, Graph>,
    /// Track 2: verify-step buffers, allocated on the first verify call.
    spec: Option<SpecBufs>,
    /// Scaled-RoPE table (YaRN) set on the context, with its attention factor; None = unscaled RoPE.
    rope_table: Option<(DeviceBuffer, Yarn, f32)>,
    /// Input embedding kept in its RTN-quantized stored form (looked up by the embed_quant kernel).
    embed_q: Option<Linear>,
    /// 12-26: tied model whose packed table is `head`; the input embedding reads its rows there.
    tied_packed: bool,
    /// Hybrid scratch (None for other architectures).
    hyb: Option<HybWork>,
    /// 2026-12-05 (UNTESTED, opt-in ATSE_HYB_SNAPSHOTS=<n>): copies of the hybrid recurrent state (conv + delta-rule
    /// state of every linear-attention layer) at chosen positions, so a sequence can be rewound to such a position
    /// (chat edits / regeneration) instead of only to 0. Allocated on first use, at most `snap_cap` of them.
    snaps: Vec<HybSnap>,
    /// buffers of dropped snapshots, reused before allocating
    snap_free: Vec<SnapBuf>,
    snap_cap: usize,
    /// 12-20: see [`Engine::constrain_next`]
    next_con: Option<Constrained>,
    snap_tick: u64,
    /// Hybrid speculative decoding (opt-in ATSE_HYB_SPEC=1): the recurrent state before the last verify step.
    spec_snap: Option<DeviceBuffer>,
    /// Hybrid full-attention layers keep the 8-bit cache of kernels/hybrid.cu (opt-in ATSE_KVC8=1; head_dim 256).
    hyb_kv8: bool,
    /// Hyper-connection models: streams, n-gram memory, block selection (hyper.rs).
    hyper: Option<hyper::Hyper>,
    /// Hybrid full-attention layers keep the packed long-context cache (K bits, V bits; ATSE_HYB_KV, 2026-12-09).
    hyb_kvq: Option<(u32, u32)>,
    /// A7 (2026-12-12): the multi-token-prediction head (hybrid checkpoints with mtp.*), drafts for speculative decoding
    mtp: Option<Mtp>,
    /// A7: new sequences get their own MTP cache (multi-user speculative decoding)
    mtp_seqs: bool,
    /// 2026-12-09: DRY penalty and loop detector of the generate calls (off until [`Engine::set_anti_loop`]).
    anti_loop: AntiLoop,
    /// A3 (2026-12-12): device table of the batched step's state pointers, per layer [conv x MAX_BATCH][state x
    /// MAX_BATCH] (u64), refilled by every decode_batch_run; `hyb_tab_rows` > 0 while it holds the step's users.
    hyb_tab: Option<DeviceBuffer>,
    hyb_tab_rows: std::cell::Cell<usize>,
    /// A3: the batched full-attention kernels take this step's users (rows), with their split-K scratch.
    hyb_att_rows: std::cell::Cell<usize>,
    /// M1.4: a mixed step's generating rows (> 0: the head runs over them plus the last row, copied to row `mixed_head`)
    mixed_head: std::cell::Cell<usize>,
    /// M1.4: rows of the prompt chunks' last tokens in a mixed step (copied to rows mixed_head, mixed_head + 1, ...)
    mixed_last: RefCell<Vec<usize>>,
    /// S2 (2026-12-12): the MTP drafter's head over a frequency-ranked subset of the vocabulary (FR-Spec): rows of
    /// the int8 head for `draft_ids` (sorted); verification keeps the full head, so the output is unchanged.
    draft_head: Option<Linear>,
    draft_ids: Vec<u32>,
    /// 12-24: the drafter's own probability of its last draft (1 when the backend cannot tell).
    draft_p: std::cell::Cell<f32>,
    /// S2 (2026-12-12): per-token state snapshots of a verify step (conv [layers][TOK_SNAP][3 C] f32, delta
    /// [layers][TOK_SNAP][state]), written while `tok_snap_on`; a rejected draft rolls back by a copy, not a re-run.
    tok_snap: Option<(DeviceBuffer, DeviceBuffer)>,
    /// 12-26: memory of `tok_snap`'s delta-rule states when prompt attention's cache copy shares it (a full card).
    snap_states: Option<std::sync::Arc<DeviceBuffer>>,
    tok_snap_on: std::cell::Cell<bool>,
    /// 12-19: the last spec_batch step wrote the snapshots (one user)
    batch_snap: std::cell::Cell<bool>,
    /// T1 (2026-12-16): the snapshot buffers did not fit in GPU memory: verify steps save and re-run (not retried)
    tok_snap_off: bool,
    hyb_att_scratch: Option<DeviceBuffer>,
    /// A3: captured batched decode steps per batch size (state pointers come from hyb_tab, so a graph serves any
    /// users); dropped when the attention scratch moves. `batch_graphs_off` after a failed capture.
    batch_graphs: BTreeMap<usize, Graph>,
    batch_graphs_off: bool,
    /// 12-20: batched steps of a split MoE model: segment graphs per (users, attention bound); the users' caches are
    /// read through hyb_tab, so one capture serves any users
    batch_moe_segs: BTreeMap<(usize, usize), MoeSegGraph>,
    /// X2: every MoE layer has its device expert table (decode / batched / verify steps route on the device)
    moe_dev_all: bool,
    /// X5: device copy of one cold expert for the host-routed (prefill) path, reused for every staged expert
    moe_stage: RefCell<Option<Expert>>,
    /// X5c: staging arena(s) of the cold experts of prompt chunks (see moe_stage_build) and one arena's bytes
    /// 12-28: the page-locked ring for split layers outside the page-locked blocks (moe_ring_copy)
    moe_stage_ring: Option<atse_cuda::PinnedBuffer>,
    moe_arena: Option<(DeviceBuffer, u64, bool)>,
    /// M1 (2026-12-16): the overflow GPU running some cold experts in decode steps (see moe_peer_build)
    moe_peer: Option<MoePeer>,
    /// 12-17: page-locked buffers for a split MoE layer's per-step copies (routing + input down, the CPU experts' sum
    /// up) and the most tokens they hold. Copies from pageable memory went through the driver's staging and took
    /// 15-146 us per layer depending on the server start (the suspected cause of slow starts); opt-in with ATSE_MOE_HOST_PINNED=1 until tested on the GPU (12-17).
    moe_hio: Option<(atse_cuda::PinnedBuffer, atse_cuda::PinnedBuffer, usize)>,
    /// 12-29: the flags of steps launched as one graph (moe_signal_env); None: a graph per layer
    moe_sig: Option<atse_cuda::PinnedBuffer>,
    /// X5c: the MoE layer whose page-locked block was last copied into each arena (copies are in flight or done)
    moe_arena_copy: std::cell::Cell<[usize; 2]>,
    /// 12-31: a prompt is being read layer by layer ([`Engine::read_layers`])
    by_layer: std::cell::Cell<bool>,
    layer_pays: bool,
    /// the layer whose experts' copy the context stream waited for last, while `by_layer`
    layer_joined: std::cell::Cell<usize>,
    /// its streams between two layers: on the card (borrowed from the lent experts' memory) or page-locked
    layer_keep: Option<DeviceBuffer>,
    layer_host: Option<atse_cuda::PinnedBuffer>,
    /// 12-20: the experts kept in the arenas while no prompt is staged (layer, expert, arena offset), and whether they
    /// are there now (a staged chunk overwrites them; the next step through moe_host_step copies them back)
    moe_guests: RefCell<Vec<MoePlace>>,
    /// 12-20: the places above (arena guests and lent blocks) follow the conversation (moe_follow): tokens routed per (MoE
    /// layer, expert) in it, the same from the model's statistics, and the routing of a staged prompt chunk's last tokens
    /// (a device buffer [MoE layer][MOE_FOLLOW_T][top_k] and the tokens in it)
    moe_conv: RefCell<Vec<f64>>,
    /// the last step's routing: its first position, and per MoE layer the experts (moe_conv_commit)
    moe_conv_step: RefCell<(usize, Vec<(usize, Vec<i32>)>)>,
    moe_prior: Vec<f64>,
    moe_heat: RefCell<MoeShift>,
    /// 12-31: every MoE layer's router in 8 bits: the processor guesses the next layer's experts and reads them into its cache while
    /// the card computes (moe_guess_build)
    moe_guess: RefCell<Vec<Option<crate::moe_cpu::Guess>>>,
    moe_conv_buf: Option<DeviceBuffer>,
    moe_conv_n: std::cell::Cell<usize>,
    /// one conversation runs: its routing is recorded and the places follow it
    moe_conv_on: std::cell::Cell<bool>,
    moe_guest_ok: std::cell::Cell<bool>,
    /// 12-29: the last words before an answer run (moe_guests_load), and whether the guests are switched off until its first word
    moe_tail: std::cell::Cell<bool>,
    moe_guest_off: std::cell::Cell<bool>,
    /// 12-29: a pass of the draft layer whose output nobody reads: only its cache rows are written
    kv_only: std::cell::Cell<bool>,
    step_end: std::cell::Cell<Instant>,
    /// 12-20: blocks of VRAM lent to more cold experts while several users may be served, the experts that can be lent a
    /// place (most used first), how many of them the blocks hold, and whether lending is on
    moe_loans: RefCell<Vec<MoeLoan>>,
    /// 12-29: host copies of the layers' staged expert tables ([`Engine::moe_mix`])
    moe_mix_tab: RefCell<BTreeMap<usize, Vec<u8>>>,
    moe_loan_rank: Vec<(usize, usize)>,
    moe_loan_next: std::cell::Cell<usize>,
    moe_loan_on: std::cell::Cell<bool>,
    /// 12-20: free VRAM (bytes) below which blocks go back / that stays free when blocks are lent; steps since the check
    moe_loan_lv: std::cell::Cell<(u64, u64)>,
    moe_loan_tick: std::cell::Cell<u32>,
    /// 12-20: prompt attention of the full-attention layers on kernels/hyb_prefill.cu (ATSE_HYB_ATTN_TC=0: cuBLAS)
    hyb_attn_tc: bool,
    /// X5c: prompt chunks of at least this many tokens stage their cold experts (usize::MAX: never)
    moe_stage_t: usize,
    /// X5c: the MoE layer whose cold experts the arena holds, and which of them (pieces of one chunk run back to back
    /// in a layer: later pieces upload only experts not staged yet)
    moe_arena_held: RefCell<(usize, Vec<bool>)>,
    /// X5: this user's routing statistics (personal hot set), while experts are split
    moe_learn: Option<RefCell<MoeLearn>>,
    /// 1c: decode steps with experts split GPU / CPU replay segment graphs (ATSE_MOE_SEG_GRAPHS=0: eager launches)
    moe_seg_graphs: bool,
    /// 1c: the active sequence's captured segment graphs
    moe_seg: Option<MoeSegGraph>,
    /// S6 (2026-12-15): segment graphs of verify steps (speculative decoding on a split file), per verify key
    moe_seg_verify: BTreeMap<usize, MoeSegGraph>,
    /// S6: verify steps of this engine could not be captured: they run eagerly (decode keeps its segment graphs)
    moe_seg_verify_off: bool,
    /// 1c: graphs and host steps recorded while a split decode step is being captured
    moe_seg_rec: RefCell<Option<(Vec<Graph>, Vec<MoeHostStep>, Vec<Graph>)>>,
    /// Multi-user step 3: row segments per layer of the batched decode step being enqueued (None = the active
    /// sequence only).
    batch_segs: RefCell<Option<Vec<Vec<SegState>>>>,
}

/// Host copy of an RTN-quantized embedding table: payload [codes][scales][mins] as stored (atse-format Quant layout).
struct HostEmbedQ {
    payload: Vec<u8>,
    q_bytes: usize,
    scale_bytes: usize,
    k: usize,
    group: usize,
    bits: u32,
    sym: bool,
}

impl HostEmbedQ {
    /// Bytes of [`Self::small`] for `t` tokens.
    fn small_bytes(&self, t: usize) -> usize {
        (t * (self.k * self.bits as usize / 8 + self.k / self.group * if self.sym { 2 } else { 4 })).next_multiple_of(4) + 4 * t
    }

    /// The rows of `ids` as a table of their own in the stored layout (codes, scales, mins), then the numbers 0 .. t.
    fn small(&self, ids: &[i32], vocab: usize) -> Result<Vec<u8>> {
        if let Some(&id) = ids.iter().find(|&&id| id < 0 || id as usize >= vocab) {
            return Err(RuntimeError::Input(format!("token id {id}")));
        }
        let (qb, sb) = (self.k * self.bits as usize / 8, self.k / self.group * 2);
        let total = self.small_bytes(ids.len());
        let mut out = Vec::with_capacity(total);
        let mins = self.q_bytes + self.scale_bytes;
        for (base, rb) in [(0, qb), (self.q_bytes, sb), (mins, if self.sym { 0 } else { sb })] {
            ids.iter().for_each(|&id| out.extend_from_slice(&self.payload[base + id as usize * rb..][..rb]));
        }
        out.resize(total - 4 * ids.len(), 0);
        (0..ids.len() as i32).for_each(|i| out.extend_from_slice(&i.to_le_bytes()));
        Ok(out)
    }

    /// Row `id` as f32 (the arithmetic of the embed_quant kernel / atse-compression dequantize_f32).
    fn row(&self, id: usize, out: &mut Vec<u8>) {
        let (k, gpr) = (self.k, self.k / self.group);
        let h16 = |b: &[u8], i: usize| half::f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32();
        let scales = &self.payload[self.q_bytes..self.q_bytes + self.scale_bytes];
        let mins = &self.payload[self.q_bytes + self.scale_bytes..];
        for j in 0..k {
            let s = h16(scales, id * gpr + j / self.group);
            let v = if self.bits == 8 {
                let c = self.payload[id * k + j];
                if self.sym { (c as i8) as f32 * s } else { c as f32 * s + h16(mins, id * gpr + j / self.group) }
            } else if self.bits == 6 {
                // 4 codes in 3 bytes, symmetric (k_embed_quant6)
                let b = &self.payload[id * (k / 4 * 3) + j / 4 * 3..][..3];
                let c = (u32::from_le_bytes([b[0], b[1], b[2], 0]) >> (6 * (j & 3))) & 63;
                (c as i32 - 32) as f32 * s
            } else {
                let c = (self.payload[id * (k / 2) + j / 2] >> ((j & 1) * 4)) & 0x0f;
                if self.sym { (c as i32 - 8) as f32 * s } else { c as f32 * s + h16(mins, id * gpr + j / self.group) }
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// One hybrid state snapshot: the state after the first `pos` tokens of the current sequence. Layout of `buf`: for
/// each linear-attention layer in order, its conv state then its delta-rule state.
struct HybSnap {
    pos: usize,
    tick: u64,
    buf: SnapBuf,
}

/// 12-20: where a state snapshot lies: in GPU memory, or (ATSE_HYB_SNAPSHOTS_HOST=1) in page-locked system RAM, for a
/// model that leaves no room on the card.
enum SnapBuf {
    Gpu(DeviceBuffer),
    Host(atse_cuda::PinnedBuffer),
}

impl SnapBuf {
    fn gpu_bytes(&self) -> u64 {
        match self {
            SnapBuf::Gpu(b) => b.bytes(),
            SnapBuf::Host(_) => 0,
        }
    }
}

fn snapshots_on_host() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HYB_SNAPSHOTS_HOST").is_ok_and(|v| v == "1"))
}

/// Multi-user step 3: one row segment of a hybrid layer step: `rows` consecutive rows of one sequence, with that
/// sequence's KV cache of this layer (full attention) or its conv + delta-rule state (linear attention).
#[derive(Clone, Copy)]
struct SegState {
    rows: usize,
    kc: DView,
    vc: DView,
    lin: Option<(DView, DView)>,
    /// Positions the caches hold (their stride).
    cap: usize,
}

impl SegState {
    /// The engine's active sequence for layer `l`, over `rows` rows.
    fn active(l: &Layer, rows: usize, cap: usize) -> SegState {
        SegState { rows, kc: l.kc.view(), vc: l.vc.view(), lin: l.lin.as_ref().map(|x| (x.conv_state.view(), x.state.view())),
                   cap }
    }
}

/// Multi-user step 2 (2026-12-11): one user's sequence state, kept outside the engine.
///
/// The engine owns the shared weights and scratch plus one *active* sequence (the KV cache of every full-attention
/// layer, the conv + delta-rule state of every linear-attention layer, the position, the kvc8 progress, the captured
/// decode / verify graphs and the hybrid snapshots). [`Engine::new_seq`] allocates another sequence of the same
/// shape; [`Engine::swap_seq`] exchanges it with the active one (pointer swaps, no copies), so a server can keep one
/// `SeqState` per user and switch between users without reading their prompts again. The captured CUDA graphs move
/// with their buffers: a graph always replays on the buffers it was captured with.
pub struct SeqState {
    /// (K cache, V cache) per layer; 4-byte placeholders for linear-attention layers, as in the engine.
    kv: Vec<(DeviceBuffer, DeviceBuffer)>,
    /// (conv state, delta-rule state) per linear-attention layer.
    lin: Vec<Option<(DeviceBuffer, DeviceBuffer)>>,
    seq_len: usize,
    kvc8_closed: usize,
    /// first position whose exact K row is still in the hybrid 8-bit cache's ring (kv8_note)
    ring_from: usize,
    /// Positions its full-attention caches hold (A4 paged KV; see Engine::new_seq_cap / grow_seq).
    cap: usize,
    decode_graph: Option<Graph>,
    moe_seg: Option<MoeSegGraph>,
    moe_seg_verify: BTreeMap<usize, MoeSegGraph>,
    verify_graphs: BTreeMap<usize, Graph>,
    snaps: Vec<HybSnap>,
    snap_free: Vec<SnapBuf>,
    snap_tick: u64,
    spec_snap: Option<DeviceBuffer>,
    /// A7: this sequence's MTP cache (K, V) and its capacity, when the engine keeps one per sequence
    /// ([`Engine::set_mtp_seqs`]); and the positions it holds from real hidden rows.
    mtp_kv: Option<(DeviceBuffer, DeviceBuffer)>,
    mtp_cap: usize,
    mtp_len: usize,
    /// hyper-connection models: block index, n-gram history and tokens
    hc: Option<hyper::HcSeq>,
    /// where its pictures are
    spans: Vec<Span>,
}

impl SeqState {
    /// Tokens in this sequence's cache.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Positions this sequence's caches hold now (it grows with Engine::grow_seq up to max_tokens).
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Device bytes held by this sequence (caches, recurrent state, snapshots).
    pub fn bytes(&self) -> u64 {
        let kv: u64 = self.kv.iter().map(|(k, v)| k.bytes() + v.bytes()).sum();
        let lin: u64 = self.lin.iter().flatten().map(|(c, s)| c.bytes() + s.bytes()).sum();
        let snaps: u64 = self.snaps.iter().map(|s| s.buf.gpu_bytes()).sum::<u64>()
            + self.snap_free.iter().map(SnapBuf::gpu_bytes).sum::<u64>()
            + self.spec_snap.as_ref().map_or(0, DeviceBuffer::bytes);
        let mtp = self.mtp_kv.as_ref().map_or(0, |(k, v)| k.bytes() + v.bytes());
        kv + lin + snaps + mtp
    }

    /// Forget every state snapshot (the buffers are kept for reuse).
    fn snaps_drop_all(&mut self) {
        let old: Vec<HybSnap> = self.snaps.drain(..).collect();
        self.snap_free.extend(old.into_iter().map(|x| x.buf));
    }
}

/// A7: ATSE_MTP=0 leaves a hybrid checkpoint's MTP head unloaded (default: loaded when the file has one).
/// A7 timing (ATSE_MTP_TIME=1): cumulative seconds from a round's start to: drafts made, state saved, verified,
/// settled; and the round count. Printed (and reset) by [`mtp_time_report`].
static MTP_T: std::sync::Mutex<[f64; 5]> = std::sync::Mutex::new([0.0; 5]);

fn mtp_time() -> bool {
    std::env::var("ATSE_MTP_TIME").is_ok_and(|v| v == "1")
}

/// A7: the round timing so far (ms per round: draft, save, verify, settle) and reset.
pub fn mtp_time_report() -> String {
    let mut g = MTP_T.lock().expect("timer");
    let n = g[4].max(1.0);
    let r = format!("rounds {} | draft {:.2} ms, save {:.2}, verify {:.2}, settle {:.2} (cumulative per round)",
                    g[4], g[0] / n * 1e3, g[1] / n * 1e3, g[2] / n * 1e3, g[3] / n * 1e3);
    *g = [0.0; 5];
    r
}

fn mtp_env() -> bool {
    std::env::var("ATSE_MTP").map(|v| v.trim() != "0").unwrap_or(true)
}

/// MoE step X2: device-routed MoE for steps of up to MOE_DEV_MAX tokens (ATSE_MOE_DEV, default on; 0 = the host
/// routing path for every step). Needs b4 SSF / SSFG experts of one spec and a softmax router.
fn moe_dev_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_DEV").map_or(true, |v| v.trim() != "0"))
}

/// Most tokens of a device-routed MoE step (decode, batched decode, verify); longer steps route on the host unless
/// moe_dev_prefill().
const MOE_DEV_MAX: usize = 16;

/// X3 (2026-12-14): prompt chunks route on the device too, with the tiled expert kernels, in pieces of at most
/// MOE_PREFILL_PIECE tokens (MoE is per token; the piece bounds the expert scratch: ~38 MB for 35B-A3B).
/// ATSE_MOE_DEV_PREFILL=0: the host routing path for chunks.
const MOE_PREFILL_PIECE: usize = 512;

/// The prompt chunk the split plan's memory allowance was measured at (ATSE_VRAM_MARGIN_MIB, the shared work block).
const PLAN_CHUNK: usize = 2048;

/// 12-19: tokens per expert step of a prompt chunk: with the tensor-core expert kernels up to 4,096 (2,048 until 12-20: a
/// 16K prompt of the 35B-A3B 3,783 -> 4,221 tok/s in chunks of 4,096; at most the chunk itself), else MOE_PREFILL_PIECE. ATSE_MOE_PIECE (a multiple of
/// 256) overrides.
fn moe_piece(ctx: &Context) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("ATSE_MOE_PIECE").ok().and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v >= 256 && *v % 256 == 0))
        .unwrap_or_else(|| if ctx.moe_gemm_min_t().is_some() { 4096 } else { MOE_PREFILL_PIECE })
}

fn moe_dev_prefill() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_DEV_PREFILL").map_or(true, |v| v.trim() != "0"))
}

/// X5 personal hot set: routing weight per (MoE layer, expert) of this user's own use, merged into
/// <model>.route.user.json (ATSE_MOE_STATS format) every ~30 s and when the engine is dropped. On while experts are
/// split GPU / RAM; ATSE_MOE_LEARN=0 turns it off. moe_split_plan blends it into the ranking at the next load.
struct MoeLearn {
    path: std::path::PathBuf,
    nl: usize,
    ne: usize,
    w: Vec<f64>,
    cnt: Vec<u64>,
    calls: u64,
    last: Instant,
}

impl MoeLearn {
    fn new(model: &Path, nl: usize, ne: usize) -> MoeLearn {
        let mut l = MoeLearn { path: user_route_path(model), nl, ne, w: vec![0.0; nl * ne], cnt: vec![0; nl * ne], calls: 0,
                               last: Instant::now() };
        // continue from the saved statistics
        if let Some((w, c, calls)) = read_route(&l.path, nl, ne) {
            l.w = w;
            l.cnt = c;
            l.calls = calls;
        }
        l
    }

    fn add(&mut self, layer: usize, pairs: impl Iterator<Item = (usize, f32)>) {
        if layer >= self.nl {
            return;
        }
        for (e, w) in pairs {
            if e < self.ne {
                self.w[layer * self.ne + e] += w as f64;
                self.cnt[layer * self.ne + e] += 1;
            }
        }
        self.calls += 1;
        if self.last.elapsed().as_secs() >= 30 {
            self.save();
        }
    }

    fn save(&mut self) {
        self.last = Instant::now();
        let rows = |f: &dyn Fn(usize) -> String| -> String {
            (0..self.nl).map(|l| format!("[{}]", (0..self.ne).map(|e| f(l * self.ne + e)).collect::<Vec<_>>().join(",")))
                .collect::<Vec<_>>().join(",")
        };
        let js = format!("{{\"layers\":{},\"experts\":{},\"calls\":{},\"count\":[{}],\"weight\":[{}]}}", self.nl, self.ne,
                         self.calls, rows(&|i| self.cnt[i].to_string()), rows(&|i| format!("{:.4}", self.w[i])));
        let tmp = self.path.with_extension("json.tmp");
        if std::fs::write(&tmp, js).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }
}

fn user_route_path(model: &Path) -> std::path::PathBuf {
    std::env::var("ATSE_MOE_USER_ROUTE").ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from)
        .unwrap_or_else(|| model.with_extension("route.user.json"))
}

/// (weight, count, calls) of a routing statistics file with nl layers of ne experts.
fn read_route(p: &Path, nl: usize, ne: usize) -> Option<(Vec<f64>, Vec<u64>, u64)> {
    let js: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()?;
    let grid = |k: &str| -> Option<Vec<f64>> {
        let a = js.get(k)?.as_array()?;
        if a.len() != nl {
            return None;
        }
        let mut v = Vec::with_capacity(nl * ne);
        for row in a {
            let r = row.as_array()?;
            if r.len() != ne {
                return None;
            }
            v.extend(r.iter().map(|x| x.as_f64().unwrap_or(0.0)));
        }
        Some(v)
    };
    let w = grid("weight")?;
    let c = grid("count").map(|v| v.iter().map(|&x| x as u64).collect()).unwrap_or_else(|| vec![0; nl * ne]);
    Some((w, c, js.get("calls").and_then(|x| x.as_u64()).unwrap_or(0)))
}

fn moe_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_TRACE").is_ok())
}

/// X5 trace (ATSE_MOE_TRACE): device-path layer times (wait for routing + copy, CPU experts, upload wait), printed
/// every 400 calls as mean microseconds.
/// 1c (2026-12-14): one host step of a split decode step's segment graphs (layer index, its MoE input and output).
#[derive(Clone, Copy)]
struct MoeHostStep {
    li: usize,
    xn: DView,
    o: DView,
    t: usize,
    /// 12-29: index in [`MoeSegGraph::own`] of the card's own work of this layer (shared expert, its experts)
    own: Option<usize>,
}

/// 12-29: a layer with experts in RAM routes first; the card goes on with the shared expert and its own experts while the routing is on
/// its way to the processor (before: the processor waited for the shared expert too, and the card for the processor's launch).
/// Same kernels on the same inputs: same bits. ATSE_MOE_EARLY=0: as before.
fn moe_early() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_EARLY").map_or(true, |v| v.trim() != "0"))
}

/// 1c: a single-token decode step with experts split GPU / CPU as graphs between the per-layer host steps:
/// graphs[i], then steps[i], ..., the last graph (head) has no step after it.
struct MoeSegGraph {
    graphs: Vec<Graph>,
    steps: Vec<MoeHostStep>,
    own: Vec<Graph>,
    /// 12-29: one graph for the whole step; the layers' exchanges run by flags ([`MoeSignal`])
    signal: bool,
}

/// 12-29: a step's flags in page-locked memory: one word per layer each way, 64 bytes apart, then the word a take sets when it gave up.
const SIG_LAYERS: usize = 128;
const SIG_BYTES: usize = (2 * SIG_LAYERS + 1) * 64;

/// ATSE_MOE_FORK=0: a layer's message to the processor, its shared expert and the card's experts one after the other.
fn moe_fork_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_FORK").map_or(true, |v| v.trim() != "0"))
}

/// Steps with experts in RAM are launched once, card and processor signal each other (Qwen4: explanations +13 %, code +25 %, same text).
/// ATSE_MOE_SIGNAL=0: a launch per layer.
fn moe_signal_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_SIGNAL").map_or(true, |v| v.trim() != "0"))
}

/// 12-17: tokens per step that moe_hio's page-locked copies cover (decode and verify steps, short prompt chunks).
const MOE_HIO_T: usize = 256;

/// 12-29: a question of 17 to this many tokens splits its cold experts: the ones most of its tokens use are copied to the card, the
/// processor runs the others meanwhile ([`Engine::moe_mix`]). Qwen4 on 16 GB: 160 tokens read in 130 ms instead of 300, same loss.
/// ATSE_MOE_MIX=0: off; a number: up to that many tokens.
fn moe_mix_t() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("ATSE_MOE_MIX").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) | None => 500,
        Some(n) => n,
    })
}
const MOE_MIX_MIN: usize = 17;
/// Room for one step's expert table behind the routing in moe_hio.
const MIX_TAB: usize = 64 << 10;

/// What decides the split, in microseconds: one token through one expert on the processor (11 threads), a copy's start, and its
/// bytes per microsecond. Fixed numbers, so the same question is always split the same way.
const MIX_CPU_US: f64 = 18.75;
const MIX_COPY_US: f64 = 3.0;
const MIX_COPY_BPUS: f64 = 24_000.0;

/// The cold experts to copy, from (expert, tokens, bytes): the most used first, as many as make the later of both sides finish first.
fn moe_mix_pick(mut cold: Vec<(usize, usize, u64)>, threads: usize) -> Vec<usize> {
    cold.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let us = MIX_CPU_US * 11.0 / threads.max(1) as f64;
    let mut cpu = cold.iter().map(|c| c.1).sum::<usize>() as f64 * us;
    let (mut copy, mut best, mut n) = (0.0, cpu, 0);
    for (i, c) in cold.iter().enumerate() {
        cpu -= c.1 as f64 * us;
        copy += MIX_COPY_US + c.2 as f64 / MIX_COPY_BPUS;
        if cpu.max(copy) < best {
            (best, n) = (cpu.max(copy), i + 1);
        }
    }
    cold.truncate(n);
    cold.into_iter().map(|c| c.0).collect()
}

/// 12-19: kept apart by tokens per step (1 .. 8, more), since a mean over decode, verify and prompt steps hid the cause of a
/// slow verify step: v = wait for the GPU, host copies + expert kernel launch + slot list, CPU experts, upload.
fn moe_trace_add(t: usize, v: [f64; 4], slots: usize) {
    static S: std::sync::Mutex<[([f64; 4], usize, usize); 10]> = std::sync::Mutex::new([([0.0; 4], 0, 0); 10]);
    let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
    let g = &mut g[t.min(9)];
    for i in 0..4 {
        g.0[i] += v[i];
    }
    g.1 += 1;
    g.2 += slots;
    if g.1 == 400 {
        let n = g.1 as f64;
        eprintln!("[moe trace] t {t} per layer: wait {:.0} us, host {:.0} us, cpu {:.0} us, upload {:.0} us, slots {:.2}",
                  g.0[0] / n * 1e6, g.0[1] / n * 1e6, g.0[2] / n * 1e6, g.0[3] / n * 1e6, g.2 as f64 / n);
        *g = ([0.0; 4], 0, 0);
    }
}

/// 12-31: how many experts were read ahead a layer, and how many of them were used.
fn moe_guess_note(t: usize, read: usize, used: usize) {
    static S: std::sync::Mutex<[[usize; 3]; 10]> = std::sync::Mutex::new([[0; 3]; 10]);
    let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
    let g = &mut g[t.min(9)];
    (g[0], g[1], g[2]) = (g[0] + 1, g[1] + read, g[2] + used);
    if g[0] == 400 {
        eprintln!("[moe guess] t {t} per layer: {:.1} experts read ahead, {:.1} of them used", g[1] as f64 / 400.0, g[2] as f64 / 400.0);
        *g = [0; 3];
    }
}

/// X5c (2026-12-14): prompt chunks of at least ATSE_MOE_STAGE_MIN_T tokens (default: set at load from the measured
/// copy bandwidth and the routing weight left on the CPU, see moe_split_plan; off when no chunk reaches it) run every
/// expert on the GPU
/// with the tiled kernels: each split layer's cold experts sit in one page-locked block, copied whole into one of two
/// arenas on a side stream while the previous layer runs (without page-locked blocks: only the experts a chunk routes
/// to, copied on the context stream). Shorter steps keep the CPU for the cold experts. Measured on t-q2 (16 GB card,
/// 6.5 GB of cold experts): a staged chunk costs ~240 ms of copying (27 GB/s), so the CPU wins below ~190 tokens;
/// 4K prompt 670 -> 1,620 tok/s, ppl identical to the all-GPU run (forced split). ATSE_MOE_STAGE=0: off (no arena).
fn moe_stage_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_STAGE").map_or(true, |v| v.trim() != "0"))
}

/// X5c: host-to-GPU copy bandwidth (GB/s) of page-locked memory on the side stream: best of 3 copies of 64 MiB.
fn h2d_bandwidth(ctx: &Context) -> Result<f64> {
    let n = 64usize << 20;
    let pb = ctx.pinned(n)?;
    let d = ctx.alloc(n as u64)?;
    let mut best = f64::MAX;
    for _ in 0..3 {
        ctx.synchronize()?;
        let t0 = std::time::Instant::now();
        // SAFETY: the page-locked buffer lives until the synchronize below
        unsafe { ctx.side_h2d(d.view(), pb.as_ptr(), n as u64)? };
        ctx.side_join()?;
        ctx.synchronize()?;
        best = best.min(t0.elapsed().as_secs_f64());
    }
    Ok(n as f64 / best / 1e9)
}

/// X5c: arena slot bytes of a cold expert (its six device parts, each 256-byte aligned).
fn moe_stage_bytes(hx: &crate::moe_cpu::HostExpert) -> u64 {
    [&hx.g, &hx.u, &hx.d].iter().flat_map(|m| m.dev_parts()).map(|b| (b as u64 + 255) & !255).sum()
}

/// 12-28: device bytes of a split 35B outside its weights, caches and arenas at prompt pieces of t tokens (work buffers, graphs,
/// runtime; 875 MiB at 1,024, 1,114 at 2,048, 1,606 at 4,096), and 50 MiB of room.
fn moe_work(t: usize) -> u64 {
    (690 << 20) + t as u64 * 245_000
}

/// 12-20: page-locked memory held back while the cold experts are locked (moe_stage_build).
const PIN_RESERVE: u64 = 256 << 20;

/// X5c: the staging arena (the largest layer's cold experts) and each split layer's staged expert table. A layer whose
/// cold experts the table cannot describe keeps the CPU path. None when no layer is split or the arena does not fit.
fn moe_stage_build(ctx: &Context, layers: &mut [Layer], experts: usize, one: bool) -> Result<Option<(DeviceBuffer, u64, bool)>> {
    let mut max = 0u64;
    for l in layers.iter_mut() {
        let Some(m) = l.moe.as_mut().filter(|m| m.n_host > 0 && m.dev.is_some()) else { continue };
        let mut off = 0u64;
        m.soff = vec![u64::MAX; m.experts.len()];
        for (e, ex) in m.experts.iter().enumerate() {
            if let ExpertW::Host(hx) = ex {
                m.soff[e] = off;
                off += moe_stage_bytes(&hx.0);
            }
        }
        max = max.max(off);
    }
    if max == 0 {
        return Ok(None);
    }
    // page-locked blocks and the side copy stream when the DLL has it and they fit in RAM; with two arenas (layers alternate)
    // the next layer's copy also overlaps this layer's work.
    // 12-30: one arena (`one`, a small card) keeps the locked blocks, so experts are still lent to the card: before, it lost both,
    // and an 8 GB card with a few MiB less free read a 4K prompt at 1,650 instead of 4,000 tok/s. The side copy waits for the
    // context stream's work enqueued before it, so the previous layer is done with the shared arena. ATSE_MOE_ONE_LOCK=0: as before
    let mut pipe = (!one || std::env::var("ATSE_MOE_ONE_LOCK").map_or(true, |v| v.trim() != "0")) && ctx.has_side_copy()
        && std::env::var("ATSE_MOE_STAGE_PIPE").map_or(true, |v| v.trim() != "0");
    // all split layers page-locked or none (a layer copying on the context stream could race a side-stream copy into
    // its arena); as the CPU experts' locking (moe_cpu::keep_resident), >= 3 GB of RAM stays free. The host copies are
    // freed as the blocks fill, so the peak is one layer above the total.
    let all_cold: u64 = layers.iter().filter_map(|l| l.moe.as_ref()).filter(|m| !m.soff.is_empty())
        .flat_map(|m| m.experts.iter()).map(|ex| if let ExpertW::Host(hx) = ex { moe_stage_bytes(&hx.0) } else { 0 }).sum();
    // ATSE_MOE_PIN_FLOOR_MIB: RAM that must stay free while the blocks are filled (default 128; 512 until 12-28 left the lock off at 1.2 GB free, and a 4K prompt took twice as long; 1024 until 12-21 left the lock off on an 8 GB card with 1.9 GB of RAM free)
    let floor = std::env::var("ATSE_MOE_PIN_FLOOR_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(128) << 20;
    if pipe && crate::moe_cpu::avail_phys().is_some_and(|a| a < max + PIN_RESERVE + floor) {
        trim_working_set();         // the file's pages
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    if pipe && crate::moe_cpu::avail_phys().is_some_and(|a| a < max + PIN_RESERVE + floor) {
        eprintln!("[atse] MoE split: cold experts not page-locked ({:.1} GB of RAM free, too little would stay while loading): prompt chunks \
                   copy them without overlap", crate::moe_cpu::avail_phys().unwrap_or(0) as f64 / 1e9);
        pipe = false;
    }
    let _ = all_cold;
    let na = if pipe && !one { 2 } else { 1 };
    let arena = match ctx.alloc(max * na) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[atse] MoE staging arena ({:.0} MiB) does not fit ({e}): cold experts of prompt chunks stay on the CPU",
                      (max * na) as f64 / 1048576.0);
            for l in layers.iter_mut() {
                if let Some(m) = l.moe.as_mut() {
                    m.soff.clear();
                }
            }
            return Ok(None);
        }
    };
    let mut npin = (0usize, 0u64);
    let mut pin_full = false;
    let pin_limit = crate::moe_cpu::pin_limit();
    let mut reserve = if pipe { ctx.pinned(PIN_RESERVE as usize).ok() } else { None };
    if reserve.is_none() {
        pin_full = pipe;
    }
    let mut rank = 0usize;
    for l in layers.iter_mut() {
        let Some(m) = l.moe.as_mut().filter(|m| !m.soff.is_empty()) else { continue };
        m.spar = rank % na as usize;
        rank += 1;
        let base = arena.view().ptr() + m.spar as u64 * max;
        let Some((tab, spec)) = m.dev.as_ref() else { continue };
        let mut raw = vec![0u8; experts * 7 * 8];
        tab.download(&mut raw)?;
        let mut t: Vec<u64> = raw.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes"))).collect();
        let mut ok = true;
        for (e, ex) in m.experts.iter().enumerate() {
            let ExpertW::Host(hx) = ex else { continue };
            let mats = [&hx.0.g, &hx.0.u, &hx.0.d];
            for mm in mats {
                if let Some(q) = mm.as_nra() {
                    if q.kind != spec.kind || q.group_size() != spec.group {
                        ok = false;
                    }
                }
            }
            let (fg, fu, fd) = (mats[0].dev_bits(), mats[1].dev_bits(), mats[2].dev_bits());
            if fg != fu {
                ok = false;
            }
            let mut p = base + m.soff[e];
            for (i, mm) in mats.iter().enumerate() {
                let [a, b] = mm.dev_parts().map(|x| (x as u64 + 255) & !255);
                t[e * 7 + 2 * i] = p;
                t[e * 7 + 2 * i + 1] = p + a;
                p += a + b;
            }
            let (gg, gu_, gd) = (mats[0].dev_gcode(), mats[1].dev_gcode(), mats[2].dev_gcode());
            if gg != gu_ {
                ok = false;
            }
            t[e * 7 + 6] = fg as u64 | if fd != fg { (fd as u64) << 8 } else { 0 } | gg << 16 | gd << 24;
        }
        if !ok {
            m.soff.clear();
            continue;
        }
        let bytes: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
        m.stab = Some(ctx.upload(&bytes)?);
        // 12-20: Windows lets a program page-lock about half of the RAM for the GPU, less what its other GPU memory takes
        // (32 GB PC: refused past ~11.9 GB in this engine; then even a small copy fails and the load with it). A reserve
        // held from the start goes back when a layer is refused, so small copies keep working; that layer and the
        // remaining ones are copied from ordinary memory.
        let cold_b: u64 = m.experts.iter().map(|ex| if let ExpertW::Host(hx) = ex { moe_stage_bytes(&hx.0) } else { 0 }).sum();
        if pipe && npin.1 + cold_b > pin_limit {
            pin_full = true;
            reserve = None;
        }
        if pipe && !pin_full {
            let sz: u64 = m.experts.iter().map(|ex| if let ExpertW::Host(hx) = ex { moe_stage_bytes(&hx.0) } else { 0 }).sum();
            match ctx.pinned(sz as usize) {
                Ok(mut pb) => {
                    let p0 = pb.as_mut_slice()?.as_mut_ptr();
                    for (e, ex) in m.experts.iter_mut().enumerate() {
                        if let ExpertW::Host(hx) = ex {
                            // SAFETY: the slot lies in the block (soff + slot bytes <= sz); the block lives in the
                            // layer next to its experts
                            unsafe { hx.0.pin_into(p0.add(m.soff[e] as usize)) };
                        }
                    }
                    npin = (npin.0 + 1, npin.1 + sz);
                    if moe_trace() {
                        eprintln!("[moe pin] layer {} locked {:.0} MiB in all, RAM free {:.0} MiB, VRAM free {:.0} MiB", m.layer, npin.1 as f64 / 1048576.0,
                                  crate::moe_cpu::avail_phys().unwrap_or(0) as f64 / 1048576.0, ctx.mem_info().map_or(0, |f| f.0) as f64 / 1048576.0);
                    }
                    m.pin = Some(pb);
                }
                Err(_) => pin_full = true,
            }
            // the limit shows as a refused block or, after a block that just fitted, as a small copy that fails
            if pin_full || tab.download(&mut raw).is_err() {
                pin_full = true;
                reserve = None;
                // Windows takes a freed block back with a delay: wait until a small copy works again (2 s at most)
                for _ in 0..40 {
                    if tab.download(&mut raw).is_ok() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
        }
    }
    eprintln!("[atse] MoE split: prompt chunks stage cold experts to the GPU ({} x {:.0} MiB arena{})", na,
              max as f64 / 1048576.0,
              if npin.0 > 0 { format!(", {} layers page-locked ({:.0} MiB){}", npin.0, npin.1 as f64 / 1048576.0,
                                      if na == 2 { ", copies overlap the previous layer" } else { "" }) } else { String::new() });
    // overlapped copies for the layers with a page-locked block; the others are copied when their turn comes
    drop(reserve);
    if pin_full {
        eprintln!("[atse] MoE split: the system's limit for page-locked memory is reached: the other layers are copied through a small buffer");
    }
    Ok(Some((arena, max, pipe && npin.0 > 0)))
}

/// 12-28: half of the page-locked ring for cold experts outside the page-locked blocks.
const MOE_RING_HALF: usize = 32 << 20;

/// ATSE_MOE_RING_PART_MIB (tests): bytes per copy, at most half the ring. 4 MiB stay in the processor's cache until the card has them
/// (a layer of 440 MiB at 6 GB: 34 -> 26 ms).
fn moe_ring_part() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_RING_PART_MIB").ok().and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(4 << 20, |m| (m << 20).clamp(1 << 20, MOE_RING_HALF)))
}

/// 12-28: a split layer without a page-locked block (Windows locks about half of the RAM: on 6 and 8 GB cards the last quarter of
/// the 35B's layers): its cold experts to the arena at `base` through a small page-locked ring that the CPU's threads fill, one half
/// while the other is copied (the driver's own copy of ordinary memory ran at 5.5 GB/s on one thread).
/// `beside`: after a side_mark, beside the work enqueued since; the caller waits (side_join) before it uses the arena.
fn moe_ring_copy(ctx: &Context, ring: &atse_cuda::PinnedBuffer, m: &MoeLayer, arena: DView, base: u64, beside: bool) -> Result<()> {
    // the layer's block as (offset, bytes), in order: what a page-locked block holds
    let mut parts: Vec<(usize, &[u8])> = Vec::with_capacity(m.experts.len() * 6);
    let mut end = 0usize;
    for (e, ex) in m.experts.iter().enumerate() {
        let ExpertW::Host(hx) = ex else { continue };
        let mut p = m.soff[e] as usize;
        for b in [&hx.0.g, &hx.0.u, &hx.0.d].into_iter().flat_map(|q| q.dev_bytes()) {
            parts.push((p, b));
            p += (b.len() + 255) & !255;
        }
        end = end.max(p);
    }
    let hold = SendPtr(ring.as_mut_ptr());
    const TASK: usize = 512 << 10;
    let part = moe_ring_part();
    for (i, a) in (0..end).step_by(part).enumerate() {
        let n = part.min(end - a);
        let half = (i % 2) * MOE_RING_HALF;
        if beside {
            ctx.side_wait(i % 2)?;     // also the layer's before, whose copies may still run
        } else if i >= 2 {
            // this half's last copy is done after this; the other half's may still run (its side_join comes later)
            ctx.synchronize()?;
        }
        let (parts, hold) = (&parts, &hold);
        crate::moe_cpu::pool().run(n.div_ceil(TASK), &|t| {
            let (x, y) = (a + t * TASK, (a + (t + 1) * TASK).min(a + n));
            let from = parts.partition_point(|p| p.0 + p.1.len() <= x);
            for &(o, b) in parts[from..].iter().take_while(|p| p.0 < y) {
                let (lo, hi) = (o.max(x), (o + b.len()).min(y));
                if lo < hi {
                    // SAFETY: [lo, hi) lies in this task's range of the half, which no copy reads now (synchronized above)
                    unsafe { copy_past_cache(b.as_ptr().add(lo - o), hold.get().add(half + lo - a), hi - lo) };
                }
            }
        });
        if beside {
            // SAFETY: this half is written again only after side_wait
            unsafe { ctx.side_put(arena.slice(base + a as u64, n as u64)?, hold.0.add(half), n as u64, i % 2)? };
            continue;
        }
        if i >= 1 {
            // the context stream waits for the copies so far, not for the one below
            ctx.side_join()?;
        }
        // SAFETY: the half stays unchanged until the copy is done (the synchronize two pieces later or below)
        unsafe { ctx.side_h2d(arena.slice(base + a as u64, n as u64)?, hold.0.add(half), n as u64)? };
    }
    if beside {
        return Ok(());
    }
    // the ring is free for the next layer
    ctx.side_join()?;
    Ok(ctx.synchronize()?)
}

/// 12-31: copy without reading the target into the cache first (a plain copy of a layer's 440 MB moves 1.3 GB through the memory).
///
/// # Safety
/// As `copy_nonoverlapping`.
unsafe fn copy_past_cache(src: *const u8, dst: *mut u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let head = dst.align_offset(16).min(n);
        // SAFETY: the caller's; loads are unaligned, stores 16-byte aligned after `head`
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            let blocks = (n - head) / 64;
            for i in 0..blocks {
                let (s, d) = (src.add(head + i * 64), dst.add(head + i * 64));
                for j in 0..4 {
                    _mm_stream_si128(d.add(j * 16).cast(), _mm_loadu_si128(s.add(j * 16).cast()));
                }
            }
            let done = head + blocks * 64;
            std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), n - done);
            _mm_sfence();
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: the caller's
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
}

struct SendPtr(*mut u8);
impl SendPtr {
    fn get(&self) -> *mut u8 {
        self.0
    }
}
// SAFETY: tasks write disjoint ranges
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// 12-20: the staging arenas are only used while a prompt chunk of `moe_stage_t`+ tokens runs. Between prompts they hold
/// the next most used cold experts (`rank`: most used first): each gets a place in the two arenas and an entry in its
/// layer's device table. Every step that reads that table with experts in RAM goes through moe_host_step, which copies
/// them back first when a prompt has overwritten them (~550 MiB, ~20 ms).
fn moe_guest_build(arena: DView, max: u64, layers: &mut [Layer], rank: &[(usize, usize)]) -> Result<Vec<MoePlace>> {
    let mut out = Vec::new();
    let mut tabs: BTreeMap<usize, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
    let mut off = 0u64;
    for &(l, e) in rank {
        let Some(m) = layers.get_mut(l).and_then(|x| x.moe.as_mut()) else { continue };
        let n = match &m.experts[e] {
            ExpertW::Host(hx) => moe_stage_bytes(&hx.0),
            ExpertW::Gpu(_) => continue,
        };
        if m.on_peer.get(e).copied().unwrap_or(false) || m.pin.is_none() {
            continue;
        }
        let (Some(stab), Some((tab, _))) = (m.stab.as_ref(), m.dev.as_ref()) else { continue };
        if off + n > arena.bytes() {
            break;
        }
        if let std::collections::btree_map::Entry::Vacant(v) = tabs.entry(l) {
            let (mut a, mut b) = (vec![0u8; tab.bytes() as usize], vec![0u8; stab.bytes() as usize]);
            tab.download(&mut a)?;
            stab.download(&mut b)?;
            v.insert((a, b));
        }
        let (t, st) = tabs.get_mut(&l).expect("just inserted");
        let ent = moe_place_entry(st, e, m.spar as u64 * max + m.soff[e], off);
        t[e * 56..(e + 1) * 56].copy_from_slice(&ent);
        if m.guest.is_empty() {
            m.guest = vec![std::cell::Cell::new(false); m.experts.len()];
        }
        m.guest[e].set(true);
        out.push(MoePlace { l, e, off, cap: n });
        off += n;
    }
    for (l, (t, _)) in &tabs {
        if let Some((tab, _)) = layers[*l].moe.as_ref().and_then(|m| m.dev.as_ref()) {
            tab.upload(t)?;
        }
    }
    debug_assert!(off <= arena.bytes());
    if !out.is_empty() {
        eprintln!("[atse] MoE split: {} more experts ({:.0} MiB) on the GPU between prompts, in the staging arenas", out.len(),
                  off as f64 / 1048576.0);
    }
    Ok(out)
}

/// X5: host-routed steps (prompt chunks) run the cold experts on the CPU (default) or upload each to the GPU
/// (ATSE_MOE_PREFILL=stage).
fn moe_prefill_cpu() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_MOE_PREFILL").map_or(true, |v| v.trim() != "stage"))
}

/// A4 paged KV (2026-12-12): a multi-user sequence's caches grow in steps of this many positions (a multiple of the
/// 8-bit cache's 128-position groups).
pub const KV_PAGE: usize = 256;

/// ATSE_KV_GROW=0: every sequence holds max_tokens positions (the behaviour before paged KV).
fn kv_grow_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_KV_GROW").map(|v| v.trim() != "0").unwrap_or(true))
}

/// ATSE_HYB_SNAPSHOTS=<n>: how many hybrid state snapshots an engine may keep (0 = off, the default until tested).
/// 2026-12-09: KV cache of the hybrid full-attention layers. ATSE_HYB_KV = f16 | kv8 (the 12-05 8-bit cache) |
/// k8v8 | k8v4 | k4v4 | k4v2 | k2v2 (the packed long-context cache of kernels/hybrid_long.cu: K per channel over
/// 128-position groups, V per row over 32-dim groups; prompt attention reads it directly, so neither the f16 copy of a
/// layer nor the [64][heads][2 n_ctx] score scratch is allocated). Unset: hyb_kv_default.
fn hyb_kv_env() -> Result<Option<HybKv>> {
    match std::env::var("ATSE_HYB_KV") {
        Err(_) => Ok(None),
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            match v.as_str() {
                "f16" => Ok(Some(HybKv::F16)),
                "kv8" => Ok(Some(HybKv::Kv8)),
                _ => {
                    let b = v.strip_prefix('k').and_then(|r| r.split_once('v'))
                        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)));
                    match b {
                        Some(kv) => Ok(Some(HybKv::Packed(kv.0, kv.1))),
                        None => Err(RuntimeError::Input(format!("ATSE_HYB_KV={v}: expected f16, kv8 or k<bits>v<bits>"))),
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HybKv {
    F16,
    Kv8,
    Packed(u32, u32),
}

/// Default KV cache of the hybrid full-attention layers when ATSE_HYB_KV is unset (kv8 from KVC8_AUTO_MIN keeps the
/// 12-05 behaviour; see hyb_kv_env).
fn hyb_kv_default(max_tokens: usize, has_kv8: bool) -> HybKv {
    if has_kv8 && max_tokens >= KVC8_AUTO_MIN { HybKv::Kv8 } else { HybKv::F16 }
}

/// Hybrid 8-bit cache: `from` = first position whose exact f16 K row is in the ring after a step of `t` tokens at `at`. The
/// ring holds two groups of 128; a step of more than 128 tokens writes only the rows of its last, open group.
fn kv8_note(from: &mut usize, at: usize, t: usize) {
    if at == 0 {
        *from = 0;
    }
    let end = at + t;
    if t > 128 {
        *from = (*from).max(end / 128 * 128);
    }
    *from = (*from).max((end.saturating_sub(1) / 128).saturating_sub(1) * 128);
}

/// Splits of the packed-cache decode kernel: one block per KV head and split, each looping over the 128-position groups
/// split, split + nsplit, ... (fixed at load: graph-safe).
/// ATSE_HYB_KVQ_REF=1 (tests): prompt steps on the packed cache dequantize the layer into an f16 copy and run the
/// generic f32 attention (the 12-05 kv8 arithmetic), to separate the cache format from the tensor-core kernel.
fn hyb_kvq_ref() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HYB_KVQ_REF").is_ok_and(|v| v == "1"))
}

fn hyb_kvq_nsplit(max_tokens: usize) -> usize {
    max_tokens.div_ceil(128).clamp(1, 128)
}

fn hyb_snapshots_env() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HYB_SNAPSHOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(64))
}

/// ATSE_HYB_SPEC=1: speculative decoding also for hybrid models (snapshot before verify, restore and re-feed on rejection).
fn hyb_spec_env() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HYB_SPEC").is_ok_and(|v| v == "1"))
}

/// Track 2: buffers of the speculative-decoding verify step.
/// Rule E.1 (2026-11-30): the host-RAM input embedding fast path. The bf16 table is copied into host memory at load
/// (no page faults on the mapping later); per step the raw rows are staged and uploaded as bf16, then expanded on the
/// GPU by the `embedding` kernel (table = the staged rows, ids = 0 .. t-1), inside enqueue so graphs see fixed buffers.
/// bf16 -> f32 is exact: bit-identical to the device table. `ATSE_HOST_EMBED_FAST=0` keeps the old f32 host path.
struct HostEmbedFast {
    table: Vec<u8>,
    /// Attempt 2: reused host staging (no per-step allocation), filled before the step's first synchronous upload.
    stage: RefCell<Vec<u8>>,
    rows: DeviceBuffer,
    iota: DeviceBuffer,
    iota_h: Vec<i32>,
}

fn host_embed_fast() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_HOST_EMBED_FAST").map_or(true, |v| v != "0"))
}

struct SpecBufs {
    /// int8 activations of up to 8 tokens (sized for the residual-activation layout as well: 2 x).
    q: DeviceBuffer,
    /// logits [8, vocab]
    logits: DeviceBuffer,
    /// argmax [8] i32
    argmax: DeviceBuffer,
}

/// Track 2: a draft source for [`Engine::generate_spec`]. `propose(history, k)` returns up to `k` guessed next tokens
/// after `history` (prompt + tokens generated so far); fewer (or none) is allowed.
pub trait Drafter {
    fn propose(&mut self, history: &[u32], k: usize) -> Result<Vec<u32>>;
    /// A7: drafts come from the engine's own MTP head instead (`propose` is not called).
    fn mtp(&self) -> bool {
        false
    }
}

/// A7 (2026-12-12): drafts from the model's multi-token-prediction head (hybrid checkpoints with mtp.*). Without a
/// loaded head no drafts are made (plain decoding).
pub struct MtpDrafter;

impl Drafter for MtpDrafter {
    fn propose(&mut self, _history: &[u32], _k: usize) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }
    fn mtp(&self) -> bool {
        true
    }
}

/// Track 2.2: n-gram / prompt-lookup drafter (no model, no GPU memory). Finds the latest earlier occurrence of the
/// last `n` tokens of the history (n = max_n down to min_n) and proposes the tokens that followed it.
pub struct NgramDrafter {
    pub max_n: usize,
    pub min_n: usize,
}

impl Drafter for NgramDrafter {
    fn propose(&mut self, history: &[u32], k: usize) -> Result<Vec<u32>> {
        let len = history.len();
        for n in (self.min_n.max(1)..=self.max_n).rev() {
            if len <= n {
                continue;
            }
            let key = &history[len - n..];
            // latest earlier match that has at least one following token
            let mut s = len - n;
            while s > 0 {
                s -= 1;
                if &history[s..s + n] == key {
                    let start = s + n;
                    let end = (start + k).min(len);
                    if start < end {
                        return Ok(history[start..end].iter().copied().take_while(|&t| !is_picture(t)).collect());
                    }
                }
            }
        }
        Ok(Vec::new())
    }
}

/// Track 2.3: a second (small) engine as the drafter, e.g. Qwen3-0.6B (same tokenizer). Greedy; its KV cache is rolled
/// back with [`Engine::truncate`] to the part of the history it has already processed.
pub struct EngineDrafter<'a> {
    pub engine: &'a mut Engine,
    /// tokens of `history` the draft engine's KV cache holds (a prefix)
    synced: usize,
}

impl<'a> EngineDrafter<'a> {
    pub fn new(engine: &'a mut Engine) -> Self {
        engine.reset();
        EngineDrafter { engine, synced: 0 }
    }
}

impl Drafter for EngineDrafter<'_> {
    fn propose(&mut self, history: &[u32], k: usize) -> Result<Vec<u32>> {
        if k == 0 || history.is_empty() {
            return Ok(Vec::new());
        }
        let e = &mut *self.engine;
        let keep = self.synced.min(history.len() - 1);
        e.truncate(keep)?;
        // feed the rest of the history (logits of its last token -> first draft)
        e.feed(&history[keep..])?;
        let mut out = Vec::with_capacity(k);
        let mut tok = e.argmax_last()?;
        out.push(tok);
        while out.len() < k {
            e.feed(&[tok])?;
            tok = e.argmax_last()?;
            out.push(tok);
        }
        self.synced = history.len();
        Ok(out)
    }
}

/// Track 2: statistics of [`Engine::generate_spec`].
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub base: GenerateStats,
    pub verify_calls: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub plain_steps: usize,
}

fn shape_err(name: &str, got: &[u64], want: &[usize]) -> RuntimeError {
    RuntimeError::Unsupported(format!("tensor '{name}' has shape {got:?}, expected {want:?}"))
}

struct Loader<'a> {
    model: &'a ShardedModel,
    ctx: &'a Context,
    fused_ok_bits: bool,
    ecsq_exec: EcsqExec,
    /// Bytes read from the mapped file since the last working-set trim (2026-12-02, GPU-only loading).
    read: std::cell::Cell<u64>,
    /// X5 (2026-12-14): [layer][expert] true = the expert stays in system RAM (see `moe_split_plan`)
    cold: Option<Vec<Vec<bool>>>,
}

/// Host staging piece of streamed tensor uploads.
const STREAM_PIECE: u64 = 64 << 20;

/// Release this process's resident pages (Windows): mapped-file pages already copied to the GPU stay in the OS file
/// cache (standby) instead of counting as this process's RAM. No-op elsewhere.
fn trim_working_set() {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32EmptyWorkingSet(process: isize) -> i32;
        }
        // SAFETY: plain Win32 calls on the current-process pseudo handle; no memory is passed.
        unsafe {
            K32EmptyWorkingSet(GetCurrentProcess());
        }
    }
}

impl Loader<'_> {
    /// Count `bytes` read from the file; trim the working set every 512 MiB.
    fn note_read(&self, bytes: u64) {
        let t = self.read.get() + bytes;
        if t >= 512 << 20 {
            trim_working_set();
            self.read.set(0);
        } else {
            self.read.set(t);
        }
    }

    /// Copy bytes `[off, off + len)` of tensor `name` as stored into `dst`, in [`STREAM_PIECE`] pieces (host memory
    /// holds one piece, not the tensor).
    fn stream_into(&self, f: &atse_storage::AtseFile, name: &str, off: u64, len: u64, dst: DView) -> Result<()> {
        let mut done = 0u64;
        while done < len {
            let n = STREAM_PIECE.min(len - done);
            let piece = f.read_range(name, off + done, n)?;
            self.ctx.upload_into(dst.slice(done, n)?, &piece)?;
            done += n;
        }
        self.note_read(len);
        Ok(())
    }

    fn entry(&self, name: &str) -> Result<(Arc<atse_storage::AtseFile>, atse_format::TensorEntry)> {
        let f = self.model.shard_of(name).ok_or_else(|| RuntimeError::Unsupported(format!("missing tensor '{name}'")))?;
        let t = f.tensor(name).unwrap().clone();
        Ok((f.clone(), t))
    }

    fn has(&self, name: &str) -> bool {
        self.model.shard_of(name).is_some()
    }

    /// X5: an NRA matrix [n, k] kept in system RAM (device field layout) for the CPU expert kernels.
    fn host_nra(&self, name: &str, n: usize, k: usize) -> Result<crate::moe_cpu::HostNra> {
        let (f, t) = self.entry(name)?;
        if t.shape != [n as u64, k as u64] {
            return Err(shape_err(name, &t.shape, &[n, k]));
        }
        if t.encoding != Encoding::Nra {
            return Err(RuntimeError::Unsupported(format!("{name}: experts in system RAM must be NRA-encoded")));
        }
        let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
        let payload = f.tensor_data(name)?;
        self.note_read(t.raw_size);
        let nt = atse_nra::NraTensor::parse(p, &t.shape, &payload).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
        let (w, a) = nra_device_fields(&nt)?;
        if p.is_dot() && !(p.bits == 4 && self.ctx.has_moe_dot4()) {
            return Err(RuntimeError::Unsupported(format!("{name}: experts in the dot trellis take 4 bits and a CUDA backend with moe_dot4")));
        }
        crate::moe_cpu::HostNra::with_dot(&w, &a, n, k, p.kind as u8, p.bits, p.group as usize, p.is_dot())
            .map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))
    }

    /// Q6d: an expert matrix in system RAM: NRA, or symmetric 6-bit (Q3: or 5-bit) with groups of 128 (12-17: 64 / 32);
    /// R (12-18): or dense bf16.
    fn host_mat(&self, name: &str, n: usize, k: usize) -> Result<crate::moe_cpu::HostMat> {
        let (f, t) = self.entry(name)?;
        if t.encoding == Encoding::Dense {
            // R (12-18): bf16 experts (the lossless files); other float types are converted to bf16
            if t.shape != [n as u64, k as u64] {
                return Err(shape_err(name, &t.shape, &[n, k]));
            }
            let data = f.dense_data(name)?;
            self.note_read(t.raw_size);
            let bytes = if t.dtype == DType::BF16 {
                data.to_vec()
            } else {
                let v = to_f32(t.dtype, &data).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
                from_f32(DType::BF16, &v).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?
            };
            return crate::moe_cpu::HostBf16::new(&bytes, n, k).map(crate::moe_cpu::HostMat::Bf16)
                .map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")));
        }
        if t.encoding != Encoding::Quant {
            return Ok(crate::moe_cpu::HostMat::Nra(self.host_nra(name, n, k)?));
        }
        if t.shape != [n as u64, k as u64] {
            return Err(shape_err(name, &t.shape, &[n, k]));
        }
        let p = QuantParams::decode(&t.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
        if !((p.bits == 5 || p.bits == 6) && p.symmetric && matches!(p.group_size, 32 | 64 | 128)) {
            return Err(RuntimeError::Unsupported(format!(
                "{name}: experts in system RAM take NRA or 5- / 6-bit symmetric matrices with groups of 32, 64 or 128")));
        }
        let mut payload = f.tensor_data(name)?;
        self.note_read(t.raw_size);
        if p.sub6 {   // 12-19: two-level scales -> one f16 per group, as the kernels read them
            payload = p.expand_sub6(&t.shape, &payload).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?.into();
        }
        crate::moe_cpu::HostQ6::with_levels(&payload, n, k, p.bits, p.group_size as usize, p.uneven).map(crate::moe_cpu::HostMat::Q6)
            .map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))
    }

    /// Dense float tensor as f32 values (dequantizing / converting as needed).
    fn f32_values(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (f, t) = self.entry(name)?;
        if atse_core::checked_numel(&t.shape) != Some(len as u64) {
            return Err(shape_err(name, &t.shape, &[len]));
        }
        let data = f.dense_data(name)?;
        to_f32(t.dtype, &data).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))
    }

    fn norm(&self, name: &str, len: usize) -> Result<DeviceBuffer> {
        Ok(self.ctx.upload_f32(&self.f32_values(name, len)?)?)
    }

    /// Zero-centered RMSNorm weight (hybrid): uploaded as `1 + w`, the factor the reference applies.
    fn norm_plus1(&self, name: &str, len: usize) -> Result<DeviceBuffer> {
        let v: Vec<f32> = self.f32_values(name, len)?.iter().map(|w| 1.0 + w).collect();
        Ok(self.ctx.upload_f32(&v)?)
    }

    /// Dense weight as bf16 bytes on the device.
    fn bf16_matrix(&self, name: &str, n: usize, k: usize) -> Result<DeviceBuffer> {
        let (f, t) = self.entry(name)?;
        if t.shape != [n as u64, k as u64] {
            return Err(shape_err(name, &t.shape, &[n, k]));
        }
        if t.dtype == DType::BF16 && t.encoding == Encoding::Dense {
            let buf = self.ctx.alloc((n * k * 2) as u64)?;
            self.stream_into(&f, name, 0, (n * k * 2) as u64, buf.view())?;
            return Ok(buf);
        }
        let data = f.dense_data(name)?;
        self.note_read(t.raw_size);
        if t.dtype == DType::BF16 {
            return Ok(self.ctx.upload(&data)?);
        }
        let v = to_f32(t.dtype, &data).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
        Ok(self.ctx.upload(&from_f32(DType::BF16, &v).unwrap())?)
    }

    fn linear(&self, name: &str, n: usize, k: usize) -> Result<Linear> {
        let mut l = self.fused(&[(name, n)], k)?;
        l.q8_ok = !q8_skipped(name);
        l.res_on = q8_res_role(name);
        l.mmq_res_on = mmq_res_role(name) && !l.table_exact;
        l.mmq_actres_on = mmq_actres_role(name);
        Ok(l)
    }

    /// Projections sharing an input: fused into one matrix when they use the
    /// same encoding and parameters (faster decode), otherwise loaded
    /// separately (e.g. mixed-precision plans that quantize q and v differently).
    fn projection(&self, parts: &[(&str, usize)], k: usize) -> Result<Vec<Linear>> {
        let keys = parts
            .iter()
            .map(|(n, _)| self.entry(n).map(|(_, t)| (t.encoding, t.encoding_params)))
            .collect::<Result<Vec<_>>>()?;
        // VQ tensors each carry their own codebook, so they cannot be fused.
        if keys.windows(2).all(|w| w[0] == w[1]) && keys[0].0 != Encoding::Vq && keys[0].0 != Encoding::Nra {
            let mut l = self.fused(parts, k)?;
            l.q8_ok = !parts.iter().any(|(n, _)| q8_skipped(n));
            l.res_on = parts.iter().all(|(n, _)| q8_res_role(n));
            l.mmq_res_on = parts.iter().all(|(n, _)| mmq_res_role(n)) && !l.table_exact;
            l.mmq_actres_on = parts.iter().all(|(n, _)| mmq_actres_role(n));
            Ok(vec![l])
        } else {
            parts.iter().map(|&(name, n)| self.linear(name, n, k)).collect()
        }
    }

    /// Load projections sharing input width `k` as one row-concatenated
    /// matrix. All parts must use the same encoding (and quantization
    /// parameters); otherwise they are loaded separately by the caller.
    fn fused(&self, parts: &[(&str, usize)], k: usize) -> Result<Linear> {
        let mut entries = Vec::new();
        for &(name, n) in parts {
            let (f, t) = self.entry(name)?;
            if t.shape != [n as u64, k as u64] {
                return Err(shape_err(name, &t.shape, &[n, k]));
            }
            entries.push((name, n, f, t));
        }
        let n_total: usize = parts.iter().map(|p| p.1).sum();
        let first = &entries[0].3;
        let same = entries.iter().all(|e| e.3.encoding == first.encoding && e.3.encoding_params == first.encoding_params);
        if !same {
            return Err(RuntimeError::Unsupported("fused projections with different encodings".into()));
        }
        let part_rows = parts.iter().map(|p| p.1).collect();
        match first.encoding {
            Encoding::Vq => {
                if entries.len() != 1 {
                    return Err(RuntimeError::Unsupported("VQ tensors cannot be fused".into()));
                }
                let (name, n, f, t) = &entries[0];
                let p = atse_format::VqParams::decode(&t.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                let q = atse_cuda::VqSpec { dim: p.dim as usize, index_bits: p.index_bits, group: p.group as usize, stages: p.stages as usize };
                let fused_ok = self.fused_ok_bits && Context::vq_gemv_supported(k, q);
                let payload = f.tensor_data(name)?;
                Ok(Linear {
                    w: Weights::Vq { p: self.ctx.upload(&payload)?, q, fused_ok },
                    n: *n,
                    k,
                    parts: part_rows,
                    q8_ok: true,
                    res_on: true,
                    mmq_res_on: true, mmq_actres_on: true, table_exact: false,
                })
            }
            Encoding::Nra => {
                if entries.len() != 1 {
                    return Err(RuntimeError::Unsupported("NRA tensors cannot be fused".into()));
                }
                let (name, n, f, t) = &entries[0];
                let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                let payload = f.tensor_data(name)?;
                self.note_read(t.raw_size);
                let nt = atse_nra::NraTensor::parse(p, &t.shape, &payload)
                    .map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
                if let atse_nra::Fields::Ecsq { delta, r, c, offsets, streams, il } = &nt.fields {
                    let tbl = match il {
                        // v8 table + the packed table of the v9 fused kernels
                        Some((m, slots)) => Some(self.ctx.upload(&Context::ecsq_il_packed_table(&m.freq, &m.cum, slots))?),
                        None => None,
                    };
                    use atse_nra::ls16;
                    let mut aux: Vec<f32> = r.iter().map(|&u| ls16::decode(u)).collect();
                    aux.extend(c.iter().map(|&u| ls16::decode(u)));
                    aux.push(ls16::decode(*delta));
                    let off: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
                    // padded to a multiple of 4 bytes + 4: the v9 kernels read aligned words
                    let mut st = streams.clone();
                    st.resize(streams.len().div_ceil(4) * 4 + 4, 0);
                    let (streams, offsets) = (self.ctx.upload(&st)?, self.ctx.upload(&off)?);
                    let rb = p.row_block as usize;
                    let cache = if self.ecsq_exec == EcsqExec::Cached {
                        // decode once on the GPU; validated like every per-use decode
                        let q = self.ctx.alloc((n * k) as u64)?;
                        let err = self.ctx.upload_i32(&[0])?;
                        let nb = n.div_ceil(rb);
                        let e = Some(err.view());
                        match &tbl {
                            Some(t) => self.ctx.ecsq_il_decode_i8(streams.view(), offsets.view(), t.view(), q.view(), *n, k, rb, 0, nb, e)?,
                            None => self.ctx.ecsq_decode_i8(streams.view(), offsets.view(), q.view(), *n, k, rb, 0, nb, e)?,
                        }
                        if self.ctx.download_i32(err.view(), 1)?[0] != 0 {
                            return Err(RuntimeError::Unsupported(format!("{name}: invalid ECSQ stream")));
                        }
                        Some(q)
                    } else {
                        None
                    };
                    return Ok(Linear {
                        w: Weights::Ecsq {
                            streams,
                            offsets,
                            aux: self.ctx.upload(&aux.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?,
                            rb,
                            tbl,
                            cache,
                        },
                        n: *n,
                        k,
                        parts: part_rows,
                        q8_ok: true,
                    res_on: true,
                    mmq_res_on: true, mmq_actres_on: true, table_exact: false,
                    });
                }
                let q = atse_cuda::NraSpec::of_file(p.kind as u8, p.bits, p.group as usize, p.is_dot());
                if !Context::nra_supported(k, q) {
                    return Err(RuntimeError::Unsupported(format!(
                        "{name}: NRA kind '{}' is not executed on the GPU in spec v0.1 (use the CPU path, atse_nra::arith)",
                        p.kind.name()
                    )));
                }
                let (mut words, aux) = nra_device_fields(&nt)?;
                let mut q = q;
                if q.kind == atse_cuda::KIND_DOT && q.bits == 5 {
                    words = atse_cuda::nra_b5_planar(&words, *n, k);   // the only layout the trellis kernels read
                }
                if b5_planar() && decode_q8() && q.bits == 5 && (q.kind == 1 || q.kind == 2) && k.is_multiple_of(128)
                    && !parts.iter().any(|(nm, _)| q8_skipped(nm))
                {
                    // Gen 1 (opt-in): lossless planar relayout for the q8 b5 kernel (GPU-only kinds 9 / 10)
                    words = atse_cuda::nra_b5_planar(&words, *n, k);
                    q.kind += 8;
                }
                Ok(Linear {
                    w: Weights::Nra { words: self.ctx.upload(&words)?, aux: self.ctx.upload(&aux)?, q },
                    n: *n,
                    k,
                    parts: part_rows,
                    q8_ok: true,
                    res_on: true,
                    mmq_res_on: true, mmq_actres_on: true, table_exact: nra_table_int8_exact(&nt),
                })
            }
            Encoding::Dense => {
                // Upload each part straight into its row range (no host-side concatenation).
                let buf = self.ctx.alloc((n_total * k * 2) as u64)?;
                let mut row = 0;
                for (name, n, f, t) in &entries {
                    let dst = buf.view().slice((row * k * 2) as u64, (n * k * 2) as u64)?;
                    if t.dtype == DType::BF16 {
                        self.stream_into(f, name, 0, (n * k * 2) as u64, dst)?;
                    } else {
                        let data = f.dense_data(name)?;
                        let v = to_f32(t.dtype, &data).map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
                        self.ctx.upload_into(dst, &from_f32(DType::BF16, &v).unwrap())?;
                    }
                    row += n;
                }
                Ok(Linear { w: Weights::Bf16(buf), n: n_total, k, parts: part_rows, q8_ok: true, res_on: true, mmq_res_on: true, mmq_actres_on: true, table_exact: false })
            }
            Encoding::Quant => {
                let stored = QuantParams::decode(&first.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                // 12-19: two-level scales stay as stored where the MoE kernels read them, else one f16 per group
                let keep = entries.iter().all(|e| keep_sub6(&self.ctx, &e.0, &stored));
                if stored.uneven && !self.ctx.has_moe_uneven5() {
                    return Err(RuntimeError::Unsupported(format!("{}: 5-bit weights with uneven levels need a newer CUDA library", entries[0].0)));
                }
                let p = if keep { stored.clone() } else { stored.plain() };
                let group = if p.group_size == 0 { k } else { p.group_size as usize };
                // Q4b: 6-bit codes go 16 to 3 words through the GEMV
                let per_word = match p.bits { 8 => 4, 6 => 16, _ => 8 };
                // Q3: 5-bit (experts only) has no dense GEMV: the MoE kernels read it through the expert table
                let fused_ok = self.fused_ok_bits && p.bits != 5 && !keep && k.is_multiple_of(8) && group.is_multiple_of(per_word);
                // The fused payload is [codes of all parts][scales of all parts][mins of all parts];
                // upload each part's sections directly to their offsets.
                let total = p.layout(&[n_total as u64, k as u64]).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                let buf = self.ctx.alloc(total.total)?;
                let (mut q_off, mut s_off, mut m_off) = (0u64, total.q_bytes, total.q_bytes + total.scale_bytes);
                for (name, n, f, _) in &entries {
                    let l = p.layout(&[*n as u64, k as u64]).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                    if stored.sub6 && !keep {   // 12-19: two-level scales expanded on the host
                        let x = stored.expand_sub6(&[*n as u64, k as u64], &f.tensor_data(name)?)
                            .map_err(|e| RuntimeError::Unsupported(format!("{name}: {e}")))?;
                        self.ctx.upload_into(buf.view().slice(q_off, l.q_bytes)?, &x[..l.q_bytes as usize])?;
                        self.ctx.upload_into(buf.view().slice(s_off, l.scale_bytes)?, &x[l.q_bytes as usize..])?;
                        q_off += l.q_bytes;
                        s_off += l.scale_bytes;
                        continue;
                    }
                    // the stored payload is [codes][scales][mins]: each section streamed to its offset
                    self.stream_into(f, name, 0, l.q_bytes, buf.view().slice(q_off, l.q_bytes)?)?;
                    self.stream_into(f, name, l.q_bytes, l.scale_bytes, buf.view().slice(s_off, l.scale_bytes)?)?;
                    if l.min_bytes > 0 {
                        self.stream_into(f, name, l.q_bytes + l.scale_bytes, l.min_bytes, buf.view().slice(m_off, l.min_bytes)?)?;
                    }
                    q_off += l.q_bytes;
                    s_off += l.scale_bytes;
                    m_off += l.min_bytes;
                }
                Ok(Linear {
                    w: Weights::Quant { p: buf, group, bits: p.bits, sym: p.symmetric, fused_ok, sub6: p.sub6, uneven: p.uneven },
                    n: n_total,
                    k,
                    parts: part_rows,
                    q8_ok: true,
                    res_on: true,
                    mmq_res_on: true, mmq_actres_on: true, table_exact: false,
                })
            }
        }
    }
}

fn v(buf: &DeviceBuffer, bytes: usize) -> Result<DView> {
    Ok(buf.view().slice(0, bytes as u64)?)
}

impl Engine {
    /// Load a model (`.atse` file, shard manifest or directory) onto a GPU.
    pub fn load(path: &Path, mut opts: EngineOptions) -> Result<Engine> {
        let t0 = Instant::now();
        let model = Arc::new(ShardedModel::open(path)?);
        if opts.verify {
            model.verify()?;
        }
        let cfg_name = "atse.file/config.json";
        let cfg_bytes = model
            .shard_of(cfg_name)
            .ok_or_else(|| RuntimeError::Unsupported("model has no embedded config.json".into()))?
            .tensor_data(cfg_name)?;
        let mut c = ModelConfig::from_json(std::str::from_utf8(&cfg_bytes).map_err(|_| RuntimeError::Unsupported("config.json not UTF-8".into()))?)?;
        // host routing (one logits copy per layer) cannot be replayed from a graph; device routing (X2) can: graphs come
        // back on below when every MoE layer has its device table
        let graphs_asked = opts.cuda_graphs;
        if c.moe.is_some() {
            opts.cuda_graphs = false;
        }
        if opts.max_tokens == 0 || opts.prefill_chunk == 0 {
            return Err(RuntimeError::Input("max_tokens and prefill_chunk must be > 0".into()));
        }
        let cuda = Cuda::load()?;
        let ctx = cuda.context(opts.device)?;
        // M1 (2026-12-16): overflow GPU for a split MoE file's cold experts (option, else ATSE_MOE_PEER=<device>)
        let peer_dev = opts.moe_peer_device
            .or_else(|| std::env::var("ATSE_MOE_PEER").ok().and_then(|v| v.trim().parse::<i32>().ok()))
            .filter(|&d| d >= 0 && d != opts.device);
        let peer_ctx: Option<Context> = match peer_dev {
            Some(d) if c.moe.is_some() => match cuda.context(d) {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!("[atse] MoE overflow GPU {d} not usable ({e}): cold experts stay on the CPU");
                    None
                }
            },
            _ => None,
        };
        let mut peer_sel: Option<Vec<Vec<bool>>> = None;
        let mut ld = Loader { model: &model, ctx: &ctx, fused_ok_bits: true, ecsq_exec: opts.ecsq_exec, read: Default::default(), cold: None };
        let mut stage_min_t: Option<usize> = None;
        let mut one_arena = false;      // 12-29: see the small-card check below
        let mut cold_rank: Vec<(usize, usize)> = Vec::new();
        let (h, d, qd, kvd, i) = (c.hidden, c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.intermediate);
        // 2026-11-29 defaults (kvc8_env / prefill_tc_env): explicit switches win; unset = on where supported
        let kv8_env = std::env::var("ATSE_KV8").is_ok_and(|v| v.starts_with('1'));
        let kvc8_ok = opts.kv_half && d == 128 && !kv8_env && kv_fq()?.is_none() && !decode_anq()
            && c.kv_heads > 0 && c.heads % c.kv_heads == 0 && [1, 2, 4, 8].contains(&(c.heads / c.kv_heads))
            && ctx.has_kvc8() && ctx.has_kvc8_qkr();
        // Hybrid (head_dim 256) has its own 8-bit cache (kernels/hybrid.cu, 2026-12-05). Like kvc8: ATSE_KVC8=1 / 0
        // forces it, unset = on from KVC8_AUTO_MIN when the kernels are there (2026-12-05 tests: ppl -0.09% on a 4B hybrid model,
        // -0.01% on a 27B one, on 6K tokens of natural text, greedy 128/128, KV -34..-39%, decode equal or faster; the 27B b4
        // reaches 12K at the default margin). The generic kvc8 path below stays off for it.
        let hyb_mode = if c.arch == Arch::Hybrid {
            let m = match hyb_kv_env()? {
                Some(m) => m,
                // ATSE_KVC8=1 / 0 kept as before for hybrid
                None => match kvc8_env() {
                    Some(true) => HybKv::Kv8,
                    Some(false) => HybKv::F16,
                    None => hyb_kv_default(opts.max_tokens, d == 256 && ctx.has_hyb_kv8() && (c.hyper.is_none() || ctx.has_hc_kv8())),
                },
            };
            if let HybKv::Packed(kb, vb) = m {
                if d != 256 || !ctx.has_hyb_kvq() || ctx.hyb_kvq_bytes(c.kv_heads, opts.max_tokens, kb, vb).is_none() {
                    return Err(RuntimeError::Unsupported(format!(
                        "ATSE_HYB_KV=k{kb}v{vb}: needs head_dim 256, a supported combination (k8v8 k8v4 k4v4 k4v2 k2v2) \
                         and the hyb_kvq kernels (rebuild atse_cuda)")));
                }
            }
            Some(m)
        } else {
            None
        };
        let hyb_kv8 = hyb_mode == Some(HybKv::Kv8);
        let hyb_kvq = match hyb_mode { Some(HybKv::Packed(kb, vb)) => Some((kb, vb)), _ => None };
        let kvc8_on = c.arch != Arch::Hybrid && kvc8_env().unwrap_or(kvc8_ok && opts.max_tokens >= KVC8_AUTO_MIN);
        let kvc8_vbits: u32 = if kvc8_on && kvc8_v4_env() { 4 } else { 8 };
        if kvc8_on {
            if kvc8_vbits == 4 && !ctx.has_kvc8_v4() {
                return Err(RuntimeError::Unsupported("ATSE_KVC8_V=4: the CUDA backend has no atse_cuda_kvc8_v_bits (rebuild atse_cuda)".into()));
            }
            ctx.kvc8_v_bits(kvc8_vbits)?;   // also resets 8 after an earlier 4-bit engine in this process
        }
        // bytes of one layer's V buffer (kvc8: 8-bit V = the K size, as before; 4-bit V smaller)
        let kv_v_bytes = |kv: u64| if kvc8_on { Context::kvc8_v_bytes(c.kv_heads, opts.max_tokens, d, kvc8_vbits) } else { kv };
        // bytes of one full-attention layer's K and V buffers
        let layer_kv = || -> (u64, u64) {
            if let Some((kb, vb)) = hyb_kvq {
                ctx.hyb_kvq_bytes(c.kv_heads, opts.max_tokens, kb, vb).expect("checked at the mode choice")
            } else if hyb_kv8 {
                (Context::hyb_kv8_k_bytes(c.kv_heads, opts.max_tokens), Context::hyb_kv8_v_bytes(c.kv_heads, opts.max_tokens))
            } else {
                let k = if kvc8_on {
                    Context::kvc8_bytes(c.kv_heads, opts.max_tokens, d)
                } else {
                    Context::kv_cache_bytes(c.kv_heads, opts.max_tokens, d, opts.kv_half)
                };
                (k, kv_v_bytes(k))
            }
        };
        let attn_tc = prefill_tc_env().unwrap_or(opts.kv_half && d == 128 && !kv8_env && ctx.has_attention_flash_tc());

        // Hybrid checkpoints of the multimodal wrapper keep the text model under model.language_model.
        let pfx = if ld.has("model.language_model.embed_tokens.weight") { "model.language_model." } else { "model." };
        let embed_name_s = format!("{pfx}embed_tokens.weight");
        let embed_name = embed_name_s.as_str();
        let tied = !ld.has("lm_head.weight");
        let hyb = c.arch == Arch::Hybrid;
        if hyb {
            let why = if c.hyper.is_some() && (!ctx.has_hc() || d != 256
                || !(hyb_mode == Some(HybKv::F16) || hyb_mode == Some(HybKv::Kv8) && ctx.has_hc_kv8())) {
                Some("hyper-connection models need a CUDA backend built 2026-12-24 or later, head_dim 256 and the f16 or 8-bit cache")
            } else if !ctx.has_hyb() || !ctx.has_embed_quant() {
                Some("the CUDA backend has no hybrid kernels (rebuild atse_cuda)")
            } else if !opts.kv_half {
                Some("hybrid models need the half KV cache")
            } else if hyb_kv8 && (d != 256 || !ctx.has_hyb_kv8()) {
                Some("ATSE_KVC8=1 with hybrid models: needs head_dim 256 and the hyb_kv8 kernels (rebuild atse_cuda)")
            } else if kvc8_on || attn_tc || kv8_env {
                Some("hybrid models (head_dim 256) do not run with ATSE_PREFILL_ATTN=tc or ATSE_KV8")
            } else if (opts.rope_yarn.is_some() || c.rope_yarn.is_some()) && !ctx.has_hyb_kvq() {
                Some("hybrid models with YaRN need a CUDA backend built 2026-12-09 or later (rebuild atse_cuda)")
            } else if kv_fq()?.is_some() || decode_anq() {
                Some("hybrid models: ATSE_KV_FQ and ATSE_DECODE_ANQ are not implemented")
            } else {
                None
            };
            if let Some(w) = why {
                return Err(RuntimeError::Unsupported(w.into()));
            }
        }
        // a quantized (RTN) input embedding stays quantized on the GPU (embed_quant kernel) instead of a bf16 copy
        let embed_quantized = !tied && ld.entry(embed_name).is_ok_and(|(_, t)| {
            t.encoding == Encoding::Quant
                && QuantParams::decode(&t.encoding_params).is_ok_and(|p| (p.bits == 4 || p.bits == 8) && p.group_size > 0
                    // 12-27: 6 bits for a table that stays in system RAM
                    || p.bits == 6 && p.symmetric && !p.sub6 && !p.uneven && opts.embedding_on_host && ctx.has_embed_quant6()
                        && p.group_size > 0 && h % 16 == 0 && h % p.group_size as usize == 0)
        }) && ctx.has_embed_quant();
        // 12-26: a tied table stored in 6 or 8 bits stays packed: one buffer, read by row (input) and as the output matrix
        let tied_packed = tied && hyb && tied_packed_env() && ld.entry(embed_name).is_ok_and(|(_, t)| {
            t.encoding == Encoding::Quant && t.shape == [c.vocab as u64, h as u64]
                && QuantParams::decode(&t.encoding_params).is_ok_and(|p| p.symmetric && !p.sub6 && !p.uneven
                    && p.group_size >= 16 && p.group_size % 16 == 0 && h % 64 == 0 && h % p.group_size as usize == 0
                    && (p.bits == 8 && ctx.has_embed_quant() || p.bits == 6 && ctx.has_embed_quant6()))
        });
        // X6 (2026-12-14): the hybrid MoE's MTP layer has a routed MLP (loaded with load_mlp, always on the GPU)
        let mtp_fc = if c.hyper.is_some() { "mtp.fc_embedding.weight" } else { "mtp.fc.weight" };
        let mtp_on = hyb && ld.has(mtp_fc) && mtp_env()
            && (c.moe.is_none() || ld.has("mtp.layers.0.mlp.gate.weight"));
        // 12-19: a MoE file larger than the free GPU memory is split anyway: its quantized input embedding stays in
        // system RAM (one row per token is read), the room goes to experts. ATSE_MOE_HOST_EMBED=0 keeps it on the GPU.
        if hyb && c.moe.is_some() && embed_quantized && !opts.embedding_on_host
            && std::env::var("ATSE_MOE_HOST_EMBED").map_or(true, |v| v.trim() != "0")
            && std::fs::metadata(path).is_ok_and(|md| ctx.mem_info().is_ok_and(|f| md.len() > f.0)) {
            opts.embedding_on_host = true;
        }
        // 12-25: a dense hybrid model whose matrices all have a prompt kernel: small conversion and scores scratch (ATSE_WORK_LEAN=0: off)
        let lean = hyb && std::env::var("ATSE_WORK_LEAN").map_or(true, |v| v.trim() != "0") && c.moe.is_none() && c.hyper.is_none() && prefill_mmq() && model.tensor_names().into_iter()
            .filter(|n| n.contains(".layers.") && !n.starts_with("atse.file/") && !n.starts_with("model.visual."))
            .all(|n| ld.entry(n).is_ok_and(|(_, t)| match t.encoding {
                Encoding::Dense => true,
                Encoding::Nra => atse_format::NraParams::decode(&t.encoding_params).is_ok_and(|p| ctx.nra_mmq_supported(
                    *t.shape.last().unwrap_or(&0) as usize,
                    atse_cuda::NraSpec::of_file(p.kind as u8, p.bits, p.group as usize, p.is_dot()))),
                _ => false,
            }));
        let mut share = if hyb && work_share_env() && hyb_kvq.is_none()
            && c.moe.as_ref().map_or(true, |m| m.softmax && moe_dev_env() && ctx.has_moe_dev()) {
            // a dense model: only when it saves memory (small ones have small dequant tiles of their own)
            WorkShare::plan(&ctx, &c, &opts, mtp_on, lean, lean && hyb_kv8).filter(|s| c.moe.is_some() || s.total < s.apart)
        } else {
            None
        };
        // 12-26: a full card: the f16 copy of one cache layer (only prompt steps use it) shares the memory of the per-token
        // draft states (only the time from a verify step to its settling), 27B at 32K: ~100 MiB
        let mut copy_in_snap = false;
        let shared_snap = |c: &ModelConfig, mt: usize| c.hybrid.as_ref().map_or(0, |hy| tok_snap_bytes(c, hy).1
            .max(2 * Context::pool_round(Context::kv_cache_bytes(c.kv_heads, hyper::copy_ctx(c, mt), c.head_dim, true))));
        // One exact arena for every large persistent buffer (weights, KV cache):
        // separate cudaMallocs are rounded to 2 MiB each by the driver.
        {
            let host_embed = opts.embedding_on_host && !tied;
            // Hybrid checkpoints carry a vision encoder and an MTP head the text engine never loads
            let unused = |n: &str| hyb && (n.starts_with("model.visual.") || (n.starts_with("mtp.") && !mtp_on)
                || n.contains(".ple.ple_embedding."));
            let mut need = 0u64;
            // X5: routed experts' arena bytes [layer][expert], placed by moe_split_plan below
            let mut exp_bytes: Vec<Vec<u64>> = c.moe.as_ref().map_or(Vec::new(), |m| vec![vec![0; m.experts]; c.layers]);
            for name in model.tensor_names() {
                if name.starts_with("atse.file/") || (host_embed && name == embed_name) || unused(name) {
                    continue;
                }
                let (_, t) = ld.entry(name)?;
                // per device buffer: the arena takes requests of >= 256 KiB (an NRA tensor is words + aux)
                let b = match t.encoding {
                    Encoding::Dense => Context::arena_part(atse_core::checked_numel(&t.shape).unwrap_or(0) * 2),
                    Encoding::Nra => nra_device_bytes(&t).unwrap_or_else(|| Context::arena_part(t.raw_size)),
                    // two-level scales take the plain layout's bytes in memory (unless the MoE kernels read them as stored)
                    Encoding::Quant => Context::arena_part(QuantParams::decode(&t.encoding_params).ok()
                        .filter(|p| p.sub6 && !keep_sub6(&ctx, name, p))
                        .and_then(|p| p.plain().layout(&t.shape).ok()).map_or(t.raw_size, |l| l.total)),
                    _ => Context::arena_part(t.raw_size),
                };
                match expert_of(name).filter(|&(l, e)| l < exp_bytes.len() && e < exp_bytes[l].len()) {
                    Some((l, e)) => exp_bytes[l][e] += b,
                    None => need += b,
                }
            }
            // ATSE_KVC8=1 (2026-11-29 fix): reserve the kvc8 buffers' size, not the f16 cache's
            let (kv, kvv) = layer_kv();
            for b in [kv, kvv] {
                if b >= Context::ARENA_MIN {
                    // a KV cache only for full-attention layers (all of them except in hybrid)
                    let full = c.hybrid.as_ref().map_or(c.layers, |hy| hy.full.iter().filter(|&&f| f).count());
                    need += full as u64 * Context::pool_round(b);
                }
            }
            // T1 (2026-12-16): a file with an MTP head drafts; its per-token snapshot buffers (280 + 26 MiB on the 35B)
            // are reserved here and allocated right after the load, so the split plan leaves room for them (12-15:
            // allocated lazily, they ran out of memory at 32K context on the split file)
            if mtp_on && spec_snap_env() && ctx.has_hyb_snap() {
                if let Some(hy) = c.hybrid.as_ref() {
                    let (cb, sb) = tok_snap_bytes(&c, hy);
                    need += Context::pool_round(cb) + Context::pool_round(sb);
                }
            }
            // 12-28: a small card, on which nothing but the staging arenas and the work buffers would fit: smaller prompt pieces, so
            // that Windows moves none of it to system RAM (6 GB with 1.2 GB used by the desktop: 1,024). MOE_WORK: work buffers,
            // graphs and runtime outside `need` and the arenas, measured on the 35B at pieces of 1,024, 2,048 and 4,096.
            // 12-29: two staging arenas do not fit even at the smallest pieces (6 GB card, 1.5 GB used by the desktop: 282 MiB over):
            // one arena, copied without overlap (prompts slower, 4K 670 -> 480 tok/s, but inside the card)
            if let (Some(m), true, Ok(free)) = (c.moe.as_ref(), share.is_some() && moe_stage_env() && ctx.has_side_copy(), ctx.mem_free_now()) {
                let layer = exp_bytes.iter().map(|l| l.iter().sum::<u64>()).max().unwrap_or(0) + 1536 * m.experts as u64;
                let free = free.saturating_sub(std::env::var("ATSE_VRAM_RESERVE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 20);
                let asked = opts.prefill_chunk;
                // 12-31: room for a prompt read layer by layer, where that pays (layer_pays), lent to experts between prompts
                if let Some(y) = &c.hyper {
                    let words = |n: usize| (n.min(opts.max_tokens) * (y.streams * c.hidden + c.hidden + y.streams) * 4) as u64;
                    let fixed = need + 2 * layer + moe_work(asked);
                    let all: u64 = exp_bytes.iter().flatten().sum();
                    let auto = if !layer_pays(all.saturating_sub(free.saturating_sub(fixed)), exp_bytes.len(), asked) { 0 }
                        else if fixed + words(LAYER_WORDS) <= free { words(LAYER_WORDS) } else { words(4096) };
                    need += layer_keep_env().unwrap_or(auto);
                }
                while opts.prefill_chunk > 512 && need + 2 * layer + moe_work(opts.prefill_chunk) > free {
                    // 4,096 3,072 2,048 1,536 1,024 768 512
                    let t = opts.prefill_chunk;
                    opts.prefill_chunk = if t.is_power_of_two() { t / 4 * 3 } else { t / 3 * 2 }.max(512);
                }
                // the estimate of the work buffers fell 300-440 MiB short at 6 GB with two arenas (peaks 6,426-6,583 MiB, 12-29):
                // ATSE_MOE_ARENA_ROOM_MIB more room for this choice only (8 GB and more have GBs to spare, so they keep two). One arena
                // is taken even when the estimate says it does not fit either: it is the smaller of the two (5,970 MiB at 6 GB)
                let ar = std::env::var("ATSE_MOE_ARENA_ROOM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(448) << 20;
                if moe_trace() {
                    eprintln!("[moe plan] need {} + arenas 2 x {} + work {} + room {} MiB against {} free (pieces {})", need >> 20, layer >> 20,
                              moe_work(opts.prefill_chunk) >> 20, ar >> 20, free >> 20, opts.prefill_chunk);
                }
                if need + 2 * layer + moe_work(opts.prefill_chunk) + ar > free
                    && std::env::var("ATSE_MOE_ONE_ARENA").map_or(true, |v| v.trim() != "0") {
                    one_arena = true;
                    eprintln!("[atse] MoE split: two staging arenas do not fit next to the work buffers: one");
                    // 12-31: the pieces were cut for two arenas; with one, the other's memory goes to larger pieces (each piece copies
                    // the experts once: 6 GB card, 4K prompt in 8 pieces of 512 = 630 tok/s). ATSE_MOE_ONE_ROOM_MIB: room kept in
                    // this choice; ATSE_MOE_ONE_REPICK=0: as before
                    if std::env::var("ATSE_MOE_ONE_REPICK").map_or(true, |v| v.trim() != "0") {
                        let room = std::env::var("ATSE_MOE_ONE_ROOM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20;
                        let mut t = asked;
                        // the work estimate is ~600 MiB above what one arena took (6 GB, pieces of 1,024: 5,450 of 5,790 MiB without
                        // the lent experts): 128 MiB of that are used, so that a few MiB of the desktop do not halve the pieces
                        while t > opts.prefill_chunk && need + layer + moe_work(t) + room > free + (128 << 20) {
                            t = if t.is_power_of_two() { t / 4 * 3 } else { t / 3 * 2 }.max(512);
                        }
                        opts.prefill_chunk = opts.prefill_chunk.max(t);
                        if moe_trace() {
                            eprintln!("[moe plan] one arena: need {} + {} + work {} + room {} MiB against {} free: pieces {}", need >> 20, layer >> 20,
                                      moe_work(opts.prefill_chunk) >> 20, room >> 20, free >> 20, opts.prefill_chunk);
                        }
                    }
                }
                if opts.prefill_chunk < asked {
                    share = WorkShare::plan(&ctx, &c, &opts, mtp_on, lean, lean && hyb_kv8);
                    eprintln!("[atse] MoE split: prompt pieces of {} tokens instead of {asked}, so that the work buffers fit", opts.prefill_chunk);
                }
            }
            {
                let margin: u64 = std::env::var("ATSE_VRAM_MARGIN_MIB").ok().and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(768) << 20;
                // S6 (2026-12-15): a file with an MTP head drafts (speculative decoding): its verify buffers, state
                // save, draft head and verify segment graphs come at the first speculative steps (the per-token
                // snapshots are in `need` since T1; ATSE_MTP_MEM=1 prints what the rest takes: trim this from that)
                let margin = margin + if mtp_on { 448 << 20 } else { 0 };
                let margin = margin + c.hyper.as_ref().map_or(0, |y| {
                    let all = hyper::extra_bytes(&c, y, opts.prefill_chunk, opts.max_tokens);
                    let shared = |t: usize| hyper::HcShared::plan(&c, y, t, opts.max_tokens).bytes();
                    // shared: `apart` below gives back the parts at PLAN_CHUNK, larger ones are counted in `total`
                    if share.is_some() { all - shared(opts.prefill_chunk) + shared(opts.prefill_chunk.min(PLAN_CHUNK)) } else { all }
                });
                // 12-19: expert scratch of the larger prompt pieces, and room the caller needs after the load (the server:
                // the caches of --parallel users); both only move experts to system RAM, the load check stays the same
                let margin = margin + c.moe.as_ref().filter(|_| ctx.has_moe_dev()).map_or(0, |m| {
                    let s = |t: usize| ctx.moe_b4_scratch(t.min(opts.prefill_chunk.min(PLAN_CHUNK)), m.top_k, c.hidden, m.inter).unwrap_or(0);
                    s(moe_piece(&ctx)).saturating_sub(s(MOE_PREFILL_PIECE))
                }) + (std::env::var("ATSE_VRAM_RESERVE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 20);
                // 12-19: what the shared work block and the small draft logits no longer take of the allowance
                // 12-20: the saving at the chunk the allowance was measured at; what a larger chunk needs on top is added
                // (before, its larger "saving" put more experts on the card: 8,192 overfilled it, ~650 tok/s)
                let base = share.as_ref().and_then(|_| WorkShare::plan(&ctx, &c,
                    &EngineOptions { prefill_chunk: opts.prefill_chunk.min(PLAN_CHUNK), ..opts.clone() }, mtp_on, lean, lean && hyb_kv8));
                let margin = margin + share.as_ref().zip(base.as_ref()).zip(c.moe.as_ref()).map_or(0, |((s, b), m)| {
                    let vd = c.hybrid.as_ref().map_or(0, |hy| hy.v_heads * hy.v_dim).max(c.heads * c.head_dim);
                    // Work / MoeWork rows outside the shared block: x xn o mx mo, attn, g u, router logits + top-k; xb
                    let row = 4 * (5 * c.hidden + vd + 2 * m.shared_inter + m.experts + 2 * m.top_k + 8)
                        + 9 * c.hidden.max(vd).max(m.shared_inter) / 4;
                    s.total.saturating_sub(b.total) + (opts.prefill_chunk.saturating_sub(PLAN_CHUNK) * row) as u64
                });
                let margin = margin.saturating_sub(base.as_ref().map_or(0, |s| s.apart.saturating_sub(s.total)
                    + if mtp_on { ((MAX_BATCH - MTP_LOGIT_ROWS) * c.vocab * 4) as u64 } else { 0 }));
                // room kept free past the allowance: with a card filled to ~16,000 of 16,303 MiB (desktop included) Windows
                // moved part of the engine's memory to system RAM in 2 of 3 server starts and every speed halved
                let margin = margin + if share.is_some() {
                    std::env::var("ATSE_VRAM_ROOM_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(300) << 20
                } else { 0 };
                if mtp_mem_env() {
                    let mb = |x: u64| x >> 20;
                    if let Some(sh) = &share {
                        let few = EngineOptions { prefill_chunk: MOE_DEV_MAX, ..opts.clone() };
                        let idle = WorkShare::plan(&ctx, &c, &few, mtp_on, lean, lean && hyb_kv8).map_or(Vec::new(), |x| sh.idle(&x));
                        eprintln!("[atse] shared block at {} words: {:?}; unused by answers: {:?} MiB", opts.prefill_chunk,
                                  sh.parts.iter().map(|p| (p.0, mb(p.1), mb(p.2))).collect::<Vec<_>>(),
                                  idle.iter().map(|p| (mb(p.0), mb(p.1))).collect::<Vec<_>>());
                    }
                    eprintln!("[atse] memory plan: weights and caches outside the experts {} MiB, work allowance {} MiB (shared block {} MiB, apart {} MiB; stream buffers {} MiB)",
                              mb(need), mb(margin), mb(share.as_ref().map_or(0, |s| s.total)), mb(share.as_ref().map_or(0, |s| s.apart)),
                              mb(c.hyper.as_ref().map_or(0, |y| hyper::extra_bytes(&c, y, opts.prefill_chunk, opts.max_tokens))));
                }
                let split_ok = c.moe.as_ref().is_some_and(|m| m.softmax) && moe_dev_env() && ctx.has_moe_cold_skip();
                // X5c: the host-to-GPU copy bandwidth decides whether prompt chunks stage cold experts (measured before
                // the free memory is read; its test buffer goes back to the driver)
                let stage = if split_ok && moe_stage_env() && ctx.has_side_copy() {
                    let bw = h2d_bandwidth(&ctx).ok().map(|bw| (bw, opts.prefill_chunk));
                    let _ = ctx.pool_trim();
                    bw
                } else {
                    None
                };
                // 12-29: a split counts other programs too. Without one nothing changes: a model that fits whole by CUDA's
                // number still loads whole
                let whole = ctx.mem_info().ok().map(|f| f.0);
                let all: u64 = exp_bytes.iter().flatten().sum();
                let free = if split_ok && whole.is_some_and(|f| need + all + margin > f) { ctx.mem_free_now().ok() } else { whole };
                // M1: the overflow GPU's room for experts (its free memory less a reserve for its context, expert
                // tables and decode scratch; ATSE_MOE_PEER_MARGIN_MIB, default 384)
                let peer_budget = if split_ok { peer_ctx.as_ref().and_then(|p| p.mem_info().ok()) } else { None }.map(|(f, _)| {
                    let pm = std::env::var("ATSE_MOE_PEER_MARGIN_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(384) << 20;
                    f.saturating_sub(pm)
                });
                let (hot, cold, smt, psel, rank) = moe_split_plan(&c, path, &exp_bytes, need, free, margin, split_ok, stage,
                                                            peer_budget)?;
                stage_min_t = smt;
                cold_rank = rank;
                need += hot;
                ld.cold = cold;
                peer_sel = psel;
            }
            if need > 0 {
                // GPU memory only: refuse to start when the weights, caches and an allowance for the work buffers and
                // the CUDA runtime do not fit in free VRAM. On Windows the driver would otherwise place the overflow in
                // shared system memory and every step would run several times slower (measured 2026-12-02: a 27B model
                // at 14.6 GiB ran 17.5 instead of 31.9 tok/s on a 16 GB card).
                // 12-24: a dense hybrid model that fills the card: smaller prompt pieces instead of work buffers that Windows
                // moves to system RAM (27B at 8K with drafts: 650-720 MiB moved, drafts 53-73 instead of 71-106 tok/s; the
                // prompt speed of 512 and 2,048 tokens is the same there)
                if c.moe.is_none() && share.is_some() {
                    if let Ok((free, _)) = ctx.mem_info() {
                        let room = std::env::var("ATSE_VRAM_ROOM_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(300) << 20;
                        while opts.prefill_chunk > 512 && share.as_ref()
                            .is_some_and(|s| need + s.dense_need(&c, &opts, mtp_on) + room > free) {
                            opts.prefill_chunk = (opts.prefill_chunk / 2).max(512);
                            share = WorkShare::plan(&ctx, &c, &opts, mtp_on, lean, lean && hyb_kv8);
                        }
                        // still too full: states for 3 drafts per step instead of 7 (27B: ~300 MiB; longer lookup drafts save
                        // the state before the step instead)
                        if mtp_on && spec_snap_env() && ctx.has_hyb_snap() && tok_snap_n(&c) > 3 && share.as_ref()
                            .is_some_and(|s| need + s.dense_need(&c, &opts, mtp_on) + room > free) {
                            let size = |c: &ModelConfig| c.hybrid.as_ref().map_or(0, |hy| {
                                let (cb, sb) = tok_snap_bytes(c, hy);
                                Context::pool_round(cb) + Context::pool_round(sb)
                            });
                            let before = size(&c);
                            c.tok_snap = 3;
                            need -= before - size(&c);
                        }
                        if mtp_on && lean && hyb_kv8 && spec_snap_env() && ctx.has_hyb_snap() && snap_share_env()
                            && (std::env::var("ATSE_SNAP_SHARE").is_ok_and(|v| v.trim() == "2")
                                || share.as_ref().is_some_and(|s| need + s.dense_need(&c, &opts, mtp_on) + room > free))
                        {
                            let own = c.hybrid.as_ref().map_or(0, |hy| Context::pool_round(tok_snap_bytes(&c, hy).1));
                            let more = Context::pool_round(shared_snap(&c, opts.max_tokens)) - own;
                            let s2 = WorkShare::plan(&ctx, &c, &opts, mtp_on, lean, false);
                            if s2.as_ref().zip(share.as_ref()).is_some_and(|(a, b)| a.total + more < b.total) {
                                copy_in_snap = true;
                                need += more;
                                share = s2;
                            }
                        }
                        // last step: prompt pieces of 384 / 256 tokens
                        while opts.prefill_chunk > 256 && opts.prefill_chunk <= 512 && share.as_ref()
                            .is_some_and(|s| need + s.dense_need(&c, &opts, mtp_on) + room > free) {
                            opts.prefill_chunk = (opts.prefill_chunk - 128).max(256);
                            share = WorkShare::plan(&ctx, &c, &opts, mtp_on, lean, lean && hyb_kv8 && !copy_in_snap);
                        }
                    }
                }
                if let Ok((free, _total)) = ctx.mem_info() {
                    // 12-24: a dense model with the shared block knows what it needs on top; others keep the 768 MiB allowance
                    let margin: u64 = match (std::env::var("ATSE_VRAM_MARGIN_MIB").ok().and_then(|v| v.parse::<u64>().ok()), &share) {
                        (Some(m), _) => m << 20,
                        (None, Some(s)) if c.moe.is_none() => s.dense_need(&c, &opts, mtp_on)
                            + (std::env::var("ATSE_VRAM_ROOM_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(300) << 20),
                        _ => 768 << 20,
                    };
                    let overflow = false;
                    if need + margin > free && !overflow {
                        return Err(RuntimeError::Unsupported(format!(
                            "not enough GPU memory: weights + KV cache need {:.0} MiB plus ~{:.0} MiB for work buffers,                              {:.0} MiB are free; lower max_tokens (context) or use a smaller model / format                              (ATSE does not spill to system RAM; ATSE_VRAM_MARGIN_MIB adjusts the allowance)",
                            need as f64 / 1048576.0, margin as f64 / 1048576.0, free as f64 / 1048576.0
                        )));
                    }
                }
                ctx.pool_reserve(need)?;
            }
        }
        let (embed, host_embed) = if embed_quantized || tied_packed {
            (None, None)
        } else if opts.embedding_on_host && !tied {
            let (_, t) = ld.entry(embed_name)?;
            if t.shape != [c.vocab as u64, h as u64] || t.encoding != Encoding::Dense {
                return Err(RuntimeError::Unsupported("host embedding needs a dense [vocab, hidden] table".into()));
            }
            (None, Some((model.clone(), embed_name.to_owned(), t.dtype)))
        } else {
            (Some(ld.bf16_matrix(embed_name, c.vocab, h)?), None)
        };
        let host_fast = match &host_embed {
            Some((_, name, DType::BF16)) if host_embed_fast() => {
                let (f, _) = ld.entry(name)?;
                let table = f.dense_data(name)?.into_owned();
                let cap = opts.prefill_chunk.max(8);
                let iota_h: Vec<i32> = (0..cap as i32).collect();
                Some(HostEmbedFast {
                    table,
                    stage: RefCell::new(Vec::with_capacity(cap * h * 2)),
                    rows: ctx.alloc((cap * h * 2) as u64)?,
                    iota: ctx.upload_i32(&iota_h)?,
                    iota_h,
                })
            }
            _ => None,
        };
        let final_norm = if c.hyper.is_some() { ctx.alloc(4)? } else if hyb { ld.norm_plus1(&format!("{pfx}norm.weight"), h)? } else { ld.norm(&format!("{pfx}norm.weight"), h)? };
        let host_embed_q = if embed_quantized && opts.embedding_on_host {
            let (f, t) = ld.entry(embed_name)?;
            let p = QuantParams::decode(&t.encoding_params).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
            let l = p.layout(&[c.vocab as u64, h as u64]).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
            let payload = f.read_range(embed_name, 0, l.total)?.into_owned();
            Some(HostEmbedQ {
                payload,
                q_bytes: l.q_bytes as usize,
                scale_bytes: l.scale_bytes as usize,
                k: h,
                group: if p.group_size == 0 { h } else { p.group_size as usize },
                bits: p.bits as u32,
                sym: p.symmetric,
            })
        } else {
            None
        };
        let embed_q = if embed_quantized && host_embed_q.is_none() { Some(ld.linear(embed_name, c.vocab, h)?) } else { None };
        let head = if ld.has("lm_head.weight") {
            Some(ld.linear("lm_head.weight", c.vocab, h)?)
        } else if tied_packed {
            Some(ld.linear(embed_name, c.vocab, h)?)
        } else if c.tie_embeddings {
            None
        } else {
            return Err(RuntimeError::Unsupported("no lm_head.weight and embeddings are not tied".into()));
        };

        let kv_elems = c.kv_heads * opts.max_tokens * d;
        let mut layers = Vec::with_capacity(c.layers);
        let qr = if hyb { 2 * qd } else { qd };
        for l in 0..c.layers {
            let p = |s: &str| format!("{pfx}layers.{l}.{s}");
            // hyper-connection models normalize in their stream mixers: no layer norms in the file
            let ln = |name: &str| if c.hyper.is_some() { Ok(ctx.alloc(4)?) } else if hyb { ld.norm_plus1(name, h) } else { ld.norm(name, h) };
            let nrm = |name: &str, len: usize| if hyb { ld.norm_plus1(name, len) } else { ld.norm(name, len) };
            let hc = match &c.hyper {
                Some(y) => Some(Box::new(hyper::HcLayer::load(&ld, &c, y, &format!("{pfx}layers.{l}."),
                    c.hybrid.as_ref().is_some_and(|hy| hy.full[l]), opts.max_tokens)?)),
                None => None,
            };
            let (gate_up, down, moe) = load_mlp(&ld, &c, &format!("{pfx}layers.{l}."), l)?;
            if let Some(hy) = c.hybrid.as_ref().filter(|hy| !hy.full[l]) {
                // Hybrid linear-attention layer: out_proj plays the role of o_proj
                let (kd, vd) = (hy.k_heads * hy.k_dim, hy.v_heads * hy.v_dim);
                let cc = 2 * kd + vd;
                let conv = ld.f32_values(&p("linear_attn.conv1d.weight"), cc * 4)?;
                layers.push(Layer {
                    ln1: ln(&p("input_layernorm.weight"))?,
                    ln2: ln(&p("post_attention_layernorm.weight"))?,
                    q_norm: None,
                    k_norm: None,
                    qkv: Vec::new(),
                    o: ld.linear(&p("linear_attn.out_proj.weight"), h, vd)?,
                    gate_up,
                    down,
                    kc: ctx.alloc(4)?,
                    vc: ctx.alloc(4)?,
                    lin: Some(LinLayer {
                        qkv: ld.linear(&p("linear_attn.in_proj_qkv.weight"), cc, h)?,
                        z: ld.linear(&p("linear_attn.in_proj_z.weight"), vd, h)?,
                        b: ld.linear(&p("linear_attn.in_proj_b.weight"), hy.v_heads, h)?,
                        a: ld.linear(&p("linear_attn.in_proj_a.weight"), hy.v_heads, h)?,
                        conv: ctx.upload_f32(&conv)?,
                        a_log: ld.norm(&p("linear_attn.A_log"), hy.v_heads)?,
                        dt_bias: ld.norm(&p("linear_attn.dt_bias"), hy.v_heads)?,
                        norm: ld.norm(&p("linear_attn.norm.weight"), hy.v_dim)?,
                        conv_state: ctx.alloc((3 * cc * 4) as u64)?,
                        state: ctx.alloc(Context::hyb_state_bytes(hy.v_heads, hy.v_dim))?,
                    }),
                    bias: None,
                    moe,
                    hc,
                });
                continue;
            }
            let qk_norm = c.arch == Arch::Qwen3 || hyb;
            // Track 1.3: with ATSE_KV8=1 (half cache) int8 codes + per-row f32 scales
            let (kv_buf, kv_vbuf) = layer_kv();
            let kc = ctx.alloc(kv_buf)?;
            let vc = ctx.alloc(kv_vbuf)?;
            let bias = if c.attn_bias {
                Some([ld.norm(&p("self_attn.q_proj.bias"), qd)?, ld.norm(&p("self_attn.k_proj.bias"), kvd)?,
                      ld.norm(&p("self_attn.v_proj.bias"), kvd)?])
            } else {
                None
            };

            layers.push(Layer {
                ln1: ln(&p("input_layernorm.weight"))?,
                ln2: ln(&p("post_attention_layernorm.weight"))?,
                q_norm: if qk_norm { Some(nrm(&p("self_attn.q_norm.weight"), d)?) } else { None },
                k_norm: if qk_norm { Some(nrm(&p("self_attn.k_norm.weight"), d)?) } else { None },
                qkv: ld.projection(&[(&p("self_attn.q_proj.weight"), qr), (&p("self_attn.k_proj.weight"), kvd), (&p("self_attn.v_proj.weight"), kvd)], h)?,
                o: ld.linear(&p("self_attn.o_proj.weight"), h, qd)?,
                gate_up,
                down,
                kc,
                vc,
                lin: None,
                bias,
                moe,
                hc,
            });
        }

        // A7: the MTP head (hybrid checkpoints that carry one; ATSE_MTP=0 leaves it out)
        let mtp_parts = if mtp_on {
            let p = |s: &str| format!("mtp.layers.0.{s}");
            let (kv_buf, kv_vbuf) = layer_kv();
            let (gate_up, down, moe) = if c.moe.is_some() {
                load_mlp(&ld, &c, "mtp.layers.0.", c.layers)?
            } else {
                (ld.projection(&[(&p("mlp.gate_proj.weight"), i), (&p("mlp.up_proj.weight"), i)], h)?,
                 ld.linear(&p("mlp.down_proj.weight"), h, i)?, None)
            };
            let layer = Layer {
                ln1: if c.hyper.is_some() { ctx.alloc(4)? } else { ld.norm_plus1(&p("input_layernorm.weight"), h)? },
                ln2: if c.hyper.is_some() { ctx.alloc(4)? } else { ld.norm_plus1(&p("post_attention_layernorm.weight"), h)? },
                q_norm: Some(ld.norm_plus1(&p("self_attn.q_norm.weight"), d)?),
                k_norm: Some(ld.norm_plus1(&p("self_attn.k_norm.weight"), d)?),
                qkv: ld.projection(&[(&p("self_attn.q_proj.weight"), qr), (&p("self_attn.k_proj.weight"), kvd),
                                     (&p("self_attn.v_proj.weight"), kvd)], h)?,
                o: ld.linear(&p("self_attn.o_proj.weight"), h, qd)?,
                gate_up,
                down,
                kc: ctx.alloc(kv_buf)?,
                vc: ctx.alloc(kv_vbuf)?,
                lin: None,
                bias: None,
                moe,
                hc: match &c.hyper {
                    Some(y) => Some(Box::new(hyper::HcLayer::load(&ld, &c, y, "mtp.layers.0.", true, opts.max_tokens)?)),
                    None => None,
                },
            };
            ctx.memset(layer.kc.view(), 0)?;
            ctx.memset(layer.vc.view(), 0)?;
            let (hw, norm) = match &c.hyper {
                Some(y) => (y.streams * h, ctx.alloc(4)?),
                None => (h, ld.norm_plus1("mtp.norm.weight", h)?),
            };
            Some((ld.linear(mtp_fc, h, if c.hyper.is_some() { h } else { 2 * h })?,
                  ld.norm_plus1("mtp.pre_fc_norm_embedding.weight", h)?,
                  ld.norm_plus1("mtp.pre_fc_norm_hidden.weight", hw)?, layer, norm))
        } else {
            None
        };
        let mut hyper = match &c.hyper {
            Some(y) => Some(hyper::Hyper::load(&ld, &model, path, &c, y, pfx, opts.prefill_chunk, opts.max_tokens, share.is_some())?),
            None => None,
        };
        let t = opts.prefill_chunk;
        let f = |n: usize| ctx.alloc((n * 4) as u64);
        // A7: the MTP fc reads [2 hidden] rows
        let widest = h.max(qd).max(i).max(if mtp_parts.is_some() { 2 * h } else { 0 })
            .max(c.hyper.as_ref().map_or(0, |y| y.streams * h));
        // VRAM plan step 1: read at every load (not cached), so one process can compare tile sizes
        let mlp_tile = mlp_tile_env().filter(|&tt| tt < t);
        let mt = mlp_tile.unwrap_or(t);   // tokens the MLP buffers hold
        let mut max_quant = 0usize;
        let (mut ecsq_need, mut ecsq_k) = (0usize, 0usize);
        let mut nra_k = 0usize;
        let mut weight_bytes = embed.as_ref().map_or(0, DeviceBuffer::bytes) + final_norm.bytes()
            + head.as_ref().map_or(0, Linear::bytes) + embed_q.as_ref().map_or(0, Linear::bytes);
        for l in layers.iter().chain(mtp_parts.as_ref().map(|m| &m.3)) {
            let mut lin_extra: Vec<&Linear> = l.lin.as_ref().map(|x| x.linears().to_vec()).unwrap_or_default();
            lin_extra.extend(l.hc.iter().flat_map(|x| x.linears()));
            if let Some(m) = &l.moe {
                lin_extra.push(&m.router);
                for e in &m.experts {
                    match e {
                        ExpertW::Gpu(e) => {
                            lin_extra.extend(e.gate_up.iter());
                            lin_extra.push(&e.down);
                        }
                        ExpertW::Host(hx) => {
                            // X5: staged to the GPU for prefill: same scratch as a device expert
                            for (n, k) in [(hx.0.g.n(), hx.0.g.k()), (hx.0.u.n(), hx.0.u.k()), (hx.0.d.n(), hx.0.d.k())] {
                                max_quant = max_quant.max(n * k);
                                nra_k = nra_k.max(k);
                            }
                        }
                    }
                }
            }
            if let Some(b) = &l.bias {
                weight_bytes += b.iter().map(DeviceBuffer::bytes).sum::<u64>();
            }
            if let Some(x) = &l.lin {
                weight_bytes += x.conv.bytes() + x.a_log.bytes() + x.dt_bias.bytes() + x.norm.bytes();
            }
            for lin in l.qkv.iter().chain(&l.gate_up).chain([&l.o, &l.down]).chain(lin_extra) {
                weight_bytes += lin.bytes();
                if matches!(lin.w, Weights::Quant { .. } | Weights::Vq { .. } | Weights::Nra { .. } | Weights::Ecsq { .. }) {
                    max_quant = max_quant.max(lin.n * lin.k);
                }
                // activation scratch of the q8 decode GEMVs (NRA, and RTN int4 / int8 with ATSE_DECODE=q8)
                if matches!(lin.w, Weights::Nra { .. } | Weights::Quant { .. }) {
                    nra_k = nra_k.max(lin.k);
                }
                if let Weights::Ecsq { rb, tbl, cache, .. } = &lin.w {
                    let fused = matches!(opts.ecsq_exec, EcsqExec::Fused | EcsqExec::FusedRows)
                        && tbl.is_some()
                        && opts.fused_max_m <= 4;
                    if cache.is_none() && !fused {
                        ecsq_need = ecsq_need.max(2 * rb * lin.k);
                        ecsq_k = ecsq_k.max(lin.k);
                    }
                }
            }
            weight_bytes += l.ln1.bytes() + l.ln2.bytes();
        }
        let mtp_hc = match (&c.hyper, &mtp_parts) {
            (Some(y), Some(_)) => Some(hyper::HcMtp::load(&ld, &c, y)?),
            _ => None,
        };
        for lin in hyper.iter().flat_map(|x| x.linears()).chain(mtp_hc.iter().flat_map(|x| x.linears())) {
            weight_bytes += lin.bytes();
            max_quant = max_quant.max(if matches!(lin.w, Weights::Bf16(_)) { 0 } else { lin.n * lin.k });
            nra_k = nra_k.max(lin.k);
        }
        for lin in head.iter().chain(mtp_parts.as_ref().map(|m| &m.0)) {
            if matches!(lin.w, Weights::Quant { .. } | Weights::Vq { .. } | Weights::Nra { .. } | Weights::Ecsq { .. }) {
                max_quant = max_quant.max(lin.n * lin.k);
            }
            if matches!(lin.w, Weights::Nra { .. } | Weights::Quant { .. }) && lin.k <= 2 * h && mtp_parts.is_some() {
                nra_k = nra_k.max(lin.k);
            }
        }
        let score_tile = opts.dequant_scratch_bytes.max(4 << 20);
        if lean {
            opts.dequant_scratch_bytes = lean_deq(&opts, h);
        }
        let hyb_tc = lean && hyb_attn_tc_on(&ctx, &c);
        let block = match &share {
            Some(s) => {
                opts.attention_block = opts.attention_block.min(share_attn_block(&c));
                Some(std::sync::Arc::new(ctx.alloc(s.total)?))
            }
            None => None,
        };
        if let (Some(y), Some(s), Some(b)) = (hyper.as_mut(), &share, &block) {
            y.place(|name| s.get(b, name))?;
        }
        // a part of the shared block, or a buffer of its own
        let sh = |name: &str, n: usize| -> Result<DeviceBuffer> {
            match (&share, &block) {
                (Some(s), Some(b)) => {
                    let p = s.get(b, name)?;
                    if p.bytes() < (n * 4) as u64 {
                        return Err(RuntimeError::Unsupported(format!("shared work block: {name} planned too small")));
                    }
                    Ok(p)
                }
                _ => Ok(f(n)?),
            }
        };
        let snap_states = match c.hybrid.as_ref().filter(|_| copy_in_snap) {
            Some(_) => Some(std::sync::Arc::new(ctx.alloc(shared_snap(&c, opts.max_tokens))?)),
            None => None,
        };
        let kv_copy_in_mlp = hyb_kv8 && lean && block.is_none()
            && Context::kv_cache_bytes(c.kv_heads, hyper::copy_ctx(&c, opts.max_tokens), d, true) <= (mt * i * 4) as u64;
        let work = Work {
            x: f(t * h)?,
            xn: f(t * h)?,
            // bf16 copies (2 bytes per element) or the MMQ activation scratch (2.25 with ATSE_MMQ_ACTRES)
            // with ATSE_MLP_TILE only the MLP's down input (width i) is limited to the tile; q / k / v / o inputs stay t
            xb: ctx.alloc(if mlp_tile.is_some() {
                let hq = h.max(qd);
                ((t * hq * 2) as u64).max(Context::nra_mmq_scratch_bytes(t, hq))
                    .max((mt * i * 2) as u64).max(Context::nra_mmq_scratch_bytes(mt, i))
            } else {
                ((t * widest * 2) as u64).max(Context::nra_mmq_scratch_bytes(t, widest))
            })?,
            q: sh("q", t * qr)?,
            k: sh("k", t * kvd)?,
            v: sh("v", t * kvd)?,
            // Hybrid linear layers write their value_dim-wide output here too
            attn: f(t * qd.max(c.hybrid.as_ref().map_or(0, |hy| hy.v_heads * hy.v_dim)))?,
            o: f(t * h)?,
            g: if c.moe.is_none() { sh("g", mt * i)? } else { f(mt * i)? },
            u: if c.moe.is_none() { sh("u", mt * i)? } else { f(mt * i)? },
            qkv1: f(qr + 2 * kvd)?,
            gu1: f(2 * i)?,
            ids: f(t)?,
            pos: f(t)?,
            // 2026-11-30 (step H): with tc prefill every multi-token attention skips this scratch; single-token
            // steps (decode, verify, split partials) need one query's worth: heads x (2 n_ctx + 256) floats
            // packed hybrid cache: only the decode kernel's split partials (prompt attention needs no scratch)
            scores: if block.is_some() { sh("scores", 0)? } else { ctx.alloc(match hyb_kvq {
                Some(_) if !hyb_kvq_ref() => ctx.hyb_kvq_decode_scratch_bytes(c.heads, hyb_kvq_nsplit(opts.max_tokens))
                    .ok_or_else(|| RuntimeError::Unsupported("hyb_kvq: no decode scratch size".into()))?,
                _ => Context::attention_scratch_bytes(if attn_tc { 1 } else if hyb_tc { 2 } else { t.min(opts.attention_block.max(1)) }, c.heads, d, hyper::plain_ctx(&c, opts.max_tokens))
                    .max(if hyb_tc { ctx.hyb_attn_decode_scratch_bytes(c.heads, opts.max_tokens).unwrap_or(0) } else { 0 }),
            })? },
            deq: if max_quant > 0 && block.is_some() { Some(sh("deq", 0)?) } else if max_quant > 0 { Some(ctx.alloc((max_quant * 2).min(opts.dequant_scratch_bytes.max(4096)) as u64)?) } else { None },
            ytile: if max_quant * 2 > opts.dequant_scratch_bytes.max(4096) && block.is_some() {
                Some(sh("ytile", 0)?)
            } else if max_quant * 2 > opts.dequant_scratch_bytes.max(4096) {
                Some(ctx.alloc(opts.dequant_scratch_bytes.max(4096) as u64)?)
            } else {
                None
            },
            logits: f(c.vocab)?,
            argmax: f(1)?,
            // int8 ECSQ state tile: a dequant tile's rows (+2 row blocks) or at least 2 row blocks
            ecsq_q: if ecsq_need > 0 {
                let deq_rows = (max_quant * 2).min(opts.dequant_scratch_bytes.max(4096)) / (2 * ecsq_k.max(1));
                Some(ctx.alloc((deq_rows * ecsq_k + ecsq_need).max(ecsq_need) as u64)?)
            } else {
                None
            },
            ecsq_err: f(1)?,
            nra_xc: if nra_k > 0 { Some(f(nra_k)?) } else { None },
            fp8: match (prefill_fp8(), ctx.fp8_scratch_bytes(t, widest, FP8_TILE_ROWS)) {
                (true, Some(b)) => Some(ctx.alloc(b)?),
                _ => None,
            },
            // 2026-11-30: not needed when every multi-token step runs the tc kernel on the packed cache
            kvc8_deq: if kvc8_on && opts.kv_half && d == 128
                && (!attn_tc || !tc_kvc8_direct() || kvc8_vbits != 8 || !ctx.has_attention_flash_tc_kvc8()) {
                let b = (c.kv_heads * opts.max_tokens * d * 2) as u64;
                Some((ctx.alloc(b)?, ctx.alloc(b)?))
            } else if kv_copy_in_mlp {
                None
            } else if let Some(ss) = &snap_states {
                let b = Context::kv_cache_bytes(c.kv_heads, hyper::copy_ctx(&c, opts.max_tokens), d, true);
                Some((DeviceBuffer::part(ss, 0, b)?, DeviceBuffer::part(ss, Context::pool_round(b), b)?))
            } else if hyb_kv8 && lean && block.is_some() {
                Some((sh("kvk", 0)?, sh("kvv", 0)?))
            } else if hyb_kv8 || (hyb_kvq.is_some() && hyb_kvq_ref()) {
                // Hybrid 8-bit cache: prompt steps attend over an f16 copy of one layer (as the generic kvc8 path)
                let b = Context::kv_cache_bytes(c.kv_heads, hyper::copy_ctx(&c, opts.max_tokens), d, true);
                Some((ctx.alloc(b)?, ctx.alloc(b)?))
            } else {
                None
            },
            kv_copy_in_mlp,
            moe: match &c.moe {
                Some(m) => Some(MoeWork {
                    mx: f(t * h)?,
                    mo: f(t * h)?,
                    logits: f(t * m.experts)?,
                    glog: f(t)?,
                    sg: f(t)?,
                    dev_scratch: if moe_dev_env() && ctx.has_moe_dev() && layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.dev.is_some())) {
                        let cap = if moe_dev_prefill() { moe_piece(&ctx) } else { MOE_DEV_MAX };
                        let b = ctx.moe_b4_scratch(t.min(cap), m.top_k, h, m.inter)?;
                        Some(if block.is_some() { sh("moe", b.div_ceil(4) as usize)? } else { ctx.alloc(b)? })
                    } else {
                        None
                    },
                    idx: f(t * (m.top_k + 1))?,
                    w: f(t * (m.top_k + 1))?,
                }),
                None => None,
            },
        };
        // YaRN: the per-pair inverse frequencies go to the context once; every rope launch (and graph) reads them
        let rope_table = match opts.rope_yarn.clone().or_else(|| c.rope_yarn.clone()) {
            Some(y) => {
                y.check()?;
                if d % 2 != 0 {
                    return Err(RuntimeError::Unsupported("yarn RoPE with an odd head_dim".into()));
                }
                if !ctx.has_rope_freqs() {
                    return Err(RuntimeError::Unsupported(
                        "yarn RoPE: the CUDA backend has no atse_cuda_set_rope_freqs (rebuild atse_cuda)".into(),
                    ));
                }
                // Hybrid: partial rotary, the table covers the rot_dim rotated dims (transformers: dim = head_dim *
                // partial_rotary_factor); its kernel takes the table when its half is rot_dim / 2
                let rd = if hyb || c.rot_dim != d { c.rot_dim } else { d };
                let (tab, ms) = y.table(rd, c.rope_theta as f64);
                let buf = ctx.alloc((tab.len() * 4) as u64)?;
                buf.upload(&tab.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                ctx.set_rope_freqs(Some(buf.view()), rd / 2, ms)?;
                Some((buf, y, ms))
            }
            None => None,
        };
        if kvc8_on {
            let bad = !opts.kv_half || d != 128 || std::env::var("ATSE_KV8").is_ok_and(|v| v.starts_with('1'))
                || kv_fq()?.is_some() || decode_anq() || ![1, 2, 4, 8].contains(&(c.heads / c.kv_heads));
            if bad {
                return Err(RuntimeError::Unsupported(format!(
                    "ATSE_KVC8=1: needs the half cache, head_dim 128 (got {d}), GQA ratio 1 / 2 / 4 / 8, and not \
                     ATSE_KV8, ATSE_KV_FQ or ATSE_DECODE_ANQ"
                )));
            }
            if !ctx.has_kvc8() || ctx.kvc8_bytes_backend(c.kv_heads, opts.max_tokens, d)? != Context::kvc8_bytes(c.kv_heads, opts.max_tokens, d) {
                return Err(RuntimeError::Unsupported("ATSE_KVC8=1: the CUDA backend has no matching atse_cuda_kvc8_* (rebuild atse_cuda)".into()));
            }
        }
        if attn_tc {
            if !opts.kv_half || std::env::var("ATSE_KV8").is_ok_and(|v| v.starts_with('1')) || d != 128 {
                return Err(RuntimeError::Unsupported(format!(
                    "ATSE_PREFILL_ATTN=tc: needs the f16 (half) cache without ATSE_KV8 and head_dim 128 (got {d})"
                )));
            }
            if !ctx.has_attention_flash_tc() {
                return Err(RuntimeError::Unsupported(
                    "ATSE_PREFILL_ATTN=tc: the CUDA backend has no atse_cuda_attention_flash_tc (rebuild atse_cuda)".into(),
                ));
            }
        }
        if let Some(q) = kv_fq()? {
            let whole = |g: usize| if g == 0 { d } else { g };
            let bad_group = match q.k {
                KvFqK::Rows { group } => d % whole(group) != 0,
                KvFqK::Channels { tokens } => tokens == 0 || tokens > opts.max_tokens,
                KvFqK::None => false,
            } || (q.v_bits > 0 && d % whole(q.v_group) != 0);
            if !opts.kv_half || std::env::var("ATSE_KV8").is_ok_and(|v| v.starts_with('1')) || bad_group || d > 1024 {
                return Err(RuntimeError::Unsupported(format!(
                    "ATSE_KV_FQ {q:?}: needs the f16 (half) cache without ATSE_KV8, groups dividing head_dim {d}, \
                     K token groups <= max_tokens"
                )));
            }
            if !ctx.has_kv_fakequant() {
                return Err(RuntimeError::Unsupported(
                    "ATSE_KV_FQ: the CUDA backend has no atse_cuda_kv_fakequant (rebuild atse_cuda)".into(),
                ));
            }
        }
        ctx.synchronize()?;
        trim_working_set();
        let (kv_k, kv_v) = layer_kv();
        let n_full = c.hybrid.as_ref().map_or(c.layers, |hy| hy.full.iter().filter(|&&f| f).count());
        let kv_bytes = n_full as u64 * (kv_k + kv_v)
            + layers.iter().filter_map(|l| l.lin.as_ref()).map(|x| x.conv_state.bytes() + x.state.bytes()).sum::<u64>();
        let hyb_work = match &c.hybrid {
            Some(hy) => {
                let (kd, vd) = (hy.k_heads * hy.k_dim, hy.v_heads * hy.v_dim);
                let cc = 2 * kd + vd;
                Some(HybWork {
                    lqkv: sh("lqkv", t * cc)?,
                    lconv: sh("lconv", t * cc)?,
                    lz: sh("lz", t * vd)?,
                    lb: sh("lb", t * hy.v_heads)?,
                    la: sh("la", t * hy.v_heads)?,
                    lgb: sh("lgb", t * 2 * hy.v_heads)?,
                    qc: sh("qc", t * qd)?,
                })
            }
            None => None,
        };
        let _ = kv_elems;
        let layer_kv_bytes: Vec<(u64, u64)> = layers.iter().map(|l| (l.kc.bytes(), l.vc.bytes())).collect();
        let max_tokens_v = opts.max_tokens;
        // A7: the MTP head embeds its tokens as the main step does (X6: the embedding may stay in system RAM)
        let mtp = match mtp_parts {
            Some((fc, pre_e, pre_h, layer, norm)) if embed.is_some() || embed_q.is_some() || host_embed.is_some()
                || host_embed_q.is_some() || tied_packed => {
                let ring = t + 8;
                let hw = c.hyper.as_ref().map_or(h, |y| y.streams * h);
                Some(Mtp { hc: mtp_hc, hw, hid_tmp: f(hw)?, fc, pre_e, pre_h, layer, norm, cat: sh("cat", t.max(MAX_BATCH) * 2 * h)?, hid: f(ring.max(MAX_BATCH) * hw)?,
                           ring, cap: opts.max_tokens, oh: f(hw)?, logits: RefCell::new(f(MTP_LOGIT_ROWS * c.vocab)?), am: f(2 * MAX_BATCH)?, tok: vec![0; ring], lo: 0, hi: 0, len: 0, track: false,
                           drafted: 0 })
            }
            _ => None,
        };
        let any_table_exact = layers.iter().any(|l| {
            l.qkv.iter().chain(l.gate_up.iter()).chain([&l.o, &l.down]).any(|x| x.table_exact)
        });
        let moe_arena = if stage_min_t.is_some() && c.moe.as_ref().is_some_and(|m| m.softmax) {
            moe_stage_build(&ctx, &mut layers, c.moe.as_ref().map_or(0, |m| m.experts), one_arena)?
        } else {
            None
        };
        // M1 (2026-12-16): the selected cold experts resident on the overflow GPU (after staging: their bytes may now
        // live in the page-locked blocks, which dev_bytes reads)
        let moe_peer = match (peer_ctx, peer_sel.as_ref(), c.moe.as_ref()) {
            (Some(pc), Some(sel), Some(mc)) if mc.softmax => {
                moe_peer_build(pc, &mut layers, sel, mc.experts, c.hidden, mc.inter, mc.top_k)?
            }
            _ => None,
        };
        let moe_stage_ring = match &moe_arena {
            Some((_, _, true)) if layers.iter().filter_map(|l| l.moe.as_ref()).any(|m| m.stab.is_some() && m.pin.is_none())
                && std::env::var("ATSE_MOE_RING").map_or(true, |v| v.trim() != "0") => ctx.pinned(2 * MOE_RING_HALF).ok(),
            _ => None,
        };
        let moe_guests = match &moe_arena {
            Some((a, max, true)) if std::env::var("ATSE_MOE_GUESTS").map_or(true, |v| v.trim() != "0") => {
                moe_guest_build(a.view(), *max, &mut layers, &cold_rank)?
            }
            _ => Vec::new(),
        };
        let moe_loan_rank: Vec<(usize, usize)> = cold_rank.iter().copied().filter(|&(l, e)| {
            layers.get(l).and_then(|x| x.moe.as_ref()).is_some_and(|m| {
                matches!(m.experts[e], ExpertW::Host(_)) && m.pin.is_some() && m.stab.is_some() && m.dev.is_some()
                    && !m.on_peer.get(e).copied().unwrap_or(false)
            })
        }).collect();
        let follow = !moe_loan_rank.is_empty() && std::env::var("ATSE_MOE_FOLLOW").map_or(true, |v| v.trim() != "0");
        let moe_prior = match c.moe.as_ref().filter(|_| follow) {
            Some(m) => moe_use_prior(path, c.layers - m.first_dense, m.experts).unwrap_or_default(),
            None => Vec::new(),
        };
        let moe_conv_buf = match c.moe.as_ref().filter(|_| !moe_prior.is_empty() && moe_arena.is_some()) {
            Some(m) => Some(ctx.alloc(((c.layers - m.first_dense) * MOE_FOLLOW_T * m.top_k * 4) as u64)?),
            None => None,
        };
        // ATSE_LAYER_READ set: as asked (tests)
        let layer_cold = std::env::var_os("ATSE_LAYER_READ").is_some() || layer_pays(layers.iter().filter_map(|l| l.moe.as_ref())
            .flat_map(|m| m.experts.iter()).map(|x| if let ExpertW::Host(hx) = x { moe_stage_bytes(&hx.0) } else { 0 }).sum(), layers.len(), opts.prefill_chunk);
        for m in layers.iter_mut().filter_map(|l| l.moe.as_mut()).filter(|m| m.n_host > 0) {
            m.loan = vec![std::cell::Cell::new(false); m.experts.len()];
            // every split layer can get guests during an answer, also one that starts without any
            if m.guest.is_empty() {
                m.guest = vec![std::cell::Cell::new(false); m.experts.len()];
            }
        }
        // X2: every MoE layer routed on the device (decode steps): CUDA graphs as asked
        let moe_dev_all = c.moe.is_some() && c.moe.as_ref().is_some_and(|m| m.softmax) && moe_dev_env() && ctx.has_moe_dev()
            && layers.iter().all(|l| l.moe.as_ref().is_none_or(|m| m.dev.is_some()))
            // X5: a step with experts in system RAM waits for the CPU in every layer: no graphs
            && layers.iter().all(|l| l.moe.as_ref().is_none_or(|m| m.n_host == 0));
        if moe_dev_all {
            opts.cuda_graphs = graphs_asked;
        }
        // 1c: split experts (every MoE layer on the device-routed path, some experts in RAM): segment graphs
        let moe_seg_graphs = graphs_asked && !moe_dev_all && c.moe.as_ref().is_some_and(|m| m.softmax) && moe_dev_env()
            && ctx.has_moe_dev() && layers.iter().all(|l| l.moe.as_ref().is_none_or(|m| m.dev.is_some()))
            && layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.n_host > 0))
            && std::env::var("ATSE_MOE_SEG_GRAPHS").map_or(true, |v| v.trim() != "0");
        let moe_hio = match c.moe.as_ref() {
            Some(mc) if layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.n_host > 0))
                && (moe_early() || std::env::var("ATSE_MOE_HOST_PINNED").is_ok_and(|v| v.trim() == "1")) => {
                let cap = MOE_HIO_T.max(moe_mix_t().min(1024));
                match (ctx.pinned(cap * (c.hidden + 2 * mc.top_k) * 4 + MIX_TAB), ctx.pinned(cap * c.hidden * 4)) {
                    (Ok(a), Ok(b)) => Some((a, b, cap)),
                    _ => None,       // no page-locked memory: the pageable copies as before
                }
            }
            _ => None,
        };
        let moe_sig = if moe_signal_env() && moe_early() && moe_hio.is_some() && ctx.has_moe_signal() && layers.len() <= SIG_LAYERS
            && layers.iter().all(|l| l.moe.as_ref().is_none_or(|m| m.peer.is_none())) { ctx.pinned(SIG_BYTES).ok() } else { None };
        let mut engine = Engine {
            score_tile,
            work_shared: share.is_some() && c.moe.is_some(),
            moe_dev_all,
            moe_stage_ring,
            moe_seg_graphs,
            moe_seg: None,
            moe_seg_verify: BTreeMap::new(),
            moe_seg_verify_off: false,
            moe_seg_rec: RefCell::new(None),
            moe_stage: RefCell::new(None),
            moe_arena,
            moe_peer,
            moe_hio,
            moe_sig,
            moe_stage_t: stage_min_t.unwrap_or(usize::MAX),
            moe_arena_held: RefCell::new((usize::MAX, Vec::new())),
            moe_arena_copy: std::cell::Cell::new([usize::MAX; 2]),
            by_layer: std::cell::Cell::new(false),
            layer_pays: layer_cold,
            layer_joined: std::cell::Cell::new(usize::MAX),
            layer_keep: None,
            layer_host: None,
            moe_guests: RefCell::new(moe_guests),
            moe_conv: RefCell::new(vec![0.0; moe_prior.len()]),
            moe_conv_step: RefCell::new((0, Vec::new())),
            moe_prior,
            moe_heat: RefCell::new(MoeShift::default()),
            moe_guess: RefCell::new(Vec::new()),
            moe_conv_buf,
            moe_conv_n: std::cell::Cell::new(0),
            moe_conv_on: std::cell::Cell::new(false),
            moe_guest_ok: std::cell::Cell::new(false),
            moe_tail: std::cell::Cell::new(false),
            moe_guest_off: std::cell::Cell::new(false),
            kv_only: std::cell::Cell::new(false),
            step_end: std::cell::Cell::new(Instant::now()),
            moe_loans: RefCell::new(Vec::new()),
            moe_mix_tab: RefCell::new(BTreeMap::new()),
            moe_loan_rank,
            moe_loan_next: std::cell::Cell::new(0),
            moe_loan_on: std::cell::Cell::new(false),
            moe_loan_lv: std::cell::Cell::new((0, 0)),
            moe_loan_tick: std::cell::Cell::new(0),
            hyb_attn_tc: hyb && hyb_attn_tc_on(&ctx, &c),
            moe_learn: (layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.n_host > 0))
                && std::env::var("ATSE_MOE_LEARN").map_or(true, |v| v != "0"))
                .then(|| c.moe.as_ref().map(|m| RefCell::new(MoeLearn::new(path, c.layers - m.first_dense, m.experts))))
                .flatten(),
            any_table_exact,
            pics: None,
            spans: Vec::new(),
            ctx,
            config: c,
            opts,
            embed,
            host_embed,
            host_embed_q,
            host_fast,
            final_norm,
            head,
            layers,
            work,
            seq_len: 0,
            kv_cap: max_tokens_v,
            hyb_caps: None,
            layer_kv_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            weight_bytes,
            kv_bytes,
            prof: None,
            decode_graph: None,
            kvc8_closed: 0,
            ring_from: 0,
            mlp_tile,
            kvc8: kvc8_on || hyb_kv8 || hyb_kvq.is_some(),
            kvc8_vbits,
            attn_tc,
            graph_error: None,
            verify: std::cell::Cell::new(false),
            verify_graphs: BTreeMap::new(),
            spec: None,
            rope_table,
            embed_q,
            tied_packed,
            hyb: hyb_work,
            snaps: Vec::new(),
            snap_free: Vec::new(),
            next_con: None,
            snap_cap: if hyb { hyb_snapshots_env() } else { 0 },
            snap_tick: 0,
            hyb_tab: None,
            hyb_tab_rows: std::cell::Cell::new(0),
            hyb_att_rows: std::cell::Cell::new(0),
            mixed_head: std::cell::Cell::new(0),
            mixed_last: RefCell::new(Vec::new()),
            draft_head: None,
            draft_ids: Vec::new(),
            draft_p: std::cell::Cell::new(1.0),
            tok_snap: None,
            snap_states,
            tok_snap_on: std::cell::Cell::new(false),
            batch_snap: std::cell::Cell::new(false),
            tok_snap_off: false,
            hyb_att_scratch: None,
            batch_graphs: BTreeMap::new(),
            batch_graphs_off: false,
            batch_moe_segs: BTreeMap::new(),
            spec_snap: None,
            batch_segs: RefCell::new(None),
            hyb_kv8,
            hyper,
            hyb_kvq,
            mtp,
            mtp_seqs: false,
            anti_loop: AntiLoop::default(),
        };
        // T1 (2026-12-16): the per-token snapshots now, from the arena the split plan reserved for them (lazily, at the
        // first speculative step, they found the memory taken; on failure verify steps save and re-run)
        if engine.mtp.is_some() {
            engine.ensure_tok_snap()?;
            engine.mtp_mem_note("after load (MTP snapshots allocated)");
        }
        if engine.hyb.is_some() {
            let cfg = String::from_utf8_lossy(&cfg_bytes);
            engine.pics = Pictures::open(&engine.ctx, &model, path, &cfg, engine.config.hidden, engine.work.pos.view(), engine.opts.prefill_chunk)
                .unwrap_or_else(|e| { eprintln!("[atse] pictures off: {e}"); None });
        }
        Ok(engine)
    }

    /// 12-24: the model can read pictures ([`Engine::add_picture`]).
    pub fn has_pictures(&self) -> bool {
        self.pics.is_some()
    }

    /// 12-24: run the picture network over a picture file (PNG, JPEG, WebP, GIF, BMP); returns the token ids that stand for it
    /// in a prompt (between the model's picture start and end tokens) and its rows down and across. Not while a step runs.
    pub fn add_picture(&mut self, file: &[u8]) -> Result<(Vec<u32>, usize, usize)> {
        let p = self.pics.as_mut().ok_or_else(|| RuntimeError::Unsupported("this model reads text only".into()))?;
        self.ctx.synchronize()?;
        p.add(&self.ctx, file)
    }

    /// The ids of a step for the embedding table (picture rows are put in after it).
    fn input_ids(&self, tokens: impl Iterator<Item = u32>) -> Vec<i32> {
        match &self.pics {
            Some(p) => p.ids(tokens),
            None => tokens.map(|x| x as i32).collect(),
        }
    }

    /// Upload the rotary positions of a step's rows: (positions, pictures of their sequence) one after the other.
    fn rope_rows<'a>(&self, segs: impl Iterator<Item = (std::ops::Range<usize>, &'a [Span])>) -> Result<()> {
        match &self.pics {
            Some(p) => {
                let mut segs = segs.peekable();
                // (only the first sequence's: the models that need them run one at a time)
                let before = segs.peek().map_or([[0; 3]; LEAD], |(r, s)| {
                    std::array::from_fn(|i| (r.start + i).checked_sub(LEAD).map_or([0; 3], |j| rope_at(s, j)))
                });
                p.rope(before, segs.flat_map(|(r, s)| r.map(move |j| rope_at(s, j))))
            }
            None => Ok(()),
        }
    }

    /// The tokens with the vocabulary's stand-in for picture rows.
    fn words<'a>(&self, tokens: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        match &self.pics {
            Some(p) if tokens.iter().any(|&t| is_picture(t)) => p.words(tokens).into(),
            _ => tokens.into(),
        }
    }

    fn pics_waiting(&self) -> bool {
        self.pics.as_ref().is_some_and(Pictures::waiting)
    }

    /// Steps with captured graphs take words only.
    fn words_only(&self, tokens: &[u32]) -> Result<()> {
        match tokens.iter().any(|&t| is_picture(t)) {
            true => Err(RuntimeError::Input("a picture can only be part of a prompt".into())),
            false => Ok(()),
        }
    }

    /// Run `f`; in profiling mode, time it on the GPU (synchronizing) and
    /// accumulate under `name`.
    fn op(&self, name: &'static str, f: impl FnOnce() -> Result<()>) -> Result<()> {
        match &self.prof {
            None => f(),
            Some(p) => {
                let mut out = Ok(());
                let ms = self.ctx.time_ms(|| {
                    out = f();
                    Ok(())
                })?;
                out?;
                *p.borrow_mut().entry(name).or_insert(0.0) += ms as f64;
                Ok(())
            }
        }
    }

    /// Measure where time goes: one prefill of `prompt` and `steps` greedy
    /// decode steps, first normally (wall clock, enqueue time), then with
    /// per-op GPU timing (each op synchronized, so op times add up to more
    /// than normal-mode wall time only when the GPU was otherwise idle).
    pub fn profile(&mut self, prompt: &[u32], steps: usize) -> Result<ProfileReport> {
        self.validate(prompt)?;
        if prompt.len() + steps + 1 > self.opts.max_tokens {
            return Err(RuntimeError::Input("prompt + steps exceeds max_tokens".into()));
        }
        let mut r = ProfileReport { prompt_tokens: prompt.len(), decode_steps: steps, ..Default::default() };
        let mut rng = 1;
        // Normal mode.
        self.reset();
        self.ctx.synchronize()?;
        let t0 = Instant::now();
        self.read_pieces(prompt)?;
        let mut tok = self.sample(true, Sampling::Greedy, &mut rng)?;
        r.prefill_wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (mut enq, t1) = (0.0, Instant::now());
        for _ in 0..steps {
            let te = Instant::now();
            self.step(&[tok], None)?;
            enq += te.elapsed().as_secs_f64();
            tok = self.sample(true, Sampling::Greedy, &mut rng)?;
        }
        r.decode_wall_ms = t1.elapsed().as_secs_f64() * 1e3 / steps.max(1) as f64;
        r.decode_enqueue_ms = enq * 1e3 / steps.max(1) as f64;
        // GPU span per step (events around the step; same graph-replay path)
        self.reset();
        self.read_pieces(prompt)?;
        let mut tok = self.sample(true, Sampling::Greedy, &mut rng)?;
        let mut gpu = 0.0f64;
        let ctx = self.ctx.clone();
        for _ in 0..steps {
            let mut res = Ok(());
            gpu += ctx.time_ms(|| {
                res = self.step(&[tok], None);
                Ok(())
            })? as f64;
            res?;
            tok = self.sample(true, Sampling::Greedy, &mut rng)?;
        }
        r.decode_gpu_ms = gpu / steps.max(1) as f64;
        // Profiling mode.
        self.reset();
        self.prof = Some(RefCell::new(BTreeMap::new()));
        let res = (|| {
            self.read_pieces(prompt)?;
            let pre = std::mem::take(&mut *self.prof.as_ref().unwrap().borrow_mut());
            let mut tok = self.sample(true, Sampling::Greedy, &mut rng)?;
            for _ in 0..steps {
                self.step(&[tok], None)?;
                tok = self.sample(true, Sampling::Greedy, &mut rng)?;
            }
            let dec = std::mem::take(&mut *self.prof.as_ref().unwrap().borrow_mut());
            Ok::<_, RuntimeError>((pre, dec))
        })();
        self.prof = None;
        let (pre, dec) = res?;
        r.prefill_ops_ms = pre.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        r.decode_ops_ms = dec.into_iter().map(|(k, v)| (k.to_owned(), v / steps.max(1) as f64)).collect();
        self.reset();
        Ok(r)
    }

    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// The 8-bit per-channel-K KV cache is on (ATSE_KVC8 / default for max_tokens >= KVC8_AUTO_MIN).
    pub fn kvc8_enabled(&self) -> bool {
        self.kvc8
    }

    /// Multi-token attention runs through the tensor-core flash kernel (ATSE_PREFILL_ATTN / default).
    pub fn prefill_tc_enabled(&self) -> bool {
        self.attn_tc
    }

    /// Tokens currently in the KV cache.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// KV-cache capacity in tokens.
    pub fn max_tokens(&self) -> usize {
        self.opts.max_tokens
    }

    /// The YaRN scaling in use and its cos / sin factor (None = unscaled RoPE).
    pub fn rope_yarn(&self) -> Option<(&Yarn, f32)> {
        self.rope_table.as_ref().map(|(_, y, ms)| (y, *ms))
    }

    /// Forget the sequence (the KV cache is overwritten from position 0).
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.kvc8_closed = 0;
        self.snaps_drop_above(0);
    }

    /// Device bytes one more sequence needs (KV caches + recurrent state, without snapshots).
    pub fn seq_bytes(&self) -> u64 {
        self.layers
            .iter()
            .zip(&self.layer_kv_bytes)
            .map(|(l, (kb, vb))| kb + vb + l.lin.as_ref().map_or(0, |x| x.conv_state.bytes() + x.state.bytes()))
            .sum()
    }

    /// A4 prefix cache (2026-12-12): make `dst` a copy of `src` (caches, recurrent state, length), as if it had read
    /// the same tokens. Both must come from this engine's [`Engine::new_seq`]; `dst`'s snapshots are dropped.
    pub fn copy_seq(&self, src: &SeqState, dst: &mut SeqState) -> Result<()> {
        self.hyper_copy(&src.hc, &mut dst.hc)?;
        dst.spans.clone_from(&src.spans);
        if src.cap != dst.cap {
            // A4 paged KV: different capacities; dst must hold src's positions
            if !self.seq_shape_ok(src) || !self.seq_shape_ok(dst) || src.seq_len > dst.cap {
                return Err(RuntimeError::Input(format!(
                    "copy_seq: {} positions do not fit a cache of {} (or not this engine's sequences)", src.seq_len, dst.cap)));
            }
            for (l, ((sk, sv), (dk, dv))) in self.layers.iter().zip(src.kv.iter().zip(&dst.kv)) {
                if l.lin.is_none() {
                    self.copy_kv(sk.view(), sv.view(), src.cap, dk.view(), dv.view(), dst.cap)?;
                }
            }
            for (s, d) in src.lin.iter().zip(&dst.lin) {
                if let (Some((sc, ss)), Some((dc, ds))) = (s, d) {
                    self.ctx.copy(dc.view(), sc.view())?;
                    self.ctx.copy(ds.view(), ss.view())?;
                }
            }
            dst.seq_len = src.seq_len;
            dst.kvc8_closed = src.kvc8_closed;
            dst.ring_from = src.ring_from;
            dst.snaps_drop_all();
            self.copy_mtp(src, dst)?;
            return Ok(());
        }
        let same = src.kv.len() == dst.kv.len()
            && src.kv.iter().zip(&dst.kv).all(|((a, b), (c, d))| a.bytes() == c.bytes() && b.bytes() == d.bytes())
            && src.lin.len() == dst.lin.len()
            && src.lin.iter().zip(&dst.lin).all(|(a, b)| match (a, b) {
                (Some((a1, a2)), Some((b1, b2))) => a1.bytes() == b1.bytes() && a2.bytes() == b2.bytes(),
                (None, None) => true,
                _ => false,
            });
        if !same {
            return Err(RuntimeError::Input("copy_seq: sequences of different shapes".into()));
        }
        for ((sk, sv), (dk, dv)) in src.kv.iter().zip(&dst.kv) {
            self.ctx.copy(dk.view(), sk.view())?;
            self.ctx.copy(dv.view(), sv.view())?;
        }
        for (s, d) in src.lin.iter().zip(&dst.lin) {
            if let (Some((sc, ss)), Some((dc, ds))) = (s, d) {
                self.ctx.copy(dc.view(), sc.view())?;
                self.ctx.copy(ds.view(), ss.view())?;
            }
        }
        dst.seq_len = src.seq_len;
        dst.kvc8_closed = src.kvc8_closed;
        dst.ring_from = src.ring_from;
        dst.snaps_drop_all();
        self.copy_mtp(src, dst)
    }

    /// A7: copy_seq's part for the sequences' own MTP caches.
    fn copy_mtp(&self, src: &SeqState, dst: &mut SeqState) -> Result<()> {
        match (&src.mtp_kv, &dst.mtp_kv) {
            (Some((sk, sv)), Some((dk, dv))) if src.mtp_len <= dst.mtp_cap => {
                self.copy_kv(sk.view(), sv.view(), src.mtp_cap, dk.view(), dv.view(), dst.mtp_cap)?;
                dst.mtp_len = src.mtp_len;
            }
            _ => dst.mtp_len = 0,
        }
        Ok(())
    }

    /// Multi-user step 2: allocate an empty sequence with the active one's shapes (see [`SeqState`]). Refuses when it
    /// would not fit in free VRAM with the ATSE_VRAM_MARGIN_MIB allowance (default 768 MiB): on Windows an overflow
    /// would go to shared system memory and slow every step down.
    pub fn new_seq(&self) -> Result<SeqState> {
        self.new_seq_cap(self.opts.max_tokens)
    }

    /// A4 paged KV (2026-12-12): whether sequences can hold fewer than max_tokens positions and grow (hybrid models
    /// with the f16 or 8-bit cache; the packed long-context cache and other architectures always hold max_tokens).
    pub fn kv_growable(&self) -> bool {
        self.hyb.is_some() && self.hyb_kvq.is_none() && self.config.head_dim == 256 && kv_grow_env()
    }

    /// The capacity a sequence that needs `tokens` positions gets: a multiple of KV_PAGE, at most max_tokens
    /// (max_tokens when the caches cannot grow).
    pub fn kv_cap_for(&self, tokens: usize) -> usize {
        if !self.kv_growable() {
            return self.opts.max_tokens;
        }
        tokens.max(1).div_ceil(KV_PAGE).saturating_mul(KV_PAGE).min(self.opts.max_tokens)
    }

    /// Bytes of one full-attention layer's (K, V) caches holding `cap` positions.
    fn kv_layer_bytes(&self, cap: usize) -> (u64, u64) {
        let c = &self.config;
        if self.hyb_kv8 {
            (Context::hyb_kv8_k_bytes(c.kv_heads, cap), Context::hyb_kv8_v_bytes(c.kv_heads, cap))
        } else {
            let b = Context::kv_cache_bytes(c.kv_heads, cap, c.head_dim, true);
            (b, b)
        }
    }

    /// Device bytes of a sequence whose caches hold `cap` positions.
    pub fn seq_bytes_cap(&self, cap: usize) -> u64 {
        if !self.kv_growable() {
            return self.seq_bytes();
        }
        (0..self.layers.len())
            .map(|i| {
                let (kb, vb) = self.seq_kv_bytes(i, cap);
                kb + vb + self.layers[i].lin.as_ref().map_or(0, |x| x.conv_state.bytes() + x.state.bytes())
            })
            .sum()
    }

    /// (K, V) bytes of layer `i` of a sequence whose caches hold `cap` positions (linear-attention placeholders and
    /// non-growable caches: the engine's own sizes).
    fn seq_kv_bytes(&self, i: usize, cap: usize) -> (u64, u64) {
        if self.layers[i].lin.is_some() || !self.kv_growable() {
            self.layer_kv_bytes[i]
        } else {
            self.kv_layer_bytes(cap)
        }
    }

    /// `s` was made by this engine (every buffer has the size of its capacity).
    fn seq_shape_ok(&self, s: &SeqState) -> bool {
        s.kv.len() == self.layers.len()
            && (self.kv_growable() || s.cap == self.opts.max_tokens)
            && s.kv.iter().enumerate().all(|(i, (k, v))| (k.bytes(), v.bytes()) == self.seq_kv_bytes(i, s.cap))
    }

    /// Copy the first min(src_cap, dst_cap) positions of one full-attention layer's caches between capacities.
    fn copy_kv(&self, sk: DView, sv: DView, c0: usize, dk: DView, dv: DView, c1: usize) -> Result<()> {
        let kh = self.config.kv_heads as u64;
        let (c0u, c1u) = (c0 as u64, c1 as u64);
        let n = c0u.min(c1u);
        let ctx = &self.ctx;
        if c0 == c1 {
            ctx.copy(dk, sk)?;
            return Ok(ctx.copy(dv, sv)?);
        }
        if self.hyb_kv8 {
            // K: codes [kh][cap][256] u8, lo / scale [kh][groups][256] f32, ring [kh][256][256] f16
            ctx.copy_2d(dk, c1u * 256, sk, c0u * 256, n * 256, kh)?;
            let (g0, g1, gn) = (c0u.div_ceil(128), c1u.div_ceil(128), n.div_ceil(128));
            let (o0, o1) = (kh * c0u * 256, kh * c1u * 256);
            for part in 0..2u64 {
                let s0 = o0 + part * kh * g0 * 256 * 4;
                let d0 = o1 + part * kh * g1 * 256 * 4;
                ctx.copy_2d(dk.slice(d0, kh * g1 * 256 * 4)?, g1 * 256 * 4, sk.slice(s0, kh * g0 * 256 * 4)?, g0 * 256 * 4,
                            gn * 256 * 4, kh)?;
            }
            let ring = kh * Context::HYB_KV8_RING * 256 * 2;
            ctx.copy(dk.slice(o1 + 2 * kh * g1 * 256 * 4, ring)?, sk.slice(o0 + 2 * kh * g0 * 256 * 4, ring)?)?;
            // V: codes [kh][cap][256] u8, then lo [kh][cap] and scale [kh][cap] f32
            ctx.copy_2d(dv, c1u * 256, sv, c0u * 256, n * 256, kh)?;
            for part in 0..2u64 {
                let s0 = o0 + part * kh * c0u * 4;
                let d0 = o1 + part * kh * c1u * 4;
                ctx.copy_2d(dv.slice(d0, kh * c1u * 4)?, c1u * 4, sv.slice(s0, kh * c0u * 4)?, c0u * 4, n * 4, kh)?;
            }
            return Ok(());
        }
        // f16 cache [kh][cap][head_dim]
        let row = self.config.head_dim as u64 * 2;
        ctx.copy_2d(dk, c1u * row, sk, c0u * row, n * row, kh)?;
        Ok(ctx.copy_2d(dv, c1u * row, sv, c0u * row, n * row, kh)?)
    }

    /// The sequence was cut back into a quantized K group whose exact rows are gone: only a single-user step can go on
    /// (it re-opens the group). The hybrid 8-bit cache keeps the rows of the last two groups: a rejected draft is fine.
    fn kv_cut(&self, s: &SeqState) -> bool {
        self.kvc8 && s.seq_len < s.kvc8_closed && !(self.hyb_kv8 && s.ring_from <= s.seq_len / 128 * 128)
    }

    /// 12-19: a split MoE model planned its work buffers and has them: only the room Windows needs stays free.
    fn vram_margin(&self) -> u64 {
        let dflt = if self.work_shared { 300 } else { 768 };
        (std::env::var("ATSE_VRAM_MARGIN_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(dflt) << 20) + Self::vram_keep()
    }

    /// 12-21: ATSE_VRAM_KEEP_MIB: VRAM that users' caches and lent experts leave free for other programs, on top of the
    /// margin (default 0; the load itself follows ATSE_VRAM_ROOM_MIB). Also makes a large card stand for a small one.
    fn vram_keep() -> u64 {
        std::env::var("ATSE_VRAM_KEEP_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    }

    /// 12-20: lend the VRAM that users' caches do not need now to the most used experts still in RAM (a split MoE
    /// model served to several users keeps room for their caches, mostly unused while few or short chats run). Off
    /// until [`Self::moe_loans_set`]; ATSE_MOE_LOANS=0 keeps it off. Also hands blocks back when another program left
    /// less than the margin free. Returns the experts lent a place now.
    pub fn moe_loans_fill(&self) -> Result<usize> {
        if !self.moe_loan_on.get() {
            return Ok(0);
        }
        self.moe_loans_low()?;
        // 12-29: between answers also what other programs took since (during an answer only CUDA's number counts, so that
        // a window opening on the desktop does not change an answer that is being written)
        while self.ctx.mem_free_now().is_ok_and(|f| f < self.moe_loan_lv.get().0) && self.moe_loan_return()? {}
        let high = self.moe_loan_lv.get().1;
        let Ok(mut free) = self.ctx.mem_free_now() else { return Ok(self.moe_loan_next.get()) };
        let held = self.moe_guests.borrow().len();
        while free >= high + MOE_LOAN_BLOCK && self.moe_loan_next.get() + held < self.moe_loan_rank.len() {
            let Ok(buf) = self.ctx.alloc(MOE_LOAN_BLOCK) else { break };
            let (mut off, mut ex) = (0u64, Vec::new());
            for &(l, e) in &self.moe_loan_rank {
                let m = self.layers[l].moe.as_ref().expect("a lent expert's layer");
                if m.guest.get(e).is_some_and(|c| c.get()) || m.loan[e].get() {
                    continue;
                }
                let ExpertW::Host(hx) = &m.experts[e] else { break };
                let n = moe_stage_bytes(&hx.0);
                if off + n > MOE_LOAN_BLOCK {
                    break;
                }
                let tab = &m.dev.as_ref().expect("expert table").0;
                let ent = self.ctx.download_i32(m.stab.as_ref().expect("staged table").view().slice((e * 56) as u64, 56)?, 14)?;
                let ent: Vec<u8> = ent.iter().flat_map(|x| x.to_le_bytes()).collect();
                let (arena, amax, _) = self.moe_arena.as_ref().expect("a pinned block's arena");
                let ent = moe_place_entry(&ent, 0, arena.view().ptr() + m.spar as u64 * amax + m.soff[e], buf.view().ptr() + off);
                self.moe_place_copy(m, e, n, buf.view().slice(off, n)?)?;
                self.ctx.upload_into(tab.view().slice((e * 56) as u64, 56)?, &ent)?;
                m.loan[e].set(true);
                ex.push(MoePlace { l, e, off, cap: n });
                off += n;
            }
            if ex.is_empty() {
                break;
            }
            self.moe_loan_next.set(self.moe_loan_next.get() + ex.len());
            self.moe_loans.borrow_mut().push(MoeLoan { buf, ex });
            free = self.ctx.mem_free_now().unwrap_or(0);
        }
        Ok(self.moe_loan_next.get())
    }

    /// A cold expert's bytes from its layer's page-locked block to a place in VRAM, in stream order, without waiting.
    fn moe_place_copy(&self, m: &MoeLayer, e: usize, n: u64, dst: DView) -> Result<()> {
        let pb = m.pin.as_ref().expect("a placed expert's page-locked block");
        debug_assert!(m.soff[e] + n <= pb.len() as u64);
        // SAFETY: the expert's slot of the layer's page-locked block, owned by the layer, never written after load
        let src = unsafe { std::slice::from_raw_parts(pb.as_ptr().cast::<u8>().add(m.soff[e] as usize), n as usize) };
        Ok(unsafe { self.ctx.upload_into_nowait(dst, src)? })
    }

    /// 12-20: a request starts that keeps `keep` of the cached tokens. Less than half of them: a new conversation, which
    /// starts from the places of the model's statistics, so that the same request gives the same text whatever ran before
    /// (an expert that moves between the CPU and the GPU changes the rounding). Otherwise the recorded use goes on.
    fn moe_conv_start(&self, keep: usize) -> Result<()> {
        if self.moe_prior.is_empty() {
            return Ok(());
        }
        self.moe_conv_commit();
        self.moe_shift_settle()?;
        {
            let mut s = self.moe_heat.borrow_mut();
            s.on = moe_shift_env();
            s.every = std::env::var("ATSE_MOE_SHIFT_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(SHIFT_EVERY).max(1);
            s.stretch = usize::MAX;
        }
        if moe_shift_env() {
            let mut s = self.moe_heat.borrow_mut();
            (s.heat, s.unit) = (vec![0.0; self.moe_prior.len()], 1.0);
            s.used.clear();
        }
        if keep * 2 < self.seq_len || keep == 0 {
            self.moe_follow_reset()?;
            self.moe_conv_on.set(true);
            return Ok(());
        }
        self.moe_conv_on.set(true);
        self.moe_conv_n.set(0);
        Ok(())
    }

    /// The last step's routing joins the conversation's use, without the tokens that were dropped again (rejected drafts),
    /// so that drafts and plain decoding record the same.
    fn moe_conv_commit(&self) {
        let (p0, v) = std::mem::take(&mut *self.moe_conv_step.borrow_mut());
        let k = self.config.moe.as_ref().map_or(1, |m| m.top_k);
        let n = self.seq_len.saturating_sub(p0) * k;
        v.iter().for_each(|(ml, ix)| self.moe_conv_add(*ml, &ix[..n.min(ix.len())]));
        if n > 0 && !v.is_empty() && self.moe_heat.borrow().on {
            let ne = self.config.moe.as_ref().map_or(0, |m| m.experts);
            let mut s = self.moe_heat.borrow_mut();
            let s = &mut *s;
            if s.heat.len() == self.moe_prior.len() {
                // token by token, so that a step of several tokens gives the same scores as several steps
                for j in 0..n / k {
                    s.unit /= SHIFT_KEEP;
                    for (ml, ix) in &v {
                        for &e in ix.get(j * k..(j + 1) * k).unwrap_or(&[]) {
                            let i = ml * ne + e as usize;
                            s.heat[i] += s.unit;
                            s.used.push(i);
                        }
                    }
                }
            }
        }
    }

    fn moe_conv_add(&self, ml: usize, ix: &[i32]) {
        let mut cv = self.moe_conv.borrow_mut();
        let ne = self.config.moe.as_ref().map_or(0, |m| m.experts);
        if let Some(row) = cv.get_mut(ml * ne..(ml + 1) * ne) {
            ix.iter().filter_map(|&e| usize::try_from(e).ok()).for_each(|e| if e < ne { row[e] += 1.0 });
        }
    }

    /// 12-20: several users (no single conversation to follow) or a new conversation: the places go back to the most used
    /// experts of the model's statistics, in the order lending uses, and nothing is recorded until a conversation starts.
    pub fn moe_follow_reset(&self) -> Result<()> {
        self.moe_conv.borrow_mut().fill(0.0);
        self.moe_conv_step.borrow_mut().1.clear();
        self.moe_conv_n.set(0);
        self.moe_conv_on.set(false);
        self.moe_follow()
    }

    /// 12-20: between a prompt and its answer: the places outside the fixed set (arena guests, lent blocks) go to the cold
    /// experts this conversation uses most, so the CPU has fewer to run. Never during an answer (see moe_loans_low).
    /// On since 12-21 (one user, 4 starts each: +7 % first answers, +10 % second ones, first token of a new conversation
    /// +28 ms); ATSE_MOE_FOLLOW=0: the places keep the experts of the model's statistics.
    fn moe_follow(&self) -> Result<()> {
        self.moe_tail.set(false);
        self.moe_guests_switch(true)?;
        self.moe_shift_settle()?;
        let Some(mc) = self.config.moe.as_ref().filter(|_| !self.moe_prior.is_empty()) else { return Ok(()) };
        let (mut guests, mut loans) = (self.moe_guests.borrow_mut(), self.moe_loans.borrow_mut());
        let places = guests.len() + loans.iter().map(|b| b.ex.len()).sum::<usize>();
        if places == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let (fd, ne, k) = (mc.first_dense, mc.experts, mc.top_k);
        self.moe_conv_commit();
        let n = self.moe_conv_n.take();
        if let (Some(b), true) = (&self.moe_conv_buf, n > 0) {
            let row = MOE_FOLLOW_T * k;
            let ix = self.ctx.download_i32(b.view(), (self.config.layers - fd) * row)?;
            ix.chunks_exact(row).enumerate().for_each(|(ml, r)| self.moe_conv_add(ml, &r[..n * k]));
        }
        let cv = self.moe_conv.borrow();
        let w = MOE_FOLLOW_PRIOR * k as f64;
        let mut order: Vec<(f64, usize)> = self.moe_loan_rank.iter().enumerate()
            .map(|(i, &(l, e))| (w * self.moe_prior[(l - fd) * ne + e] + cv[(l - fd) * ne + e], i)).collect();
        if self.moe_conv_on.get() {
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        }
        // 12-29: a place takes experts of its own size only (it was made for one), the most used of that size first. So the chosen set
        // follows from the use and the places alone; with smaller experts in larger places it also depended on who sat where before.
        let mut room: BTreeMap<u64, usize> = BTreeMap::new();
        loans.iter().flat_map(|b| b.ex.iter()).chain(guests.iter()).for_each(|p| *room.entry(p.cap).or_default() += 1);
        order.retain(|&(_, i)| {
            let (l, e) = self.moe_loan_rank[i];
            let ExpertW::Host(hx) = &self.layers[l].moe.as_ref().expect("a ranked expert's layer").experts[e] else { return false };
            room.get_mut(&moe_stage_bytes(&hx.0)).filter(|n| **n > 0).map(|n| *n -= 1).is_some()
        });
        let want: std::collections::HashSet<(usize, usize)> = order.iter().map(|&(_, i)| self.moe_loan_rank[i]).collect();
        // the wanted experts without a place, most used first, with their bytes (formats differ, so sizes do)
        let mut incoming: std::collections::VecDeque<(usize, usize, u64)> = order.iter().filter_map(|&(_, i)| {
            let (l, e) = self.moe_loan_rank[i];
            let m = self.layers[l].moe.as_ref().expect("a ranked expert's layer");
            match &m.experts[e] {
                ExpertW::Host(hx) if !(m.guest.get(e).is_some_and(|c| c.get()) || m.loan[e].get()) => {
                    Some((l, e, moe_stage_bytes(&hx.0)))
                }
                _ => None,
            }
        }).collect();
        let (arena, amax, _) = self.moe_arena.as_ref().expect("a placed expert's arena");
        let ok = self.moe_guest_ok.get();
        let mut tabs: BTreeMap<usize, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
        let mut load = |l: usize, tabs: &mut BTreeMap<usize, (Vec<u8>, Vec<u8>)>| -> Result<()> {
            if let std::collections::btree_map::Entry::Vacant(v) = tabs.entry(l) {
                let m = self.layers[l].moe.as_ref().expect("a ranked expert's layer");
                let get = |b: &DeviceBuffer| -> Result<Vec<u8>> {
                    Ok(self.ctx.download_i32(b.view(), ne * 14)?.iter().flat_map(|x| x.to_le_bytes()).collect())
                };
                v.insert((get(&m.dev.as_ref().expect("expert table").0)?, get(m.stab.as_ref().expect("staged table"))?));
            }
            Ok(())
        };
        let mut moved = 0usize;
        let mut swap = |p: &mut MoePlace, base: DView, guest: bool| -> Result<()> {
            if want.contains(&(p.l, p.e)) {
                return Ok(());
            }
            let Some(at) = incoming.iter().position(|x| x.2 == p.cap) else { return Ok(()) };
            let (l, e, n) = incoming.remove(at).expect("found above");
            let m = self.layers[l].moe.as_ref().expect("a ranked expert's layer");
            load(p.l, &mut tabs)?;
            load(l, &mut tabs)?;
            let old = self.layers[p.l].moe.as_ref().expect("a placed expert's layer");
            // a cold expert's entry: no addresses, format 0 (moe_dev_table)
            tabs.get_mut(&p.l).expect("loaded").0[p.e * 56..(p.e + 1) * 56].fill(0);
            if guest { old.guest[p.e].set(false) } else { old.loan[p.e].set(false) }
            let (t, st) = tabs.get_mut(&l).expect("loaded");
            let ent = moe_place_entry(st, e, arena.view().ptr() + m.spar as u64 * amax + m.soff[e], base.ptr() + p.off);
            t[e * 56..(e + 1) * 56].copy_from_slice(&ent);
            if guest { m.guest[e].set(true) } else { m.loan[e].set(true) }
            // the arenas were overwritten by a prompt: moe_guests_load copies every guest before the next step
            if !guest || ok {
                self.moe_place_copy(m, e, n, base.slice(p.off, n)?)?;
            }
            (p.l, p.e) = (l, e);
            moved += 1;
            Ok(())
        };
        for b in loans.iter_mut() {
            let v = b.buf.view();
            b.ex.iter_mut().try_for_each(|p| swap(p, v, false))?;
        }
        guests.iter_mut().try_for_each(|p| swap(p, arena.view(), true))?;
        for (l, (t, _)) in &tabs {
            self.ctx.upload_into(self.layers[*l].moe.as_ref().and_then(|m| m.dev.as_ref()).expect("expert table").0.view(), t)?;
        }
        if moe_trace() {
            eprintln!("[moe follow] {moved} of {places} places changed, {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// 12-29: between two steps of an answer: the places outside the fixed set go to the experts the answer uses now. The least
    /// used one leaves at once (the CPU runs it), the new one is copied beside the next step and used from the one after it.
    fn moe_shift(&self) -> Result<()> {
        if !self.moe_heat.borrow().on || self.moe_prior.is_empty() || !self.moe_conv_on.get() {
            return Ok(());
        }
        let mc = self.config.moe.as_ref().expect("a prior means experts");
        let (fd, ne) = (mc.first_dense, mc.experts);
        {
            let mut s = self.moe_heat.borrow_mut();
            let now = self.seq_len / s.every;
            if std::mem::replace(&mut s.stretch, now) == now {
                return Ok(());
            }
        }
        self.moe_conv_commit();
        self.moe_shift_settle()?;
        let mut s = self.moe_heat.borrow_mut();
        let s = &mut *s;
        if s.unit > 1e100 {
            let u = std::mem::replace(&mut s.unit, 1.0);
            s.heat.iter_mut().for_each(|x| *x /= u);
        }
        let mut used = std::mem::take(&mut s.used);
        used.sort_unstable();
        used.dedup();
        let pw = SHIFT_PRIOR * mc.top_k as f64 / (1.0 - SHIFT_KEEP);
        let score = |i: usize| s.heat[i] / s.unit + pw * self.moe_prior[i];
        let cold = |i: usize| {
            let m = self.layers[i / ne + fd].moe.as_ref().expect("a routed layer");
            let e = i % ne;
            matches!(m.experts[e], ExpertW::Host(_)) && m.pin.is_some() && m.stab.is_some() && m.dev.is_some()
                && !m.on_peer.get(e).copied().unwrap_or(false) && !m.guest.get(e).is_some_and(|c| c.get()) && !m.loan[e].get()
        };
        let mut new: Vec<(f64, usize)> = used.into_iter().filter(|&i| cold(i)).map(|i| (score(i), i)).collect();
        if new.is_empty() {
            return Ok(());
        }
        new.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let (mut guests, mut loans) = (self.moe_guests.borrow_mut(), self.moe_loans.borrow_mut());
        // who leaves depends on the experts alone (score, number, same size), never on which place holds which: that follows from
        // the answers before, and the same request must give the same text
        let size = |i: usize| match &self.layers[i / ne + fd].moe.as_ref().expect("a routed layer").experts[i % ne] {
            ExpertW::Host(hx) => moe_stage_bytes(&hx.0),
            _ => 0,
        };
        let mut old: Vec<(f64, usize, usize, usize)> = loans.iter().enumerate()
            .flat_map(|(b, x)| x.ex.iter().enumerate().map(move |(j, p)| (b, j, (p.l - fd) * ne + p.e)))
            .chain(guests.iter().enumerate().filter(|_| self.moe_guest_ok.get()).map(|(j, p)| (usize::MAX, j, (p.l - fd) * ne + p.e)))
            .map(|(b, j, i)| (score(i), i, b, j)).collect();
        old.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let Some((arena, _, _)) = self.moe_arena.as_ref() else { return Ok(()) };
        let mut copies = Vec::new();
        for (sc, i) in new.into_iter().take(SHIFT_MAX) {
            let (l, e) = (i / ne + fd, i % ne);
            let m = self.layers[l].moe.as_ref().expect("a routed layer");
            let ExpertW::Host(hx) = &m.experts[e] else { continue };
            let n = moe_stage_bytes(&hx.0);
            let at = old.iter().take_while(|o| o.0 + SHIFT_MARGIN < sc).position(|o| size(o.1) == n);
            let Some((_, _, b, j)) = at.map(|x| old.remove(x)) else { continue };
            let base = if b == usize::MAX { arena.view() } else { loans[b].buf.view() };
            let p = if b == usize::MAX { &mut guests[j] } else { &mut loans[b].ex[j] };
            let was = self.layers[p.l].moe.as_ref().expect("a placed expert's layer");
            // a cold expert's entry: no addresses, format 0 (moe_dev_table)
            // SAFETY: pageable memory: the driver takes its copy before the call returns
            unsafe { self.ctx.upload_into_nowait(was.dev.as_ref().expect("expert table").0.view().slice((p.e * 56) as u64, 56)?, &[0u8; 56])? };
            if b == usize::MAX { was.guest[p.e].set(false) } else { was.loan[p.e].set(false) }
            let pb = m.pin.as_ref().expect("checked");
            debug_assert!(m.soff[e] + n <= pb.len() as u64);
            // SAFETY: the expert's slot of the layer's page-locked block, owned by the layer, never written after load
            copies.push((base.slice(p.off, n)?, unsafe { pb.as_ptr().cast::<u8>().add(m.soff[e] as usize) }, n));
            (p.l, p.e) = (l, e);
            s.coming.push((b, j));
        }
        // SAFETY: slots of the layers' page-locked blocks (see above)
        unsafe { self.ctx.side_h2d_many(&copies)? };
        s.moved += s.coming.len();
        Ok(())
    }

    /// The experts [`Self::moe_shift`] copied are used from now on.
    fn moe_shift_settle(&self) -> Result<()> {
        let mut s = self.moe_heat.borrow_mut();
        let s = &mut *s;
        if s.coming.is_empty() {
            return Ok(());
        }
        self.ctx.side_join()?;
        let (guests, loans) = (self.moe_guests.borrow(), self.moe_loans.borrow());
        let (arena, amax, _) = self.moe_arena.as_ref().expect("a placed expert's arena");
        for (b, j) in s.coming.drain(..) {
            let (p, base) = if b == usize::MAX { (guests[j], arena.view()) } else { (loans[b].ex[j], loans[b].buf.view()) };
            let m = self.layers[p.l].moe.as_ref().expect("a placed expert's layer");
            if let std::collections::btree_map::Entry::Vacant(v) = s.stab.entry(p.l) {
                let st = m.stab.as_ref().expect("staged table");
                v.insert(self.ctx.download_i32(st.view(), m.experts.len() * 14)?.iter().flat_map(|x| x.to_le_bytes()).collect());
            }
            let ent = moe_place_entry(&s.stab[&p.l], p.e, arena.view().ptr() + m.spar as u64 * amax + m.soff[p.e], base.ptr() + p.off);
            unsafe { self.ctx.upload_into_nowait(m.dev.as_ref().expect("expert table").0.view().slice((p.e * 56) as u64, 56)?, &ent)? };
            if b == usize::MAX { m.guest[p.e].set(true) } else { m.loan[p.e].set(true) }
        }
        Ok(())
    }

    /// 12-20: blocks back while less VRAM is free than the low mark. Called during answers, which never lend more: an
    /// expert that moves between the CPU and the GPU changes the rounding, and drafts would no longer give exactly the
    /// text of plain decoding.
    pub fn moe_loans_low(&self) -> Result<()> {
        if !self.moe_loan_on.get() || self.moe_loans.borrow().is_empty() {
            return Ok(());
        }
        while self.ctx.mem_info().is_ok_and(|(f, _)| f < self.moe_loan_lv.get().0) && self.moe_loan_return()? {}
        Ok(())
    }

    /// 12-20: tokens routed so far per (MoE layer, expert), layer by layer; empty unless experts are split GPU / RAM and
    /// usage is recorded (ATSE_MOE_LEARN, on by default).
    pub fn moe_use_counts(&self) -> Vec<u64> {
        self.moe_learn.as_ref().map(|l| l.borrow().cnt.clone()).unwrap_or_default()
    }

    /// 12-29: where every expert is, layer by layer: 0 on the card for good, 1 in RAM, 2 a guest in the arenas, 3 in a lent block.
    pub fn moe_where(&self) -> Vec<u8> {
        self.layers.iter().filter_map(|l| l.moe.as_ref()).flat_map(|m| {
            (0..m.experts.len()).map(|e| match &m.experts[e] {
                ExpertW::Gpu(_) => 0,
                ExpertW::Host(_) if m.guest.get(e).is_some_and(|c| c.get()) => 2,
                ExpertW::Host(_) if m.loan.get(e).is_some_and(|c| c.get()) => 3,
                ExpertW::Host(_) => 1,
            })
        }).collect()
    }

    /// Experts lent a place now, and the blocks' bytes.
    pub fn moe_loans_now(&self) -> (usize, u64) {
        (self.moe_loan_next.get(), self.moe_loans.borrow().len() as u64 * MOE_LOAN_BLOCK)
    }

    /// The last lent block back to the driver (its experts run on the CPU again); false when none is lent.
    pub(super) fn moe_loan_return(&self) -> Result<bool> {
        self.moe_shift_settle()?;
        let Some(loan) = self.moe_loans.borrow_mut().pop() else { return Ok(false) };
        for &MoePlace { l, e, .. } in &loan.ex {
            let m = self.layers[l].moe.as_ref().expect("a lent expert's layer");
            // a cold expert's entry: no addresses, format 0 (moe_dev_table)
            self.ctx.upload_into(m.dev.as_ref().expect("expert table").0.view().slice((e * 56) as u64, 56)?, &[0u8; 56])?;
            m.loan[e].set(false);
        }
        self.moe_loan_next.set(self.moe_loan_next.get() - loan.ex.len());
        self.ctx.synchronize()?;
        drop(loan);
        self.ctx.pool_trim()?;
        Ok(true)
    }

    /// 12-20: one user's loops call this every step: every 32nd looks at the free VRAM. When a browser or a video needs
    /// more of it, CUDA's free figure reaches 0 ~300 MiB before Windows moves the engine's memory to system RAM (which
    /// halves the speed), so blocks go back in time.
    fn moe_loans_tick(&self) -> Result<()> {
        let n = self.moe_loan_tick.get().wrapping_add(1);
        self.moe_loan_tick.set(n);
        if n % 32 == 0 {
            self.moe_loans_low()?;
        }
        Ok(())
    }

    /// Turn lending on (and lend now) or off (every block back); returns (experts lent a place, blocks' bytes).
    /// `single`: one request at a time, whose caches exist already: blocks may take all but ~192 MiB of what CUDA calls
    /// free. Otherwise the VRAM margin for new users' caches stays free.
    pub fn moe_loans_set(&self, on: bool, single: bool) -> Result<(usize, u64)> {
        let m = self.vram_margin();
        // 12-28: ATSE_MOE_LOAN_ROOM_MIB (default 0): more room that lent experts leave free, for tests with small cards
        let room = std::env::var("ATSE_MOE_LOAN_ROOM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20;
        let (low, high) = if single { (Self::vram_keep() + (48 << 20), Self::vram_keep() + (192 << 20)) } else { (m, m + MOE_LOAN_SLACK) };
        self.moe_loan_lv.set((low + room, high + room));
        let env = std::env::var("ATSE_MOE_LOANS").map_or(true, |v| v.trim() != "0");
        self.moe_loan_on.set(on && env && !self.moe_loan_rank.is_empty());
        if on && single && self.moe_guess.borrow().is_empty() && moe_guess_most() > 0 {
            self.moe_guess_build()?;
        }
        if self.moe_loan_on.get() {
            self.ctx.pool_trim()?;
            self.moe_loans_fill()?;
        } else {
            while self.moe_loan_return()? {}
        }
        Ok(self.moe_loans_now())
    }

    /// The routers of the layers with experts in RAM, read back through the card (one-hot inputs: whatever format they are stored in).
    fn moe_guess_build(&self) -> Result<()> {
        const ROWS: usize = 256;
        let Some(mc) = self.config.moe.as_ref().filter(|m| m.softmax) else { return Ok(()) };
        let (h, ne, n) = (self.config.hidden, mc.experts, ROWS.min(self.opts.prefill_chunk));
        let (x, y) = (self.ctx.alloc((n * h * 4) as u64)?, self.ctx.alloc((n * ne * 4) as u64)?);
        let mut out = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let Some(m) = l.moe.as_ref().filter(|m| m.n_host > 0) else {
                out.push(None);
                continue;
            };
            let mut w = vec![0f32; ne * h];
            for a in (0..h).step_by(n) {
                let c = n.min(h - a);
                let mut one = vec![0u8; c * h * 4];
                (0..c).for_each(|r| one[(r * h + a + r) * 4..][..4].copy_from_slice(&1f32.to_le_bytes()));
                self.ctx.upload_into(x.view().slice(0, (c * h * 4) as u64)?, &one)?;
                self.linear(&m.router, x.view().slice(0, (c * h * 4) as u64)?, y.view().slice(0, (c * ne * 4) as u64)?, c)?;
                let v = self.ctx.download_f32(y.view(), c * ne)?;
                (0..c).for_each(|r| (0..ne).for_each(|e| w[e * h + a + r] = v[r * ne + e]));
            }
            out.push(Some(crate::moe_cpu::Guess::new(&w, h)));
        }
        *self.moe_guess.borrow_mut() = out;
        drop((x, y));
        self.ctx.pool_trim()?;
        Ok(())
    }

    /// While the card works on layer `li`: its likely experts, judged by the input `x` of the layer before, into the processor's cache.
    fn moe_guess_read(&self, li: usize, x: &[f32], t: usize, stop: &(dyn Fn() -> bool + Sync)) -> Vec<usize> {
        let g = self.moe_guess.borrow();
        let (Some(Some(g)), Some(m)) = (g.get(li), self.layers[li].moe.as_ref()) else { return Vec::new() };
        // plain copies: the cells are not for other threads
        let cold: Vec<bool> = m.experts.iter().enumerate().map(|(e, x)| matches!(x, ExpertW::Host(_))
            && !m.on_peer.get(e).copied().unwrap_or(false) && !m.guest.get(e).is_some_and(|c| c.get()) && !m.loan.get(e).is_some_and(|c| c.get())).collect();
        let pool = crate::moe_cpu::pool();
        let o = g.rank(pool, x, t, &|e| cold[e], moe_guess_most().min(3 * t + 3));
        let ex: Vec<&crate::moe_cpu::HostExpert> = o.iter().filter_map(|&e| match &m.experts[e] {
            ExpertW::Host(hx) => Some(&hx.0),
            _ => None,
        }).collect();
        let parts = crate::moe_cpu::Guess::fetch(pool, &ex, stop);
        // whole experts read, for the trace
        o[..(parts * ex.len()).checked_div(ex.iter().map(|e| (e.g.n() + e.u.n() + e.d.n()).div_ceil(64)).sum::<usize>()).unwrap_or(0).min(o.len())].to_vec()
    }

    /// VRAM check before allocating `need` bytes (ATSE_VRAM_MARGIN_MIB allowance; ended users' pooled memory is
    /// handed back first).
    fn vram_check(&self, need: u64, what: &str) -> Result<()> {
        if let Ok((mut free, _total)) = self.ctx.mem_info() {
            let margin = self.vram_margin();
            if need + margin > free && self.ctx.pool_stats().is_ok_and(|p| p.cached_bytes > 0) {
                self.ctx.pool_trim()?;
                free = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(free);
            }
            // 12-20: lent blocks come back before anything is refused
            while need + margin > free && self.moe_loan_return()? {
                free = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(free);
            }
            if need + margin > free {
                return Err(RuntimeError::Unsupported(format!(
                    "not enough GPU memory for {what}: it needs {:.0} MiB plus a {:.0} MiB margin, {:.0} MiB are free; \
                     lower max_tokens (context per user) or serve fewer users",
                    need as f64 / 1048576.0, margin as f64 / 1048576.0, free as f64 / 1048576.0)));
            }
        }
        Ok(())
    }

    /// Grow `s`'s caches to hold at least `tokens` positions (doubling, in KV_PAGE steps, at most max_tokens); its
    /// contents are kept. A no-op when it holds enough already. Not for the active sequence.
    pub fn grow_seq(&self, s: &mut SeqState, tokens: usize) -> Result<()> {
        if tokens <= s.cap {
            return Ok(());
        }
        if tokens > self.opts.max_tokens || !self.kv_growable() {
            return Err(RuntimeError::Input(format!("grow_seq: {tokens} positions exceed max_tokens {}", self.opts.max_tokens)));
        }
        let full = self.layers.iter().filter(|l| l.lin.is_none()).count() as u64 + s.mtp_kv.is_some() as u64;
        let (ok, ov) = self.kv_layer_bytes(s.cap);
        let mut cap = self.kv_cap_for(tokens.max(s.cap.saturating_mul(2)));
        let (mut kb, mut vb) = self.kv_layer_bytes(cap);
        // 12-19: short of memory, the old caches go back to the driver layer by layer (the growth plus one layer is
        // enough), and the caches grow by what is needed now instead of doubling
        let mut tight = false;
        if self.vram_check(full * (kb + vb), "a longer sequence cache").is_err() {
            tight = true;
            let need = |kb: u64, vb: u64| full * (kb + vb).saturating_sub(ok + ov) + kb + vb;
            if self.vram_check(need(kb, vb), "a longer sequence cache").is_err() {
                cap = self.kv_cap_for(tokens);
                (kb, vb) = self.kv_layer_bytes(cap);
                self.vram_check(need(kb, vb), "a longer sequence cache")?;
            }
        }
        for (l, (k, v)) in self.layers.iter().zip(s.kv.iter_mut()) {
            if l.lin.is_some() {
                continue;
            }
            let (nk, nv) = (self.ctx.alloc(kb)?, self.ctx.alloc(vb)?);
            self.copy_kv(k.view(), v.view(), s.cap, nk.view(), nv.view(), cap)?;
            *k = nk;
            *v = nv;
            if tight {
                self.ctx.synchronize()?;
                self.ctx.pool_trim()?;
            }
        }
        if let Some((k, v)) = s.mtp_kv.as_mut() {
            let (nk, nv) = (self.ctx.alloc(kb)?, self.ctx.alloc(vb)?);
            self.copy_kv(k.view(), v.view(), s.mtp_cap, nk.view(), nv.view(), cap)?;
            *k = nk;
            *v = nv;
            s.mtp_cap = cap;
        }
        s.cap = cap;
        // graphs captured the old buffers and capacity
        s.decode_graph = None;
        s.moe_seg = None;
        s.moe_seg_verify.clear();
        s.verify_graphs.clear();
        Ok(())
    }

    /// A4 paged KV: an empty sequence whose caches hold `cap` positions (rounded up to KV_PAGE; max_tokens when the
    /// caches cannot grow). Refuses as new_seq does when it would not fit in free VRAM.
    pub fn new_seq_cap(&self, cap: usize) -> Result<SeqState> {
        let cap = self.kv_cap_for(cap);
        self.vram_check(self.seq_bytes_cap(cap) + self.mtp_seq_bytes(cap), "another sequence")?;
        self.alloc_seq_cap(cap)
    }

    /// 12-20: the smallest empty sequence, without the VRAM check: it replaces the caches of a user that gives way
    /// (they are freed right after; the margin covers the few MiB in between).
    pub fn new_seq_small(&self) -> Result<SeqState> {
        self.alloc_seq_cap(self.kv_cap_for(1))
    }

    fn alloc_seq_cap(&self, cap: usize) -> Result<SeqState> {
        let mtp_kv = match self.mtp.as_ref().filter(|_| self.mtp_seqs) {
            Some(_) => {
                let (kb, vb) = self.mtp_kv_bytes(cap);
                let (k, v) = (self.ctx.alloc(kb)?, self.ctx.alloc(vb)?);
                self.ctx.memset(k.view(), 0)?;
                self.ctx.memset(v.view(), 0)?;
                Some((k, v))
            }
            None => None,
        };
        let mut kv = Vec::with_capacity(self.layers.len());
        let mut lin = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let (kb, vb) = self.seq_kv_bytes(i, cap);
            kv.push((self.ctx.alloc(kb)?, self.ctx.alloc(vb)?));
            lin.push(match &self.layers[i].lin {
                Some(x) => Some((self.ctx.alloc(x.conv_state.bytes())?, self.ctx.alloc(x.state.bytes())?)),
                None => None,
            });
        }
        Ok(SeqState {
            kv,
            lin,
            seq_len: 0,
            kvc8_closed: 0,
            ring_from: 0,
            cap,
            decode_graph: None,
            moe_seg: None,
            moe_seg_verify: BTreeMap::new(),
            verify_graphs: BTreeMap::new(),
            snaps: Vec::new(),
            snap_free: Vec::new(),
            snap_tick: 0,
            spec_snap: None,
            mtp_kv,
            mtp_cap: if self.kv_growable() { cap } else { self.opts.max_tokens },
            mtp_len: 0,
            hc: self.hyper_seq()?,
            spans: Vec::new(),
        })
    }

    /// A7: (K, V) bytes of a sequence's own MTP cache of `cap` positions.
    fn mtp_kv_bytes(&self, cap: usize) -> (u64, u64) {
        if self.kv_growable() {
            self.kv_layer_bytes(cap)
        } else {
            self.kv_layer_bytes(self.opts.max_tokens)
        }
    }

    /// A7: device bytes a new sequence's own MTP cache takes (0 unless [`Engine::set_mtp_seqs`] is on).
    pub fn mtp_seq_bytes(&self, cap: usize) -> u64 {
        if self.mtp.is_some() && self.mtp_seqs {
            let (k, v) = self.mtp_kv_bytes(self.kv_cap_for(cap));
            k + v
        } else {
            0
        }
    }

    /// A7: give every sequence made from now on its own MTP cache (multi-user speculative decoding with the MTP
    /// head); false when the model has no MTP head.
    pub fn set_mtp_seqs(&mut self, on: bool) -> bool {
        self.mtp_seqs = on && self.mtp.is_some();
        self.mtp_seqs
    }

    /// A7: keep the hidden rows of every step for the MTP head (prompt reading before MTP drafts).
    pub fn set_mtp_track(&mut self, on: bool) {
        if let Some(m) = self.mtp.as_mut() {
            m.track = on;
        }
    }

    /// Multi-user step 2: exchange the active sequence with `s` (pointer swaps only). Afterwards the engine continues
    /// `s`'s sequence and `s` holds the one that was active. `s` must come from this engine's [`Engine::new_seq`].
    pub fn swap_seq(&mut self, s: &mut SeqState) -> Result<()> {
        if !self.seq_shape_ok(s) {
            return Err(RuntimeError::Input("swap_seq: the sequence was not made by this engine".into()));
        }
        // work already enqueued on the active buffers must finish before another sequence uses the shared scratch
        self.ctx.synchronize()?;
        for (l, ((k, v), st)) in self.layers.iter_mut().zip(s.kv.iter_mut().zip(s.lin.iter_mut())) {
            std::mem::swap(&mut l.kc, k);
            std::mem::swap(&mut l.vc, v);
            if let (Some(x), Some((c, r))) = (l.lin.as_mut(), st.as_mut()) {
                std::mem::swap(&mut x.conv_state, c);
                std::mem::swap(&mut x.state, r);
            }
        }
        self.hyper_swap(&mut s.hc);
        std::mem::swap(&mut self.spans, &mut s.spans);
        std::mem::swap(&mut self.seq_len, &mut s.seq_len);
        std::mem::swap(&mut self.kvc8_closed, &mut s.kvc8_closed);
        std::mem::swap(&mut self.ring_from, &mut s.ring_from);
        std::mem::swap(&mut self.kv_cap, &mut s.cap);
        std::mem::swap(&mut self.decode_graph, &mut s.decode_graph);
        std::mem::swap(&mut self.moe_seg, &mut s.moe_seg);
        std::mem::swap(&mut self.moe_seg_verify, &mut s.moe_seg_verify);
        std::mem::swap(&mut self.verify_graphs, &mut s.verify_graphs);
        std::mem::swap(&mut self.snaps, &mut s.snaps);
        std::mem::swap(&mut self.snap_free, &mut s.snap_free);
        std::mem::swap(&mut self.snap_tick, &mut s.snap_tick);
        std::mem::swap(&mut self.spec_snap, &mut s.spec_snap);
        if let (Some(m), Some((k, v))) = (self.mtp.as_mut(), s.mtp_kv.as_mut()) {
            // A7: the sequence's own MTP cache; the kept hidden rows belong to the other sequence
            std::mem::swap(&mut m.layer.kc, k);
            std::mem::swap(&mut m.layer.vc, v);
            std::mem::swap(&mut m.cap, &mut s.mtp_cap);
            std::mem::swap(&mut m.len, &mut s.mtp_len);
            m.lo = 0;
            m.hi = 0;
        }
        Ok(())
    }

    /// The ECSQ execution strategy this engine was loaded with.
    pub fn opts_ecsq_exec(&self) -> EcsqExec {
        self.opts.ecsq_exec
    }

    /// ECSQ-IL decode step with `m` tokens: fused GEMV (true) or decode-to-tile (false).
    fn ecsq_fused(&self, m: usize) -> bool {
        match self.opts.ecsq_exec {
            EcsqExec::Fused | EcsqExec::FusedRows => true,
            EcsqExec::Auto => m == 1,
            _ => false,
        }
    }

    /// True when `m` rows go through the GEMV kernels (decode path).
    fn small_m(&self, lin: &Linear, m: usize) -> bool {
        m <= self.opts.fused_max_m
            && match &lin.w {
                Weights::Bf16(_) => lin.k.is_multiple_of(8),
                Weights::Quant { fused_ok, .. } => *fused_ok,
                Weights::Vq { fused_ok, .. } => *fused_ok,
                // planar b5 (kinds 9 / 10) runs only through the q8 GEMV (m = 1) and the dequant path
                Weights::Nra { q, .. } => q.kind < 8 || m == 1,
                Weights::Ecsq { .. } => true,
            }
    }

    /// Track 1.1: the q8 parts of a projection group for the fused decode prologue, when every part qualifies
    /// (NRA b4 or planar b5, same k and group, rows % 4 == 0, q8 not skipped, no per-role residual override).
    fn anq_parts(&self, lins: &[Linear]) -> Option<Vec<(DView, DView, usize, atse_cuda::NraSpec)>> {
        let k = lins.first()?.k;
        let xc = self.work.nra_xc.as_ref()?;
        if lins.is_empty() || lins.len() > 3 || (xc.bytes() as usize) < lins.len() * (k + k / 8) {
            return None;
        }
        let mut out = Vec::with_capacity(lins.len());
        let mut group = None;
        for l in lins {
            let Weights::Nra { words, aux, q } = &l.w else { return None };
            let fmt_ok = q.q8_any();
            if !(l.q8_ok && l.k == k && l.n % 4 == 0 && fmt_ok && self.ctx.nra_q8_supported(k, *q)) {
                return None;
            }
            if *group.get_or_insert(q.group) != q.group {
                return None;
            }
            out.push((words.view(), aux.view(), l.n, *q));
        }
        Some(out)
    }

    /// Track 1.1: (x += o), xn = norm(x), q8 activations for `lins`, then their GEMVs into `multi`; one view per part.
    #[allow(clippy::too_many_arguments)]
    fn anq_project(&self, parts: &[(DView, DView, usize, atse_cuda::NraSpec)], x: DView, o: Option<DView>, nw: DView, xn: DView,
                   multi: &[&DeviceBuffer], k: usize, eps: f32) -> Result<Vec<DView>> {
        let xc = self.work.nra_xc.as_ref().expect("anq_parts checked");
        let qb = v(xc, parts.len() * (k + k / 8))?;
        let pa: Vec<(DView, usize)> = parts.iter().map(|p| (p.1, p.2)).collect();
        self.ctx.add_norm_q8(x, o, nw, xn, eps, k, qb, &pa)?;
        let mut ys = Vec::with_capacity(parts.len());
        let mut gp = Vec::with_capacity(parts.len());
        for (p, b) in parts.iter().zip(multi) {
            let y = v(b, p.2 * 4)?;
            gp.push((p.0, p.1, y, p.2, p.3));
            ys.push(y);
        }
        self.ctx.nra_q8_gemv_parts_mixed_nq(qb, &gp, k)?;
        Ok(ys)
    }

    /// y[m, n] = x[m, k] · Wᵀ over all (fused) rows.
    /// Whether `m` rows take the multi-token q8 GEMVs: verify steps, and (M1) batched decode steps of up to
    /// ATSE_BATCH_MT rows.
    fn mt_rows(&self, m: usize) -> bool {
        m > 1 && self.verify.get()
    }

    /// M1: a batched decode step (rows of several users) is being enqueued.
    fn batch_mode(&self) -> bool {
        self.batch_segs.try_borrow().is_ok_and(|b| b.is_some())
    }

    /// M1: whether a batched decode step's `m` rows of `lin` take the multi-token q8 GEMVs (weights read once per 8
    /// rows): NRA b4 / planar b5 up to ATSE_BATCH_MT rows (default 8; beyond, the MMQ GEMM reads them once for all
    /// rows), the int8 head / int8 linears up to MAX_BATCH (the other path dequantizes the whole matrix every step).
    fn batch_mt(&self, lin: &Linear, m: usize) -> bool {
        if m < 2 || !self.ctx.has_q8_mt() || !self.batch_mode() {
            return false;
        }
        match &lin.w {
            Weights::Nra { q, .. } if q.q8_any() => {
                m <= batch_mt_max() || (q.bits == 4 && m <= nra_tc_max() && self.ctx.has_nra_tc_small())
            }
            Weights::Quant { bits: 8, sym: true, .. } => m <= MAX_BATCH && batch_mt_max() > 0,
            // Q4b: 6-bit through the multi-token qgemv (weights read once per 4 rows)
            Weights::Quant { bits: 6, fused_ok: true, .. } => m <= Q6_MT_MAX,
            // S3.4: an int4 head through q8_i4_gemv_mt (32 rows per launch)
            Weights::Quant { bits: 4, group, .. } => {
                group % 32 == 0 && decode_q8() && lin.q8_ok
                    && ((m <= batch_mt_max() && self.ctx.has_q8_i4_mt())
                        || (m <= MAX_BATCH && q8_tc_min() > 8 && m >= q8_tc_min() && lin.n >= Q4_TC_MIN_ROWS
                            && self.ctx.has_q4_tc() && lin.k % 64 == 0))
            }
            _ => false,
        }
    }

    fn linear(&self, lin: &Linear, x: DView, y: DView, m: usize) -> Result<()> {
        if self.mt_rows(m) || self.batch_mt(lin, m) {
            return self.linear_mt(lin, x, y, m);
        }
        let fm = self.opts.fused_max_m.max(1);
        if m > fm && m <= 2 * fm && matches!(lin.w, Weights::Quant { .. } | Weights::Vq { .. }) && self.small_m(lin, fm)
            && chunk_small_m()
        {
            // A3 (2026-12-12): 5..8 rows (multi-user decode batches, short prompt chunks; at 16 rows the dequant + GEMM path
            // was as fast, measured on Qwen3.5-0.8B int8) as fused multi-row GEMVs of
            // fused_max_m rows: the weights are read m / fused_max_m times instead of dequantized to bf16 and read
            // again by a GEMM every step (ATSE_CHUNK_SMALL_M=0: the dequant path)
            let (n, k) = (lin.n, lin.k);
            let mut r0 = 0;
            while r0 < m {
                let mm = fm.min(m - r0);
                let xs = x.slice((r0 * k * 4) as u64, (mm * k * 4) as u64)?;
                let ys = y.slice((r0 * n * 4) as u64, (mm * n * 4) as u64)?;
                self.linear(lin, xs, ys, mm)?;
                r0 += mm;
            }
            return Ok(());
        }
        let ctx = &self.ctx;
        let (n, k) = (lin.n, lin.k);
        let small = self.small_m(lin, m);
        match &lin.w {
            Weights::Bf16(w) if small => ctx.gemv_bf16(x, w.view(), y, m, n, k)?,
            Weights::Quant { p, group, bits: 8, sym: true, .. }
                if small && m == 1 && decode_q8() && lin.q8_ok && ctx.q8_i8_supported(k, *group)
                    && self.work.nra_xc.as_ref().is_some_and(|b| b.bytes() >= Context::nra_q8_scratch_bytes(k)) =>
            {
                // Gen 1 (opt-in ATSE_DECODE=q8): int8 x int8 GEMV (e.g. the int8 output layer); scratch = nra_xc
                let sc = v(self.work.nra_xc.as_ref().expect("checked"), Context::nra_q8_scratch_bytes(k) as usize)?;
                if q8_res_roles().is_some() {
                    ctx.q8_res_override(if lin.res_on { q8_res_level() } else { 0 })?;
                }
                ctx.q8_i8_gemv(x, sc, p.view(), y, n, k, *group)?
            }
            Weights::Quant { p, group, bits: 4, sym, .. }
                if small && m == 1 && decode_q8() && lin.q8_ok && group % 32 == 0
                    && ctx.q8_i4_scratch_bytes(k).is_some_and(|need| self.work.nra_xc.as_ref().is_some_and(|b| b.bytes() >= need)) =>
            {
                // 2026-12-02 (ATSE_DECODE=q8): int8-activation x int4 GEMV with dp4a (as llama.cpp mmvq); scratch = nra_xc
                let need = ctx.q8_i4_scratch_bytes(k).expect("checked") as usize;
                let sc = v(self.work.nra_xc.as_ref().expect("checked"), need)?;
                ctx.q8_i4_gemv(x, sc, p.view(), y, n, k, *group, *sym)?
            }
            Weights::Quant { p, group, bits, sym, .. } if small => ctx.qgemv(x, p.view(), y, m, n, k, *group, *bits, *sym)?,
            Weights::Vq { p, q, .. } if small => ctx.vq_gemv(x, p.view(), y, m, n, k, *q)?,
            Weights::Nra { words, aux, q }
                if small && m == 1 && decode_q8() && lin.q8_ok && self.work.nra_xc.is_some() && ctx.nra_q8_supported(k, *q) =>
            {
                // Gen 1 D2 (opt-in): the nra_xc scratch (k floats = 4k bytes) holds the int8 activations + block scales
                let qb = v(self.work.nra_xc.as_ref().expect("checked"), Context::nra_q8_scratch_bytes(k) as usize)?;
                if q8_res_roles().is_some() {
                    ctx.q8_res_override(if lin.res_on { q8_res_level() } else { 0 })?;
                }
                ctx.nra_mmq_quant(x, aux.view(), qb, 1, n, k, *q)?;
                ctx.nra_q8_gemv(qb, words.view(), aux.view(), y, n, k, *q, 0, n)?
            }
            Weights::Nra { words, aux, q } if small && m == 1 && self.work.nra_xc.is_some() => {
                // single token: x * c once into a scratch, then the GEMV reads only xc (ABI v11)
                let xc = v(self.work.nra_xc.as_ref().expect("checked"), k * 4)?;
                ctx.nra_gemv_xc(x, xc, words.view(), aux.view(), y, n, k, *q)?
            }
            Weights::Nra { words, aux, q } if small => ctx.nra_gemv(x, words.view(), aux.view(), y, m, n, k, *q)?,
            Weights::Ecsq { aux, cache: Some(cq), .. } if small => ctx.ecsq_gemv_i8(x, cq.view(), aux.view(), y, m, n, k, 0, n)?,
            Weights::Ecsq { streams, offsets, aux, rb, tbl: Some(t), .. }
                if small && self.ecsq_fused(m) && Context::ecsq_il_gemv_supported(m, k) =>
            {
                let err = Some(self.work.ecsq_err.view());
                let variant = if self.opts.ecsq_exec == EcsqExec::FusedRows { EcsqFused::RowTile } else { EcsqFused::Registers };
                ctx.ecsq_il_gemv(streams.view(), offsets.view(), t.view(), aux.view(), x, y, m, n, k, *rb, variant, err)?
            }
            Weights::Ecsq { streams, offsets, aux, rb, tbl, .. } if small => {
                let qb = self.work.ecsq_q.as_ref().expect("allocated when ECSQ layers take the tile path");
                let fast = self.opts.ecsq_exec != EcsqExec::Tile;
                let tile = ((qb.bytes() as usize / k) / rb * rb).max(*rb).min(n.div_ceil(*rb) * rb);
                let mut r0 = 0;
                while r0 < n {
                    let rows = tile.min(n - r0);
                    let (b0, nb) = (r0 / rb, rows.div_ceil(*rb));
                    let err = Some(self.work.ecsq_err.view());
                    match tbl {
                        Some(t) if fast => ctx.ecsq_il_decode_i8_fast(streams.view(), offsets.view(), t.view(), qb.view(), n, k, *rb, b0, nb, err)?,
                        Some(t) => ctx.ecsq_il_decode_i8(streams.view(), offsets.view(), t.view(), qb.view(), n, k, *rb, b0, nb, err)?,
                        None => ctx.ecsq_decode_i8(streams.view(), offsets.view(), qb.view(), n, k, *rb, b0, nb, err)?,
                    }
                    ctx.ecsq_gemv_i8(x, qb.view(), aux.view(), y, m, n, k, r0, rows)?;
                    r0 += rows;
                }
            }
            Weights::Nra { words, aux, q } if m > 1 && !small && self.work.fp8.is_some() => {
                // Track 3.2: FP8 prefill path
                let sc = self.work.fp8.as_ref().expect("checked").view();
                ctx.nra_fp8_linear(x, words.view(), aux.view(), y, m, n, k, *q, 0, n, sc, FP8_TILE_ROWS)?;
            }
            Weights::Nra { words, aux, q } if self.mmq_ok(lin, m) => {
                let qb = v(&self.work.xb, Context::nra_mmq_scratch_bytes(m, k) as usize)?;
                if mmq_res_roles().is_some() {
                    ctx.mmq_res_override(lin.mmq_res_on as i32)?;
                } else if self.any_table_exact {
                    // no role list: the variable applies, except to int8-exact tables (2026-11-29)
                    ctx.mmq_res_override(if lin.table_exact { 0 } else { -1 })?;
                }
                if mmq_actres_roles().is_some() || mmq_actres_layers().is_some() {
                    ctx.mmq_actres_override(lin.mmq_actres_on as i32)?;
                }
                ctx.nra_mmq_quant(x, aux.view(), qb, m, n, k, *q)?;
                ctx.nra_mmq_gemm(qb, words.view(), aux.view(), y, m, n, k, *q, 0, n)?;
            }
            Weights::Quant { p, group, bits: 8, sym: true, .. }
                if !small && m >= q8_tc_min() && q8_tc_prefill(self.hyper.is_some()) && ctx.has_q8_tc() && k % 64 == 0
                    && (if *group == 0 { k } else { *group }) % 32 == 0
                    && m * (k + k / 8) <= self.work.xb.bytes() as usize =>
            {
                // X8 (2026-12-13): int8 matrices in prompt chunks through the int8 tensor-core GEMM (activations
                // quantized to int8 per block in the xb scratch) instead of dequantizing the weights to bf16 every chunk
                let sc = v(&self.work.xb, m * (k + k / 8))?;
                ctx.q8_i8_gemm_tc(x, sc, p.view(), y, n, k, *group, m)?
            }
            _ => {
                let xb = v(&self.work.xb, m * k * 2)?;
                ctx.f32_to_bf16(x, xb, m * k)?;
                self.matmul_rows(lin, xb, m, 0, n, y)?;
            }
        }
        Ok(())
    }

    /// True when the opt-in MMQ prefill path (ATSE_PREFILL=mmq) runs this linear for `m` tokens: multi-token,
    /// NRA SSF / SSFG b4 with k % 128 == 0, and a backend that has the MMQ symbols.
    fn mmq_ok(&self, lin: &Linear, m: usize) -> bool {
        prefill_mmq()
            && !self.small_m(lin, m)
            && matches!(&lin.w, Weights::Nra { q, .. } if self.ctx.nra_mmq_supported(lin.k, *q))
            // the quantized activations live in the xb scratch (m·k·2 bytes >= m·k·1.125)
            && Context::nra_mmq_scratch_bytes(m, lin.k) <= self.work.xb.bytes()
    }

    /// y[m, nrows] = xb[m, k] (bf16) · W[row0 .. row0+nrows]ᵀ, with y contiguous.
    /// Dense weights use a row sub-view; quantized / VQ weights are
    /// dequantized in row tiles bounded by `dequant_scratch_bytes`.
    fn matmul_rows(&self, lin: &Linear, xb: DView, m: usize, row0: usize, nrows: usize, y: DView) -> Result<()> {
        let ctx = &self.ctx;
        let k = lin.k;
        if let Weights::Bf16(w) = &lin.w {
            let wp = w.view().slice((row0 * k * 2) as u64, (nrows * k * 2) as u64)?;
            return Ok(ctx.gemm_bf16(xb, wp, y, m, nrows, k, 0.0)?);
        }
        let deq = self.work.deq.as_ref().expect("allocated when quantized layers exist");
        let mut tile = (deq.bytes() as usize / (k * 2)).max(1).min(nrows);
        if tile < nrows {
            let yt = self.work.ytile.as_ref().expect("tile buffer allocated when tiling is possible");
            tile = tile.min((yt.bytes() as usize / (m * 4)).max(1));
        }
        if tile >= nrows {
            let w = self.dense_rows(lin, row0, nrows)?;
            return Ok(ctx.gemm_bf16(xb, w, y, m, nrows, k, 0.0)?);
        }
        if gemm_ldc() {
            // Phase 2.1 A/B (ATSE_GEMM_LDC=1): each tile's GEMM writes its column block of y in place
            // (leading dimension nrows), with no tile buffer and no strided copy.
            let mut r = 0;
            while r < nrows {
                let rows = tile.min(nrows - r);
                let w = self.dense_rows(lin, row0 + r, rows)?;
                let dst = y.slice((r * 4) as u64, y.bytes() - (r * 4) as u64)?;
                ctx.gemm_bf16_ldc(xb, w, dst, m, rows, k, nrows, 0.0)?;
                r += rows;
            }
            return Ok(());
        }
        let yt = self.work.ytile.as_ref().expect("tile buffer allocated when tiling is possible");
        let mut r = 0;
        while r < nrows {
            let rows = tile.min(nrows - r);
            let w = self.dense_rows(lin, row0 + r, rows)?;
            let ytv = v(yt, m * rows * 4)?;
            ctx.gemm_bf16(xb, w, ytv, m, rows, k, 0.0)?;
            let dst = y.slice((r * 4) as u64, y.bytes() - (r * 4) as u64)?;
            ctx.copy_2d(dst, (nrows * 4) as u64, ytv, (rows * 4) as u64, (rows * 4) as u64, m as u64)?;
            r += rows;
        }
        Ok(())
    }

    /// BF16 rows [r0, r0 + rows) of a quantized / VQ linear in the dequant scratch.
    fn dense_rows(&self, lin: &Linear, r0: usize, rows: usize) -> Result<DView> {
        let deq = v(self.work.deq.as_ref().expect("allocated when quantized layers exist"), rows * lin.k * 2)?;
        // Profiling: also reported on its own ("dequant*", a subset of the linear.* ops).
        self.op("dequant*", || self.dequant_into(lin, deq, r0, rows))?;
        Ok(deq)
    }

    fn dequant_into(&self, lin: &Linear, deq: DView, r0: usize, rows: usize) -> Result<()> {
        match &lin.w {
            Weights::Bf16(_) => unreachable!("dense weights are not tiled"),
            Weights::Quant { sub6: true, .. } => {
                return Err(RuntimeError::Unsupported("expert matrix with two-level scales outside the MoE kernels \
                                                      (ATSE_MOE_SUB6_DEV=0 expands them at load)".into()));
            }
            Weights::Quant { uneven: true, .. } => {
                return Err(RuntimeError::Unsupported("weights with uneven 5-bit levels outside the MoE kernels".into()));
            }
            Weights::Quant { p, group, bits, sym, .. } => {
                self.ctx.dequant_bf16_rows(p.view(), deq, lin.n, lin.k, *group, *bits, *sym, r0, rows)?
            }
            Weights::Vq { p, q, .. } => {
                self.ctx.vq_dequant_bf16_rows(p.view(), deq, lin.n, lin.k, *q, r0, rows)?
            }
            Weights::Nra { words, aux, q } => {
                self.ctx.nra_dequant_bf16_rows(words.view(), aux.view(), deq, lin.n, lin.k, *q, r0, rows)?
            }
            Weights::Ecsq { aux, cache: Some(cq), .. } => {
                self.ctx.ecsq_i8_to_bf16(cq.view(), aux.view(), deq, lin.n, lin.k, 0, r0, rows)?
            }
            Weights::Ecsq { streams, offsets, aux, rb, tbl: Some(t), .. }
                if matches!(self.opts.ecsq_exec, EcsqExec::Fused | EcsqExec::FusedRows | EcsqExec::Auto) =>
            {
                let err = Some(self.work.ecsq_err.view());
                self.ctx.ecsq_il_decode_bf16(streams.view(), offsets.view(), t.view(), aux.view(), deq, lin.n, lin.k, *rb,
                                             r0, rows, err)?
            }
            Weights::Ecsq { streams, offsets, aux, rb, tbl, .. } => {
                let qb = self.work.ecsq_q.as_ref().expect("allocated when ECSQ layers take the tile path");
                let (b0, b1) = (r0 / rb, (r0 + rows).div_ceil(*rb));
                let err = Some(self.work.ecsq_err.view());
                let fast = self.opts.ecsq_exec != EcsqExec::Tile;
                match tbl {
                    Some(t) if fast => self.ctx.ecsq_il_decode_i8_fast(streams.view(), offsets.view(), t.view(), qb.view(),
                                                                      lin.n, lin.k, *rb, b0, b1 - b0, err)?,
                    Some(t) => self.ctx.ecsq_il_decode_i8(streams.view(), offsets.view(), t.view(), qb.view(), lin.n, lin.k,
                                                          *rb, b0, b1 - b0, err)?,
                    None => self.ctx.ecsq_decode_i8(streams.view(), offsets.view(), qb.view(), lin.n, lin.k, *rb, b0,
                                                    b1 - b0, err)?,
                }
                self.ctx.ecsq_i8_to_bf16(qb.view(), aux.view(), deq, lin.n, lin.k, b0 * rb, r0, rows)?
            }
        }
        Ok(())
    }

    /// Multi-token path for fused projections: one (tiled) matmul per part,
    /// each writing its own contiguous [m, part] output.
    fn linear_parts(&self, lin: &Linear, x: DView, outs: &[DView], m: usize) -> Result<()> {
        let k = lin.k;
        if let (Weights::Nra { words, aux, q }, Some(fp)) = (&lin.w, self.work.fp8.as_ref()) {
            if m > 1 && !self.small_m(lin, m) {
                // Track 3.2: FP8 prefill path, one call per part (row range)
                let mut row = 0;
                for (&n, y) in lin.parts.iter().zip(outs) {
                    self.ctx.nra_fp8_linear(x, words.view(), aux.view(), *y, m, lin.n, k, *q, row, n, fp.view(), FP8_TILE_ROWS)?;
                    row += n;
                }
                return Ok(());
            }
        }
        if let Weights::Nra { words, aux, q } = &lin.w {
            if self.mmq_ok(lin, m) {
                // one activation quantization for all parts (they share x and the column scales c)
                let qb = v(&self.work.xb, Context::nra_mmq_scratch_bytes(m, k) as usize)?;
                if mmq_res_roles().is_some() {
                    self.ctx.mmq_res_override(lin.mmq_res_on as i32)?;
                }
                if mmq_actres_roles().is_some() || mmq_actres_layers().is_some() {
                    self.ctx.mmq_actres_override(lin.mmq_actres_on as i32)?;
                }
                self.ctx.nra_mmq_quant(x, aux.view(), qb, m, lin.n, k, *q)?;
                let mut row = 0;
                for (&n, y) in lin.parts.iter().zip(outs) {
                    self.ctx.nra_mmq_gemm(qb, words.view(), aux.view(), *y, m, lin.n, k, *q, row, n)?;
                    row += n;
                }
                return Ok(());
            }
        }
        let fm = self.opts.fused_max_m.max(1);
        if m > 1 && m <= 2 * fm && matches!(lin.w, Weights::Quant { .. } | Weights::Vq { .. }) && self.small_m(lin, fm)
            && chunk_small_m()
        {
            // A3 (2026-12-12): multi-user batches / short chunks: the fused GEMV over all parts into a scratch [m, n]
            // (the batch logits buffer, written by the head only later in the step), then each part's columns out,
            // instead of dequantizing the weights to bf16 every step
            if let Some(sp) = self.spec.as_ref().filter(|sp| sp.logits.bytes() as usize >= m * lin.n * 4) {
                let full = v(&sp.logits, m * lin.n * 4)?;
                self.linear(lin, x, full, m)?;
                let mut row = 0;
                for (&n, y) in lin.parts.iter().zip(outs) {
                    let src = full.slice((row * 4) as u64, full.bytes() - (row * 4) as u64)?;
                    self.ctx.copy_2d(*y, (n * 4) as u64, src, (lin.n * 4) as u64, (n * 4) as u64, m as u64)?;
                    row += n;
                }
                return Ok(());
            }
        }
        let xb = v(&self.work.xb, m * k * 2)?;
        self.ctx.f32_to_bf16(x, xb, m * k)?;
        let mut row = 0;
        for (&n, y) in lin.parts.iter().zip(outs) {
            self.matmul_rows(lin, xb, m, row, n, *y)?;
            row += n;
        }
        Ok(())
    }

    /// Run a projection group and return one view per part, each [m, part].
    /// Track 2: RMSNorm of `t` rows; in a verify step one row at a time (the single-token kernel of the decode step).
    #[allow(clippy::too_many_arguments)]
    fn norm_rows(&self, x: DView, w: DView, xn: DView, t: usize, h: usize, eps: f32) -> Result<()> {
        if debug_skip("norm") {
            return Ok(());
        }
        if self.verify.get() && t > 1 {
            for r in 0..t {
                let xr = x.slice((r * h * 4) as u64, (h * 4) as u64)?;
                let yr = xn.slice((r * h * 4) as u64, (h * 4) as u64)?;
                self.ctx.rmsnorm(xr, w, yr, 1, h, eps, false)?;
            }
            Ok(())
        } else {
            Ok(self.ctx.rmsnorm(x, w, xn, t, h, eps, false)?)
        }
    }

    /// Track 2 (verify step, UNTESTED): y [m, n] for m (2..8) tokens with the decode step's per-token arithmetic: NRA
    /// b4 / planar b5 through nra_mmq_quant(m) + nra_q8_gemv_mt, the int8 head through q8_i8_gemv_mt.
    fn linear_mt(&self, lin: &Linear, x: DView, y: DView, m: usize) -> Result<()> {
        if let Weights::Quant { p, group, bits: 8, sym: true, .. } = &lin.w {
            let tmin = q8_tc_min();
            if tmin > 0 && m >= tmin && !self.mt_rows(m) && self.ctx.has_q8_tc() && lin.k % 64 == 0 {
                let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("batched step without its buffers".into()))?;
                return Ok(self.ctx.q8_i8_gemm_tc(x, spec.q.view(), p.view(), y, lin.n, lin.k, *group, m)?);
            }
        }
        if let Weights::Quant { p, group, bits: 4, sym, .. } = &lin.w {
            // S3.4: an int4 head in batched decode (never the verify step: m >= ATSE_Q8_TC_MIN > 8)
            let tmin = q8_tc_min();
            // (large matrices only: a few rows, e.g. linear_attn.in_proj_a / b, would run as one thread block)
            if tmin > 8 && m >= tmin && lin.n >= Q4_TC_MIN_ROWS && self.ctx.has_q4_tc() && lin.k % 64 == 0 && group % 32 == 0
                && self.batch_mode() {
                let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("batched step without its buffers".into()))?;
                return Ok(self.ctx.q8_i4_gemm_tc(x, spec.q.view(), p.view(), y, lin.n, lin.k, *group, *sym, m)?);
            }
        }
        let mr = self.ctx.q8_mt_rows();
        if m > mr {
            // multi-user batches of more rows than the multi-token kernels take per launch (8; 32 since M1)
            let (n, k) = (lin.n, lin.k);
            let mut r0 = 0;
            while r0 < m {
                let mm = mr.min(m - r0);
                let xs = x.slice((r0 * k * 4) as u64, (mm * k * 4) as u64)?;
                let ys = y.slice((r0 * n * 4) as u64, (mm * n * 4) as u64)?;
                self.linear_mt(lin, xs, ys, mm)?;
                r0 += mm;
            }
            return Ok(());
        }
        let ctx = &self.ctx;
        let (n, k) = (lin.n, lin.k);
        let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("verify step without its buffers".into()))?;
        match &lin.w {
            // P2: batched decode (several users, not the verify step) through the tensor cores
            Weights::Nra { words, aux, q } if q.bits == 4 && q.q8_any() && !self.verify.get() && self.batch_mode()
                && m >= nra_tc_min() && m <= nra_tc_max() && ctx.has_nra_tc_small() => {
                let qb = spec.q.view();
                ctx.mmq_actres_override(0)?;
                let r = ctx.nra_mmq_quant(x, aux.view(), qb, m, n, k, *q)
                    .and_then(|_| ctx.nra_tc_small(qb, words.view(), aux.view(), y, n, k, *q, 0, n, m));
                ctx.mmq_actres_override(-1)?;
                Ok(r?)
            }
            Weights::Nra { words, aux, q } if q.q8_any() => {
                let qb = spec.q.view();
                // the verify step quantizes like the decode step: plain int8 activations (no ATSE_MMQ_ACTRES layout)
                ctx.mmq_actres_override(0)?;
                let r = ctx.nra_mmq_quant(x, aux.view(), qb, m, n, k, *q)
                    .and_then(|_| ctx.nra_q8_gemv_mt(qb, words.view(), aux.view(), y, n, k, *q, 0, n, m));
                ctx.mmq_actres_override(-1)?;
                Ok(r?)
            }
            Weights::Quant { p, group, bits: 8, sym: true, .. } => Ok(ctx.q8_i8_gemv_mt(x, spec.q.view(), p.view(), y, n, k, *group, m)?),
            Weights::Quant { p, group, bits: 6, sym, fused_ok: true, .. } => Ok(ctx.qgemv(x, p.view(), y, m, n, k, *group, 6, *sym)?),
            // S3.4: int4 RTN (e.g. a 4-bit head) when the single-token path is q8_i4_gemv: weights read once
            Weights::Quant { p, group, bits: 4, sym, .. }
                if decode_q8() && lin.q8_ok && group % 32 == 0 && ctx.has_q8_i4_mt()
                    && ctx.q8_i4_scratch_bytes(k).is_some_and(|need| spec.q.bytes() >= m as u64 * need)
                    && self.work.nra_xc.as_ref().is_some_and(|b| ctx.q8_i4_scratch_bytes(k).is_some_and(|need| b.bytes() >= need))
                    && self.small_m(lin, 1) =>
            {
                Ok(ctx.q8_i4_gemv_mt(x, spec.q.view(), p.view(), y, n, k, *group, *sym, m)?)
            }
            // 12-19 (U0): bf16 (the shared expert of the Quality files): up to 4 rows per pass over the weights, the same
            // sums per row as m = 1; one launch per row read the weights 4 times and cost ~2-4 ms per verify step
            Weights::Bf16(w) if k.is_multiple_of(8) => Ok(ctx.gemv_bf16(x, w.view(), y, m, n, k)?),
            // any other linear (int4 RTN, VQ ...; hybrid since 2026-12-05, every architecture since 12-12 for
            // multi-user batches) runs once per row with the decode step's single-token path, so each row keeps the
            // decode step's arithmetic
            _ => self.linear_rows(lin, x, y, m),
        }
    }

    /// `m` single-token linears (verify-step fallback): row r of `x` [m, k] -> row r of `y` [m, n].
    fn linear_rows(&self, lin: &Linear, x: DView, y: DView, m: usize) -> Result<()> {
        let (n, k) = (lin.n, lin.k);
        for r in 0..m {
            let xr = x.slice((r * k * 4) as u64, (k * 4) as u64)?;
            let yr = y.slice((r * n * 4) as u64, (n * 4) as u64)?;
            self.linear(lin, xr, yr, 1)?;
        }
        Ok(())
    }

    fn project(&self, lins: &[Linear], x: DView, m: usize, single: &DeviceBuffer, multi: &[&DeviceBuffer]) -> Result<Vec<DView>> {
        if self.mt_rows(m) {
            // Track 2 verify step: one multi-token GEMV per part (each part quantized with its own column scales)
            if lins.len() == 1 && lins[0].parts.len() > 1 {
                // A7 (2026-12-12): a fused group (e.g. the int8 MTP layer's q / k / v) over m rows: the multi-token GEMV
                // into the batch logits scratch (the head writes it only later), then each part's columns out
                let lin = &lins[0];
                let sp = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("verify step without its buffers".into()))?;
                // as many rows at a time as the scratch holds
                let cap = (sp.logits.bytes() as usize / (lin.n * 4)).max(1).min(m);
                let outs = lin.parts.iter().zip(multi).map(|(&n, b)| Ok(v(b, m * n * 4)?)).collect::<Result<Vec<_>>>()?;
                let mut r0 = 0;
                while r0 < m {
                    let mm = cap.min(m - r0);
                    let full = v(&sp.logits, mm * lin.n * 4)?;
                    self.linear_mt(lin, x.slice((r0 * lin.k * 4) as u64, (mm * lin.k * 4) as u64)?, full, mm)?;
                    let mut row = 0;
                    for (&n, y) in lin.parts.iter().zip(&outs) {
                        let src = full.slice((row * 4) as u64, full.bytes() - (row * 4) as u64)?;
                        let dst = y.slice((r0 * n * 4) as u64, (mm * n * 4) as u64)?;
                        self.ctx.copy_2d(dst, (n * 4) as u64, src, (lin.n * 4) as u64, (n * 4) as u64, mm as u64)?;
                        row += n;
                    }
                    r0 += mm;
                }
                return Ok(outs);
            }
            if lins.len() == 1 {
                let y = v(single, m * lins[0].n * 4)?;
                self.linear_mt(&lins[0], x, y, m)?;
                return Ok(vec![y]);
            }
            let mut ys = Vec::with_capacity(lins.len());
            for (lin, b) in lins.iter().zip(multi) {
                let y = v(b, m * lin.n * 4)?;
                self.linear_mt(lin, x, y, m)?;
                ys.push(y);
            }
            return Ok(ys);
        }
        if self.opts.ecsq_group && lins.len() > 1 && lins.len() <= 4 && self.small_m(&lins[0], m) && self.ecsq_fused(m)
            && Context::ecsq_il_gemv_supported(m, lins[0].k)
            && lins.iter().all(|l| l.k == lins[0].k && matches!(l.w, Weights::Ecsq { tbl: Some(_), cache: None, .. }))
        {
            // ECSQ-IL parts sharing x: one grouped fused launch (ABI v10), so the serial rANS
            // chains of all parts run together (bit-identical to one launch per part).
            let mut parts = Vec::with_capacity(lins.len());
            let mut ys = Vec::with_capacity(lins.len());
            for (lin, b) in lins.iter().zip(multi) {
                let Weights::Ecsq { streams, offsets, aux, rb, tbl: Some(t), .. } = &lin.w else { unreachable!() };
                let y = v(b, m * lin.n * 4)?;
                parts.push(atse_cuda::EcsqPart { streams: streams.view(), offsets: offsets.view(), tbl: t.view(),
                                                 aux: aux.view(), y, rows: lin.n, row_block: *rb });
                ys.push(y);
            }
            self.ctx.ecsq_il_gemv_group(&parts, x, m, lins[0].k, Some(self.work.ecsq_err.view()))?;
            return Ok(ys);
        }
        if lins.len() > 1 && lins.len() <= 3 && m == 1 && decode_q8() && decode_fuse() {
            // Gen 1 D3 (opt-in): parts sharing x in two launches, when every part qualifies
            let k = lins[0].k;
            let q0 = match &lins[0].w { Weights::Nra { q, .. } => Some(*q), _ => None };
            let need = lins.len() * Context::nra_q8_scratch_bytes(k) as usize;
            if let (Some(q0), Some(xc)) = (q0, self.work.nra_xc.as_ref()) {
                let ok = xc.bytes() as usize >= need
                    && self.ctx.nra_q8_supported(k, q0)
                    && lins.iter().all(|l| l.q8_ok && l.k == k && l.n % 4 == 0 && matches!(&l.w, Weights::Nra { q, .. } if *q == q0));
                if ok {
                    let mut ys = Vec::with_capacity(lins.len());
                    let mut parts = Vec::with_capacity(lins.len());
                    for (lin, b) in lins.iter().zip(multi) {
                        let Weights::Nra { words, aux, .. } = &lin.w else { unreachable!() };
                        let y = v(b, lin.n * 4)?;
                        parts.push((words.view(), aux.view(), y, lin.n));
                        ys.push(y);
                    }
                    if q8_res_roles().is_some() {
                        let on = lins.iter().all(|l| l.res_on);
                        self.ctx.q8_res_override(if on { q8_res_level() } else { 0 })?;
                    }
                    self.ctx.nra_q8_gemv_parts(x, v(xc, need)?, &parts, k, q0)?;
                    return Ok(ys);
                }
                // mixed widths (opt-in): every part b4 or planar b5, same k and group
                let mixed_ok = decode_fuse_mixed()
                    && self.ctx.has_q8_gemv_parts_mixed()
                    && xc.bytes() as usize >= need
                    && lins.iter().all(|l| {
                        l.q8_ok && l.k == k && l.n % 4 == 0
                            && matches!(&l.w, Weights::Nra { q, .. } if q.group == q0.group
                                && q.q8_any()
                                && self.ctx.nra_q8_supported(k, *q))
                    });
                if mixed_ok {
                    let mut ys = Vec::with_capacity(lins.len());
                    let mut parts = Vec::with_capacity(lins.len());
                    for (lin, b) in lins.iter().zip(multi) {
                        let Weights::Nra { words, aux, q } = &lin.w else { unreachable!() };
                        let y = v(b, lin.n * 4)?;
                        parts.push((words.view(), aux.view(), y, lin.n, *q));
                        ys.push(y);
                    }
                    if q8_res_roles().is_some() {
                        let on = lins.iter().all(|l| l.res_on);
                        self.ctx.q8_res_override(if on { q8_res_level() } else { 0 })?;
                    }
                    self.ctx.nra_q8_gemv_parts_mixed(x, v(xc, need)?, &parts, k)?;
                    return Ok(ys);
                }
            }
        }
        if lins.len() > 1 {
            // Unfused: one linear per part, each into its own buffer.
            return lins
                .iter()
                .zip(multi)
                .map(|(lin, b)| {
                    let y = v(b, m * lin.n * 4)?;
                    self.linear(lin, x, y, m)?;
                    Ok(y)
                })
                .collect();
        }
        let lin = &lins[0];
        if m == 1 && self.small_m(lin, 1) {
            // One GEMV over all rows; for one token the parts are contiguous.
            let y = v(single, lin.n * 4)?;
            self.linear(lin, x, y, 1)?;
            let mut off = 0;
            lin.parts.iter().map(|&n| { let s = y.slice((off * 4) as u64, (n * 4) as u64); off += n; Ok(s?) }).collect()
        } else {
            let outs: Vec<DView> = lin.parts.iter().zip(multi).map(|(&n, b)| v(b, m * n * 4)).collect::<Result<_>>()?;
            self.linear_parts(lin, x, &outs, m)?;
            Ok(outs)
        }
    }

    /// Host-resident embedding: put the rows of `ids` on the device before enqueue. Fast path (rule E.1): raw bf16 rows
    /// into the staging buffer (expanded in enqueue); old path: f32 rows straight into `x`.
    /// Fast path: gather the bf16 rows of `ids` into the host staging buffer. Called before the step's first
    /// synchronous upload, so it overlaps the GPU work still queued from the previous step.
    fn gather_host_embed(&self, ids: &[i32]) -> Result<()> {
        if let Some(hf) = &self.host_fast {
            let rb = self.config.hidden * 2;
            let mut st = hf.stage.borrow_mut();
            st.clear();
            for &id in ids {
                let o = id as usize * rb;
                st.extend_from_slice(hf.table.get(o..o + rb).ok_or_else(|| RuntimeError::Input(format!("token id {id}")))?);
            }
        }
        Ok(())
    }

    fn upload_host_embed(&self, ids: &[i32]) -> Result<()> {
        let h = self.config.hidden;
        if let Some(hf) = &self.host_fast {
            let st = hf.stage.borrow();
            if st.len() != ids.len() * h * 2 {
                return Err(RuntimeError::Input("host embedding rows not gathered for this step".into()));
            }
            hf.rows.upload(&st)?;
        } else if let Some((he, dev)) = self.host_embed_q.as_ref().zip(self.work.deq.as_ref())
            .filter(|(he, d)| ids.len() > 16 && self.ctx.has_embed_quant() && d.bytes() >= he.small_bytes(ids.len()) as u64) {
            // 12-24: a prompt piece: its rows as stored, unpacked on the GPU (4,096 tokens: 49 -> 6 ms); the dequant
            // scratch holds them, no layer runs yet
            let t = ids.len();
            let small = he.small(ids, self.config.vocab)?;
            let dev = v(dev, small.len())?;
            self.ctx.upload_into(dev, &small)?;
            let at = (small.len() - 4 * t) as u64;
            let iota: Vec<i32> = (0..t as i32).collect();
            self.ctx.embed_quant(dev.slice(0, at)?, dev.slice(at, 4 * t as u64)?, self.work.x.view(), t, t, h, he.bits as u8,
                                 he.group, he.sym, &iota)?;
        } else if let Some(he) = &self.host_embed_q {
            let mut rows = Vec::with_capacity(ids.len() * h * 4);
            for &id in ids {
                if id < 0 || id as usize >= self.config.vocab {
                    return Err(RuntimeError::Input(format!("token id {id}")));
                }
                he.row(id as usize, &mut rows);
            }
            self.work.x.upload(&rows)?;
        } else if let Some((model, name, dtype)) = &self.host_embed {
            // Gather the rows on the host (zero-copy reads of the mapping) and upload them.
            let f = model.shard_of(name).expect("checked at load");
            let rb = (h * dtype.size_bytes()) as u64;
            let mut rows = Vec::with_capacity(ids.len() * h * 4);
            for &id in ids {
                let raw = f.read_range(name, id as u64 * rb, rb)?;
                let vals = to_f32(*dtype, &raw).map_err(|e| RuntimeError::Unsupported(e.to_string()))?;
                rows.extend(vals.iter().flat_map(|x| x.to_le_bytes()));
            }
            self.work.x.upload(&rows)?;
        }
        Ok(())
    }

    /// The packed table on the GPU that input embeddings are read from: its own, or the output head of a tied model.
    fn packed_table(&self) -> Option<&Linear> {
        if self.tied_packed { self.head.as_ref() } else { self.embed_q.as_ref() }
    }

    /// Embedding table used as the (tied) output head. Tied models never put
    /// the embedding on the host (see `EngineOptions::embedding_on_host`).
    fn tied_table(&self) -> &DeviceBuffer {
        self.embed.as_ref().expect("tied output head keeps the embedding table on the GPU")
    }

    fn head_linear(&self, x: DView, y: DView, m: usize) -> Result<()> {
        match &self.head {
            Some(l) => self.linear(l, x, y, m),
            None => {
                let (n, k) = (self.config.vocab, self.config.hidden);
                if m <= self.opts.fused_max_m && k.is_multiple_of(8) {
                    return Ok(self.ctx.gemv_bf16(x, self.tied_table().view(), y, m, n, k)?);
                }
                let xb = v(&self.work.xb, m * k * 2)?;
                self.ctx.f32_to_bf16(x, xb, m * k)?;
                Ok(self.ctx.gemm_bf16(xb, self.tied_table().view(), y, m, n, k, 0.0)?)
            }
        }
    }

    /// Scoring head: logits of all `m` tokens in vocabulary tiles, each tile
    /// folded into the online log-sum-exp state (no [m, vocab] buffer).
    fn head_lse(&self, xn: DView, m: usize, sc: &Scoring) -> Result<()> {
        let ctx = &self.ctx;
        let (n, k) = (self.config.vocab, self.config.hidden);
        let xb = v(&self.work.xb, m * k * 2)?;
        ctx.f32_to_bf16(xn, xb, m * k)?;
        let mut tile = (sc.tile.bytes() as usize / (m * 4)).max(1).min(n);
        if let Some(Linear { w: Weights::Quant { .. } | Weights::Vq { .. } | Weights::Nra { .. } | Weights::Ecsq { .. }, .. }) = &self.head {
            let deq = self.work.deq.as_ref().expect("allocated when quantized layers exist");
            tile = tile.min((deq.bytes() as usize / (k * 2)).max(1));
        }
        let targets = v(&sc.targets, m * 4)?;
        let state = v(&sc.state, m * 12)?;
        let mut r0 = 0;
        while r0 < n {
            let rows = tile.min(n - r0);
            let w = match &self.head {
                None => self.tied_table().view().slice((r0 * k * 2) as u64, (rows * k * 2) as u64)?,
                Some(lin @ Linear { w: Weights::Bf16(b), .. }) => {
                    debug_assert_eq!(lin.parts.len(), 1);
                    b.view().slice((r0 * k * 2) as u64, (rows * k * 2) as u64)?
                }
                Some(lin) => self.dense_rows(lin, r0, rows)?,
            };
            let yt = v(&sc.tile, m * rows * 4)?;
            ctx.gemm_bf16(xb, w, yt, m, rows, k, 0.0)?;
            ctx.lse_update(yt, m, rows, r0, targets, state)?;
            if let Some((k, vals, ids)) = &sc.top {
                ctx.topk_update(yt, m, rows, r0, *k, v(vals, m * k * 4)?, v(ids, m * k * 4)?)?;
            }
            r0 += rows;
        }
        Ok(())
    }

    fn seq_fits(&self, t: usize) -> Result<()> {
        if self.seq_len + t > self.kv_cap {
            if self.seq_len + t <= self.opts.max_tokens {
                return Err(RuntimeError::Input(format!(
                    "sequence would exceed its cache of {} positions (grow_seq it first)", self.kv_cap)));
            }
            return Err(RuntimeError::Input(format!("sequence would exceed max_tokens = {}", self.opts.max_tokens)));
        }
        Ok(())
    }

    /// Whether prompts can be read layer by layer: experts partly in RAM, copied to the card for every piece.
    fn by_layer_ok(&self) -> bool {
        self.moe_arena.as_ref().is_some_and(|a| a.2) && self.opts.prefill_chunk >= self.moe_stage_t && self.prof.is_none()
            && self.batch_segs.borrow().is_none() && !self.verify.get() && moe_stats_path().is_none() && moe_dump_dir().is_none()
            && self.layers.iter().all(|l| l.hc.is_some() && l.moe.is_some()) && self.layer_pays
    }

    fn zero_states(&self) -> Result<()> {
        for l in &self.layers {
            if let Some(x) = &l.lin {
                self.ctx.memset(x.conv_state.view(), 0)?;
                self.ctx.memset(x.state.view(), 0)?;
            }
        }
        Ok(())
    }

    /// Before a step at `seq_len`: the 8-bit cache's group the sequence now ends in.
    fn cache_reopen(&mut self) -> Result<()> {
        // ATSE_KVC8=1: a truncation into quantized K groups re-opens the group the sequence now ends in (its rows go
        // back to the f16 ring, dequantized); groups past it are ignored by position.
        if self.kvc8 && self.seq_len < self.kvc8_closed {
            // the hybrid 8-bit cache: nothing to do while the ring still has the group's exact rows (a rejected draft)
            if self.seq_len % 128 != 0 && !(self.hyb_kv8 && self.ring_from <= self.seq_len / 128 * 128) {
                let g = self.seq_len / 128;
                self.ring_from = g * 128;
                for l in &self.layers {
                    if let Some((kb, _)) = self.hyb_kvq {
                        if l.lin.is_none() {
                            self.ctx.hyb_kvq_reopen(l.kc.view(), self.config.kv_heads, self.opts.max_tokens, g, kb)?;
                        }
                        continue;
                    }
                    if self.hyb_kv8 {
                        if l.lin.is_none() {
                            self.ctx.hyb_kv8_reopen(l.kc.view(), self.config.kv_heads, self.kv_cap, g)?;
                        }
                        continue;
                    }
                    self.ctx.kvc8_reopen(l.kc.view(), self.config.kv_heads, self.config.head_dim, self.opts.max_tokens, g)?;
                }
            }
            self.kvc8_closed = self.seq_len / 128 * 128;
        }
        Ok(())
    }

    /// Run `tokens` (≤ prefill_chunk) through the model at the current
    /// position. Writes logits of the last token, or (scoring) updates the
    /// per-token log-sum-exp state of every token.
    fn step(&mut self, tokens: &[u32], scoring: Option<&Scoring>) -> Result<()> {
        let t = tokens.len();
        if t == 0 || t > self.opts.prefill_chunk {
            return Err(RuntimeError::Input(format!("step of {t} tokens (chunk {})", self.opts.prefill_chunk)));
        }
        self.seq_fits(t)?;
        let ts = Instant::now();
        // A7: the MTP head catches up first (it uses the work buffers)
        self.mtp_pre(tokens)?;
        let t_pre = ts.elapsed();
        if let Some(p) = &self.pics {
            p.note(&mut self.spans, self.seq_len, tokens);
        }
        let ids = self.input_ids(tokens.iter().copied());
        let pos: Vec<i32> = (self.seq_len..self.seq_len + t).map(|p| p as i32).collect();
        self.rope_rows(std::iter::once((self.seq_len..self.seq_len + t, &self.spans[..])))?;
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        if self.seq_len == 0 {
            // Hybrid: a new sequence starts from zero conv and delta-rule states
            self.zero_states()?;
        }
        self.gather_host_embed(&ids)?;
        let mut tm = [ts.elapsed(); 3];
        {
            let w = &self.work;
            self.op("upload", || {
                // 12-29: the processor's part first: the first upload waits until the card has done the piece before
                self.hyper_upload(&self.words(tokens), self.seq_len)?;
                tm[0] = ts.elapsed();
                self.upload_host_embed(&ids)?;
                tm[1] = ts.elapsed();
                w.ids.upload(&as_bytes(&ids))?;
                w.pos.upload(&as_bytes(&pos))?;
                tm[2] = ts.elapsed();
                Ok(())
            })?;
        }
        if step_time_env() {
            eprintln!("[step] {t} at {}: {:.1} ms since the last; draft layer {:.1}, rows {:.1}, words {:.1}, ids {:.1}", self.seq_len,
                      self.step_end.replace(Instant::now()).elapsed().as_secs_f64() * 1e3, t_pre.as_secs_f64() * 1e3,
                      (tm[0] - t_pre).as_secs_f64() * 1e3, (tm[1] - tm[0]).as_secs_f64() * 1e3, (tm[2] - tm[1]).as_secs_f64() * 1e3);
        }
        self.cache_reopen()?;
        // 1c: experts split GPU / CPU: segment graphs between the per-layer host steps
        if t == 1 && scoring.is_none() && self.moe_seg_graphs && self.prof.is_none() && !self.pics_waiting() {
            if self.moe_seg.is_none() {
                match self.moe_seg_capture(&ids, &pos, self.kv_cap) {
                    Ok(g) => self.moe_seg = Some(g),
                    Err(e) => {
                        self.graph_error = Some(format!("MoE segment graphs: {e}"));
                        self.moe_seg_graphs = false;
                    }
                }
            }
            match &self.moe_seg {
                Some(sg) => self.moe_seg_replay(sg)?,
                None => self.enqueue(&ids, &pos, scoring, None)?,
            }
            self.mtp_post(t)?;
            kv8_note(&mut self.ring_from, self.seq_len, t);
            self.seq_len += t;
            if self.kvc8 {
                self.kvc8_closed = self.seq_len / 128 * 128;
            }
            return Ok(());
        }
        // Single-token decode: replay a captured graph (inputs were just
        // uploaded to the fixed buffers the graph reads).
        let graphable = t == 1 && scoring.is_none() && self.opts.cuda_graphs && self.prof.is_none() && !self.pics_waiting();
        if graphable && self.decode_graph.is_none() {
            let ctx = self.ctx.clone();
            let captured = ctx.capture(|| {
                self.enqueue(&ids, &pos, None, Some(self.kv_cap))
                    .map_err(|e| atse_cuda::CudaError { status: -2, message: e.to_string() })
            });
            match captured {
                Ok(g) => self.decode_graph = Some(g),
                Err(e) => {
                    // Graphs are an optimization: fall back to eager launches.
                    self.graph_error = Some(e.to_string());
                    self.opts.cuda_graphs = false;
                }
            }
        }
        match (&self.decode_graph, graphable && self.opts.cuda_graphs) {
            (Some(g), true) => g.launch()?,
            _ => self.enqueue(&ids, &pos, scoring, None)?,
        }
        self.mtp_post(t)?;
        kv8_note(&mut self.ring_from, self.seq_len, t);
        self.seq_len += t;
        if self.kvc8 {
            self.kvc8_closed = self.seq_len / 128 * 128;
        }
        Ok(())
    }

    /// The step's word rows (and picture rows) into `x` [t][hidden].
    fn enqueue_words(&self, ids: &[i32], x: DView) -> Result<()> {
        let (c, ctx, w, t, h) = (&self.config, &self.ctx, &self.work, ids.len(), self.config.hidden);
        if let Some(eq) = self.packed_table() {
            let Weights::Quant { p, group, bits, sym, .. } = &eq.w else {
                return Err(RuntimeError::Unsupported("quantized embedding: not an RTN table".into()));
            };
            self.op("embedding", || {
                Ok(ctx.embed_quant(p.view(), v(&w.ids, t * 4)?, x, t, c.vocab, h, *bits, *group, *sym, ids)?)
            })?;
        } else if let Some(embed) = &self.embed {
            if self.host_embed.is_none() {
                self.op("embedding", || Ok(ctx.embedding(embed.view(), v(&w.ids, t * 4)?, x, t, h, c.vocab, ids)?))?;
            }
        } else if let Some(hf) = &self.host_fast {
            self.op("embedding", || Ok(ctx.embedding(hf.rows.view(), hf.iota.view(), x, t, h, t, &hf.iota_h[..t])?))?;
        }
        if let Some(p) = &self.pics {
            p.put(ctx, x)?;
        }
        Ok(())
    }

    /// Enqueue the forward pass for tokens already uploaded to `work.ids` /
    /// `work.pos`. `ids` / `pos` are the host copies (for validation only).
    /// `n_ctx_bound` fixes attention launch shapes (graph capture).
    /// Hybrid mixer of one layer: x stays the residual input, `o` receives the mixer output (after o_proj /
    /// out_proj), as the generic path leaves it for the residual add.
    /// - linear attention: in_proj_qkv / z / b / a, causal conv + SiLU, q / k L2 norm, g / beta, recurrent gated delta
    ///   rule (state carried across steps), gated RMSNorm, out_proj;
    /// - full attention: q (with gate) / k / v projections, q / k norm + partial RoPE + half KV store, attention over the
    ///   cache, sigmoid output gate, o_proj.
    /// Multi-user step 3 (2026-12-11): the rows are split into `segs`, consecutive rows of one sequence each, with that
    /// sequence's cache / state. The norms and projections run once over all rows (one weight read for every user);
    /// the conv, delta rule, KV store and attention run per segment. One segment = the single-sequence path.
    #[allow(clippy::too_many_arguments)]
    fn hyb_mixer(&self, li: usize, l: &Layer, segs: &[SegState], x: DView, xn: DView, attn: DView, o: DView, posv: DView,
                 pos: &[i32], t: usize, n_ctx_bound: Option<usize>) -> Result<()> {
        let c = &self.config;
        let ctx = &self.ctx;
        let w = &self.work;
        let hy = c.hybrid.as_ref().ok_or_else(|| RuntimeError::Unsupported("hyb_mixer without a hybrid config".into()))?;
        let qw = self.hyb.as_ref().ok_or_else(|| RuntimeError::Unsupported("hyb_mixer without its scratch".into()))?;
        let (h, qd) = (c.hidden, c.heads * c.head_dim);
        if segs.iter().map(|s| s.rows).sum::<usize>() != t || segs.is_empty() {
            return Err(RuntimeError::Input("hyb_mixer: segments do not cover the rows".into()));
        }
        let rows = |buf: DView, r0: usize, n: usize, w: usize| buf.slice((r0 * w * 4) as u64, (n * w * 4) as u64);
        if l.hc.is_none() {
            self.op("norm", || self.norm_rows(x, l.ln1.view(), xn, t, h, c.rms_eps))?;
        } else if segs.len() != 1 {
            return Err(RuntimeError::Unsupported("hyper-connection models run one sequence at a time".into()));
        }
        match &l.lin {
            Some(lin) => {
                let (kd, vd, nv) = (hy.k_heads * hy.k_dim, hy.v_heads * hy.v_dim, hy.v_heads);
                let cc = 2 * kd + vd;
                let (lqkv, lconv, lz) = (v(&qw.lqkv, t * cc * 4)?, v(&qw.lconv, t * cc * 4)?, v(&qw.lz, t * vd * 4)?);
                let (lb, la, lgb) = (v(&qw.lb, t * nv * 4)?, v(&qw.la, t * nv * 4)?, v(&qw.lgb, t * 2 * nv * 4)?);
                self.op("linear.qkv", || {
                    self.linear(&lin.qkv, xn, lqkv, t)?;
                    self.linear(&lin.z, xn, lz, t)?;
                    self.linear(&lin.b, xn, lb, t)?;
                    self.linear(&lin.a, xn, la, t)
                })?;
                self.op("linear_attn", || {
                    // a verify step runs the recurrent kernel (the decode step's arithmetic per token); else the
                    // backend's choice (ATSE_HYB_DELTA)
                    let mode = if self.verify.get() { 1 } else { 0 };
                    let tab_rows = self.hyb_tab_rows.get();
                    if !segs.is_empty() && tab_rows == segs.len() && segs.iter().all(|sg| sg.rows == 1) {
                        // multi-user batch with the pointer table (A3, 2026-12-12): one launch each for every user
                        let tab = self.hyb_tab.as_ref().expect("hyb_tab_rows > 0").view();
                        let base = (li * 2 * MAX_BATCH * 8) as u64;
                        let (tc, ts) = (tab.slice(base, (t * 8) as u64)?, tab.slice(base + (MAX_BATCH * 8) as u64, (t * 8) as u64)?);
                        ctx.hyb_gbeta(lb, la, lin.a_log.view(), lin.dt_bias.view(), lgb, t, nv)?;
                        ctx.hyb_conv_silu_batch(lqkv, lin.conv.view(), tc, lconv, t, cc)?;
                        ctx.hyb_l2norm_qk(lconv, t, hy.k_heads, cc)?;
                        ctx.hyb_delta_rule_batch(lconv, lgb, ts, rows(attn, 0, t, vd)?, t, nv, hy.k_heads, cc, hy.v_dim, vd)?;
                        self.gated_norm(rows(attn, 0, t, vd)?, lz, lin.norm.view(), t, nv, hy.v_dim, vd, c.rms_eps)?;
                        return Ok(());
                    }
                    if tab_rows > 0 && tab_rows < segs.len() && segs[..tab_rows].iter().all(|sg| sg.rows == 1) {
                        // M1.4 mixed step (2026-12-12): the leading one-row segments (generating users) through the
                        // pointer table, the remaining segments (a prompt chunk) on their own state
                        let tb = tab_rows;
                        let tab = self.hyb_tab.as_ref().expect("hyb_tab_rows > 0").view();
                        let base = (li * 2 * MAX_BATCH * 8) as u64;
                        let (tc, ts) = (tab.slice(base, (tb * 8) as u64)?, tab.slice(base + (MAX_BATCH * 8) as u64, (tb * 8) as u64)?);
                        ctx.hyb_gbeta(lb, la, lin.a_log.view(), lin.dt_bias.view(), lgb, t, nv)?;
                        ctx.hyb_conv_silu_batch(rows(lqkv, 0, tb, cc)?, lin.conv.view(), tc, rows(lconv, 0, tb, cc)?, tb, cc)?;
                        let mut r0 = tb;
                        for sg in &segs[tb..] {
                            let n = sg.rows;
                            let (conv_state, _) = sg.lin.ok_or_else(|| {
                                RuntimeError::Input("hyb_mixer: linear-attention layer without a recurrent state".into())
                            })?;
                            ctx.hyb_conv_silu(rows(lqkv, r0, n, cc)?, lin.conv.view(), conv_state, rows(lconv, r0, n, cc)?, n, cc)?;
                            r0 += n;
                        }
                        ctx.hyb_l2norm_qk(lconv, t, hy.k_heads, cc)?;
                        ctx.hyb_delta_rule_batch(rows(lconv, 0, tb, cc)?, rows(lgb, 0, tb, 2 * nv)?, ts, rows(attn, 0, tb, vd)?,
                                                 tb, nv, hy.k_heads, cc, hy.v_dim, vd)?;
                        let mut r0 = tb;
                        for sg in &segs[tb..] {
                            let n = sg.rows;
                            let (_, state) = sg.lin.expect("checked above");
                            ctx.hyb_delta_rule_mode(rows(lconv, r0, n, cc)?, rows(lgb, r0, n, 2 * nv)?, state,
                                                    rows(attn, r0, n, vd)?, n, nv, hy.k_heads, cc, hy.v_dim, vd, mode)?;
                            r0 += n;
                        }
                        self.gated_norm(rows(attn, 0, t, vd)?, lz, lin.norm.view(), t, nv, hy.v_dim, vd, c.rms_eps)?;
                        return Ok(());
                    }
                    if segs.len() > 1 {
                        // multi-user batch (A3, 2026-12-12): only the conv and the delta rule read a user's own state;
                        // the row-wise kernels (gate / beta, q / k L2 norm, gated norm) run once over every row
                        ctx.hyb_gbeta(lb, la, lin.a_log.view(), lin.dt_bias.view(), lgb, t, nv)?;
                        let mut r0 = 0;
                        for sg in segs {
                            let n = sg.rows;
                            let (conv_state, _) = sg.lin.ok_or_else(|| {
                                RuntimeError::Input("hyb_mixer: linear-attention layer without a recurrent state".into())
                            })?;
                            ctx.hyb_conv_silu(rows(lqkv, r0, n, cc)?, lin.conv.view(), conv_state, rows(lconv, r0, n, cc)?, n, cc)?;
                            r0 += n;
                        }
                        ctx.hyb_l2norm_qk(lconv, t, hy.k_heads, cc)?;
                        let mut r0 = 0;
                        for sg in segs {
                            let n = sg.rows;
                            let (_, state) = sg.lin.expect("checked above");
                            ctx.hyb_delta_rule_mode(rows(lconv, r0, n, cc)?, rows(lgb, r0, n, 2 * nv)?, state,
                                                    rows(attn, r0, n, vd)?, n, nv, hy.k_heads, cc, hy.v_dim, vd, mode)?;
                            r0 += n;
                        }
                        self.gated_norm(rows(attn, 0, t, vd)?, lz, lin.norm.view(), t, nv, hy.v_dim, vd, c.rms_eps)?;
                        return Ok(());
                    }
                    if debug_skip("lin") {
                        return Ok(());
                    }
                    let mut r0 = 0;
                    for sg in segs {
                        let n = sg.rows;
                        let (conv_state, state) = sg.lin.ok_or_else(|| {
                            RuntimeError::Input("hyb_mixer: linear-attention layer without a recurrent state".into())
                        })?;
                        let (sqkv, sconv, sz) = (rows(lqkv, r0, n, cc)?, rows(lconv, r0, n, cc)?, rows(lz, r0, n, vd)?);
                        let (sb, sa, sgb) = (rows(lb, r0, n, nv)?, rows(la, r0, n, nv)?, rows(lgb, r0, n, 2 * nv)?);
                        let sattn = rows(attn, r0, n, vd)?;
                        // S2: a verify step of the active sequence keeps the state after each token for rollback
                        let snap = match &self.tok_snap {
                            Some((cs, ss)) if self.tok_snap_on.get() && mode == 1 && segs.len() == 1 && n >= 2
                                && n - 1 <= tok_snap_n(c) && li < self.layers.len() => {
                                let (cb, sb) = ((3 * cc * 4) as u64, Context::hyb_state_bytes(nv, hy.v_dim));
                                let j = (lin_ord(hy, li) * tok_snap_n(c)) as u64;
                                let ss = if snap_replay_env() {
                                    let z = snap_slot(c, hy).2;
                                    ss.view().slice(lin_ord(hy, li) as u64 * z, z)?
                                } else {
                                    ss.view().slice(j * sb, (n - 1) as u64 * sb)?
                                };
                                Some((cs.view().slice(j * cb, (n - 1) as u64 * cb)?, ss))
                            }
                            _ => None,
                        };
                        match snap {
                            Some((cs, _)) => ctx.hyb_conv_silu_snap(sqkv, lin.conv.view(), conv_state, sconv, n, cc, cs)?,
                            None => ctx.hyb_conv_silu(sqkv, lin.conv.view(), conv_state, sconv, n, cc)?,
                        }
                        ctx.hyb_l2norm_qk(sconv, n, hy.k_heads, cc)?;
                        ctx.hyb_gbeta(sb, sa, lin.a_log.view(), lin.dt_bias.view(), sgb, n, nv)?;
                        match snap {
                            Some((_, ss)) if snap_replay_env() => {
                                let (ox, og, _) = snap_slot(c, hy);
                                let k = (n - 1) as u64 * 4;
                                ctx.copy(ss, state.slice(0, Context::hyb_state_bytes(nv, hy.v_dim))?)?;
                                ctx.copy(ss.slice(ox, k * cc as u64)?, sconv.slice(0, k * cc as u64)?)?;
                                ctx.copy(ss.slice(og, k * 2 * nv as u64)?, sgb.slice(0, k * 2 * nv as u64)?)?;
                                ctx.hyb_delta_rule_mode(sconv, sgb, state, sattn, n, nv, hy.k_heads, cc, hy.v_dim, vd, 1)?
                            }
                            Some((_, ss)) => ctx.hyb_delta_rule_snap(sconv, sgb, state, sattn, n, nv, hy.k_heads, cc, hy.v_dim, vd, ss)?,
                            None => ctx.hyb_delta_rule_mode(sconv, sgb, state, sattn, n, nv, hy.k_heads, cc, hy.v_dim, vd, mode)?,
                        }
                        self.gated_norm(sattn, sz, lin.norm.view(), n, nv, hy.v_dim, vd, c.rms_eps)?;
                        r0 += n;
                    }
                    Ok(())
                })?;
            }
            None => {
                let mut qkv = Vec::new();
                self.op("linear.qkv", || {
                    qkv = self.project(&l.qkv, xn, t, &w.qkv1, &[&w.q, &w.k, &w.v])?;
                    Ok(())
                })?;
                let (qg, k, vv) = (qkv[0], qkv[1], qkv[2]);
                debug_assert!(!self.kv_only.get() || segs.len() == 1);
                let qc = v(&qw.qc, t * qd * 4)?;
                if !segs.is_empty() && self.hyb_att_rows.get() == segs.len() && segs.iter().all(|sg| sg.rows == 1) {
                    // multi-user batch through the pointer table (A3, 2026-12-12): one launch each for every user
                    let (qn, kn) = match (&l.q_norm, &l.k_norm) {
                        (Some(a), Some(b)) => (a.view(), b.view()),
                        _ => return Err(RuntimeError::Unsupported("Hybrid full attention without q / k norms".into())),
                    };
                    let tab = self.hyb_tab.as_ref().expect("hyb_att_rows > 0").view();
                    let base = (li * 2 * MAX_BATCH * 8) as u64;
                    let (tk, tv) = (tab.slice(base, (t * 8) as u64)?, tab.slice(base + (MAX_BATCH * 8) as u64, (t * 8) as u64)?);
                    let mt = self.opts.max_tokens;
                    let kv8 = self.hyb_kv8;
                    // each user's cache capacity (A4 paged KV)
                    let caps = Some(self.hyb_caps.as_ref().expect("hyb_att_rows > 0").view());
                    self.op("rope+kv_store", || {
                        if kv8 {
                            // 8-bit cache: rope (row-wise, k back into its f32 rows), then each user's store
                            ctx.hyb_qk_rope_kout(qg, k, qn, kn, qc, posv, t, c.heads, c.kv_heads, c.head_dim, c.rot_dim,
                                                 c.rms_eps, c.rope_theta)?;
                            return Ok(ctx.hyb_kv8_store_batch(k, vv, tk, tv, posv, caps, t, c.kv_heads, mt)?);
                        }
                        Ok(ctx.hyb_qk_rope_kv_batch(qg, k, vv, qn, kn, qc, tk, tv, posv, caps, t, c.heads, c.kv_heads,
                                                    c.head_dim, c.rot_dim, mt, c.rms_eps, c.rope_theta)?)
                    })?;
                    // graph capture fixes the launch at max_tokens (splits past a user's position return at once)
                    let n_ctx = n_ctx_bound.unwrap_or(*pos.iter().max().expect("t >= 1") as usize + 1);
                    let sc = self.hyb_att_scratch.as_ref().expect("hyb_att_rows > 0").view();
                    self.op("attention", || {
                        if kv8 {
                            ctx.hyb_kv8_attn_decode_batch(qc, tk, tv, posv, caps, attn, sc, t, c.heads, c.kv_heads, mt, n_ctx)?;
                        } else {
                            ctx.hyb_attn_decode_batch(qc, tk, tv, posv, caps, attn, sc, t, c.heads, c.kv_heads, c.head_dim, mt,
                                                      n_ctx)?;
                        }
                        Ok(ctx.hyb_attn_gate(attn, qg, t, c.heads, c.head_dim)?)
                    })?;
                } else if self.hyb_att_rows.get() > 0 && self.hyb_att_rows.get() < segs.len()
                    && segs[..self.hyb_att_rows.get()].iter().all(|sg| sg.rows == 1) {
                    // M1.4 mixed step (2026-12-12): generating users' rows through the pointer table, then each
                    // remaining segment (a prompt chunk) with its own cache; the output gate once over every row
                    let tb = self.hyb_att_rows.get();
                    let (qn, kn) = match (&l.q_norm, &l.k_norm) {
                        (Some(a), Some(b)) => (a.view(), b.view()),
                        _ => return Err(RuntimeError::Unsupported("Hybrid full attention without q / k norms".into())),
                    };
                    let kvd = c.kv_heads * c.head_dim;
                    let tab = self.hyb_tab.as_ref().expect("hyb_att_rows > 0").view();
                    let base = (li * 2 * MAX_BATCH * 8) as u64;
                    let (tk, tv) = (tab.slice(base, (tb * 8) as u64)?, tab.slice(base + (MAX_BATCH * 8) as u64, (tb * 8) as u64)?);
                    let mt = self.opts.max_tokens;
                    let kv8 = self.hyb_kv8;
                    let caps = Some(self.hyb_caps.as_ref().expect("hyb_att_rows > 0").view());
                    let (qgb, kb, vb, qcb) = (rows(qg, 0, tb, 2 * qd)?, rows(k, 0, tb, kvd)?, rows(vv, 0, tb, kvd)?, rows(qc, 0, tb, qd)?);
                    let posb = posv.slice(0, (tb * 4) as u64)?;
                    self.op("rope+kv_store", || {
                        if kv8 {
                            ctx.hyb_qk_rope_kout(qgb, kb, qn, kn, qcb, posb, tb, c.heads, c.kv_heads, c.head_dim, c.rot_dim,
                                                 c.rms_eps, c.rope_theta)?;
                            return Ok(ctx.hyb_kv8_store_batch(kb, vb, tk, tv, posb, caps, tb, c.kv_heads, mt)?);
                        }
                        Ok(ctx.hyb_qk_rope_kv_batch(qgb, kb, vb, qn, kn, qcb, tk, tv, posb, caps, tb, c.heads, c.kv_heads,
                                                    c.head_dim, c.rot_dim, mt, c.rms_eps, c.rope_theta)?)
                    })?;
                    let n_ctx = *pos[..tb].iter().max().expect("tb >= 1") as usize + 1;
                    let sc = self.hyb_att_scratch.as_ref().expect("hyb_att_rows > 0").view();
                    let attb = rows(attn, 0, tb, qd)?;
                    self.op("attention", || {
                        if kv8 {
                            ctx.hyb_kv8_attn_decode_batch(qcb, tk, tv, posb, caps, attb, sc, tb, c.heads, c.kv_heads, mt, n_ctx)?;
                        } else {
                            ctx.hyb_attn_decode_batch(qcb, tk, tv, posb, caps, attb, sc, tb, c.heads, c.kv_heads, c.head_dim, mt,
                                                      n_ctx)?;
                        }
                        Ok(())
                    })?;
                    let mut r0 = tb;
                    for sg in &segs[tb..] {
                        let n = sg.rows;
                        self.hyb_full_seg(l, sg, rows(qg, r0, n, 2 * qd)?, rows(k, r0, n, kvd)?, rows(vv, r0, n, kvd)?,
                                          rows(qc, r0, n, qd)?, rows(attn, r0, n, qd)?, posv.slice((r0 * 4) as u64, (n * 4) as u64)?,
                                          &pos[r0..r0 + n], n, None, false)?;
                        r0 += n;
                    }
                    self.op("attention", || Ok(ctx.hyb_attn_gate(attn, qg, t, c.heads, c.head_dim)?))?;
                } else if segs.len() == 1 {
                    if let Some(hc) = &l.hc {
                        self.hyper_index(hc, xn, posv, t)?;
                    }
                    self.hyb_full_seg(l, &segs[0], qg, k, vv, qc, attn, posv, pos, t, n_ctx_bound, true)?;
                } else {
                    let kvd = c.kv_heads * c.head_dim;
                    let mut r0 = 0;
                    for sg in segs {
                        let n = sg.rows;
                        self.hyb_full_seg(l, sg, rows(qg, r0, n, 2 * qd)?, rows(k, r0, n, kvd)?, rows(vv, r0, n, kvd)?,
                                          rows(qc, r0, n, qd)?, rows(attn, r0, n, qd)?, posv.slice((r0 * 4) as u64, (n * 4) as u64)?,
                                          &pos[r0..r0 + n], n, None, false)?;
                        r0 += n;
                    }
                    // A3 (2026-12-12): the output gate is row-wise: once over every user's rows
                    self.op("attention", || Ok(ctx.hyb_attn_gate(attn, qg, t, c.heads, c.head_dim)?))?;
                }
            }
        }
        if self.kv_only.get() {
            return Ok(());
        }
        self.op("linear.o", || self.linear(&l.o, attn, o, t))
    }

    /// Hybrid full-attention part of one row segment (one user's rows): q / k norm + partial RoPE + KV store into the
    /// segment's cache, attention over it, output gate. `qg` / `k` / `vv` / `qc` / `attn` / `posv` / `pos` are that
    /// segment's rows. A single segment over all rows is the 2026-12-10 code path unchanged.
    #[allow(clippy::too_many_arguments)]
    fn hyb_full_seg(&self, l: &Layer, sg: &SegState, qg: DView, k: DView, vv: DView, qc: DView, attn: DView, posv: DView,
                    pos: &[i32], t: usize, n_ctx_bound: Option<usize>, gate: bool) -> Result<()> {
        let c = &self.config;
        let ctx = &self.ctx;
        let w = &self.work;
        let (d, qd) = (c.head_dim, c.heads * c.head_dim);
        let (qn, kn) = match (&l.q_norm, &l.k_norm) {
            (Some(a), Some(b)) => (a.view(), b.view()),
            _ => return Err(RuntimeError::Unsupported("Hybrid full attention without q / k norms".into())),
        };
        if let Some((kb, vb)) = self.hyb_kvq {
            // 2026-12-09 packed long-context cache: rope (k back into its f32 buffer), store, then one decode
            // launch per token (t == 1, verify) or the tensor-core prompt kernel over all t tokens
            self.op("rope+kv_store", || {
                ctx.hyb_qk_rope_kout(qg, k, qn, kn, qc, posv, t, c.heads, c.kv_heads, d, c.rot_dim, c.rms_eps,
                                     c.rope_theta)?;
                Ok(ctx.hyb_kvq_store(k, vv, sg.kc, sg.vc, posv, t, c.kv_heads, self.opts.max_tokens,
                                     pos, kb, vb)?)
            })?;
            if self.kv_only.get() {
                return Ok(());
            }
            let mt = self.opts.max_tokens;
            self.op("attention", || {
                if t == 1 || self.verify.get() {
                    let ns = hyb_kvq_nsplit(mt);
                    for s0 in 0..t {
                        let qs = qc.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                        let os = attn.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                        let ps = posv.slice((s0 * 4) as u64, 4)?;
                        ctx.hyb_kvq_attn_decode(qs, sg.kc, sg.vc, ps, os, w.scores.view(), c.heads,
                                                c.kv_heads, mt, ns, kb, vb)?;
                    }
                } else if let (true, Some((kd, vd))) = (hyb_kvq_ref(), &w.kvc8_deq) {
                    let nc = *pos.iter().max().expect("t >= 1") as usize + 1;
                    ctx.hyb_kvq_dequant(sg.kc, sg.vc, kd.view(), vd.view(), c.kv_heads, mt, mt, nc, kb, vb)?;
                    let qb = self.opts.attention_block.max(1).min(t);
                    let mut s0 = 0;
                    while s0 < t {
                        let n = qb.min(t - s0);
                        let qs = qc.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                        let os = attn.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                        let ps = posv.slice((s0 * 4) as u64, (n * 4) as u64)?;
                        ctx.attention(qs, kd.view(), vd.view(), ps, os, w.scores.view(), n, c.heads, c.kv_heads, d, mt,
                                      &pos[s0..s0 + n], n_ctx_bound, true)?;
                        s0 += n;
                    }
                } else {
                    ctx.hyb_kvq_attn_prefill(qc, sg.kc, sg.vc, posv, attn, t, c.heads, c.kv_heads, mt,
                                             pos, kb, vb)?;
                }
                if gate { ctx.hyb_attn_gate(attn, qg, t, c.heads, d)?; } Ok(())
            })?;
            return Ok(());
        }
        let kv8 = self.hyb_kv8;
        self.op("rope+kv_store", || {
            if kv8 {
                return Ok(ctx.hyb_qk_rope_kv8(qg, k, vv, qn, kn, qc, sg.kc, sg.vc, posv, t, c.heads,
                                              c.kv_heads, d, c.rot_dim, sg.cap, pos, c.rms_eps,
                                              c.rope_theta)?);
            }
            Ok(ctx.hyb_qk_rope_kv(qg, k, vv, qn, kn, qc, sg.kc, sg.vc, posv, t, c.heads, c.kv_heads, d,
                                  c.rot_dim, sg.cap, pos, c.rms_eps, c.rope_theta)?)
        })?;
        if self.kv_only.get() {
            return Ok(());
        }
        if let Some(hc) = &l.hc {
            if self.hyper_attend(hc, qc, sg.kc, sg.vc, posv, attn, pos, t, sg.cap, n_ctx_bound.is_some(), kv8,
                                 w.kv_copy())? {
                if gate {
                    self.op("attention", || Ok(ctx.hyb_attn_gate(attn, qg, t, c.heads, d)?))?;
                }
                return Ok(());
            }
        }
        let n_ctx = n_ctx_bound.unwrap_or(pos[t - 1] as usize + 1);
        let verify = self.verify.get();
        let split_ok = (t == 1 || verify) && d == 256
            && ctx.hyb_attn_decode_scratch_bytes(c.heads, n_ctx).is_some_and(|b| b <= w.scores.bytes());
        if split_ok {
            // 2026-12-04: split-K decode attention for head_dim 256 (the generic path scanned every position
            // with one block per head: a 4B hybrid model at 16K context 47 vs 124 tok/s at a short one). A verify step
            // (2026-12-05) runs it once per token, as the decode step would.
            self.op("attention", || {
                for s0 in 0..t {
                    let qs = qc.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                    let os = attn.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                    let ps = posv.slice((s0 * 4) as u64, 4)?;
                    let nc = n_ctx_bound.unwrap_or(pos[s0] as usize + 1);
                    if kv8 {
                        ctx.hyb_kv8_attn_decode(qs, sg.kc, sg.vc, ps, os, w.scores.view(), c.heads,
                                                c.kv_heads, sg.cap, nc)?;
                    } else {
                        ctx.hyb_attn_decode(qs, sg.kc, sg.vc, ps, os, w.scores.view(), c.heads,
                                            c.kv_heads, d, sg.cap, nc)?;
                    }
                }
                if gate { ctx.hyb_attn_gate(attn, qg, t, c.heads, d)?; } Ok(())
            })?;
            return Ok(());
        }
        if kv8 && t == 1 {
            return Err(RuntimeError::Unsupported("Hybrid 8-bit cache: decode attention scratch too small".into()));
        }
        self.op("attention", || {
            // 8-bit cache: prompt steps attend over an f16 copy of this layer's positions so far
            let copy_rows = hyper::copy_ctx(c, self.opts.max_tokens);
            let (kcv, vcv) = match w.kv_copy() {
                Some(_) if kv8 && self.snap_states.is_some() && self.tok_snap_on.get() => {
                    return Err(RuntimeError::Unsupported("draft step needs the cache copy that shares its states' memory".into()));
                }
                Some((kd, vd)) if kv8 => {
                    let nc = *pos.iter().max().expect("t >= 1") as usize + 1;
                    ctx.hyb_kv8_dequant(sg.kc, sg.vc, kd, vd, c.kv_heads, sg.cap, copy_rows, nc)?;
                    (kd, vd)
                }
                _ if kv8 => return Err(RuntimeError::Unsupported("Hybrid 8-bit cache without its f16 scratch".into())),
                _ => (sg.kc, sg.vc),
            };
            let fit = (w.scores.bytes() / Context::attention_scratch_bytes(1, c.heads, d, hyper::plain_ctx(c, self.opts.max_tokens))).max(1);
            let qb = if verify { 1 } else { self.opts.attention_block.max(1).min(t).min(fit as usize) };
            // the f16 copy of the 8-bit cache has this many rows per head; the f16 cache its capacity
            let stride = if kv8 { copy_rows } else { sg.cap };
            let mut s0 = 0;
            // 12-20: prompt chunks on the tensor-core kernel (f16 K / V of any capacity, consecutive positions)
            if !verify && t >= 16 && d == 256 && self.hyb_attn_tc {
                ctx.hyb_attn_prefill(qc, kcv, vcv, posv, attn, t, c.heads, c.kv_heads, stride, pos)?;
                s0 = t;
            }
            while s0 < t {
                let n = qb.min(t - s0);
                let qs = qc.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                let os = attn.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                let ps = posv.slice((s0 * 4) as u64, (n * 4) as u64)?;
                ctx.attention(qs, kcv, vcv, ps, os, w.scores.view(), n, c.heads, c.kv_heads, d,
                              stride, &pos[s0..s0 + n], n_ctx_bound, true)?;
                s0 += n;
            }
            if gate { ctx.hyb_attn_gate(attn, qg, t, c.heads, d)?; } Ok(())
        })?;
        Ok(())
    }

    /// Routed MoE MLP of one layer on `xn` [t][hidden] (normalized), result in `o` [t][hidden]: the shared expert, then
    /// router logits on the GPU, top-k on the host (one synchronous copy each way per layer), then each chosen expert
    /// on the rows routed to it (gather, gate / up, SiLU-mul, down, weighted scatter-add into `o`).
    /// X5 / 1c: the host part of a split MoE layer, after its routing and input were copied to the logits buffer
    /// (packed) or are still in their own buffers: download, the GPU's hot experts, the CPU's cold experts, their sum
    /// added to o. Runs eagerly, also between the segment graphs of a split decode step.
    /// 12-20: the guests back into the staging arenas after a prompt used them (moe_guest_build).
    fn moe_guests_load(&self) -> Result<()> {
        if self.moe_guest_ok.get() || self.moe_guest_off.get() || self.moe_guests.borrow().is_empty() {
            return Ok(());
        }
        let Some((arena, _, _)) = &self.moe_arena else { return Ok(()) };
        // 12-29: the few words between a prompt and the first word of its answer: the places change right after that word
        // (moe_follow), so the copy (530 MiB, 20 ms) waits until then and the processor runs these experts
        if self.moe_tail.get() && !self.moe_prior.is_empty() && guests_late_env() {
            return self.moe_guests_switch(false);
        }
        self.op("moe.guests", || {
            // the last staged layer started copying the first layer's block for a next chunk: after that copy
            self.ctx.side_join()?;
            self.moe_arena_copy.set([usize::MAX; 2]);
            for &MoePlace { l, e, off, .. } in self.moe_guests.borrow().iter() {
                let m = self.layers[l].moe.as_ref().expect("a guest's layer");
                let ExpertW::Host(hx) = &m.experts[e] else { continue };
                let n = moe_stage_bytes(&hx.0);
                self.moe_place_copy(m, e, n, arena.view().slice(off, n)?)?;
            }
            Ok(())
        })?;
        self.moe_guest_ok.set(true);
        Ok(())
    }

    /// 12-29: takes the guests out of the expert tables (the processor runs them), or puts them back (their bytes follow with
    /// moe_guests_load).
    fn moe_guests_switch(&self, on: bool) -> Result<()> {
        if self.moe_guest_off.get() != on {
            return Ok(());
        }
        let (arena, amax, _) = self.moe_arena.as_ref().expect("guests live in the arenas");
        let mut by: BTreeMap<usize, Vec<(usize, u64)>> = BTreeMap::new();
        self.moe_guests.borrow().iter().for_each(|p| by.entry(p.l).or_default().push((p.e, p.off)));
        for (l, v) in by {
            let m = self.layers[l].moe.as_ref().expect("a guest's layer");
            let (tab, stab) = (m.dev.as_ref().expect("expert table").0.view(), m.stab.as_ref().expect("staged table"));
            let get = |b: DView| -> Result<Vec<u8>> {
                Ok(self.ctx.download_i32(b, m.experts.len() * 14)?.iter().flat_map(|x| x.to_le_bytes()).collect())
            };
            let mut t = get(tab)?;
            let st = if on { get(stab.view())? } else { Vec::new() };
            for (e, off) in v {
                let row = &mut t[e * 56..(e + 1) * 56];
                if on {
                    let from = arena.view().ptr() + m.spar as u64 * amax + m.soff[e];
                    row.copy_from_slice(&moe_place_entry(&st, e, from, arena.view().ptr() + off));
                } else {
                    row.fill(0);
                }
                m.guest[e].set(on);
            }
            self.ctx.upload_into(tab, &t)?;
        }
        self.moe_guest_off.set(!on);
        Ok(())
    }

    /// A routed step's bookkeeping, and the experts the processor runs: (row, expert, weight).
    fn moe_host_slots<'a>(&self, m: &'a MoeLayer, ix: &[i32], wt: &[f32], peer: bool) -> Vec<(usize, &'a crate::moe_cpu::HostExpert, f32)> {
        let c = &self.config;
        let mc = c.moe.as_ref().expect("a MoE layer");
        let k = mc.top_k;
        if let Some(lr) = &self.moe_learn {
            lr.borrow_mut().add(m.layer, ix.iter().zip(wt).map(|(&e, &w)| (e as usize, w)));
        }
        if self.moe_conv_on.get() && m.layer + mc.first_dense < c.layers {
            let mut st = self.moe_conv_step.borrow_mut();
            if st.1.last().is_none_or(|x| x.0 >= m.layer) {
                drop(st);
                self.moe_conv_commit();
                st = self.moe_conv_step.borrow_mut();
                st.0 = self.seq_len;
            }
            st.1.push((m.layer, ix.to_vec()));
        }
        let mut slots = Vec::new();
        for (s, (&e, &wgt)) in ix.iter().zip(wt).enumerate() {
            if peer && m.on_peer.get(e as usize).copied().unwrap_or(false) {
                continue;
            }
            if m.guest.get(e as usize).is_some_and(|c| c.get()) || m.loan.get(e as usize).is_some_and(|c| c.get()) {
                continue;
            }
            if let Some(ExpertW::Host(hx)) = m.experts.get(e as usize) {
                slots.push((s / k, &hx.0, wgt));
            }
        }
        slots
    }

    /// 12-29: the processor's side of a step launched as one graph: per layer it waits for the routing, runs its experts and raises
    /// the flag the card waits for.
    fn moe_signal_replay(&self, sg: &MoeSegGraph, sig: &atse_cuda::PinnedBuffer) -> Result<()> {
        use std::sync::atomic::{AtomicU32, Ordering};
        let (hin, hout, _) = self.moe_hio.as_ref().expect("signals need the page-locked copies");
        let mc = self.config.moe.as_ref().expect("a MoE model");
        let (h, k) = (self.config.hidden, mc.top_k);
        // SAFETY: page-locked words (64-byte steps, so aligned) that live as long as the engine; the card writes them too
        let word = |i: usize| unsafe { &*sig.as_ptr().add(i * 64).cast::<AtomicU32>() };
        self.moe_guests_load()?;
        // the step before reads its flags until its last layer is done
        self.ctx.synchronize()?;
        if word(2 * SIG_LAYERS).swap(0, Ordering::SeqCst) != 0 {
            return Err(RuntimeError::Unsupported("the card waited over a second for the processor; the last step is not valid".into()));
        }
        (0..sg.steps.len()).for_each(|i| {
            word(i).store(0, Ordering::SeqCst);
            word(SIG_LAYERS + i).store(0, Ordering::SeqCst);
        });
        // whatever ends this function early (an error, a panic) must not leave the card waiting
        struct Free<'a>(&'a dyn Fn(usize) -> &'a AtomicU32, usize);
        impl Drop for Free<'_> {
            fn drop(&mut self) {
                for i in 0..self.1 {
                    let _ = (self.0)(SIG_LAYERS + i).compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);
                }
            }
        }
        let _free = Free(&word, sg.steps.len());
        sg.graphs[0].launch()?;
        self.ctx.flush()?;
        let mut before: Option<(usize, crate::moe_cpu::Scratch)> = None;   // the last layer's rows and input
        for (i, st) in sg.steps.iter().enumerate() {
            let m = self.layers[st.li].moe.as_ref().expect("a captured MoE layer");
            let t = st.t;
            let t0 = Instant::now();
            let flag = word(i);
            let ahead = match before.take().filter(|b| b.0 == t && moe_guess_most() > 0) {
                Some((_, x)) => self.moe_guess_read(st.li, &x, t, &|| flag.load(Ordering::Relaxed) != 0),
                None => Vec::new(),
            };
            let mut n = 0u32;
            while word(i).load(Ordering::Acquire) == 0 {
                std::hint::spin_loop();
                n = n.wrapping_add(1);
                if n % 4096 == 0 && t0.elapsed().as_secs_f64() > 2.0 {
                    // a card that stopped with an error says so here
                    self.ctx.synchronize()?;
                    return Err(RuntimeError::Unsupported("no routing from the card".into()));
                }
            }
            let tw = t0.elapsed().as_secs_f64();
            // SAFETY: the card wrote these words before its flag and writes them again only after this layer's answer
            let all = unsafe { std::slice::from_raw_parts(hin.as_ptr().cast::<f32>(), t * h + 2 * t * k) };
            let ix: Vec<i32> = all[t * h + t * k..].iter().map(|f| f.to_bits() as i32).collect();
            let slots = self.moe_host_slots(m, &ix, &all[t * h..t * h + t * k], false);
            if moe_trace() && !ahead.is_empty() {
                moe_guess_note(t, ahead.len(), ahead.iter().filter(|&&e| ix.contains(&(e as i32))).count());
            }
            let t1 = Instant::now();
            let mut xh = crate::moe_cpu::Scratch::f32(t * h);
            xh.copy_from_slice(&all[..t * h]);
            if !slots.is_empty() {
                // SAFETY: the card reads hout only after the flag below
                let out = unsafe { std::slice::from_raw_parts_mut(hout.as_mut_ptr().cast::<f32>(), t * h) };
                crate::moe_cpu::experts(crate::moe_cpu::pool(), &xh, h, mc.inter, t, &slots, out);
            }
            let t2 = Instant::now();
            word(SIG_LAYERS + i).store(if slots.is_empty() { 1 } else { 2 }, Ordering::SeqCst);
            before = Some((t, xh));
            if moe_trace() {
                moe_trace_add(t, [tw, (t1 - t0).as_secs_f64() - tw, (t2 - t1).as_secs_f64(), 0.0], slots.len());
            }
        }
        Ok(())
    }

    /// `own`: enqueues the card's own work of this layer (see [`moe_early`]); None = only its experts, after the routing has arrived.
    fn moe_host_step(&self, m: &MoeLayer, xn: DView, o: DView, t: usize, own: Option<&dyn Fn() -> Result<()>>) -> Result<()> {
        self.moe_guests_load()?;
        let c = &self.config;
        let mc = c.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("MoE layer without a MoE config".into()))?;
        let ctx = &self.ctx;
        let mw = self.work.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("MoE layer without its scratch".into()))?;
        let (Some((tab, spec)), Some(scr)) = (m.dev.as_ref(), mw.dev_scratch.as_ref()) else {
            return Err(RuntimeError::Unsupported("MoE host step without the device expert table".into()));
        };
        let (h, k) = (c.hidden, mc.top_k);
        let so = v(&mw.mo, t * h * 4)?;
        let sg = v(&mw.sg, t * 4)?;
        let (iv, wv) = (v(&mw.idx, t * k * 4)?, v(&mw.w, t * k * 4)?);
        let td0 = std::time::Instant::now();
        let mut tw = 0f64; // U0 trace: until the GPU's results are here
        let pk = t * h + 2 * t * k;
        let hio = self.moe_hio.as_ref().filter(|io| t <= io.2);
        let (ix, wt, all) = if mw.logits.bytes() >= (pk * 4) as u64 {
            let all = if let Some((hin, _, _)) = hio {
                // SAFETY: hin holds MOE_HIO_T * (h + 2k) f32 >= pk; nothing else reads or writes it, and the copy is
                // complete after the synchronize (which also waits for the previous step's upload out of hout)
                unsafe { ctx.download_into_nowait(hin.as_mut_ptr(), mw.logits.view(), (pk * 4) as u64)? };
                if let Some(f) = own {
                    let mark = ctx.mark()?;
                    let r = f();
                    ctx.wait_mark(mark)?;
                    r?;
                } else {
                    ctx.synchronize()?;
                }
                tw = td0.elapsed().as_secs_f64();
                let mut b = crate::moe_cpu::Scratch::f32(pk);
                b.copy_from_slice(unsafe { std::slice::from_raw_parts(hin.as_ptr().cast::<f32>(), pk) });
                b
            } else {
                let mut b = crate::moe_cpu::Scratch::f32(pk);
                ctx.download_f32_into(mw.logits.view(), &mut b)?;
                tw = td0.elapsed().as_secs_f64();
                b
            };
            let ix: Vec<i32> = all[t * h + t * k..].iter().map(|f| f.to_bits() as i32).collect();
            let wt = all[t * h..t * h + t * k].to_vec();
            (ix, wt, all)
        } else {
            let mut b = crate::moe_cpu::Scratch::f32(t * h);
            ctx.download_f32_into(xn, &mut b)?;
            (ctx.download_i32(iv, t * k)?, ctx.download_f32(wv, t * k)?, b)
        };
        let xh = &all[..t * h];
        // M1 (2026-12-16): the overflow GPU's experts first (copies + kernel queued on its stream, no wait), so it works
        // while this GPU runs the hot experts and the CPU the rest
        let peer = match (&self.moe_peer, &m.peer) {
            (Some(pr), Some((_, ptab))) if t <= PEER_T
                && ix.iter().any(|&e| m.on_peer.get(e as usize).copied().unwrap_or(false)) => Some((pr, ptab)),
            _ => None,
        };
        if let Some((pr, ptab)) = peer {
            self.op("moe.peer", || {
                let (xb, kb) = (t * h * 4, t * k * 4);
                let base = pr.hin.as_mut_ptr();
                // SAFETY: hin holds PEER_T * (h + 2k) f32 (t <= PEER_T); the previous step's copies out of it finished
                // (its synchronize below), and nothing else touches it until this step's synchronize
                unsafe {
                    std::ptr::copy_nonoverlapping(xh.as_ptr().cast::<u8>(), base, xb);
                    std::ptr::copy_nonoverlapping(ix.as_ptr().cast::<u8>(), base.add(xb), kb);
                    std::ptr::copy_nonoverlapping(wt.as_ptr().cast::<u8>(), base.add(xb + kb), kb);
                    let s = |o: usize, n: usize| std::slice::from_raw_parts(base.add(o), n);
                    pr.ctx.upload_into_nowait(pr.x.view().slice(0, xb as u64)?, s(0, xb))?;
                    pr.ctx.upload_into_nowait(pr.idx.view().slice(0, kb as u64)?, s(xb, kb))?;
                    pr.ctx.upload_into_nowait(pr.w.view().slice(0, kb as u64)?, s(xb + kb, kb))?;
                }
                let (px, pi, pw, po) = (pr.x.view().slice(0, xb as u64)?, pr.idx.view().slice(0, kb as u64)?,
                                        pr.w.view().slice(0, kb as u64)?, pr.out.view().slice(0, xb as u64)?);
                // the routed sum of this GPU's experts only (the others have zero table entries: skipped)
                pr.ctx.moe_b4_decode(px, ptab.view(), pi, pw, t, k, h, mc.inter, spec.clone(), pr.scratch.view(), None,
                                     None, po)?;
                // SAFETY: hout holds PEER_T * h f32; read only after this step's synchronize
                unsafe { pr.ctx.download_into_nowait(pr.hout.as_mut_ptr(), po, xb as u64)? };
                Ok(())
            })?;
        }
        if own.is_none() {
            self.op("moe.experts", || {
                Ok(ctx.moe_b4_decode(xn, tab.view(), iv, wv, t, k, h, mc.inter, spec.clone(), scr.view(), Some(so),
                                     m.sgate.as_ref().map(|_| sg), o)?)
            })?;
        }
        let slots = self.moe_host_slots(m, &ix, &wt, peer.is_some());
        if slots.is_empty() && peer.is_none() {
            return Ok(());
        }
        let mut out = crate::moe_cpu::Scratch::f32(t * h);
        out.fill(0.0);
        let td1 = std::time::Instant::now();
        if !slots.is_empty() {
            self.op("moe.cpu", || {
                crate::moe_cpu::experts(crate::moe_cpu::pool(), xh, h, mc.inter, t, &slots, &mut out[..]);
                Ok(())
            })?;
        }
        if let Some((pr, _)) = peer {
            self.op("moe.peer", || {
                pr.ctx.synchronize()?;
                // SAFETY: the copy into hout (t * h f32) completed (synchronized above)
                let po = unsafe { std::slice::from_raw_parts(pr.hout.as_mut_ptr().cast::<f32>(), t * h) };
                out.iter_mut().zip(po).for_each(|(a, &b)| *a += b);
                Ok(())
            })?;
        }
        let td2 = std::time::Instant::now();
        let cb = v(&mw.mx, t * h * 4)?;
        if let Some((_, hout, _)) = hio {
            // SAFETY: hout holds MOE_HIO_T * h f32 >= t * h; the copy reads it on the context stream before the next
            // host step writes it again (that step synchronizes first, see above)
            unsafe {
                std::ptr::copy_nonoverlapping(out.as_ptr(), hout.as_mut_ptr().cast::<f32>(), t * h);
                ctx.upload_into_nowait(cb, std::slice::from_raw_parts(hout.as_ptr(), t * h * 4))?;
            }
        } else {
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(out.as_ptr().cast(), t * h * 4) };
            ctx.upload_into(cb, bytes)?;
        }
        if moe_trace() {
            moe_trace_add(t, [tw, (td1 - td0).as_secs_f64() - tw, (td2 - td1).as_secs_f64(), td2.elapsed().as_secs_f64()], slots.len());
        }
        self.op("moe.cpu", || Ok(ctx.add(o, cb, t * h)?))
    }

    /// Whether [`Self::moe_mix`] can run this layer's t tokens (`pk` packed words of routing and input, room for the table behind them).
    fn moe_mix_ok(&self, m: &MoeLayer, t: usize, pk: usize, room: u64) -> bool {
        m.n_host > 0 && m.experts.len() * 56 <= MIX_TAB && m.stab.is_some() && m.pin.is_some() && m.peer.is_none() && self.moe_seg_rec.borrow().is_none()
            && self.moe_arena.as_ref().is_some_and(|a| a.2) && self.moe_hio.as_ref().is_some_and(|io| t <= io.2)
            && room >= (pk * 4).next_multiple_of(256) as u64 + m.experts.len() as u64 * 56
    }

    /// 12-29: a short question's layer (see [`moe_mix_t`]). The routing comes to the processor while the card runs `own` (the shared
    /// expert); the most used cold experts go to their arena slots, and the card runs them with its own experts from a table of this
    /// step only; the processor runs the rest meanwhile.
    fn moe_mix(&self, m: &MoeLayer, xn: DView, o: DView, t: usize, own: &dyn Fn() -> Result<()>) -> Result<()> {
        let c = &self.config;
        let miss = || RuntimeError::Unsupported("mixed MoE step without its buffers".into());
        let (mc, ctx) = (c.moe.as_ref().ok_or_else(miss)?, &self.ctx);
        let mw = self.work.moe.as_ref().ok_or_else(miss)?;
        let (Some((_, spec)), Some(scr), Some(stab), Some(pin), Some((arena, amax, _)), Some((hin, hout, _))) =
            (m.dev.as_ref(), mw.dev_scratch.as_ref(), m.stab.as_ref(), m.pin.as_ref(), self.moe_arena.as_ref(), self.moe_hio.as_ref())
        else {
            return Err(miss());
        };
        let (h, k, ne) = (c.hidden, mc.top_k, m.experts.len());
        let (xb, kb) = ((t * h * 4) as u64, (t * k * 4) as u64);
        let (iv, wv) = (v(&mw.idx, t * k * 4)?, v(&mw.w, t * k * 4)?);
        let t0 = std::time::Instant::now();
        let lb = mw.logits.view();
        ctx.copy(lb.slice(0, xb)?, xn.slice(0, xb)?)?;
        ctx.copy(lb.slice(xb, kb)?, wv)?;
        ctx.copy(lb.slice(xb + kb, kb)?, iv)?;
        let pk = t * h + 2 * t * k;
        // SAFETY: hin holds io.2 >= t tokens (moe_mix_ok); nothing else touches it until the mark below has passed
        unsafe { ctx.download_into_nowait(hin.as_mut_ptr(), lb, (pk * 4) as u64)? };
        let mark = ctx.mark()?;
        if let Some(b) = self.moe_conv_buf.as_ref().filter(|_| m.layer + mc.first_dense < c.layers) {
            // the routing of the last tokens, for moe_follow (as after a staged piece)
            let (n, kb) = (t.min(MOE_FOLLOW_T), k as u64 * 4);
            ctx.copy(b.view().slice((m.layer * MOE_FOLLOW_T) as u64 * kb, n as u64 * kb)?, iv.slice((t - n) as u64 * kb, n as u64 * kb)?)?;
            self.moe_conv_n.set(n);
        }
        let r = own();
        ctx.wait_mark(mark)?;
        r?;
        let t1 = std::time::Instant::now();
        // SAFETY: the copy into hin has finished; the next one starts in the next layer
        let all = unsafe { std::slice::from_raw_parts(hin.as_ptr().cast::<f32>(), pk) };
        let (xh, wt) = (&all[..t * h], &all[t * h..t * h + t * k]);
        let ix: Vec<usize> = all[t * h + t * k..].iter().map(|f| f.to_bits() as usize).collect();
        if let Some(lr) = &self.moe_learn {
            lr.borrow_mut().add(m.layer, ix.iter().zip(wt).map(|(&e, &w)| (e, w)));
        }
        let lent = |e: usize| m.loan.get(e).is_some_and(|c| c.get());
        let mut used = vec![0usize; ne];
        for &e in &ix {
            *used.get_mut(e).ok_or_else(|| RuntimeError::Unsupported("mixed MoE step: expert out of range".into()))? += 1;
        }
        let cold = (0..ne).filter(|&e| used[e] > 0 && !lent(e)).filter_map(|e| match &m.experts[e] {
            ExpertW::Host(hx) => Some((e, used[e], moe_stage_bytes(&hx.0))),
            _ => None,
        }).collect();
        let pick = moe_mix_pick(cold, crate::moe_cpu::pool().threads());
        // the arenas' guests are overwritten, and no layer's block is whole any more
        self.moe_guest_ok.set(false);
        self.moe_arena_copy.set([usize::MAX; 2]);
        let mut here = vec![false; ne];
        let mut copies = Vec::with_capacity(pick.len());
        for &e in &pick {
            here[e] = true;
            let ExpertW::Host(hx) = &m.experts[e] else { continue };
            let n = moe_stage_bytes(&hx.0);
            if m.soff[e] + n > pin.len() as u64 {
                return Err(miss());
            }
            // SAFETY: soff[e] + n is inside the layer's page-locked block (checked above)
            copies.push((arena.view().slice(m.spar as u64 * amax + m.soff[e], n)?, unsafe { pin.as_ptr().add(m.soff[e] as usize) }, n));
        }
        if !copies.is_empty() {
            // SAFETY: the block is page-locked, owned by the layer and never written after load
            unsafe { ctx.side_h2d_many(&copies)? };
        }
        // this step's table: the card's own experts, the lent ones where they are, the picked ones in the arena, zeros for the rest
        let mut keep = self.moe_mix_tab.borrow_mut();
        let base = match keep.entry(m.layer) {
            std::collections::btree_map::Entry::Occupied(x) => x.into_mut(),
            std::collections::btree_map::Entry::Vacant(x) => {
                let mut b = vec![0u8; stab.bytes() as usize];
                stab.download(&mut b)?;
                x.insert(b)
            }
        };
        let mut tab = base.clone();
        for e in 0..ne {
            if matches!(m.experts[e], ExpertW::Host(_)) && !here[e] {
                tab[e * 56..(e + 1) * 56].fill(0);
            }
        }
        for b in self.moe_loans.borrow().iter() {
            for p in b.ex.iter().filter(|p| p.l == m.layer + mc.first_dense && lent(p.e)) {
                let from = arena.view().ptr() + m.spar as u64 * amax + m.soff[p.e];
                tab[p.e * 56..(p.e + 1) * 56].copy_from_slice(&moe_place_entry(base, p.e, from, b.buf.view().ptr() + p.off));
            }
        }
        drop(keep);
        let tv = lb.slice(((pk * 4).next_multiple_of(256)) as u64, tab.len() as u64)?;
        // SAFETY: the MIX_TAB bytes behind the routing (at most io.2 tokens of it); written again only after the next layer's mark
        unsafe {
            let at = hin.as_mut_ptr().add(pk * 4);
            std::ptr::copy_nonoverlapping(tab.as_ptr(), at, tab.len());
            ctx.upload_into_nowait(tv, std::slice::from_raw_parts(at, tab.len()))?;
        }
        if !copies.is_empty() {
            ctx.side_join()?;
        }
        let so = v(&mw.mo, t * h * 4)?;
        let sg = v(&mw.sg, t * 4)?;
        self.op("moe.experts", || {
            Ok(ctx.moe_b4_decode(xn, tv, iv, wv, t, k, h, mc.inter, spec.clone(), scr.view(), Some(so), m.sgate.as_ref().map(|_| sg), o)?)
        })?;
        ctx.flush()?;
        let slots: Vec<_> = ix.iter().zip(wt).enumerate().filter(|(_, (&e, _))| !here[e] && !lent(e)).filter_map(|(s, (&e, &w))| {
            match &m.experts[e] {
                ExpertW::Host(hx) => Some((s / k, &hx.0, w)),
                _ => None,
            }
        }).collect();
        let t2 = std::time::Instant::now();
        if !slots.is_empty() {
            let mut out = crate::moe_cpu::Scratch::f32(t * h);
            out.fill(0.0);
            crate::moe_cpu::experts(crate::moe_cpu::pool(), xh, h, mc.inter, t, &slots, &mut out[..]);
            let cb = v(&mw.mx, t * h * 4)?;
            // SAFETY: hout holds io.2 * h f32 >= t * h; the card reads it before the next layer's mark, and only then is it written again
            unsafe {
                std::ptr::copy_nonoverlapping(out.as_ptr(), hout.as_mut_ptr().cast::<f32>(), t * h);
                ctx.upload_into_nowait(cb, std::slice::from_raw_parts(hout.as_ptr(), t * h * 4))?;
            }
            ctx.add(o, cb, t * h)?;
        }
        if moe_trace() {
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
            eprintln!("[moe mix] layer {} t {t} copied {} left {} wait {:.2} ms prepare {:.2} ms cpu {:.2} ms", m.layer, pick.len(), slots.len(),
                      ms(t0, t1), ms(t1, t2), ms(t2, std::time::Instant::now()));
        }
        Ok(())
    }

    /// This split layer's RAM experts to their staging arena, unless `cp` (the layer each arena holds) says they are there.
    fn moe_stage_in(&self, mm: &MoeLayer, cp: &mut [usize; 2], beside: bool) -> Result<()> {
        let ctx = &self.ctx;
        let Some((arena, amax, _)) = &self.moe_arena else { return Ok(()) };
        if cp[mm.spar] != mm.layer {
            self.moe_guest_ok.set(false);
            if let Some(pb) = mm.pin.as_ref() {
                let dst = arena.view().slice(mm.spar as u64 * amax, pb.len() as u64)?;
                // SAFETY: the block is page-locked, owned by the layer and never written after load
                unsafe { ctx.side_h2d(dst, pb.as_ptr(), pb.len() as u64)? };
            } else if let Some(ring) = &self.moe_stage_ring {
                moe_ring_copy(ctx, ring, mm, arena.view(), mm.spar as u64 * amax, beside)?;
            } else {
                for (e, ex) in mm.experts.iter().enumerate() {
                    let ExpertW::Host(hx) = ex else { continue };
                    let mut p = mm.spar as u64 * amax + mm.soff[e];
                    for part in [&hx.0.g, &hx.0.u, &hx.0.d].into_iter().flat_map(|q| q.dev_bytes()) {
                        let n = part.len() as u64;
                        if n > 0 {
                            // SAFETY: the host expert lives as long as the engine and is never written
                            unsafe { ctx.side_h2d(arena.view().slice(p, n)?, part.as_ptr(), n)? };
                        }
                        p += (n + 255) & !255;
                    }
                }
            }
            cp[mm.spar] = mm.layer;
        }
        Ok(())
    }

    /// Layer by layer: this layer's copy runs beside the mixers of its pieces. `first`: before they are enqueued (a page-locked block
    /// starts now, a ring copy only marks what it has to wait for); then again after them.
    pub(super) fn moe_stage_ahead(&self, m: &MoeLayer, first: bool) -> Result<()> {
        if m.stab.is_none() || m.n_host == 0 || self.moe_arena_copy.get()[m.spar] == m.layer {
            return Ok(());
        }
        let ring = m.pin.is_none() && self.moe_stage_ring.is_some() && self.ctx.has_side_ring();
        if first && ring {
            return Ok(self.ctx.side_mark()?);
        }
        let mut cp = self.moe_arena_copy.get();
        let r = self.moe_stage_in(m, &mut cp, ring);
        self.moe_arena_copy.set(cp);
        r
    }

    fn moe_mlp(&self, l: &Layer, m: &MoeLayer, xn: DView, o: DView, t: usize) -> Result<()> {
        let c = &self.config;
        let mc = c.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("MoE layer without a MoE config".into()))?;
        let ctx = &self.ctx;
        let w = &self.work;
        if let Some(dir) = moe_dump_dir() {
            // X4 calibration: append this layer's normalized MoE input (t x hidden, f16) to DIR/layer_NN.f16
            let nl = c.layers.saturating_sub(mc.first_dense).max(1);
            let x = ctx.download_f32(xn, t * c.hidden)?;
            moe_dump_add(dir, nl, &x);
        }
        let mw = w.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("MoE layer without its scratch".into()))?;
        let h = c.hidden;
        // X3: chunks on the device unless routing statistics are collected or cold experts are staged
        let dev_t = t <= MOE_DEV_MAX
            || (moe_dev_prefill() && moe_stats_path().is_none() && moe_dump_dir().is_none()
                && (m.n_host == 0 || moe_prefill_cpu()));
        let piece = if t > MOE_DEV_MAX { moe_piece(ctx) } else { MOE_PREFILL_PIECE };
        if dev_t && t > piece && m.dev.is_some() && mc.softmax && mw.dev_scratch.is_some() {
            for s0 in (0..t).step_by(piece) {
                let n = piece.min(t - s0);
                let (a, b) = (((s0 * h) * 4) as u64, ((n * h) * 4) as u64);
                self.moe_mlp(l, m, xn.slice(a, b)?, o.slice(a, b)?, n)?;
            }
            return Ok(());
        }
        if let (Some((tab, spec)), Some(scr)) = (m.dev.as_ref().filter(|_| dev_t && mc.softmax), mw.dev_scratch.as_ref()) {
            // X2: shared expert -> mo; router (+ shared gate) logits; top-k and the experts on the device -> o
            let so = v(&mw.mo, t * h * 4)?;
            let shared = || self.op("moe.shared", || {
                let gu = self.project(&l.gate_up, xn, t, &w.gu1, &[&w.g, &w.u])?;
                ctx.silu_mul(gu[0], gu[1], gu[0], t * mc.shared_inter, false)?;
                self.linear(&l.down, gu[0], so, t)
            });
            // layer by layer: a prompt's short last piece finds its layer's experts in the arena already
            let held = self.by_layer.get() && self.moe_arena.as_ref().is_some_and(|a| a.2) && self.moe_arena_copy.get()[m.spar] == m.layer;
            let staged = m.stab.is_some() && self.moe_arena.is_some() && (t >= self.moe_stage_t || held) && self.moe_seg_rec.borrow().is_none();
            let mix = !held && (MOE_MIX_MIN..=moe_mix_t()).contains(&t) && self.moe_mix_ok(m, t, t * h + 2 * t * mc.top_k, mw.logits.bytes());
            let staged = staged && !mix;
            let early = moe_early() && m.n_host > 0 && !staged && self.prof.is_none() && self.moe_hio.as_ref().is_some_and(|io| t <= io.2)
                && mw.logits.bytes() >= ((t * h + 2 * t * mc.top_k) * 4) as u64;
            if !early {
                shared()?;
            }
            let logits = v(&mw.logits, t * mc.experts * 4)?;
            let (gl, sg) = (v(&mw.glog, t * 4)?, v(&mw.sg, t * 4)?);
            let (iv, wv) = (v(&mw.idx, t * mc.top_k * 4)?, v(&mw.w, t * mc.top_k * 4)?);
            self.op("moe.router", || {
                self.linear(&m.router, xn, logits, t)?;
                if let Some(mk) = &m.mask {
                    ctx.add_bias(logits, mk.view(), t, mc.experts)?;
                }
                if let Some(g) = &m.sgate {
                    self.linear(g, xn, gl, t)?;
                }
                Ok(ctx.moe_route(logits, m.sgate.as_ref().map(|_| gl), t, mc.experts, mc.top_k, mc.norm_topk, iv, wv,
                                 m.sgate.as_ref().map(|_| sg))?)
            })?;
            if m.n_host == 0 {
                return self.op("moe.experts", || {
                    Ok(ctx.moe_b4_decode(xn, tab.view(), iv, wv, t, mc.top_k, h, mc.inter, spec.clone(), scr.view(),
                                         Some(so), m.sgate.as_ref().map(|_| sg), o)?)
                });
            }
            if mix {
                return self.moe_mix(m, xn, o, t, &|| if early { shared() } else { Ok(()) });
            }
            // X5c: a prompt chunk: its cold experts to their arena slots, then every expert on the GPU
            if let (Some(stab), Some((arena, amax, pipe))) = (m.stab.as_ref(), self.moe_arena.as_ref()) {
                if staged && *pipe {
                    // pipelined: this layer's block (unless already copied), the context stream waits for it, then the
                    // next split layer's block starts copying into the other arena while this layer runs
                    self.op("moe.stage", || {
                        let mut cp = self.moe_arena_copy.get();
                        self.moe_stage_in(m, &mut cp, false)?;
                        // a layer's later pieces: the copy has been waited for; a second wait would be for the next layer's
                        if !(held && self.layer_joined.replace(m.layer) == m.layer) {
                            ctx.side_join()?;
                        }
                        let li = self.layers.iter().position(|x| std::ptr::eq(x, l)).unwrap_or(0);
                        fn split(x: &Layer) -> Option<&MoeLayer> {
                            x.moe.as_ref().filter(|q| q.stab.is_some())
                        }
                        let next = self.layers[li + 1..].iter().find_map(split)
                            .or_else(|| self.layers[..li].iter().find_map(split));
                        if let Some(nm) = next.filter(|nm| nm.spar != m.spar && nm.pin.is_some()) {
                            self.moe_stage_in(nm, &mut cp, false)?;
                        }
                        self.moe_arena_copy.set(cp);
                        if let Some(b) = self.moe_conv_buf.as_ref().filter(|_| m.layer + mc.first_dense < c.layers) {
                            // the routing of the chunk's last tokens, for moe_follow
                            let (n, kb) = (t.min(MOE_FOLLOW_T), mc.top_k as u64 * 4);
                            ctx.copy(b.view().slice((m.layer * MOE_FOLLOW_T) as u64 * kb, n as u64 * kb)?,
                                     iv.slice((t - n) as u64 * kb, n as u64 * kb)?)?;
                            self.moe_conv_n.set(n);
                        }
                        Ok(())
                    })?;
                    return self.op("moe.experts", || {
                        Ok(ctx.moe_b4_decode(xn, stab.view(), iv, wv, t, mc.top_k, h, mc.inter, spec.clone(), scr.view(),
                                             Some(so), m.sgate.as_ref().map(|_| sg), o)?)
                    });
                }
                if t >= self.moe_stage_t && self.moe_seg_rec.borrow().is_none() {
                    let k = mc.top_k;
                    let ix = ctx.download_i32(iv, t * k)?;
                    if let Some(lr) = &self.moe_learn {
                        let wt = ctx.download_f32(wv, t * k)?;
                        lr.borrow_mut().add(m.layer, ix.iter().zip(&wt).map(|(&e, &w)| (e as usize, w)));
                    }
                    let mut held = self.moe_arena_held.borrow_mut();
                    if held.0 != m.layer {
                        *held = (m.layer, vec![false; m.experts.len()]);
                    }
                    let seen = &mut held.1;
                    let trace = moe_trace();
                    if trace {
                        ctx.synchronize()?;
                    }
                    let (ts, mut sb, mut sn) = (std::time::Instant::now(), 0u64, 0usize);
                    self.op("moe.stage", || {
                        for &e in &ix {
                            let e = e as usize;
                            if e >= seen.len() || seen[e] {
                                continue;
                            }
                            seen[e] = true;
                            let ExpertW::Host(hx) = &m.experts[e] else { continue };
                            let mut p = m.soff[e];
                            for mm in [&hx.0.g, &hx.0.u, &hx.0.d] {
                                for part in mm.dev_bytes() {
                                    let n = part.len() as u64;
                                    // SAFETY: the host expert lives as long as the engine and is never written
                                    unsafe { ctx.upload_into_nowait(arena.view().slice(m.spar as u64 * amax + p, n)?, part)? };
                                    p += (n + 255) & !255;
                                    sb += n;
                                }
                            }
                            sn += 1;
                        }
                        Ok(())
                    })?;
                    if trace {
                        ctx.synchronize()?;
                        let dt = ts.elapsed().as_secs_f64();
                        eprintln!("[moe stage] layer {} t {t} experts {sn} {:.1} MB {:.2} ms {:.1} GB/s", m.layer,
                                  sb as f64 / 1e6, dt * 1e3, sb as f64 / 1e9 / dt.max(1e-9));
                    }
                    return self.op("moe.experts", || {
                        Ok(ctx.moe_b4_decode(xn, stab.view(), iv, wv, t, k, h, mc.inter, spec.clone(), scr.view(),
                                             Some(so), m.sgate.as_ref().map(|_| sg), o)?)
                    });
                }
            }
            // X5: routing and the step's input to the host; the GPU runs the hot experts (cold ones are skipped)
            // while the CPU runs the cold ones; their sum is added to o
            let k = mc.top_k;
            if let (true, Some(sig), Some((hin, hout, _))) = (early && self.moe_seg_rec.borrow().is_some(), &self.moe_sig, &self.moe_hio) {
                let i = self.moe_seg_rec.borrow().as_ref().map_or(0, |r| r.1.len());
                let li = self.layers.iter().position(|x| std::ptr::eq(x, l))
                    .ok_or_else(|| RuntimeError::Unsupported("MoE step graph: layer not found".into()))?;
                // SAFETY: page-locked buffers of the engine, freed after its graphs; t <= the tokens they hold (`early`), i < SIG_LAYERS
                let word = |n: usize| unsafe { sig.as_mut_ptr().add(n * 64) };
                let post = || -> Result<()> { Ok(unsafe { ctx.moe_post(xn, wv, iv, t * h, t * k, hin.as_mut_ptr(), word(i))? }) };
                if moe_fork_env() {
                    // three things that only read the routing and this layer's input, each into buffers of its own
                    ctx.branch(0, post)?;
                    ctx.branch(1, &shared)?;
                } else {
                    post()?;
                    shared()?;
                }
                ctx.moe_b4_decode(xn, tab.view(), iv, wv, t, k, h, mc.inter, spec.clone(), scr.view(), Some(so),
                                  m.sgate.as_ref().map(|_| sg), o)?;
                ctx.join()?;
                unsafe { ctx.moe_take(o, hout.as_ptr(), t * h, word(SIG_LAYERS + i), word(2 * SIG_LAYERS))? };
                if let Some(rec) = self.moe_seg_rec.borrow_mut().as_mut() {
                    rec.1.push(MoeHostStep { li, xn, o, t, own: None });
                }
                return Ok(());
            }
            // one synchronous copy: x, w and idx packed into the router logits buffer (free after routing) when it is
            // large enough
            let pk = t * h + 2 * t * k;
            if mw.logits.bytes() >= (pk * 4) as u64 {
                let lb = mw.logits.view();
                ctx.copy(lb.slice(0, (t * h * 4) as u64)?, xn.slice(0, (t * h * 4) as u64)?)?;
                ctx.copy(lb.slice((t * h * 4) as u64, (t * k * 4) as u64)?, wv)?;
                ctx.copy(lb.slice(((t * h + t * k) * 4) as u64, (t * k * 4) as u64)?, iv)?;
            } else if self.moe_seg_rec.borrow().is_some() {
                return Err(RuntimeError::Unsupported("MoE segment graphs need the packed host copy".into()));
            }
            // 1c: capturing segment graphs: this segment ends here (the copies above are its last launches); replay
            // runs the host step between this segment's graph and the next one's
            let own = || {
                shared()?;
                self.op("moe.experts", || {
                    Ok(ctx.moe_b4_decode(xn, tab.view(), iv, wv, t, k, h, mc.inter, spec.clone(), scr.view(), Some(so),
                                         m.sgate.as_ref().map(|_| sg), o)?)
                })
            };
            if let Some(rec) = self.moe_seg_rec.borrow_mut().as_mut() {
                let li = self.layers.iter().position(|x| std::ptr::eq(x, l))
                    .ok_or_else(|| RuntimeError::Unsupported("MoE segment graph: layer not found".into()))?;
                rec.0.push(ctx.capture_end()?);
                let own = if early {
                    ctx.capture_begin()?;
                    own()?;
                    rec.2.push(ctx.capture_end()?);
                    Some(rec.2.len() - 1)
                } else {
                    None
                };
                rec.1.push(MoeHostStep { li, xn, o, t, own });
                ctx.capture_begin()?;
                return Ok(());
            }
            return self.moe_host_step(m, xn, o, t, if early { Some(&own) } else { None });
        }
        // shared expert -> o (gated: -> mo, scaled into o after routing)
        let so = if m.sgate.is_some() { v(&mw.mo, t * h * 4)? } else { o };
        self.op("moe.shared", || {
            let gu = self.project(&l.gate_up, xn, t, &w.gu1, &[&w.g, &w.u])?;
            ctx.silu_mul(gu[0], gu[1], gu[0], t * mc.shared_inter, false)?;
            self.linear(&l.down, gu[0], so, t)
        })?;
        // router logits -> host top-k
        let logits = v(&mw.logits, t * mc.experts * 4)?;
        self.op("moe.router", || {
            self.linear(&m.router, xn, logits, t)?;
            if let Some(mk) = &m.mask {
                ctx.add_bias(logits, mk.view(), t, mc.experts)?;
            }
            Ok(())
        })?;
        if let Some(sg) = &m.sgate {
            // o = sigmoid(x . w_gate) * shared, as a weighted scatter of the t shared rows (indices 0..t)
            let gl = v(&mw.glog, t * 4)?;
            self.op("moe.router", || self.linear(sg, xn, gl, t))?;
            let g = ctx.download_f32(gl, t)?;
            let base = (t * mc.top_k * 4) as u64;
            let ib: Vec<u8> = (0..t as i32).flat_map(|x| x.to_le_bytes()).collect();
            let wb: Vec<u8> = g.iter().flat_map(|&z| (1.0 / (1.0 + (-z).exp())).to_le_bytes()).collect();
            let iv = mw.idx.view().slice(base, (t * 4) as u64)?;
            let wv = mw.w.view().slice(base, (t * 4) as u64)?;
            ctx.upload_into(iv, &ib)?;
            ctx.upload_into(wv, &wb)?;
            self.op("moe.shared", || {
                ctx.memset(o, 0)?;
                Ok(ctx.scatter_add_scaled(so, iv, wv, o, t, h)?)
            })?;
        }
        let lg = ctx.download_f32(logits, t * mc.experts)?;
        let per = if mc.softmax {
            route_softmax(&lg, mc.experts, t, mc.top_k, mc.norm_topk)
        } else {
            route_sigmoid(&lg, &m.corr, t, mc.top_k, mc.norm_topk, mc.scaling)
        };
        if let Some(path) = moe_stats_path().filter(|_| m.layer < c.layers.saturating_sub(mc.first_dense)) {
            let nl = c.layers.saturating_sub(mc.first_dense).max(1);
            moe_stats_add(path, nl, mc.experts, &per);
        }
        let (mut idx, mut wt, mut runs) = (Vec::with_capacity(t * mc.top_k), Vec::with_capacity(t * mc.top_k), Vec::new());
        // X5: cold experts on the CPU (default) while the GPU runs the hot ones; ATSE_MOE_PREFILL=stage uploads each
        // cold expert to the GPU instead
        let cpu_cold = m.n_host > 0 && moe_prefill_cpu();
        if let Some(lr) = &self.moe_learn {
            lr.borrow_mut().add(m.layer, per.iter().enumerate().flat_map(|(e, p)| p.iter().map(move |&(_, w)| (e, w))));
        }
        let mut slots = Vec::new();
        for (e, pairs) in per.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            if cpu_cold {
                if let ExpertW::Host(hx) = &m.experts[e] {
                    slots.extend(pairs.iter().map(|&(tok, wv)| (tok as usize, &hx.0, wv)));
                    continue;
                }
            }
            runs.push((e, idx.len(), pairs.len()));
            for &(tok, wv) in pairs {
                idx.push(tok);
                wt.push(wv);
            }
        }
        let tr0 = std::time::Instant::now();
        let xh = if slots.is_empty() { None } else { Some(ctx.download_f32(xn, t * h)?) };
        let ib: Vec<u8> = idx.iter().flat_map(|x| x.to_le_bytes()).collect();
        let wb: Vec<u8> = wt.iter().flat_map(|x| x.to_le_bytes()).collect();
        ctx.upload_into(v(&mw.idx, ib.len())?, &ib)?;
        ctx.upload_into(v(&mw.w, wb.len())?, &wb)?;
        for (e, off, n) in runs {
            let staged;
            let ex = match &m.experts[e] {
                ExpertW::Gpu(x) => x,
                ExpertW::Host(hx) => {
                    staged = self.stage_expert(hx)?;
                    &*staged
                }
            };
            let iv = mw.idx.view().slice((off * 4) as u64, (n * 4) as u64)?;
            let wv = mw.w.view().slice((off * 4) as u64, (n * 4) as u64)?;
            let xin = if t == 1 {
                xn
            } else {
                let mx = v(&mw.mx, n * h * 4)?;
                self.op("moe.gather", || Ok(ctx.gather_rows(xn, iv, mx, n, h)?))?;
                mx
            };
            let mo = v(&mw.mo, n * h * 4)?;
            self.op("moe.experts", || {
                let gu = self.project(&ex.gate_up, xin, n, &w.gu1, &[&w.g, &w.u])?;
                ctx.silu_mul(gu[0], gu[1], gu[0], n * mc.inter, false)?;
                self.linear(&ex.down, gu[0], mo, n)
            })?;
            self.op("moe.scatter", || Ok(ctx.scatter_add_scaled(mo, iv, wv, o, n, h)?))?;
        }
        let tr1 = std::time::Instant::now();
        if !slots.is_empty() {
            // the GPU loop above is queued (asynchronous); the CPU works meanwhile
            let mut out = vec![0f32; t * h];
            self.op("moe.cpu", || {
                crate::moe_cpu::experts(crate::moe_cpu::pool(), xh.as_ref().expect("host x"), h, mc.inter, t, &slots, &mut out);
                Ok(())
            })?;
            let cb = v(&mw.mx, t * h * 4)?;
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(out.as_ptr().cast(), t * h * 4) };
            let tr2 = std::time::Instant::now();
            ctx.upload_into(cb, bytes)?;
            self.op("moe.cpu", || Ok(ctx.add(o, cb, t * h)?))?;
            if std::env::var("ATSE_MOE_TRACE").is_ok() {
                eprintln!("[moe trace] t {t} slots {} enqueue {:.2} ms cpu {:.2} ms wait {:.2} ms", slots.len(),
                          (tr1 - tr0).as_secs_f64() * 1e3, (tr2 - tr1).as_secs_f64() * 1e3, tr2.elapsed().as_secs_f64() * 1e3);
            }
        }
        Ok(())
    }

    /// X5: copy a cold expert into the staging expert (device buffers reused while large enough; the synchronous
    /// uploads also wait for the previous staged expert's kernels).
    fn stage_expert(&self, hx: &(crate::moe_cpu::HostExpert, [String; 3])) -> Result<std::cell::Ref<'_, Expert>> {
        {
            let mut st = self.moe_stage.borrow_mut();
            let mut old = st.take().map(|e| {
                let mut v = e.gate_up;
                v.push(e.down);
                v
            }).unwrap_or_default();
            let mut lins = Vec::with_capacity(3);
            let (Some(g), Some(u), Some(d)) = (hx.0.g.as_nra(), hx.0.u.as_nra(), hx.0.d.as_nra()) else {
                return Err(RuntimeError::Unsupported(
                    "ATSE_MOE_PREFILL=stage: 6-bit expert matrices are not staged; use the default prefill".into()));
            };
            for (i, mm) in [g, u, d].into_iter().enumerate() {
                let (wb, ab) = (mm.words_bytes(), mm.aux_bytes());
                let q = atse_cuda::NraSpec::of_file(mm.kind, mm.bits, mm.group_size(), mm.dot);
                let prev = if old.is_empty() { None } else { Some(old.remove(0)) };
                let (words, aux) = match prev.map(|l| l.w) {
                    Some(Weights::Nra { words, aux, .. }) if words.bytes() >= wb.len() as u64 && aux.bytes() >= ab.len() as u64 => (words, aux),
                    _ => (self.ctx.alloc(wb.len() as u64)?, self.ctx.alloc(ab.len() as u64)?),
                };
                self.ctx.upload_into(words.view().slice(0, wb.len() as u64)?, wb)?;
                self.ctx.upload_into(aux.view().slice(0, ab.len() as u64)?, ab)?;
                let name = &hx.1[i];
                lins.push(Linear {
                    w: Weights::Nra { words, aux, q },
                    n: mm.n,
                    k: mm.k,
                    parts: vec![mm.n],
                    q8_ok: !q8_skipped(name),
                    res_on: q8_res_role(name),
                    mmq_res_on: mmq_res_role(name),
                    mmq_actres_on: mmq_actres_role(name),
                    table_exact: false,
                });
            }
            let down = lins.pop().expect("3 linears");
            *st = Some(Expert { gate_up: lins, down });
        }
        Ok(std::cell::Ref::map(self.moe_stage.borrow(), |s| s.as_ref().expect("staged expert")))
    }

    fn enqueue(&self, ids: &[i32], pos: &[i32], scoring: Option<&Scoring>, n_ctx_bound: Option<usize>) -> Result<()> {
        let c = &self.config;
        let t = ids.len();
        let ctx = self.ctx.clone();
        let w = &self.work;
        let (h, d, qd, i) = (c.hidden, c.head_dim, c.heads * c.head_dim, c.intermediate);
        let x = v(&w.x, t * h * 4)?;
        let xn = v(&w.xn, t * h * 4)?;
        let aw = qd.max(c.hybrid.as_ref().map_or(0, |hy| hy.v_heads * hy.v_dim));
        let attn = v(&w.attn, t * aw * 4)?;
        let o = v(&w.o, t * h * 4)?;
        let g = v(&w.g, t.min(self.mlp_tile.unwrap_or(t)) * i * 4)?;
        let posv = v(&w.pos, t * 4)?;
        self.enqueue_words(ids, x)?;
        // Track 1.1 (opt-in ATSE_DECODE_ANQ=1): fused single-token prologues; the residual add after down is deferred
        // into the next layer's fused add + norm + quantization (`pending`)
        let anq = t == 1 && decode_q8() && decode_anq() && ctx.has_anq() && !Context::q8_res() && q8_res_roles().is_none()
            && self.hyb.is_none() && c.moe.is_none() && !c.attn_bias;
        let mut pending: Option<DView> = None;
        if self.hyper.is_some() {
            self.hyper_begin(x, t)?;
        }
        let batch = self.batch_segs.borrow();
        let mut pending: Option<DView> = None;
        for (li, l) in self.layers.iter().enumerate().take(debug_layers()) {
            if self.hyb.is_some() {
                // Hybrid: linear-attention or gated full-attention mixer, then the shared MLP below
                let one = [SegState::active(l, t, self.kv_cap)];
                let segs: &[SegState] = match batch.as_ref() {
                    Some(b) => &b[li],
                    None => &one,
                };
                if let Some(hc) = &l.hc {
                    self.hyper_in(li, hc, false, pending.take(), xn, t)?;
                    self.hyb_mixer(li, l, segs, x, xn, attn, o, posv, pos, t, n_ctx_bound)?;
                    self.hyper_in(li, hc, true, Some(o), xn, t)?;
                    let m = l.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("hyper-connection model without MoE layers".into()))?;
                    self.moe_mlp(l, m, xn, o, t)?;
                    if li + 1 < self.layers.len().min(debug_layers()) {
                        pending = Some(o);   // added with the next layer's input
                    } else {
                        self.hyper_add(o, t)?;
                    }
                    continue;
                }
                self.hyb_mixer(li, l, segs, x, xn, attn, o, posv, pos, t, n_ctx_bound)?;
            } else {
                let mut qkv = Vec::new();
                match self.anq_parts(&l.qkv).filter(|_| anq) {
                    Some(parts) => self.op("linear.qkv", || {
                        qkv = self.anq_project(&parts, x, pending.take(), l.ln1.view(), xn, &[&w.q, &w.k, &w.v], h, c.rms_eps)?;
                        Ok(())
                    })?,
                    None => {
                        if let Some(o) = pending.take() {
                            self.op("add", || Ok(ctx.add(x, o, t * h)?))?;
                        }
                        self.op("norm", || self.norm_rows(x, l.ln1.view(), xn, t, h, c.rms_eps))?;
                        self.op("linear.qkv", || {
                            qkv = self.project(&l.qkv, xn, t, &w.qkv1, &[&w.q, &w.k, &w.v])?;
                            Ok(())
                        })?;
                    }
                }
                if let Some(b) = &l.bias {
                    let kvd = c.kv_heads * d;
                    self.op("bias", || {
                        ctx.add_bias(qkv[0], b[0].view(), t, qd)?;
                        ctx.add_bias(qkv[1], b[1].view(), t, kvd)?;
                        Ok(ctx.add_bias(qkv[2], b[2].view(), t, kvd)?)
                    })?;
                }
                let (q, k, vv) = (qkv[0], qkv[1], qkv[2]);
                let qkr = match (&l.q_norm, &l.k_norm) {
                    // ATSE_KVC8=1: single-token steps only (kvc8_qkr); multi-token steps take the separate kernels
                    (Some(qn), Some(kn)) if batch.is_none() && decode_qkr() && ctx.has_qk_norm_rope_kv() && d % 32 == 0 && d <= 1024
                        && (!self.kvc8 || (t == 1 && ctx.has_kvc8_qkr())) => Some((qn, kn)),
                    _ => None,
                };
                if let Some((qn, kn)) = qkr {
                    // Gen 1 (opt-in ATSE_DECODE_QKR=1): the q / k norms, both RoPEs and the KV store in one launch
                    self.op("rope+kv_store", || {
                        if self.kvc8 {
                            return Ok(ctx.kvc8_qkr(q, k, vv, qn.view(), kn.view(), l.kc.view(), l.vc.view(), posv, c.heads,
                                                   c.kv_heads, d, self.opts.max_tokens, pos, c.rms_eps, c.rope_theta)?);
                        }
                        Ok(ctx.qk_norm_rope_kv(q, k, vv, qn.view(), kn.view(), l.kc.view(), l.vc.view(), posv, t, c.heads,
                                               c.kv_heads, d, self.opts.max_tokens, pos, c.rms_eps, c.rope_theta,
                                               self.opts.kv_half)?)
                    })?;
                } else {
                    if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                        self.op("norm", || {
                            ctx.rmsnorm(q, qn.view(), q, t * c.heads, d, c.rms_eps, false)?;
                            Ok(ctx.rmsnorm(k, kn.view(), k, t * c.kv_heads, d, c.rms_eps, false)?)
                        })?;
                    }
                    self.op("rope+kv_store", || {
                        if c.rot_dim != d {
                            ctx.rope_partial(q, posv, t, c.heads, d, c.rot_dim, c.rope_theta)?;
                            ctx.rope_partial(k, posv, t, c.kv_heads, d, c.rot_dim, c.rope_theta)?;
                        } else {
                            ctx.rope(q, posv, t, c.heads, d, c.rope_theta)?;
                            ctx.rope(k, posv, t, c.kv_heads, d, c.rope_theta)?;
                        }
                        if batch.is_some() {
                            // multi-user batch: each row is stored into its own user's cache below
                            return Ok(());
                        }
                        if self.kvc8 {
                            return Ok(ctx.kvc8_store(k, vv, l.kc.view(), l.vc.view(), posv, t, c.kv_heads, d, self.opts.max_tokens, pos)?);
                        }
                        Ok(ctx.kv_store(k, vv, l.kc.view(), l.vc.view(), posv, t, c.kv_heads, d, self.opts.max_tokens, pos, self.opts.kv_half)?)
                    })?;
                }
                if let Some(q) = kv_fq()?.filter(|_| batch.is_none()) {
                    // KV compression emulation (ATSE_KV_FQ): the just-stored rows become what a compressed cache returns
                    self.op("kv_fakequant", || {
                        Ok(ctx.kv_fakequant(l.kc.view(), l.vc.view(), posv, t, c.kv_heads, d, self.opts.max_tokens, pos, &q,
                                            c.rope_theta)?)
                    })?;
                }
                // Track 1.1: with ANQ, the attention launch also writes the o projection's q8 activations
                let o_q8 = self.anq_parts(std::slice::from_ref(&l.o)).filter(|_| anq).and_then(|p| {
                    let xc = self.work.nra_xc.as_ref()?;
                    let qb = v(xc, qd + qd / 8).ok()?;
                    Some((p[0], qb))
                });
                let o_q8 = match o_q8 {
                    Some(((ow, oa, on, oq), qb)) if ctx.attention_set_q8out(Some((oa, on, qb)))? => Some((ow, oa, on, oq, qb)),
                    _ => None,
                };
                self.op("attention", || {
                    if let Some(bs) = batch.as_ref() {
                        // multi-user batched decode: one row per user, stored into and attending over that user's
                        // cache (projections, MLP and head run once for all rows)
                        let kvd = c.kv_heads * d;
                        for (r, sg) in bs[li].iter().enumerate() {
                            if sg.rows != 1 {
                                return Err(RuntimeError::Unsupported("batched decode: one row per user".into()));
                            }
                            let sl = |b: DView, wd: usize| b.slice((r * wd * 4) as u64, (wd * 4) as u64);
                            let (qs, ks, vs, os, ps) = (sl(q, qd)?, sl(k, kvd)?, sl(vv, kvd)?, sl(attn, qd)?, sl(posv, 1)?);
                            let pr = &pos[r..r + 1];
                            let n_ctx = pos[r] as usize + 1;
                            if self.kvc8 {
                                ctx.kvc8_store(ks, vs, sg.kc, sg.vc, ps, 1, c.kv_heads, d, self.opts.max_tokens, pr)?;
                                ctx.kvc8_attention(qs, sg.kc, sg.vc, ps, os, w.scores.view(), c.heads, c.kv_heads, d,
                                                   self.opts.max_tokens, pr, n_ctx)?;
                            } else {
                                ctx.kv_store(ks, vs, sg.kc, sg.vc, ps, 1, c.kv_heads, d, self.opts.max_tokens, pr,
                                             self.opts.kv_half)?;
                                ctx.attention(qs, sg.kc, sg.vc, ps, os, w.scores.view(), 1, c.heads, c.kv_heads, d,
                                              self.opts.max_tokens, pr, None, self.opts.kv_half)?;
                            }
                        }
                        return Ok(());
                    }
                    // Query sub-blocks: attention is independent per query given the KV cache. The flash path (same
                    // conditions as the backend's: >= 2 queries, half KV, head_dim 128) takes all queries in one launch.
                    let verify = self.verify.get();
                    // kvc8: one token reads the packed cache (decode kernel); more tokens too with tc (2026-11-30),
                    // else an f16 copy of this layer
                    if self.kvc8 && (t == 1 || verify) {
                        // a Track 2 verify step runs each query as the decode step does (one launch per query)
                        for s0 in 0..t {
                            let qs = q.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                            let os = attn.slice((s0 * qd * 4) as u64, (qd * 4) as u64)?;
                            let ps = posv.slice((s0 * 4) as u64, 4)?;
                            let n_ctx = n_ctx_bound.unwrap_or(pos[s0] as usize + 1);
                            ctx.kvc8_attention(qs, l.kc.view(), l.vc.view(), ps, os, w.scores.view(), c.heads, c.kv_heads, d,
                                               self.opts.max_tokens, &pos[s0..s0 + 1], n_ctx)?;
                        }
                        return Ok(());
                    }
                    if self.kvc8 && !verify && self.attn_tc && tc_kvc8_direct() && self.kvc8_vbits == 8 && ctx.has_attention_flash_tc_kvc8() {
                        return Ok(ctx.attention_flash_tc_kvc8(q, l.kc.view(), l.vc.view(), posv, attn, t, c.heads, c.kv_heads,
                                                              d, self.opts.max_tokens, pos)?);
                    }
                    if self.kvc8 && w.kvc8_deq.is_none() {
                        return Err(RuntimeError::Unsupported("kvc8: multi-token attention without its f16 scratch".into()));
                    }
                    let (kcv, vcv) = match &w.kvc8_deq {
                        Some((kd, vd)) if self.kvc8 => {
                            if t == 1 {
                                let n_ctx = n_ctx_bound.unwrap_or(pos[0] as usize + 1);
                                return Ok(ctx.kvc8_attention(q, l.kc.view(), l.vc.view(), posv, attn, w.scores.view(), c.heads,
                                                             c.kv_heads, d, self.opts.max_tokens, pos, n_ctx)?);
                            }
                            let n_ctx = *pos.iter().max().expect("t >= 1") as usize + 1;
                            ctx.kvc8_dequant(l.kc.view(), l.vc.view(), kd.view(), vd.view(), c.kv_heads, d, self.opts.max_tokens,
                                             self.opts.max_tokens, n_ctx)?;
                            (kd.view(), vd.view())
                        }
                        _ => (l.kc.view(), l.vc.view()),
                    };
                    let flash = !verify && prefill_attn_flash() && t >= 2 && self.opts.kv_half && d == 128;
                    if !verify && self.attn_tc && t >= 2 && self.opts.kv_half && d == 128 {
                        return Ok(ctx.attention_flash_tc(q, kcv, vcv, posv, attn, t, c.heads, c.kv_heads, d,
                                                         self.opts.max_tokens, pos)?);
                    }
                    // Track 2 verify step: one query per launch = the decode step's single-token attention, per token
                    let qb = if flash { t } else if verify { 1 } else { self.opts.attention_block.max(1).min(t) };
                    let mut s0 = 0;
                    while s0 < t {
                        let n = qb.min(t - s0);
                        let qs = q.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                        let os = attn.slice((s0 * qd * 4) as u64, (n * qd * 4) as u64)?;
                        let ps = posv.slice((s0 * 4) as u64, (n * 4) as u64)?;
                        ctx.attention(qs, kcv, vcv, ps, os, w.scores.view(), n, c.heads, c.kv_heads, d,
                                      self.opts.max_tokens, &pos[s0..s0 + n], n_ctx_bound, self.opts.kv_half)?;
                        s0 += n;
                    }
                    Ok(())
                })?;
                match o_q8 {
                    Some((ow, oa, on, oq, qb)) => self.op("linear.o", || Ok(ctx.nra_q8_gemv(qb, ow, oa, o, on, qd, oq, 0, on)?))?,
                    None => self.op("linear.o", || self.linear(&l.o, attn, o, t))?,
                }
            }
            if let Some(m) = &l.moe {
                // routed MoE: shared expert + top-k experts, written to o, then the residual add
                self.op("add", || Ok(ctx.add(x, o, t * h)?))?;
                self.op("norm", || self.norm_rows(x, l.ln2.view(), xn, t, h, c.rms_eps))?;
                self.moe_mlp(l, m, xn, o, t)?;
                self.op("add", || Ok(ctx.add(x, o, t * h)?))?;
                continue;
            }
            let gu_parts = self.anq_parts(&l.gate_up).filter(|_| anq);
            let down_parts = self.anq_parts(std::slice::from_ref(&l.down)).filter(|_| anq);
            match (gu_parts, down_parts) {
                (Some(gp), Some(dp)) => {
                    // fused: add + norm2 + quantization (gate / up), GEMVs; SiLU-mul + quantization (down), GEMV
                    self.op("linear.mlp", || {
                        let gu = self.anq_project(&gp, x, Some(o), l.ln2.view(), xn, &[&w.g, &w.u], h, c.rms_eps)?;
                        let (dw, da, dn, dq) = dp[0];
                        let xc = self.work.nra_xc.as_ref().expect("anq_parts checked");
                        let qb = v(xc, i + i / 8)?;
                        ctx.silu_q8(gu[0], gu[1], da, dn, i, qb)?;
                        Ok(ctx.nra_q8_gemv(qb, dw, da, o, dn, i, dq, 0, dn)?)
                    })?;
                    pending = Some(o);
                }
                _ => {
                    // VRAM plan step 1 (opt-in ATSE_MLP_TILE): the same per-row operations on balanced token tiles
                    // (every tile >= half the tile size, so no tile falls into a small-m path). Per token the add,
                    // RMSNorm, activation quantization, MMQ GEMM and SiLU-mul do not depend on the other tokens of the
                    // launch, so the result is bit-identical on the NRA MMQ path (dense cuBLAS paths may differ).
                    let (tile, ntiles) = match self.mlp_tile.filter(|&tt| t > tt && !self.verify.get()) {
                        Some(tt) => { let n = t.div_ceil(tt); (t.div_ceil(n), n) }
                        None => (t, 1),
                    };
                    for ti in 0..ntiles {
                        let s0 = ti * tile;
                        let n = tile.min(t - s0);
                        let (xs, xns, os) = if ntiles == 1 {
                            (x, xn, o)
                        } else {
                            let r = |b: DView, wd: usize| b.slice((s0 * wd * 4) as u64, (n * wd * 4) as u64);
                            (r(x, h)?, r(xn, h)?, r(o, h)?)
                        };
                        self.op("add", || Ok(ctx.add(xs, os, n * h)?))?;
                        self.op("norm", || self.norm_rows(xs, l.ln2.view(), xns, n, h, c.rms_eps))?;
                        let mut act = g;
                        if debug_skip("mlp") {
                            continue;
                        }
                        self.op("linear.mlp", || {
                            let gu = self.project(&l.gate_up, xns, n, &w.gu1, &[&w.g, &w.u])?;
                            act = gu[0];
                            Ok(ctx.silu_mul(gu[0], gu[1], gu[0], n * i, false)?)
                        })?;
                        self.op("linear.mlp", || self.linear(&l.down, act, os, n))?;
                        self.op("add", || Ok(ctx.add(xs, os, n * h)?))?;
                    }
                }
            }
        }
        if let Some(o) = pending.take() {
            self.op("add", || Ok(ctx.add(x, o, t * h)?))?;
        }
        match scoring {
            Some(sc) => {
                if self.hyper.is_some() {
                    self.hyper_out(0, t, xn)?;
                } else {
                    self.op("norm", || Ok(ctx.rmsnorm(x, self.final_norm.view(), xn, t, h, c.rms_eps, false)?))?;
                }
                self.op("lm_head", || self.head_lse(xn, t, sc))?;
            }
            None if (self.verify.get() || batch.is_some()) && t > 1 => {
                // Track 2 verify step / multi-user batched decode: logits and greedy argmax of every row
                let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("verify step without its buffers".into()))?;
                if self.hyper.is_some() {
                    self.hyper_out(0, t, xn)?;
                } else {
                    self.op("norm", || self.norm_rows(x, self.final_norm.view(), xn, t, h, c.rms_eps))?;
                }
                // M1.4 mixed step: only the generating rows and the prompt chunk's last row need logits
                let mh = self.mixed_head.get();
                // P1: a prompts-only packed step has mh == 0 and its chunks' last rows in mixed_last
                let mixed = mh > 0 || !self.mixed_last.borrow().is_empty();
                let t = if mixed && mh < t {
                    // each chunk's last row to row mh + j (a destination never holds a later chunk's last row)
                    let lasts = self.mixed_last.borrow();
                    for (j, &src) in lasts.iter().enumerate() {
                        if src != mh + j {
                            ctx.copy(xn.slice(((mh + j) * h * 4) as u64, (h * 4) as u64)?, xn.slice((src * h * 4) as u64, (h * 4) as u64)?)?;
                        }
                    }
                    mh + lasts.len()
                } else {
                    t
                };
                let lg = spec.logits.view().slice(0, (t * c.vocab * 4) as u64)?;
                self.op("lm_head", || match &self.head {
                    // multi-user batch (A3, 2026-12-12): all rows in one multi-row launch (the weights are read once,
                    // not once per user); the verify step keeps the decode step's per-row arithmetic below
                    _ if batch.is_some() => self.head_linear(xn, lg, t),
                    Some(l) => self.linear_mt(l, xn, lg, t),
                    None => {
                        // tied head: the decode step's head once per row
                        let (hh, vv) = (c.hidden, c.vocab);
                        for r in 0..t {
                            self.head_linear(xn.slice((r * hh * 4) as u64, (hh * 4) as u64)?,
                                             lg.slice((r * vv * 4) as u64, (vv * 4) as u64)?, 1)?;
                        }
                        Ok(())
                    }
                })?;
                self.op("lm_head", || Ok(ctx.argmax(lg, spec.argmax.view(), t, c.vocab)?))?;
            }
            None => {
                let last = x.slice(((t - 1) * h * 4) as u64, (h * 4) as u64)?;
                let xl = xn.slice(0, (h * 4) as u64)?;
                if self.hyper.is_some() {
                    self.hyper_out(t - 1, 1, xl)?;
                } else {
                    self.op("norm", || Ok(ctx.rmsnorm(last, self.final_norm.view(), xl, 1, h, c.rms_eps, false)?))?;
                }
                if !debug_skip("head") { self.op("lm_head", || self.head_linear(xl, w.logits.view(), 1))?; }
            }
        }
        Ok(())
    }

    /// Append `tokens` to the sequence; returns logits of the last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.validate(tokens)?;
        self.read_pieces(tokens)?;
        Ok(self.ctx.download_f32(self.work.logits.view(), self.config.vocab)?)
    }

    pub(crate) fn validate(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(RuntimeError::Input("empty token list".into()));
        }
        for &x in tokens.iter().filter(|&&x| x as usize >= self.config.vocab) {
            match self.pics.as_ref().filter(|_| is_picture(x)) {
                Some(p) => p.check(x)?,
                None => return Err(RuntimeError::Input(format!("token id {x} >= vocab {}", self.config.vocab))),
            }
        }
        Ok(())
    }

    /// 12-29: the streams after the last layer for every token of a fresh text (what the draft layer reads), as bf16 bytes.
    pub fn stream_rows(&mut self, tokens: &[u32]) -> Result<Vec<u8>> {
        let c = self.config.hyper.as_ref().map(|y| y.streams * self.config.hidden)
            .ok_or_else(|| RuntimeError::Unsupported("stream_rows: a model with streams".into()))?;
        self.validate(tokens)?;
        self.reset();
        let mut out = Vec::with_capacity(tokens.len() * c * 2);
        for piece in tokens.chunks(self.opts.prefill_chunk) {
            self.step(piece, None)?;
            let x = self.ctx.download_f32(self.hyper_streams(0, piece.len())?, piece.len() * c)?;
            out.extend(x.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()));
        }
        self.reset();
        Ok(out)
    }

    /// Log-probability of each next token: `out[j] = log p(tokens[j+1] | tokens[..=j])`.
    /// Starts a fresh sequence. Used for perplexity evaluation. The output
    /// head runs in vocabulary tiles with an online log-sum-exp on the GPU,
    /// so no [chunk, vocab] logits buffer is allocated.
    pub fn score(&mut self, tokens: &[u32]) -> Result<Vec<f64>> {
        Ok(self.score_run(tokens, 0)?.0)
    }

    /// What a small model that learns from this one needs (12-30). For every position of a fresh text the `k` most likely next tokens
    /// and their log-probabilities (over the whole vocabulary), both [tokens, k], most likely first.
    pub fn teacher_scores(&mut self, tokens: &[u32], k: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        if !(1..=64).contains(&k) || k > self.config.vocab {
            return Err(RuntimeError::Input(format!("teacher_scores: k = {k} (1..64)")));
        }
        let (_, ids, logp) = self.score_run(tokens, k)?;
        Ok((ids, logp))
    }

    fn score_run(&mut self, tokens: &[u32], k: usize) -> Result<(Vec<f64>, Vec<u32>, Vec<f32>)> {
        self.validate(tokens)?;
        self.reset();
        let vocab = self.config.vocab;
        let chunk = self.opts.prefill_chunk;
        let tile_bytes = (chunk * vocab * 4).min(self.score_tile);
        let sc = Scoring {
            targets: self.ctx.alloc((chunk * 4) as u64)?,
            state: self.ctx.alloc((chunk * 12) as u64)?,
            tile: self.ctx.alloc(tile_bytes as u64)?,
            top: match k {
                0 => None,
                _ => Some((k, self.ctx.alloc((chunk * k * 4) as u64)?, self.ctx.alloc((chunk * k * 4) as u64)?)),
            },
        };
        let (mut top_ids, mut top_logp) = (Vec::with_capacity(tokens.len() * k), Vec::with_capacity(tokens.len() * k));
        let mut out = Vec::with_capacity(tokens.len().saturating_sub(1));
        let mut start = 0;
        while start < tokens.len() {
            let end = (start + chunk).min(tokens.len());
            let n = end - start;
            let targets: Vec<i32> = (start..end).map(|j| tokens.get(j + 1).map_or(-1, |&t| if is_picture(t) { -1 } else { t as i32 })).collect();
            sc.targets.upload(&targets.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            let init: Vec<u8> = (0..n).flat_map(|_| [f32::NEG_INFINITY, 0.0, f32::NAN]).flat_map(|x| x.to_le_bytes()).collect();
            sc.state.upload(&init)?;
            if let Some((k, vals, ids)) = &sc.top {
                vals.upload(&f32::NEG_INFINITY.to_le_bytes().repeat(chunk * k))?;
                ids.upload(&(-1i32).to_le_bytes().repeat(chunk * k))?;
            }
            self.tokens_ahead(&tokens[end..]);
            self.step(&tokens[start..end], Some(&sc))?;
            let st = self.ctx.download_f32(sc.state.view(), n * 3)?;
            for (j, s) in st.chunks(3).enumerate() {
                if start + j + 1 < tokens.len() {
                    out.push(s[2] as f64 - (s[0] as f64 + (s[1] as f64).ln()));
                }
            }
            if let Some((k, vals, ids)) = &sc.top {
                let vals = self.ctx.download_f32(vals.view(), n * k)?;
                top_ids.extend(self.ctx.download_i32(ids.view(), n * k)?.into_iter().map(|x| x as u32));
                for (j, row) in vals.chunks(*k).enumerate() {
                    let lz = st[j * 3] as f64 + (st[j * 3 + 1] as f64).ln();
                    top_logp.extend(row.iter().map(|&x| (x as f64 - lz) as f32));
                }
            }
            start = end;
        }
        Ok((out, top_ids, top_logp))
    }

    fn sample(&self, logits_on_gpu: bool, sampling: Sampling, rng: &mut u64) -> Result<u32> {
        match sampling {
            Sampling::Greedy => {
                debug_assert!(logits_on_gpu);
                self.ctx.argmax(self.work.logits.view(), self.work.argmax.view(), 1, self.config.vocab)?;
                Ok(self.ctx.download_i32(self.work.argmax.view(), 1)?[0] as u32)
            }
            Sampling::TopK { temperature, k, .. } => {
                let logits = self.ctx.download_f32(self.work.logits.view(), self.config.vocab)?;
                Ok(sample_top_k(&logits, temperature, k, rng))
            }
            Sampling::Nucleus { .. } => self.draw(&mut Sampler::new(sampling, self.config.vocab, &AntiLoop::default())),
        }
    }

    /// Next token under `sp` (GPU argmax when no host work is needed); notes the token for the presence penalty.
    fn draw(&self, sp: &mut Sampler) -> Result<u32> {
        let tok = if sp.gpu() {
            self.ctx.argmax(self.work.logits.view(), self.work.argmax.view(), 1, self.config.vocab)?;
            self.ctx.download_i32(self.work.argmax.view(), 1)?[0] as u32
        } else {
            let mut logits = self.ctx.download_f32(self.work.logits.view(), self.config.vocab)?;
            sp.penalize(&mut logits);
            match sp.s {
                Sampling::Nucleus { temperature, top_k, top_p, min_p, .. } => {
                    sample_nucleus(&logits, temperature, top_k, top_p, min_p, &mut sp.rng)
                }
                Sampling::TopK { temperature, k, .. } => sample_top_k(&logits, temperature, k, &mut sp.rng),
                Sampling::Greedy => sample_top_k(&logits, 0.0, 0, &mut sp.rng),
            }
        };
        sp.note(tok);
        Ok(tok)
    }

    /// 2026-12-09: DRY penalty and loop detector of later generate calls ([`AntiLoop`]; the default is all off).
    pub fn set_anti_loop(&mut self, a: AntiLoop) {
        self.anti_loop = a;
    }

    pub fn anti_loop(&self) -> &AntiLoop {
        &self.anti_loop
    }

    /// Track 1.4 (instrumentation for the 11-28 session): bytes of every work buffer, the verify-step buffers and the
    /// KV cache, to decide which buffers to size down (the ~525 MiB between weights + KV and the measured peak).
    pub fn work_buffer_bytes(&self) -> Vec<(&'static str, u64)> {
        let w = &self.work;
        let o = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, |b| b.bytes());
        let mut v = vec![
            ("x", w.x.bytes()), ("xn", w.xn.bytes()), ("xb", w.xb.bytes()), ("q", w.q.bytes()), ("k", w.k.bytes()),
            ("v", w.v.bytes()), ("attn", w.attn.bytes()), ("o", w.o.bytes()), ("g", w.g.bytes()), ("u", w.u.bytes()),
            ("qkv1", w.qkv1.bytes()), ("gu1", w.gu1.bytes()), ("ids", w.ids.bytes()), ("pos", w.pos.bytes()),
            ("scores", w.scores.bytes()), ("deq", o(&w.deq)), ("ytile", o(&w.ytile)), ("logits", w.logits.bytes()),
            ("argmax", w.argmax.bytes()), ("ecsq_q", o(&w.ecsq_q)), ("ecsq_err", w.ecsq_err.bytes()), ("nra_xc", o(&w.nra_xc)),
        ];
        if let Some(hf) = &self.host_fast {
            v.push(("host_embed_rows", hf.rows.bytes()));
            v.push(("host_embed_iota", hf.iota.bytes()));
        }
        if let Some(sp) = &self.spec {
            v.push(("spec_q", sp.q.bytes()));
            v.push(("spec_logits", sp.logits.bytes()));
        }
        v.push(("kv_cache_total", self.kv_bytes));
        v.push(("weights_total", self.weight_bytes));
        v
    }

    /// Hybrid models keep a recurrent linear-attention state that holds every token seen: the sequence can restart (0),
    /// keep everything, or (2026-12-05) go back to a position with a state snapshot. Every path that moves `seq_len`
    /// back goes through this check.
    fn check_rewind(&self, len: usize, what: &str) -> Result<()> {
        if len > self.seq_len {
            return Err(RuntimeError::Input(format!("{what}: {len} > sequence length {}", self.seq_len)));
        }
        if self.hyb.is_some() && len != 0 && len != self.seq_len && !self.snaps.iter().any(|x| x.pos == len) {
            return Err(RuntimeError::Unsupported(format!(
                "{what}: hybrid linear-attention state cannot be rewound to {len} of {} tokens (use 0 to restart, keep \
                 the whole sequence, or a position with a state snapshot: {:?})",
                self.seq_len,
                self.snapshot_positions()
            )));
        }
        Ok(())
    }

    /// Move the sequence back to its first `len` tokens (checked by `check_rewind`); hybrid restores the snapshot at
    /// `len`. Snapshots past `len` are dropped (the tokens after `len` are about to change).
    fn rewind_to(&mut self, len: usize, what: &str) -> Result<()> {
        self.check_rewind(len, what)?;
        if self.hyb.is_some() && len != 0 && len != self.seq_len {
            let i = self.snaps.iter().position(|x| x.pos == len).expect("check_rewind found it");
            self.snap_tick += 1;
            self.snaps[i].tick = self.snap_tick;
            let mut x = self.snaps.swap_remove(i);
            let r = self.snap_copy(&mut x.buf, false);
            self.snaps.push(x);
            r?;
        }
        self.snaps_drop_above(len);
        self.seq_len = len;
        Ok(())
    }

    /// Bytes of one hybrid state snapshot (0 for other architectures): conv + delta-rule state of every
    /// linear-attention layer.
    pub fn snapshot_bytes(&self) -> u64 {
        self.state_bufs().map(DeviceBuffer::bytes).sum()
    }

    /// The active sequence's state that is not indexed by position (saved and restored by snapshots).
    fn state_bufs(&self) -> impl Iterator<Item = &DeviceBuffer> {
        self.layers.iter().filter_map(|l| l.lin.as_ref()).flat_map(|x| [&x.conv_state, &x.state])
            .chain(self.layers.iter().filter_map(|l| hyper::index_state(&l.hc)))
            .chain(self.hyper.as_ref().and_then(|x| x.state()))
    }

    /// How many snapshots this engine may keep (ATSE_HYB_SNAPSHOTS; 0 = off or not hybrid).
    pub fn snapshot_capacity(&self) -> usize {
        self.snap_cap
    }

    /// Positions that currently have a state snapshot, ascending.
    pub fn snapshot_positions(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.snaps.iter().map(|x| x.pos).collect();
        v.sort_unstable();
        v
    }

    /// Drop every snapshot (their buffers are kept for reuse).
    pub fn clear_snapshots(&mut self) {
        self.snaps_drop_above(0);
    }

    /// Release the snapshot buffers' VRAM too.
    pub fn free_snapshots(&mut self) {
        self.snaps.clear();
        self.snap_free.clear();
        self.spec_snap = None;
    }

    fn snaps_drop_above(&mut self, len: usize) {
        let mut i = 0;
        while i < self.snaps.len() {
            if self.snaps[i].pos > len {
                let x = self.snaps.swap_remove(i);
                self.snap_free.push(x.buf);
            } else {
                i += 1;
            }
        }
    }

    /// Longest prefix this engine can keep for a new request sharing `common` tokens with the current sequence:
    /// `common` itself for architectures without recurrent state, else the largest of 0, the snapshot positions and
    /// (if it fits) the whole sequence that is <= `common`.
    pub fn rewind_target(&self, common: usize) -> usize {
        let common = common.min(self.seq_len);
        if self.hyb.is_none() || common == self.seq_len {
            return common;
        }
        self.snaps.iter().map(|x| x.pos).filter(|&p| p <= common).max().unwrap_or(0)
    }

    /// Save the hybrid recurrent state at the current position (no-op for other architectures, when snapshots are
    /// off, at position 0, or when one exists there already). Evicts the least recently used snapshot when full.
    /// Returns whether a snapshot exists at the current position afterwards.
    pub fn snapshot(&mut self) -> Result<bool> {
        if self.hyb.is_none() || self.snap_cap == 0 || self.seq_len == 0 {
            return Ok(false);
        }
        self.snap_tick += 1;
        let tick = self.snap_tick;
        if let Some(x) = self.snaps.iter_mut().find(|x| x.pos == self.seq_len) {
            x.tick = tick;
            return Ok(true);
        }
        let mut buf = if self.snaps.len() >= self.snap_cap {
            let i = (0..self.snaps.len()).min_by_key(|&i| self.snaps[i].tick).expect("cap > 0");
            self.snaps.swap_remove(i).buf
        } else if let Some(b) = self.snap_free.pop() {
            b
        } else {
            // 12-31: no memory for another one (page-locked memory runs out on a small card): the ones there take turns, and
            // without any the prompt is read as if snapshots were off
            let new = if snapshots_on_host() {
                self.ctx.pinned(self.snapshot_bytes() as usize).map(SnapBuf::Host)
            } else {
                self.ctx.alloc(self.snapshot_bytes()).map(SnapBuf::Gpu)
            };
            match new {
                Ok(b) => b,
                Err(_) => {
                    self.snap_cap = self.snaps.len();
                    match (0..self.snaps.len()).min_by_key(|&i| self.snaps[i].tick) {
                        Some(i) => self.snaps.swap_remove(i).buf,
                        None => return Ok(false),
                    }
                }
            }
        };
        self.snap_copy(&mut buf, true)?;
        self.snaps.push(HybSnap { pos: self.seq_len, tick, buf });
        Ok(true)
    }

    /// 12-20: [`Engine::hyb_state_copy`] for a snapshot in GPU memory or in system RAM (both stream-ordered).
    fn snap_copy(&self, buf: &mut SnapBuf, save: bool) -> Result<()> {
        let host = match buf {
            SnapBuf::Gpu(b) => return self.hyb_state_copy(b.view(), save),
            SnapBuf::Host(h) => h,
        };
        let mut off = 0usize;
        for b in self.state_bufs() {
            host.copy_queued(&self.ctx, off, b.view(), save)?;
            off += b.bytes() as usize;
        }
        Ok(())
    }

    /// Copy the recurrent state of every linear-attention layer into `buf` (save) or back from it (stream-ordered).
    fn hyb_state_copy(&self, buf: DView, save: bool) -> Result<()> {
        let mut off = 0u64;
        for b in self.state_bufs() {
            let part = buf.slice(off, b.bytes())?;
            if save {
                self.ctx.copy(part, b.view())?;
            } else {
                self.ctx.copy(b.view(), part)?;
            }
            off += b.bytes();
        }
        Ok(())
    }

    /// 12-20: the next [`Engine::continue_generate`] call samples only tokens `c` allows, from its first token on or once
    /// it has generated `after` (the end of its thinking).
    pub fn constrain_next(&mut self, c: Box<dyn TokenConstraint>, after: Option<u32>) {
        self.next_con = Some(Constrained::new(c, after));
    }

    /// Snapshots are taken automatically by the chat paths (continue_generate*) for this engine.
    fn snap_auto(&self) -> bool {
        self.hyb.is_some() && self.snap_cap > 0
    }

    /// Feed the tokens of a chat turn; with automatic snapshots, the state at the start of the turn and the state
    /// before its last token are saved (a regenerated reply re-feeds one token; an edited last message resumes from
    /// the start of the turn). The last token then runs alone (the decode step), so the logits are the same kind.
    fn feed_turn(&mut self, tokens: &[u32]) -> Result<()> {
        let auto = self.snap_auto();
        if auto {
            self.snapshot()?;
        }
        let n = tokens.len();
        // 12-29: a few words after a saved state (an answer's header) run as one step: that state is near enough
        let split = auto && n >= 2 && !(self.hyper.is_some() && self.seq_len > 0 && n <= 8);
        let (head, last) = tokens.split_at(if split { n - 1 } else { n });
        if n <= 16 && self.seq_len > 0 {   // a new conversation always starts with its guests in place
            self.moe_tail.set(true);
        }
        let mut r = self.read_pieces(head);
        if split && r.is_ok() {
            self.moe_tail.set(true);
            r = self.snapshot().and_then(|_| self.step(last, None));
        }
        self.moe_tail.set(false);
        r
    }

    /// A7: whether the KV cache closes 8-bit groups of 128 positions (no drafts may reach a group's last position).
    pub fn kv8_groups(&self) -> bool {
        self.kvc8
    }

    /// A7: whether the model carries a loaded MTP head (drafts for speculative decoding).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// A7: the MTP head over `n` rows at positions j0 .. j0 + n of the active sequence: token ids `ids` (the token
    /// after each position) and the main model's normed hidden rows `hid` ([n][hidden]); writes its own cache at those
    /// positions. Returns the greedy draft after the last row when `want` (the token two after its position).
    fn mtp_rows(&self, j0: usize, ids: &[i32], hid: DView, want: bool) -> Result<Option<u32>> {
        let m = self.mtp.as_ref().ok_or_else(|| RuntimeError::Input("no MTP head".into()))?;
        let n = ids.len();
        let pos: Vec<i32> = (j0..j0 + n).map(|p| p as i32).collect();
        let l = &m.layer;
        let seg = [SegState { rows: n, kc: l.kc.view(), vc: l.vc.view(), lin: None, cap: m.cap }];
        if std::env::var("ATSE_MTP_DEBUG").is_ok() {
            eprintln!("mtp_rows j0 {j0} n {n} cap {} kv_cap {} kc {} bytes {}", m.cap, self.kv_cap, l.kc.view().ptr(), l.kc.bytes());
        }
        self.rope_rows(std::iter::once((j0..j0 + n, &self.spans[..])))?;
        let want_rows: Vec<usize> = if want { vec![n - 1] } else { Vec::new() };
        Ok(self.mtp_pass(m, ids, &pos, hid, &seg, &want_rows)?.first().copied())
    }

    /// A7: one MTP pass over row segments (one per sequence, each with its own MTP cache): ids / pos / hid per row.
    /// Returns the greedy draft after each row in `want`; `oh` gets the last row's output (for a chained draft).
    fn mtp_pass(&self, m: &Mtp, ids: &[i32], pos: &[i32], hid: DView, segs: &[SegState], want: &[usize]) -> Result<Vec<u32>> {
        // up to MAX_BATCH rows (draft rounds, batched catch-up) take the verify step's multi-token q8 GEMVs, not the
        // prompt path
        let n = ids.len();
        let prev = self.verify.replace(n > 1 && n <= MAX_BATCH && self.ctx.has_q8_mt());
        if std::env::var("ATSE_MTP_DEBUG").is_ok() {
            eprintln!("mtp_pass n {n} pos {:?} segs {:?}", pos, segs.iter().map(|g| (g.rows, g.cap, g.kc.ptr() % 16, g.vc.ptr() % 16, g.kc.bytes())).collect::<Vec<_>>());
        }
        let (tr, ar) = (self.hyb_tab_rows.replace(0), self.hyb_att_rows.replace(0));
        // 12-29: rows nobody drafts from (a prompt's words) leave only their keys and values, which come from the layer's input:
        // no attention and no experts for them (Qwen4, 12K prompt: 45 ms)
        self.kv_only.set(want.is_empty() && segs.len() == 1 && draft_kv_only_env());
        let r = self.mtp_pass_in(m, ids, pos, hid, segs, want);
        self.kv_only.set(false);
        if let Err(e) = &r {
            if std::env::var("ATSE_MTP_DEBUG").is_ok() { eprintln!("mtp_pass error {e}"); }
        }
        self.hyb_tab_rows.set(tr);
        self.hyb_att_rows.set(ar);
        self.verify.set(prev);
        r
    }

    fn mtp_pass_in(&self, m: &Mtp, ids: &[i32], pos: &[i32], hid: DView, segs: &[SegState], want: &[usize])
        -> Result<Vec<u32>> {
        let c = &self.config;
        let ctx = &self.ctx;
        let w = &self.work;
        let n = ids.len();
        let (h, i) = (c.hidden, c.intermediate);
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let ids = &self.input_ids(ids.iter().map(|&x| x as u32))[..];
        w.ids.upload(&as_bytes(ids))?;
        w.pos.upload(&as_bytes(pos))?;
        let x = v(&w.x, n * h * 4)?;
        let xn = v(&w.xn, n * h * 4)?;
        let aw = (c.heads * c.head_dim).max(c.hybrid.as_ref().map_or(0, |hy| hy.v_heads * hy.v_dim));
        let attn = v(&w.attn, n * aw * 4)?;
        let o = v(&w.o, n * h * 4)?;
        let posv = v(&w.pos, n * 4)?;
        let idv = v(&w.ids, n * 4)?;
        if let Some(eq) = self.packed_table() {
            let Weights::Quant { p, group, bits, sym, .. } = &eq.w else {
                return Err(RuntimeError::Unsupported("quantized embedding: not an RTN table".into()));
            };
            ctx.embed_quant(p.view(), idv, x, n, c.vocab, h, *bits, *group, *sym, ids)?;
        } else if let (Some(e), None) = (&self.embed, &self.host_embed) {
            ctx.embedding(e.view(), idv, x, n, h, c.vocab, ids)?;
        } else {
            // X6: embedding in system RAM (the main step's path: staged rows, expanded on the device)
            self.gather_host_embed(ids)?;
            self.upload_host_embed(ids)?;
            if let Some(hf) = &self.host_fast {
                ctx.embedding(hf.rows.view(), hf.iota.view(), x, n, h, n, &hf.iota_h[..n])?;
            }
        }
        if let Some(p) = &self.pics {
            p.put(ctx, x)?;
        }
        let (rp, cp) = ((h * 4) as u64, (2 * h * 4) as u64);
        if let Some(hl) = &m.layer.hc {
            if segs.len() != 1 {
                return Err(RuntimeError::Unsupported("hyper-connection models draft one sequence at a time".into()));
            }
            let l = &m.layer;
            self.hyper_draft_in(m, x, hid, xn, o, n)?;
            self.hyper_in(usize::MAX, hl, false, None, xn, n)?;
            self.hyb_mixer(usize::MAX, l, segs, x, xn, attn, o, posv, pos, n, None)?;
            if self.kv_only.get() {
                return Ok(Vec::new());
            }
            self.hyper_in(usize::MAX, hl, true, Some(o), xn, n)?;
            let mm = l.moe.as_ref().ok_or_else(|| RuntimeError::Unsupported("hyper-connection draft head without MoE".into()))?;
            self.moe_mlp(l, mm, xn, o, n)?;
            self.hyper_add(o, n)?;
            ctx.copy(m.oh.view(), self.hyper_streams(n - 1, 1)?)?;
            if want.is_empty() {
                return Ok(Vec::new());
            }
            for (k, &r) in want.iter().enumerate() {
                self.hyper_draft_out(m, r, xn.slice((k * h * 4) as u64, rp)?)?;
            }
            return self.mtp_pick(m, xn, want.len());
        }
        let cat = v(&m.cat, n * 2 * h * 4)?;
        ctx.rmsnorm(x, m.pre_e.view(), xn, n, h, c.rms_eps, false)?;
        ctx.copy_2d(cat, cp, xn, rp, rp, n as u64)?;
        ctx.rmsnorm(hid, m.pre_h.view(), xn, n, h, c.rms_eps, false)?;
        ctx.copy_2d(cat.slice(rp, cat.bytes() - rp)?, cp, xn, rp, rp, n as u64)?;
        self.linear(&m.fc, cat, x, n)?;
        let l = &m.layer;
        self.hyb_mixer(usize::MAX, l, segs, x, xn, attn, o, posv, pos, n, None)?;
        if self.kv_only.get() {
            return Ok(Vec::new());
        }
        ctx.add(x, o, n * h)?;
        self.norm_rows(x, l.ln2.view(), xn, n, h, c.rms_eps)?;
        if let Some(mm) = &l.moe {
            self.moe_mlp(l, mm, xn, o, n)?;
        } else {
            let gu = self.project(&l.gate_up, xn, n, &w.gu1, &[&w.g, &w.u])?;
            ctx.silu_mul(gu[0], gu[1], gu[0], n * i, false)?;
            self.linear(&l.down, gu[0], o, n)?;
        }
        ctx.add(x, o, n * h)?;
        let last = x.slice(((n - 1) * h * 4) as u64, rp)?;
        ctx.rmsnorm(last, m.norm.view(), m.oh.view(), 1, h, c.rms_eps, false)?;
        if want.is_empty() {
            return Ok(Vec::new());
        }
        // the wanted rows' outputs (after the MTP norm) side by side, then the model's head over them
        let nw = want.len();
        for (k, &r) in want.iter().enumerate() {
            let xr = x.slice((r * h * 4) as u64, rp)?;
            ctx.rmsnorm(xr, m.norm.view(), xn.slice((k * h * 4) as u64, rp)?, 1, h, c.rms_eps, false)?;
        }
        self.mtp_pick(m, xn, nw)
    }

    /// The draft of every one of the `nw` output rows at the front of `xn`: the model's head over them, its best token.
    fn mtp_pick(&self, m: &Mtp, xn: DView, nw: usize) -> Result<Vec<u32>> {
        let c = &self.config;
        let ctx = &self.ctx;
        let h = c.hidden;
        let xw = xn.slice(0, (nw * h * 4) as u64)?;
        if m.logits.borrow().bytes() < (nw * c.vocab * 4) as u64 {
            ctx.synchronize()?;
            m.logits.replace(ctx.alloc((nw.next_power_of_two().min(MAX_BATCH) * c.vocab * 4) as u64)?);
        }
        let mlg = m.logits.borrow().view();
        self.draft_p.set(1.0);
        if let (None, Some(nd), Some(Linear { w: Weights::Quant { p, group, bits: 8, sym: true, .. }, n: hn, k, .. }), Some(spec)) =
            (&self.draft_head, draft_words(c.vocab), &self.head, &self.spec)
        {
            // 12-24: the first ids of the vocabulary only, read from the full head in place
            if nw <= 8 && ctx.has_draft_pick() && ctx.q8_i8_supported(*k, *group) {
                let lg = mlg.slice(0, (nw * nd * 4) as u64)?;
                ctx.q8_i8_gemv_first(xw, spec.q.view(), p.view(), lg, *hn, nd, *k, *group, nw)?;
                return self.draft_picks(m, lg, nw, nd);
            }
        }
        if let (None, Some(nd), Some(Linear { w: Weights::Nra { words, aux, q }, n: hn, k, .. }), Some(spec)) =
            (&self.draft_head, draft_words(c.vocab), &self.head, &self.spec)
        {
            // 12-24: the same for a 4 / 5-bit head in our own format
            if nw <= 8 && ctx.has_draft_pick() && ctx.has_q8_mt() && k % 128 == 0
                && q.q8_any() {
                let lg = mlg.slice(0, (nw * nd * 4) as u64)?;
                let qb = spec.q.view();
                ctx.mmq_actres_override(0)?;
                let r = ctx.nra_mmq_quant(xw, aux.view(), qb, nw, *hn, *k, *q)
                    .and_then(|_| ctx.nra_q8_gemv_mt(qb, words.view(), aux.view(), lg, *hn, *k, *q, 0, nd, nw));
                ctx.mmq_actres_override(-1)?;
                r?;
                return self.draft_picks(m, lg, nw, nd);
            }
        }
        if let Some(dh) = &self.draft_head {
            // S2: draft head over the frequency-ranked subset; the argmax index maps back to a token id
            let nd = dh.n;
            let lg = mlg.slice(0, (nw * nd * 4) as u64)?;
            self.linear(dh, xw, lg, nw)?;
            let am = m.am.view().slice(0, (nw * 4) as u64)?;
            ctx.argmax(lg, am, nw, nd)?;
            return Ok(ctx.download_i32(am, nw)?.into_iter().map(|x| self.draft_ids[x as usize]).collect());
        }
        let lg = mlg.slice(0, (nw * c.vocab * 4) as u64)?;
        self.head_linear(xw, lg, nw)?;
        let am = m.am.view().slice(0, (nw * 4) as u64)?;
        ctx.argmax(lg, am, nw, c.vocab)?;
        Ok(ctx.download_i32(am, nw)?.into_iter().map(|x| x as u32).collect())
    }

    /// 12-24: the drafts of `nw` rows of scores, and in `draft_p` how sure the drafter is of the last one.
    fn draft_picks(&self, m: &Mtp, lg: DView, nw: usize, nd: usize) -> Result<Vec<u32>> {
        let am = m.am.view().slice(0, (nw * 8) as u64)?;
        self.ctx.draft_pick(lg, am, nw, nd)?;
        let r = self.ctx.download_i32(am, 2 * nw)?;
        self.draft_p.set(f32::from_bits(r[2 * nw - 1] as u32));
        Ok((0..nw).map(|i| r[2 * i] as u32).collect())
    }

    /// S2 (2026-12-12): the MTP drafter scores only `ids` (e.g. the most frequent tokens, FR-Spec): their rows of the
    /// int8 head are copied into a smaller draft head. Drafts outside the set are never proposed (fewer accepted
    /// drafts, never a different output: verification uses the full head). Empty `ids`: the full head again.
    /// Returns the draft vocabulary size. Models with an untied int8 (symmetric) head only.
    pub fn set_draft_vocab(&mut self, ids: &[u32]) -> Result<usize> {
        if ids.is_empty() {
            self.draft_head = None;
            self.draft_ids.clear();
            return Ok(0);
        }
        let (vocab, k) = (self.config.vocab, self.config.hidden);
        // S3.4: int8 (symmetric) or int4 (asymmetric too) head rows; layout codes, scales f16 [, mins f16]
        let Some(Linear { w: Weights::Quant { p, group, bits, sym, fused_ok, .. }, n, .. }) = &self.head else {
            return Err(RuntimeError::Unsupported("set_draft_vocab: needs an untied int8 / int4 head".into()));
        };
        let (bits, sym) = (*bits, *sym);
        if !(bits == 8 && sym) && bits != 4 {
            return Err(RuntimeError::Unsupported("set_draft_vocab: needs an untied int8 / int4 head".into()));
        }
        if *n != vocab {
            return Err(RuntimeError::Unsupported("set_draft_vocab: head rows differ from the vocabulary".into()));
        }
        let mut sel: Vec<u32> = ids.iter().copied().filter(|&t| (t as usize) < vocab).collect();
        sel.sort_unstable();
        sel.dedup();
        let nd = sel.len();
        let g = if *group == 0 { k } else { *group };
        let groups = k / g;
        let rq = (k * bits as usize / 8) as u64; // code bytes per row
        let rs = (groups * 2) as u64;
        let (qb, sb) = (nd as u64 * rq, nd as u64 * rs);
        let nmin = if sym { 0 } else { sb };
        let buf = self.ctx.alloc(qb + sb + nmin)?;
        let (src_q, src_s) = (0u64, vocab as u64 * rq);
        let src_m = src_s + vocab as u64 * rs;
        // copy runs of consecutive ids at once
        let mut j = 0;
        while j < nd {
            let mut e = j + 1;
            while e < nd && sel[e] == sel[e - 1] + 1 {
                e += 1;
            }
            let (r0, len) = (sel[j] as u64, (e - j) as u64);
            let pv = p.view();
            self.ctx.copy(buf.view().slice(j as u64 * rq, len * rq)?, pv.slice(src_q + r0 * rq, len * rq)?)?;
            self.ctx.copy(buf.view().slice(qb + j as u64 * rs, len * rs)?, pv.slice(src_s + r0 * rs, len * rs)?)?;
            if !sym {
                self.ctx.copy(buf.view().slice(qb + sb + j as u64 * rs, len * rs)?, pv.slice(src_m + r0 * rs, len * rs)?)?;
            }
            j = e;
        }
        let fused_ok = *fused_ok;
        let group = *group;
        self.draft_head = Some(Linear { w: Weights::Quant { p: buf, group, bits, sym, fused_ok, sub6: false, uneven: false }, n: nd, k, parts: vec![nd],
                                        q8_ok: true, res_on: false, mmq_res_on: false, mmq_actres_on: false, table_exact: false });
        self.draft_ids = sel;
        Ok(nd)
    }

    /// A7: rows the MTP can run in one pass (the work buffers' rows; the MLP tile when set).
    fn mtp_piece(&self) -> usize {
        self.mlp_tile.unwrap_or(self.opts.prefill_chunk).min(self.opts.prefill_chunk)
    }

    /// A7: run the MTP head over positions [len, upto) (their hidden rows and next tokens must be known: positions up to
    /// `upto` in the token ring, hidden rows in [lo, hi)); returns the draft after the last row when `want`.
    fn mtp_catch_up(&mut self, upto: usize, want: bool) -> Result<Option<u32>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        self.ensure_spec(16)?;
        let Some(m) = self.mtp.as_ref() else { return Ok(None) };
        let (ring, h) = (m.ring, m.hw);
        let j0 = m.len.max(m.lo).min(upto);
        if upto > m.hi {
            return Err(RuntimeError::Input(format!("MTP catch-up to {upto} past the kept hidden rows (< {})", m.hi)));
        }
        let piece = self.mtp_piece();
        let mut j = j0;
        let mut out = None;
        while j < upto {
            // contiguous in the ring, at most one pass
            let r = j % ring;
            let n = (upto - j).min(ring - r).min(piece);
            let m = self.mtp.as_ref().expect("checked");
            let ids: Vec<i32> = (j..j + n).map(|p| m.tok[(p + 1) % ring] as i32).collect();
            let hid = m.hid.view().slice((r * h * 4) as u64, (n * h * 4) as u64)?;
            out = self.mtp_rows(j, &ids, hid, want && j + n == upto)?;
            j += n;
        }
        if let Some(m) = self.mtp.as_mut() {
            m.len = upto.max(m.len.min(upto));
        }
        Ok(out)
    }

    /// A7: before a step / verify step of `tokens` at seq_len: note the tokens, run the head over the positions it has
    /// not seen whose hidden rows are kept (it then never falls behind the ring).
    fn mtp_pre(&mut self, tokens: &[u32]) -> Result<()> {
        let a = self.seq_len;
        let Some(m) = self.mtp.as_mut().filter(|m| m.track) else { return Ok(()) };
        let ring = m.ring;
        // a cut-back: cache rows past `a` are stale
        m.len = m.len.min(a);
        m.tok[a % ring] = tokens[0];
        if m.hi < a || m.lo > a {
            m.lo = a;
            m.hi = a;
            m.len = m.len.max(a);
        } else {
            m.hi = m.hi.min(a);
            self.mtp_catch_up(a, false)?;
        }
        // the other tokens only after the catch-up (they may take ring slots of the rows it read)
        let m = self.mtp.as_mut().expect("checked");
        for (k, &t) in tokens.iter().enumerate().skip(1) {
            m.tok[(a + k) % ring] = t;
        }
        Ok(())
    }

    /// A7: after a step / verify step of `t` tokens at seq_len (not yet advanced): keep their final-normed hidden rows.
    fn mtp_post(&mut self, t: usize) -> Result<()> {
        let a = self.seq_len;
        let Some(m) = self.mtp.as_ref().filter(|m| m.track) else { return Ok(()) };
        let (ring, h) = (m.ring, m.hw);
        let x = self.work.x.view();
        let mut k = 0;
        while k < t {
            let r = (a + k) % ring;
            let n = (t - k).min(ring - r);
            let dst = m.hid.view().slice((r * h * 4) as u64, (n * h * 4) as u64)?;
            if self.hyper.is_some() {
                self.ctx.copy(dst, self.hyper_streams(k, n)?)?;
                k += n;
                continue;
            }
            let src = x.slice((k * h * 4) as u64, (n * h * 4) as u64)?;
            self.ctx.rmsnorm(src, self.final_norm.view(), dst, n, h, self.config.rms_eps, false)?;
            k += n;
        }
        let m = self.mtp.as_mut().expect("checked");
        m.hi = a + t;
        m.lo = m.lo.max((a + t).saturating_sub(ring - 1));
        Ok(())
    }

    /// A7: up to `k` MTP drafts after `next` (the token after the cache, not in it yet): the head catches up to the
    /// cache end, then chains on its own output.
    pub fn mtp_draft(&mut self, next: u32, k: usize) -> Result<Vec<u32>> {
        let a = self.seq_len;
        let Some(m) = self.mtp.as_mut() else { return Ok(Vec::new()) };
        if a == 0 || m.hi != a || m.lo >= a {
            return Ok(Vec::new());
        }
        let ring = m.ring;
        m.tok[a % ring] = next;
        let mut d = match self.mtp_catch_up(a, true)? {
            Some(d) => d,
            None => return Ok(Vec::new()),
        };
        // `sure`: the chance that every draft so far is right; a check row costs more than an unlikely draft gives
        let pmin = draft_pmin(self.config.moe.is_some());
        let mut sure = self.draft_p.get();
        if sure < pmin {
            return Ok(Vec::new());
        }
        let mut out = vec![d];
        while out.len() < k && a + out.len() < self.opts.max_tokens {
            let m = self.mtp.as_ref().expect("checked");
            let oh = m.oh.view();
            // the chained row reads oh and writes oh (after its last use): copy it into the cat-free scratch first
            let tmp = v(if m.hw > self.config.hidden { &m.hid_tmp } else { &self.work.o }, m.hw * 4)?;
            self.ctx.copy(tmp, oh)?;
            match self.mtp_rows(a + out.len() - 1, &[d as i32], tmp, true)? {
                Some(n) => {
                    sure *= self.draft_p.get();
                    if sure < pmin {
                        break;
                    }
                    d = n;
                    out.push(d);
                }
                None => break,
            }
        }
        if let Some(m) = self.mtp.as_mut() {
            m.drafted += out.len();
        }
        Ok(out)
    }

    /// Speculative decoding on hybrid models is allowed (ATSE_HYB_SPEC=1); always true for other architectures.
    fn spec_arch_ok(&self) -> bool {
        self.hyb.is_none() || hyb_spec_env()
    }

    /// Before a verify step: hybrid saves its recurrent state (the verify step advances it by every token, drafts
    /// included).
    fn spec_save(&mut self) -> Result<()> {
        if self.hyb.is_none() {
            return Ok(());
        }
        if self.spec_snap.is_none() {
            self.spec_snap = Some(self.ctx.alloc(self.snapshot_bytes())?);
        }
        let v = self.spec_snap.as_ref().expect("allocated above").view();
        self.hyb_state_copy(v, true)
    }

    /// Hybrid: back to the state saved by `spec_save` (the sequence length is the caller's business).
    fn spec_restore(&mut self) -> Result<()> {
        if self.hyb.is_none() {
            return Ok(());
        }
        let v = self.spec_snap.as_ref().ok_or_else(|| RuntimeError::Input("no state saved before verify".into()))?.view();
        self.hyb_state_copy(v, false)
    }

    /// After a verify step of `inp` (not yet accepted): keep its first `n` tokens. Other architectures only move the
    /// sequence length; hybrid, when tokens were rejected, restores the state before the step and feeds the kept
    /// tokens again with the decode step's per-token arithmetic (one decode step, or a verify step of 2..8 tokens).
    fn spec_settle(&mut self, inp: &[u32], n: usize) -> Result<()> {
        if self.hyb.is_none() || n == inp.len() {
            return self.accept(n);
        }
        self.spec_restore()?;
        self.refeed(&inp[..n])
    }

    /// 12-19: the last [`Engine::spec_batch`] step kept per-token states, so a rejected draft leaves nothing to read again.
    pub fn batch_snap_used(&self) -> bool {
        self.batch_snap.get()
    }

    /// S2: the per-token snapshot buffers (hybrid models with the snapshot kernels; ATSE_SPEC_SNAP=0 off).
    fn ensure_tok_snap(&mut self) -> Result<bool> {
        if self.tok_snap.is_some() {
            return Ok(true);
        }
        let Some(hy) = self.config.hybrid.as_ref() else { return Ok(false) };
        if !spec_snap_env() || !self.ctx.has_hyb_snap() || self.hyb.is_none() {
            return Ok(false);
        }
        if self.tok_snap_off {
            return Ok(false);
        }
        let (cb, sb) = tok_snap_bytes(&self.config, hy);
        self.mtp_mem_note("before per-token snapshots");
        // T1 (2026-12-16): short of GPU memory (12-15: 280 MiB at 32K context on the split 35B, every server request
        // failed) the verify steps keep the save / re-run path instead of failing the request
        let alloc = |me: &Self| -> Result<(DeviceBuffer, DeviceBuffer)> {
            let cs = me.ctx.alloc(cb)?;
            let ss = match &me.snap_states {
                Some(b) => DeviceBuffer::part(b, 0, sb)?,
                None => me.ctx.alloc(sb)?,
            };
            Ok((cs, ss))
        };
        let bufs = match alloc(&*self) {
            Ok(b) => Ok(b),
            Err(_) => {
                let _ = self.ctx.pool_trim();
                alloc(&*self)
            }
        };
        match bufs {
            Ok(b) => {
                self.tok_snap = Some(b);
                self.mtp_mem_note("after per-token snapshots");
                Ok(true)
            }
            Err(e) => {
                self.tok_snap_off = true;
                self.graph_error = Some(format!("per-token snapshots not allocated ({e}): verify steps save and re-run"));
                if mtp_mem_env() {
                    eprintln!("[atse] MTP: per-token snapshots ({} MiB) do not fit: {e}", (cb + sb) >> 20);
                }
                Ok(false)
            }
        }
    }

    /// M1 (2026-12-16): the overflow GPU's device index and how many experts it holds (None: not in use).
    pub fn moe_peer_info(&self) -> Option<(i32, usize)> {
        let pr = self.moe_peer.as_ref()?;
        let n = self.layers.iter().filter_map(|l| l.moe.as_ref()).map(|m| m.on_peer.iter().filter(|&&x| x).count()).sum();
        Some((pr.ctx.device(), n))
    }

    /// T1: ATSE_MTP_MEM=1 prints the free GPU memory with `what` (lazy speculative-decoding allocations).
    fn mtp_mem_note(&self, what: &str) {
        if mtp_mem_env() {
            if let Ok((free, _)) = self.ctx.mem_info() {
                eprintln!("[atse] MTP memory: {what}: {} MiB free", free >> 20);
            }
        }
    }

    /// Linear-attention layer `li` back to its states after token `n` (>= 1) of the last verify step with snapshots.
    pub(crate) fn snap_back(&self, li: usize, conv: DView, state: DView, n: usize) -> Result<()> {
        let c = &self.config;
        let hy = c.hybrid.as_ref().expect("snapshots need a hybrid model");
        let vd = hy.v_heads * hy.v_dim;
        let cc = 2 * hy.k_heads * hy.k_dim + vd;
        let (cb, sb) = ((3 * cc * 4) as u64, Context::hyb_state_bytes(hy.v_heads, hy.v_dim));
        let (cs, ss) = self.tok_snap.as_ref().expect("snapshots written");
        let ord = lin_ord(hy, li);
        let j = (ord * tok_snap_n(c) + n - 1) as u64;
        self.ctx.copy(conv, cs.view().slice(j * cb, cb)?)?;
        if !snap_replay_env() {
            return Ok(self.ctx.copy(state, ss.view().slice(j * sb, sb)?)?);
        }
        let (ox, og, z) = snap_slot(c, hy);
        let s = ss.view().slice(ord as u64 * z, z)?;
        self.ctx.copy(state, s.slice(0, sb)?)?;
        // the outputs go to the mixers' output buffer, which the next step writes first
        let out = v(&self.work.attn, n * vd * 4)?;
        Ok(self.ctx.hyb_delta_rule_mode(s.slice(ox, (n * cc * 4) as u64)?, s.slice(og, (n * 2 * hy.v_heads * 4) as u64)?, state, out, n,
                                        hy.v_heads, hy.k_heads, cc, hy.v_dim, vd, 1)?)
    }

    /// S2: after a verify step of `t` tokens at `p0` written with snapshots, keep its first `n`: all kept, or the
    /// states after token n - 1 copied back from the snapshots (what re-feeding the kept tokens would compute).
    fn snap_settle(&mut self, p0: usize, t: usize, n: usize) -> Result<()> {
        if n < t {
            for (li, l) in self.layers.iter().enumerate() {
                if let Some(x) = &l.lin {
                    self.snap_back(li, x.conv_state.view(), x.state.view(), n)?;
                }
            }
        }
        self.hyper_back(t - n)?;
        self.accept(n)?;
        // MTP: hidden rows up to the kept tokens stay valid (the verify step wrote them); nothing past them
        if let Some(m) = self.mtp.as_mut() {
            m.hi = m.hi.min(p0 + n);
            m.len = m.len.min(p0 + n);
        }
        Ok(())
    }

    /// Feed `toks` (1..8) with the decode step's per-token arithmetic.
    fn refeed(&mut self, toks: &[u32]) -> Result<()> {
        if toks.len() == 1 {
            return self.step(toks, None);
        }
        self.verify(toks)?;
        self.accept(toks.len())
    }

    /// Track 2: drop the sequence back to its first `len` tokens (the KV entries beyond are overwritten later).
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        self.rewind_to(len, "truncate")?;
        // 12-27: an empty cache is a new conversation, also when its prompt then comes in pieces (feed: restore points of the
        // server): the lent places held the previous chat's experts, so answers depended on it (moe_conv_start)
        if len == 0 && !self.moe_prior.is_empty() {
            self.moe_follow_reset()?;
            self.moe_conv_on.set(true);
        }
        Ok(())
    }

    /// Track 2: append `tokens` (prefill chunks); the logits of the last one are left in the logits buffer.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        self.validate(tokens)?;
        self.read_pieces(tokens)?;
        Ok(())
    }

    /// Track 2: greedy next token after the last fed token.
    pub fn argmax_last(&mut self) -> Result<u32> {
        let mut rng = 1u64;
        self.sample(true, Sampling::Greedy, &mut rng)
    }

    /// Track 2.1 (UNTESTED): verify step of speculative decoding. Runs `tokens` (2..8: the last accepted token followed
    /// by drafts) at positions seq_len .. seq_len + t with the single-token decode step's arithmetic per token (one-row
    /// norms, multi-token q8 GEMVs bit-identical per token, one attention launch per query), and returns the greedy
    /// next token after each of them. The sequence length is NOT advanced: call [`Engine::accept`] with the number of
    /// tokens to keep. Needs ATSE_DECODE=q8 models whose linears are NRA b4 / planar b5 plus an int8 head.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let t = tokens.len();
        if !(2..=8).contains(&t) {
            return Err(RuntimeError::Input(format!("verify step of {t} tokens (2..8)")));
        }
        self.validate(tokens)?;
        self.words_only(tokens)?;
        if self.seq_len + t > self.kv_cap || t > self.opts.prefill_chunk {
            return Err(RuntimeError::Input("verify step would exceed max_tokens".into()));
        }
        if !self.ctx.has_q8_mt() {
            return Err(RuntimeError::Unsupported("verify step: the CUDA backend has no multi-token q8 GEMV".into()));
        }
        self.ensure_spec(tokens.len())?;
        self.mtp_pre(tokens)?;
        if let Some(p) = &self.pics {
            p.note(&mut self.spans, self.seq_len, tokens);
        }
        let ids = self.input_ids(tokens.iter().copied());
        let pos: Vec<i32> = (self.seq_len..self.seq_len + t).map(|p| p as i32).collect();
        self.rope_rows(std::iter::once((self.seq_len..self.seq_len + t, &self.spans[..])))?;
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.gather_host_embed(&ids)?;
        self.work.ids.upload(&as_bytes(&ids))?;
        self.work.pos.upload(&as_bytes(&pos))?;
        self.upload_host_embed(&ids)?;
        self.hyper_upload(tokens, self.seq_len)?;
        self.verify.set(true);
        let r = self.verify_run(&ids, &pos, t);
        self.verify.set(false);
        r?;
        self.mtp_post(t)?;
        let spec = self.spec.as_ref().expect("allocated above");
        Ok(self.ctx.download_i32(spec.argmax.view(), t)?.into_iter().map(|x| x as u32).collect())
    }

    /// Track 2 / multi-user step 3: the q, logits + argmax buffers (allocated on first use). X8 (2026-12-13): the logits
    /// buffer holds `rows` rows (at least 16; grown on demand), not MAX_BATCH: 128 x vocab f32 is 121 MiB on a 248K
    /// vocabulary, which 8 users at one row each never touch.
    fn ensure_spec(&mut self, rows: usize) -> Result<()> {
        let rows = rows.clamp(16, MAX_BATCH);
        let lbytes = (rows * self.config.vocab * 4) as u64;
        if self.spec.is_none() {
            let widest = self.layers.iter().flat_map(|l| [l.down.k, l.o.k]).max().unwrap_or(0).max(self.config.hidden);
            let qbytes = 2 * MAX_BATCH * (widest + widest / 8 + 64);
            self.spec = Some(SpecBufs {
                q: self.ctx.alloc(qbytes as u64)?,
                logits: self.ctx.alloc(lbytes)?,
                argmax: self.ctx.alloc((MAX_BATCH * 4) as u64)?,
            });
        } else if let Some(sp) = self.spec.as_mut() {
            if sp.logits.bytes() < lbytes {
                self.ctx.synchronize()?;
                self.batch_graphs.clear();       // they write the old buffer
                self.batch_moe_segs.clear();
                self.moe_seg_verify.clear();
                self.verify_graphs.clear();
                sp.logits = self.ctx.alloc(lbytes)?;
            }
        }
        Ok(())
    }

    /// Multi-user step 3 (2026-12-11; first version): one greedy decode step for up to 8
    /// sequences at once. `tokens[i]` is the next input token of `seqs[i]`; returns each sequence's next token. The
    /// norms, projections, MLP and head run once over all rows (the weights are read once for every user); the conv,
    /// delta rule, KV store and attention run per sequence on its own state. Hybrid models only; eager launches
    /// (no CUDA graph yet); every sequence must hold a prompt already (prefill it while it is the active sequence).
    /// The engine's active sequence is not touched.
    pub fn decode_batch(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32]) -> Result<Vec<u32>> {
        self.decode_batch_run(seqs, tokens)?;
        let b = seqs.len();
        let spec = self.spec.as_ref().expect("allocated by decode_batch_run");
        if b == 1 {
            // one row takes the decode step's head (logits of the last row into work.logits)
            self.ctx.argmax(self.work.logits.view(), spec.argmax.view(), 1, self.config.vocab)?;
        }
        Ok(self.ctx.download_i32(spec.argmax.view(), b)?.into_iter().map(|x| x as u32).collect())
    }

    /// [`Engine::decode_batch`] with each sequence's own sampling (`samplers[i]` for `seqs[i]`: temperature, top-k /
    /// top-p / min-p, presence penalty, DRY). Greedy rows take the GPU argmax; the others download their logits row.
    pub fn decode_batch_sample(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32], samplers: &mut [&mut BatchSampler])
        -> Result<Vec<u32>> {
        if samplers.len() != seqs.len() {
            return Err(RuntimeError::Input("decode_batch_sample: one sampler per sequence".into()));
        }
        self.decode_batch_run(seqs, tokens)?;
        let b = seqs.len();
        let vocab = self.config.vocab;
        let spec = self.spec.as_ref().expect("allocated by decode_batch_run");
        let rows = if b == 1 { self.work.logits.view() } else { spec.logits.view() };
        self.ctx.argmax(rows, spec.argmax.view(), b, vocab)?;
        let am = self.ctx.download_i32(spec.argmax.view(), b)?;
        let mut out = Vec::with_capacity(b);
        for (r, sp) in samplers.iter_mut().enumerate() {
            let tok = if sp.0.gpu() {
                am[r] as u32
            } else {
                let row = rows.slice((r * vocab * 4) as u64, (vocab * 4) as u64)?;
                let mut lg = self.ctx.download_f32(row, vocab)?;
                sp.0.sample_host(&mut lg)
            };
            sp.0.note_if_gpu(tok);
            out.push(tok);
        }
        Ok(out)
    }

    /// M1.4 (2026-12-12): one step that both decodes one token for each of `seqs` (as
    /// [`Engine::decode_batch_sample`]) and reads `chunk`, the next piece of a prompt, into `pseq`: the projections, MLP
    /// and head run once over every row, so the prompt rides along the generating users' weight reads instead of
    /// stopping them. Returns the sampled tokens of `seqs` and, with `want_last`, the logits after the chunk's last
    /// token. Hybrid models with the batched kernels only; eager launches (no CUDA graph).
    pub fn decode_batch_mixed(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32], samplers: &mut [&mut BatchSampler],
                              prompts: &mut [(&mut SeqState, &[u32], bool)]) -> Result<(Vec<u32>, Vec<Option<Vec<f32>>>)> {
        let b = seqs.len();
        let n: usize = prompts.iter().map(|p| p.1.len()).sum();
        let np = prompts.len();
        if b != tokens.len() || samplers.len() != b || np == 0 || prompts.iter().any(|p| p.1.is_empty())
            || b + np > MAX_BATCH || b + n > self.opts.prefill_chunk {
            return Err(RuntimeError::Input(format!(
                "decode_batch_mixed: {b} sequences, {n} prompt tokens (1..{} rows in all, under {MAX_BATCH} sequences)",
                self.opts.prefill_chunk)));
        }
        if !self.can_prefill_batch() {
            return Err(RuntimeError::Unsupported("decode_batch_mixed: hybrid models with the batched kernels".into()));
        }
        if b > 0 {   // prefill_batch (P1) passes no generating rows
            self.validate(tokens)?;
            self.words_only(tokens)?;
        }
        for p in prompts.iter() {
            self.validate(p.1)?;
        }
        for (i, s) in seqs.iter().enumerate() {
            if !self.seq_shape_ok(s) || s.seq_len == 0 || s.seq_len + 1 > s.cap || self.kv_cut(s) {
                return Err(RuntimeError::Input(format!("decode_batch_mixed: sequence {i} cannot take a step")));
            }
        }
        for (pseq, chunk, _) in prompts.iter() {
            if !self.seq_shape_ok(pseq) || pseq.seq_len + chunk.len() > pseq.cap || self.kv_cut(pseq) {
                return Err(RuntimeError::Input("decode_batch_mixed: a prompt's sequence cannot take its chunk".into()));
            }
        }
        self.ensure_spec(b + prompts.len())?;
        for (pseq, _, _) in prompts.iter() {
            if pseq.seq_len == 0 {
                // a new prompt starts from zero conv and delta-rule states (as Engine::step)
                for (c, st) in pseq.lin.iter().flatten() {
                    self.ctx.memset(c.view(), 0)?;
                    self.ctx.memset(st.view(), 0)?;
                }
            }
        }
        if let Some(p) = &self.pics {
            for (s, t) in seqs.iter_mut().zip(tokens) {
                p.note(&mut s.spans, s.seq_len, &[*t]);
            }
            for (s, chunk, _) in prompts.iter_mut() {
                p.note(&mut s.spans, s.seq_len, chunk);
            }
        }
        self.rope_rows(seqs.iter().map(|s| (s.seq_len..s.seq_len + 1, &s.spans[..]))
            .chain(prompts.iter().map(|(s, chunk, _)| (s.seq_len..s.seq_len + chunk.len(), &s.spans[..]))))?;
        let ids = self.input_ids(tokens.iter().copied().chain(prompts.iter().flat_map(|p| p.1.iter().copied())));
        let mut pos: Vec<i32> = seqs.iter().map(|s| s.seq_len as i32).collect();
        let mut lasts = Vec::with_capacity(np);
        for (pseq, chunk, _) in prompts.iter() {
            pos.extend((0..chunk.len()).map(|j| (pseq.seq_len + j) as i32));
            lasts.push(pos.len() - 1);
        }
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.gather_host_embed(&ids)?;
        self.work.ids.upload(&as_bytes(&ids))?;
        self.work.pos.upload(&as_bytes(&pos))?;
        self.upload_host_embed(&ids)?;
        let per_layer: Vec<Vec<SegState>> = (0..self.layers.len())
            .map(|li| {
                let mut v: Vec<SegState> = seqs.iter()
                    .map(|s| SegState { rows: 1, cap: s.cap, kc: s.kv[li].0.view(), vc: s.kv[li].1.view(),
                                        lin: s.lin[li].as_ref().map(|(c, r)| (c.view(), r.view())) })
                    .collect();
                for (pseq, chunk, _) in prompts.iter() {
                    v.push(SegState { rows: chunk.len(), cap: pseq.cap, kc: pseq.kv[li].0.view(), vc: pseq.kv[li].1.view(),
                                      lin: pseq.lin[li].as_ref().map(|(c, r)| (c.view(), r.view())) });
                }
                v
            })
            .collect();
        if self.hyb_tab.is_none() {
            self.hyb_tab = Some(self.ctx.alloc((self.layers.len() * 2 * MAX_BATCH * 8) as u64)?);
        }
        let mut tab = vec![0u64; self.layers.len() * 2 * MAX_BATCH];
        for (li, layer) in per_layer.iter().enumerate() {
            for (r, sg) in layer.iter().take(b).enumerate() {
                let (a, bb) = match sg.lin {
                    Some((c, st)) => (c.ptr(), st.ptr()),
                    None => (sg.kc.ptr(), sg.vc.ptr()),
                };
                tab[li * 2 * MAX_BATCH + r] = a;
                tab[li * 2 * MAX_BATCH + MAX_BATCH + r] = bb;
            }
        }
        let bytes: Vec<u8> = tab.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.hyb_tab.as_ref().expect("allocated above").upload(&bytes)?;
        if self.hyb_caps.is_none() {
            self.hyb_caps = Some(self.ctx.alloc((MAX_BATCH * 4) as u64)?);
        }
        let mut caps = vec![0i32; MAX_BATCH];
        for (r, sq) in seqs.iter().enumerate() {
            caps[r] = sq.cap as i32;
        }
        self.hyb_caps.as_ref().expect("allocated above").upload(&as_bytes(&caps))?;
        let att = self.hyb_kvq.is_none() && self.config.head_dim == 256
            && if self.hyb_kv8 { self.ctx.has_hyb_kv8_batch() } else { self.ctx.has_hyb_attn_batch() };
        // P1 (2026-12-13): no generating rows (prompt chunks only, Engine::prefill_batch): every segment runs the
        // prompt path, so the decode rows' batched attention is not needed
        let mut att_ok = b == 0;
        if att && b > 0 {
            let n_ctx = *pos[..b].iter().max().expect("b >= 1") as usize + 1;
            if let (Some(per), Some(per_full)) = (self.ctx.hyb_attn_decode_scratch_bytes(self.config.heads, n_ctx),
                                                  self.ctx.hyb_attn_decode_scratch_bytes(self.config.heads, self.opts.max_tokens)) {
                let need = per * b as u64;
                if self.hyb_att_scratch.as_ref().is_none_or(|s| s.bytes() < need) {
                    self.hyb_att_scratch = None;
                    self.hyb_att_scratch = Some(self.ctx.alloc((per_full * b as u64).max(need))?);
                    self.batch_graphs.clear();
                    self.batch_moe_segs.clear();
                }
                att_ok = true;
            }
        }
        if !att_ok {
            return Err(RuntimeError::Unsupported("decode_batch_mixed: no batched attention kernels for this model".into()));
        }
        self.hyb_tab_rows.set(b);
        self.hyb_att_rows.set(b);
        self.mixed_head.set(b);
        *self.mixed_last.borrow_mut() = lasts;
        *self.batch_segs.borrow_mut() = Some(per_layer);
        let r = self.enqueue(&ids, &pos, None, None);
        *self.batch_segs.borrow_mut() = None;
        self.hyb_tab_rows.set(0);
        self.hyb_att_rows.set(0);
        self.mixed_head.set(0);
        self.mixed_last.borrow_mut().clear();
        r?;
        for s in seqs.iter_mut() {
            kv8_note(&mut s.ring_from, s.seq_len, 1);
            s.seq_len += 1;
            if self.kvc8 {
                s.kvc8_closed = s.seq_len / 128 * 128;
            }
        }
        for (pseq, chunk, _) in prompts.iter_mut() {
            kv8_note(&mut pseq.ring_from, pseq.seq_len, chunk.len());
            pseq.seq_len += chunk.len();
            if self.kvc8 {
                pseq.kvc8_closed = pseq.seq_len / 128 * 128;
            }
        }
        let vocab = self.config.vocab;
        let spec = self.spec.as_ref().expect("ensure_spec above");
        let rows = spec.logits.view();
        let am = if b > 0 {
            self.ctx.argmax(rows, spec.argmax.view(), b, vocab)?;
            self.ctx.download_i32(spec.argmax.view(), b)?
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(b);
        for (r, sp) in samplers.iter_mut().enumerate() {
            let tok = if sp.0.gpu() {
                am[r] as u32
            } else {
                let mut lg = self.ctx.download_f32(rows.slice((r * vocab * 4) as u64, (vocab * 4) as u64)?, vocab)?;
                sp.0.sample_host(&mut lg)
            };
            sp.0.note_if_gpu(tok);
            out.push(tok);
        }
        let mut last = Vec::with_capacity(np);
        for (j, (_, _, want)) in prompts.iter().enumerate() {
            last.push(if *want {
                Some(self.ctx.download_f32(rows.slice(((b + j) * vocab * 4) as u64, (vocab * 4) as u64)?, vocab)?)
            } else {
                None
            });
        }
        Ok((out, last))
    }

    /// P1 (2026-12-13): whether [`Engine::prefill_batch`] (and the mixed step) can run on this model and backend.
    pub fn can_prefill_batch(&self) -> bool {
        self.hyper.is_none() && self.hyb.is_some() && self.ctx.has_hyb_batch() && hyb_batch_kernels() && !self.verify.get()
    }

    /// P1 (2026-12-13): read the next chunk of several prompts in one pass, as vLLM / SGLang chunked prefill packs the
    /// waiting prompts of a step together: `prompts[i] = (sequence, chunk, want logits after its last token)`. The
    /// projections, MLP and head run once over all rows (one weight read for every user instead of one pass per
    /// user); the linear-attention and attention parts run per sequence on its own state. Hybrid models with the
    /// batched kernels ([`Engine::can_prefill_batch`]); at most MAX_BATCH prompts and prefill_chunk tokens in all.
    pub fn prefill_batch(&mut self, prompts: &mut [(&mut SeqState, &[u32], bool)]) -> Result<Vec<Option<Vec<f32>>>> {
        // (one row in all would take the single-token head, which writes work.logits)
        if prompts.iter().map(|p| p.1.len()).sum::<usize>() < 2 {
            return Err(RuntimeError::Input("prefill_batch: at least 2 prompt tokens in all".into()));
        }
        let (_, last) = self.decode_batch_mixed(&mut [], &[], &mut [], prompts)?;
        Ok(last)
    }

    /// The batched step itself: logits of row i (sequence i) in `spec.logits` (b > 1) or `work.logits` (b = 1).
    fn decode_batch_run(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32]) -> Result<()> {
        let b = seqs.len();
        if b == 0 || b != tokens.len() || b > MAX_BATCH || b > self.opts.prefill_chunk {
            return Err(RuntimeError::Input(format!(
                "decode_batch: {b} sequences for {} tokens (1..{MAX_BATCH}, at most prefill_chunk)", tokens.len())));
        }
        self.validate(tokens)?;
        self.words_only(tokens)?;
        for (i, s) in seqs.iter().enumerate() {
            if !self.seq_shape_ok(s) {
                return Err(RuntimeError::Input(format!("decode_batch: sequence {i} was not made by this engine")));
            }
            if s.seq_len == 0 {
                return Err(RuntimeError::Input(format!("decode_batch: sequence {i} is empty (prefill it first)")));
            }
            if s.seq_len + 1 > s.cap {
                return Err(RuntimeError::Input(format!(
                    "decode_batch: sequence {i} would exceed its cache ({} positions; grow_seq it first, max_tokens {})",
                    s.cap, self.opts.max_tokens)));
            }
            if self.kv_cut(s) {
                return Err(RuntimeError::Input(format!("decode_batch: sequence {i} was truncated into its 8-bit cache")));
            }
        }
        self.ensure_spec(seqs.len())?;
        if self.hyper.is_some() {
            return self.hyper_batch_step(seqs, tokens);
        }
        if let Some(p) = &self.pics {
            for (s, t) in seqs.iter_mut().zip(tokens) {
                p.note(&mut s.spans, s.seq_len, &[*t]);
            }
        }
        self.rope_rows(seqs.iter().map(|s| (s.seq_len..s.seq_len + 1, &s.spans[..])))?;
        let ids = self.input_ids(tokens.iter().copied());
        let pos: Vec<i32> = seqs.iter().map(|s| s.seq_len as i32).collect();
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.gather_host_embed(&ids)?;
        self.work.ids.upload(&as_bytes(&ids))?;
        self.work.pos.upload(&as_bytes(&pos))?;
        self.upload_host_embed(&ids)?;
        let per_layer: Vec<Vec<SegState>> = (0..self.layers.len())
            .map(|li| {
                seqs.iter()
                    .map(|s| SegState {
                        rows: 1,
                        cap: s.cap,
                        kc: s.kv[li].0.view(),
                        vc: s.kv[li].1.view(),
                        lin: s.lin[li].as_ref().map(|(c, r)| (c.view(), r.view())),
                    })
                    .collect()
            })
            .collect();
        // A3: the users' recurrent-state pointers for the batched hybrid kernels (one upload per step)
        let use_tab = self.hyb.is_some() && self.ctx.has_hyb_batch() && hyb_batch_kernels() && !self.verify.get();
        if use_tab {
            if self.hyb_tab.is_none() {
                self.hyb_tab = Some(self.ctx.alloc((self.layers.len() * 2 * MAX_BATCH * 8) as u64)?);
            }
            let mut tab = vec![0u64; self.layers.len() * 2 * MAX_BATCH];
            for (li, layer) in per_layer.iter().enumerate() {
                for (r, sg) in layer.iter().enumerate() {
                    // linear-attention layers: conv / recurrent state; full-attention layers: K / V cache
                    let (a, bb) = match sg.lin {
                        Some((c, st)) => (c.ptr(), st.ptr()),
                        None => (sg.kc.ptr(), sg.vc.ptr()),
                    };
                    tab[li * 2 * MAX_BATCH + r] = a;
                    tab[li * 2 * MAX_BATCH + MAX_BATCH + r] = bb;
                }
            }
            let bytes: Vec<u8> = tab.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.hyb_tab.as_ref().expect("allocated above").upload(&bytes)?;
            if self.hyb_caps.is_none() {
                self.hyb_caps = Some(self.ctx.alloc((MAX_BATCH * 4) as u64)?);
            }
            let mut caps = vec![0i32; MAX_BATCH];
            for (r, sq) in seqs.iter().enumerate() {
                caps[r] = sq.cap as i32;
            }
            self.hyb_caps.as_ref().expect("allocated above").upload(&as_bytes(&caps))?;
        }
        self.hyb_tab_rows.set(if use_tab { b } else { 0 });
        // full attention through the table: f16 cache, head_dim 256 (split-K kernel), scratch for every user
        let att = use_tab && self.hyb_kvq.is_none() && self.config.head_dim == 256
            && if self.hyb_kv8 { self.ctx.has_hyb_kv8_batch() } else { self.ctx.has_hyb_attn_batch() };
        let mut att_ok = false;
        // graphs: every launch shape fixed (attention sized for max_tokens, as the single-user decode graph)
        let graphable = att && (self.config.moe.is_none() || self.moe_dev_all) && self.opts.cuda_graphs && self.prof.is_none()
            && !self.batch_graphs_off && batch_graphs_env();
        // 12-20: experts in RAM: segment graphs, the attention launches sized for the longest cache of these users
        let seg_bound = seqs.iter().map(|s| s.cap).max().expect("b >= 1").next_power_of_two().min(self.opts.max_tokens);
        let segs = att && self.moe_seg_graphs && self.prof.is_none() && !self.batch_graphs_off && batch_graphs_env();
        if att {
            let n_ctx = *pos.iter().max().expect("b >= 1") as usize + 1;
            let heads = self.config.heads;
            if let (Some(per), Some(per_full)) = (self.ctx.hyb_attn_decode_scratch_bytes(heads, n_ctx),
                                                  self.ctx.hyb_attn_decode_scratch_bytes(heads, self.opts.max_tokens)) {
                // graphs need the scratch of their bound (at most the whole context's)
                let need = if graphable || segs { per_full } else { per } * b as u64;
                if self.hyb_att_scratch.as_ref().is_none_or(|s| s.bytes() < need) {
                    // grow to the whole context for this many users at once, so it is allocated rarely
                    self.hyb_att_scratch = None;
                    self.hyb_att_scratch = Some(self.ctx.alloc((per_full * b as u64).max(need))?);
                    self.batch_graphs.clear();   // they read the old scratch
                    self.batch_moe_segs.clear();
                }
                att_ok = true;
            }
        }
        self.hyb_att_rows.set(if att_ok { b } else { 0 });
        *self.batch_segs.borrow_mut() = Some(per_layer);
        let r = if graphable && att_ok {
            if !self.batch_graphs.contains_key(&b) {
                let ctx = self.ctx.clone();
                let captured = ctx.capture(|| {
                    self.enqueue(&ids, &pos, None, Some(self.opts.max_tokens))
                        .map_err(|e| atse_cuda::CudaError { status: -2, message: e.to_string() })
                });
                match captured {
                    Ok(g) => {
                        self.batch_graphs.insert(b, g);
                    }
                    Err(e) => {
                        // graphs are an optimization: eager launches from now on
                        self.graph_error = Some(format!("batched decode graph: {e}"));
                        self.batch_graphs_off = true;
                    }
                }
            }
            match self.batch_graphs.get(&b) {
                Some(g) => g.launch().map_err(RuntimeError::from),
                None => self.enqueue(&ids, &pos, None, None),
            }
        } else if segs && att_ok {
            let key = (b, seg_bound);
            if !self.batch_moe_segs.contains_key(&key) {
                if self.batch_moe_segs.len() >= 24 {
                    self.ctx.synchronize()?;
                    self.batch_moe_segs.clear();
                }
                match self.moe_seg_capture(&ids, &pos, seg_bound) {
                    Ok(g) => {
                        self.batch_moe_segs.insert(key, g);
                    }
                    Err(e) => {
                        eprintln!("[atse] batched steps run without CUDA graphs (slower): {e}");
                        self.graph_error = Some(format!("batched MoE segment graphs: {e}"));
                        self.batch_graphs_off = true;
                    }
                }
            }
            match self.batch_moe_segs.get(&key) {
                Some(sg) => self.moe_seg_replay(sg),
                None => self.enqueue(&ids, &pos, None, None),
            }
        } else {
            self.enqueue(&ids, &pos, None, None)
        };
        *self.batch_segs.borrow_mut() = None;
        self.hyb_tab_rows.set(0);
        self.hyb_att_rows.set(0);
        r?;
        for s in seqs.iter_mut() {
            kv8_note(&mut s.ring_from, s.seq_len, 1);
            s.seq_len += 1;
            if self.kvc8 {
                s.kvc8_closed = s.seq_len / 128 * 128;
            }
        }
        Ok(())
    }

    /// A7 (2026-12-12): save (or restore) sequence `s`'s recurrent state in its own spec buffer.
    fn seq_state_copy(&self, s: &mut SeqState, save: bool) -> Result<()> {
        if s.spec_snap.is_none() {
            if !save {
                return Err(RuntimeError::Input("spec_batch: no state saved".into()));
            }
            s.spec_snap = Some(self.ctx.alloc(self.snapshot_bytes())?);
        }
        let buf = s.spec_snap.as_ref().expect("allocated above").view();
        let mut off = 0u64;
        for (c, st) in s.lin.iter().flatten() {
            for b in [c, st] {
                let part = buf.slice(off, b.bytes())?;
                if save {
                    self.ctx.copy(part, b.view())?;
                } else {
                    self.ctx.copy(b.view(), part)?;
                }
                off += b.bytes();
            }
        }
        Ok(())
    }

    /// A7 (2026-12-12): multi-user verify step of speculative decoding. `inputs[i]` (1..=8 tokens) runs at positions
    /// seq_len .. seq_len + len of `seqs[i]` (typically: tokens to read again after a rejection, the last sampled
    /// token, its drafts). Every row keeps the decode step's per-token arithmetic (as [`Engine::verify`]); the weights
    /// are read once for all users. Saves each sequence's recurrent state first and does not advance them: settle with
    /// [`Engine::spec_batch_settle`]. Returns the greedy next token after every row (users' rows in order). At most
    /// MAX_BATCH rows in all. Hybrid models only.
    pub fn spec_batch(&mut self, seqs: &mut [&mut SeqState], inputs: &[Vec<u32>]) -> Result<Vec<u32>> {
        let b = seqs.len();
        let total: usize = inputs.iter().map(Vec::len).sum();
        if b == 0 || b != inputs.len() || total > MAX_BATCH || total > self.opts.prefill_chunk || self.hyb.is_none() {
            return Err(RuntimeError::Input(format!(
                "spec_batch: {b} sequences, {} inputs, {total} rows (1..{MAX_BATCH} rows; hybrid models)", inputs.len())));
        }
        if !self.ctx.has_q8_mt() {
            return Err(RuntimeError::Unsupported("spec_batch: the CUDA backend has no multi-token q8 GEMV".into()));
        }
        for (i, (s, inp)) in seqs.iter().zip(inputs).enumerate() {
            self.validate(inp)?;
            self.words_only(inp)?;
            if !(1..=8).contains(&inp.len()) || !self.seq_shape_ok(s) || s.seq_len == 0 || s.seq_len + inp.len() > s.cap {
                return Err(RuntimeError::Input(format!(
                    "spec_batch: sequence {i}: {} tokens at {} (1..8, cache {}; prefilled, grown first)", inp.len(), s.seq_len, s.cap)));
            }
            if self.kv_cut(s) {
                return Err(RuntimeError::Input(format!("spec_batch: sequence {i} was truncated into its 8-bit cache")));
            }
        }
        self.ensure_spec(total)?;
        // 12-19: one user's short verify step keeps the state after every token (spec_batch_settle then copies the kept
        // one back: no save before, nothing to read again)
        let snap = b == 1 && self.prof.is_none() && (2..=tok_snap_n(&self.config) + 1).contains(&inputs[0].len())
            && self.ensure_tok_snap()?;
        self.batch_snap.set(snap);
        if !snap {
            for s in seqs.iter_mut() {
                self.seq_state_copy(s, true)?;
            }
        }
        if b == 1 && self.prof.is_none() {
            // one user: the single-sequence paths with their CUDA graphs (verify step for 2..8 rows, decode step for
            // one), on the swapped-in sequence; the length is set back (settle advances it)
            let s = &mut *seqs[0];
            let inp = &inputs[0];
            self.swap_seq(s)?;
            let r = if inp.len() >= 2 {
                self.tok_snap_on.set(snap);
                let r = self.verify(inp);
                self.tok_snap_on.set(false);
                r
            } else {
                let r = self.step(inp, None);
                if r.is_ok() {
                    self.seq_len -= 1;
                }
                r.and_then(|_| {
                    let spec = self.spec.as_ref().expect("allocated above");
                    self.ctx.argmax(self.work.logits.view(), spec.argmax.view(), 1, self.config.vocab)?;
                    Ok(vec![self.ctx.download_i32(spec.argmax.view(), 1)?[0] as u32])
                })
            };
            self.swap_seq(s)?;
            return r;
        }
        if self.hyper.is_some() {
            return self.hyper_batch_verify(seqs, inputs);
        }
        if let Some(p) = &self.pics {
            for (s, inp) in seqs.iter_mut().zip(inputs) {
                p.note(&mut s.spans, s.seq_len, inp);
            }
        }
        self.rope_rows(seqs.iter().zip(inputs).map(|(s, inp)| (s.seq_len..s.seq_len + inp.len(), &s.spans[..])))?;
        let ids = self.input_ids(inputs.iter().flatten().copied());
        let pos: Vec<i32> = seqs.iter().zip(inputs).flat_map(|(s, inp)| (0..inp.len()).map(move |r| (s.seq_len + r) as i32)).collect();
        let as_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.gather_host_embed(&ids)?;
        self.work.ids.upload(&as_bytes(&ids))?;
        self.work.pos.upload(&as_bytes(&pos))?;
        self.upload_host_embed(&ids)?;
        let per_layer: Vec<Vec<SegState>> = (0..self.layers.len())
            .map(|li| {
                seqs.iter().zip(inputs)
                    .map(|(s, inp)| SegState {
                        rows: inp.len(),
                        cap: s.cap,
                        kc: s.kv[li].0.view(),
                        vc: s.kv[li].1.view(),
                        lin: s.lin[li].as_ref().map(|(c, r)| (c.view(), r.view())),
                    })
                    .collect()
            })
            .collect();
        *self.batch_segs.borrow_mut() = Some(per_layer);
        self.hyb_tab_rows.set(0);
        self.hyb_att_rows.set(0);
        self.verify.set(true);
        let r = self.enqueue(&ids, &pos, None, None);
        self.verify.set(false);
        *self.batch_segs.borrow_mut() = None;
        r?;
        let spec = self.spec.as_ref().expect("allocated above");
        if total == 1 {
            self.ctx.argmax(self.work.logits.view(), spec.argmax.view(), 1, self.config.vocab)?;
        }
        Ok(self.ctx.download_i32(spec.argmax.view(), total)?.into_iter().map(|x| x as u32).collect())
    }

    /// A7: the acceptance rule for one user of the last [`Engine::spec_batch`]: its rows start at `row0` of `total`;
    /// `input` = its tokens, of which the first `r` are re-read ones (decided already), then the last sampled token
    /// and drafts. Greedy samplers compare with the row argmax `am`; the others apply the speculative-sampling rule of
    /// continue_generate_spec on the downloaded rows. Returns (input rows to keep in the cache, new tokens: the kept
    /// drafts and the next token). Call before spec_batch_settle (whose MTP pass reuses the logits scratch).
    pub fn spec_accept(&self, am: &[u32], row0: usize, total: usize, input: &[u32], r: usize, sp: &mut BatchSampler)
        -> Result<(usize, Vec<u32>)> {
        let t = input.len();
        let vocab = self.config.vocab;
        let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("spec_accept: no spec_batch yet".into()))?;
        let rows = if total == 1 { self.work.logits.view() } else { spec.logits.view() };
        let mut new = Vec::with_capacity(t);
        for j in r..t {
            let next = if sp.0.gpu() {
                if j + 1 < t && am[row0 + j] == input[j + 1] {
                    sp.0.note(input[j + 1]);
                    new.push(input[j + 1]);
                    continue;
                }
                am[row0 + j]
            } else {
                let row = rows.slice(((row0 + j) * vocab * 4) as u64, (vocab * 4) as u64)?;
                let l = self.ctx.download_f32(row, vocab)?;
                let dist = sp.0.dist(&l);
                if j + 1 < t {
                    let d = input[j + 1];
                    let p = dist.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
                    if p > 0.0 && next_rand(&mut sp.0.rng) < p {
                        sp.0.note(d);
                        new.push(d);
                        continue;
                    }
                    draw_from(&dist, Some(d), &mut sp.0.rng)
                } else {
                    draw_from(&dist, None, &mut sp.0.rng)
                }
            };
            sp.0.note(next);
            new.push(next);
            return Ok((j + 1, new));
        }
        Err(RuntimeError::Input("spec_accept: no row to decide (r >= input length)".into()))
    }

    /// A7: settle the last [`Engine::spec_batch`]. Sequence i keeps `keep[i]` of its input rows: all of them advance
    /// it; fewer restore its state from before the step (it does not advance; the caller feeds `inputs[i][..keep[i]]`
    /// again in its next step). With `draft`, one MTP pass over every user's kept rows from `mtp_from[i]` on (their
    /// hidden rows from the step; the token after the last one is `next[i]`) writes each user's MTP cache and returns
    /// each user's draft after `next[i]`.
    pub fn spec_batch_settle(&mut self, seqs: &mut [&mut SeqState], inputs: &[Vec<u32>], keep: &[usize], next: &[u32],
                             mtp_from: &[usize], k: usize) -> Result<Vec<Vec<u32>>> {
        let b = seqs.len();
        if keep.len() != b || next.len() != b || mtp_from.len() != b || inputs.len() != b {
            return Err(RuntimeError::Input("spec_batch_settle: one keep / next / mtp_from per sequence".into()));
        }
        if self.hyper.is_some() {
            return self.hyper_batch_settle(seqs, inputs, keep, next, mtp_from, k);
        }
        let mut drafts = vec![Vec::new(); b];
        if k > 0 && self.mtp.is_some() {
            let h = self.config.hidden;
            let m = self.mtp.as_ref().expect("checked");
            let x = self.work.x.view();
            let (mut ids, mut pos, mut segs, mut want, mut users) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut row0 = 0;
            for (i, s) in seqs.iter().enumerate() {
                let (a, j0) = (keep[i], mtp_from[i].min(keep[i]));
                if a > j0 {
                    // rows j0 .. a of user i: hidden rows of the step, the token after each, its MTP cache
                    let src = x.slice(((row0 + j0) * h * 4) as u64, ((a - j0) * h * 4) as u64)?;
                    let dst = m.hid.view().slice((ids.len() * h * 4) as u64, ((a - j0) * h * 4) as u64)?;
                    self.ctx.rmsnorm(src, self.final_norm.view(), dst, a - j0, h, self.config.rms_eps, false)?;
                    for j in j0..a {
                        ids.push(if j + 1 < a { inputs[i][j + 1] } else { next[i] } as i32);
                        pos.push((s.seq_len + j) as i32);
                    }
                    let (kc, vc, cap) = match &s.mtp_kv {
                        Some((k, v)) => (k.view(), v.view(), s.mtp_cap),
                        None => (m.layer.kc.view(), m.layer.vc.view(), m.cap),
                    };
                    segs.push(SegState { rows: a - j0, kc, vc, lin: None, cap });
                    want.push(ids.len() - 1);
                    users.push(i);
                }
                row0 += inputs[i].len();
            }
            if !ids.is_empty() {
                let hid = m.hid.view().slice(0, (ids.len() * h * 4) as u64)?;
                self.rope_rows(users.iter().map(|&u| {
                    let (s, a) = (&seqs[u], keep[u]);
                    (s.seq_len + mtp_from[u].min(a)..s.seq_len + a, &s.spans[..])
                }))?;
                let d = self.mtp_pass(m, &ids, &pos, hid, &segs, &want)?;
                for (&u, dd) in users.iter().zip(d) {
                    drafts[u] = Some(dd).filter(|&x| (x as usize) < self.config.vocab).into_iter().collect();
                }
                // 12-19: one user: the head goes on from its own output and draft (as Engine::mtp_draft)
                if b == 1 && !drafts[0].is_empty() {
                    let cap = segs[0].cap;
                    while drafts[0].len() < k {
                        let p = pos[pos.len() - 1] as usize + drafts[0].len();
                        if p + 1 >= cap.min(self.opts.max_tokens) {
                            break;
                        }
                        let tmp = v(&self.work.o, h * 4)?;
                        self.ctx.copy(tmp, m.oh.view())?;
                        let seg = SegState { rows: 1, kc: segs[0].kc, vc: segs[0].vc, lin: None, cap };
                        let last = *drafts[0].last().expect("one draft") as i32;
                        self.rope_rows(std::iter::once((p..p + 1, &seqs[0].spans[..])))?;
                        match self.mtp_pass(m, &[last], &[p as i32], tmp, &[seg], &[0])?.first() {
                            Some(&x) if (x as usize) < self.config.vocab => drafts[0].push(x),
                            _ => break,
                        }
                    }
                }
            }
            for (i, s) in seqs.iter_mut().enumerate() {
                s.mtp_len = s.seq_len + keep[i];
            }
            // the pass used the hidden-row ring as scratch
            if let Some(m) = self.mtp.as_mut() {
                m.lo = 0;
                m.hi = 0;
            }
        }
        for (i, s) in seqs.iter_mut().enumerate() {
            kv8_note(&mut s.ring_from, s.seq_len, inputs[i].len());
            if keep[i] >= inputs[i].len() {
                s.seq_len += inputs[i].len();
                if self.kvc8 {
                    s.kvc8_closed = s.seq_len / 128 * 128;
                }
            } else if self.batch_snap.get() && keep[i] > 0 {
                // the state after token keep - 1 from the step's snapshots: the kept tokens count as read
                for (li, l) in s.lin.iter().enumerate() {
                    if let Some((conv, st)) = l {
                        self.snap_back(li, conv.view(), st.view(), keep[i])?;
                    }
                }
                s.seq_len += keep[i];
            } else {
                self.seq_state_copy(s, false)?;
            }
        }
        Ok(drafts)
    }

    /// Multi-user speed work (A3, 2026-12-12): GPU milliseconds per op name over `steps` batched decode steps of
    /// `seqs` (each op synchronized, so the sum exceeds the normal step time), plus "wall_ms_unprofiled" = the same
    /// number of steps run normally first. The sequences advance by 2 x `steps` tokens.
    pub fn profile_batch(&mut self, seqs: &mut [&mut SeqState], tokens: &[u32], steps: usize)
        -> Result<BTreeMap<String, f64>> {
        let mut out = BTreeMap::new();
        self.decode_batch_run(seqs, tokens)?;            // warm (allocations, first launches)
        self.ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..steps {
            self.decode_batch_run(seqs, tokens)?;
        }
        self.ctx.synchronize()?;
        out.insert("wall_ms_unprofiled".to_string(), t0.elapsed().as_secs_f64() * 1000.0 / steps as f64);
        self.prof = Some(RefCell::new(BTreeMap::new()));
        let mut r = Ok(());
        for _ in 0..steps {
            r = self.decode_batch_run(seqs, tokens);
            if r.is_err() {
                break;
            }
        }
        let p = self.prof.take().expect("set above").into_inner();
        r?;
        for (k, v) in p {
            out.insert(k.to_string(), v / steps as f64);
        }
        Ok(out)
    }

    /// Tokens per prompt step ([`EngineOptions::prefill_chunk`]).
    pub fn prefill_chunk(&self) -> usize {
        self.opts.prefill_chunk
    }

    pub fn vocab(&self) -> usize {
        self.config.vocab
    }

    /// 1c: capture one split step (decode or verify) as segment graphs between the per-layer host steps. Nothing runs
    /// while capturing; on an error the caller runs the step eagerly.
    fn moe_seg_capture(&self, ids: &[i32], pos: &[i32], bound: usize) -> std::result::Result<MoeSegGraph, String> {
        let ctx = self.ctx.clone();
        *self.moe_seg_rec.borrow_mut() = Some((Vec::new(), Vec::new(), Vec::new()));
        let r = ctx.capture_begin().map_err(RuntimeError::from).and_then(|_| self.enqueue(ids, pos, None, Some(bound)));
        let rec = self.moe_seg_rec.borrow_mut().take();
        let fin = match r {
            Ok(()) => ctx.capture_end().map_err(RuntimeError::from),
            Err(e) => {
                ctx.capture_abort();
                Err(e)
            }
        };
        match (fin, rec) {
            (Ok(last), Some((mut graphs, steps, own))) if graphs.len() == steps.len() || graphs.is_empty() => {
                let signal = graphs.is_empty() && !steps.is_empty();
                graphs.push(last);
                Ok(MoeSegGraph { graphs, steps, own, signal })
            }
            (r, _) => Err(r.err().map_or("unbalanced capture".to_string(), |e| e.to_string())),
        }
    }

    /// 1c: replay a split step: each segment graph, then its layer's host step (CPU experts).
    fn moe_seg_replay(&self, sg: &MoeSegGraph) -> Result<()> {
        if let (true, Some(sig)) = (sg.signal, &self.moe_sig) {
            return self.moe_signal_replay(sg, sig);
        }
        for (i, g) in sg.graphs.iter().enumerate() {
            g.launch()?;
            if let Some(st) = sg.steps.get(i) {
                let m = self.layers[st.li].moe.as_ref()
                    .ok_or_else(|| RuntimeError::Unsupported("MoE segment step without MoE".into()))?;
                match st.own.and_then(|i| sg.own.get(i)) {
                    Some(g) => self.moe_host_step(m, st.xn, st.o, st.t, Some(&|| Ok(g.launch()?)))?,
                    None => self.moe_host_step(m, st.xn, st.o, st.t, None)?,
                }
            }
        }
        Ok(())
    }

    /// Track 2: enqueue (or replay the captured graph of) a verify step; `self.verify` is set by the caller.
    // A7: attention launches are bounded by the active sequence's cache (paged KV), not max_tokens
    fn verify_run(&mut self, ids: &[i32], pos: &[i32], t: usize) -> Result<()> {
        let graphable = self.opts.cuda_graphs && self.prof.is_none();
        // S2: steps writing the per-token state snapshots are captured apart (their launches differ)
        let key = t | (usize::from(self.tok_snap_on.get()) << 8);
        // S6 (2026-12-15): split file (experts in RAM): segment graphs per verify key, as single-token decode
        if self.moe_seg_graphs && self.prof.is_none() {
            if !self.moe_seg_verify_off && !self.moe_seg_verify.contains_key(&key) {
                match self.moe_seg_capture(ids, pos, self.kv_cap) {
                    Ok(g) => {
                        self.moe_seg_verify.insert(key, g);
                    }
                    Err(e) => {
                        // 12-19 (U0): say it once; eager verify steps are ~2x slower (MTP can end below plain decode)
                        eprintln!("[atse] speculative verify steps run without CUDA graphs (slower): {e}");
                        self.graph_error = Some(format!("MoE verify segment graphs: {e}"));
                        self.moe_seg_verify_off = true;
                    }
                }
            }
            if let Some(sg) = self.moe_seg_verify.get(&key) {
                return self.moe_seg_replay(sg);
            }
            return self.enqueue(ids, pos, None, Some(self.kv_cap));
        }
        if graphable && !self.verify_graphs.contains_key(&key) {
            let ctx = self.ctx.clone();
            let captured = ctx.capture(|| {
                self.enqueue(ids, pos, None, Some(self.kv_cap))
                    .map_err(|e| atse_cuda::CudaError { status: -2, message: e.to_string() })
            });
            if let Ok(g) = captured {
                self.verify_graphs.insert(key, g);
            }
        }
        match self.verify_graphs.get(&key) {
            Some(g) if graphable => g.launch()?,
            _ => self.enqueue(ids, pos, None, Some(self.kv_cap))?,
        }
        Ok(())
    }

    /// Track 2 debugging (2026-11-30): the logits of every row of the last verify step ([t][vocab]).
    pub fn last_verify_logits(&self, t: usize) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().ok_or_else(|| RuntimeError::Input("no verify step yet".into()))?;
        Ok(self.ctx.download_f32(spec.logits.view(), t * self.config.vocab)?)
    }

    /// Track 2: keep `n` more tokens of the last verify step in the sequence.
    pub fn accept(&mut self, n: usize) -> Result<()> {
        if self.seq_len + n > self.opts.max_tokens {
            return Err(RuntimeError::Input("accept beyond max_tokens".into()));
        }
        self.seq_len += n;
        Ok(())
    }

    /// Track 2 (UNTESTED): greedy generation with speculative decoding. Each round the drafter proposes up to `k`
    /// tokens (k <= 7); one verify step checks them; the longest matching prefix plus the verifier's next token are
    /// kept. Under greedy decoding the output equals `generate(.., Sampling::Greedy, ..)` token for token, provided the
    /// verify step's per-token arithmetic equals the decode step's (the design of Track 2.1; to be tested).
    pub fn generate_spec(&mut self, prompt: &[u32], max_new: usize, k: usize, stop: &[u32], drafter: &mut dyn Drafter)
                         -> Result<(Vec<u32>, SpecStats)> {
        self.validate(prompt)?;
        if prompt.len() + max_new + 8 > self.opts.max_tokens {
            return Err(RuntimeError::Input(format!("prompt + max_new + 8 exceeds max_tokens = {}", self.opts.max_tokens)));
        }
        let k = k.clamp(1, 7);
        self.reset();
        let mut st = SpecStats { base: GenerateStats { prompt_tokens: prompt.len(), ..Default::default() }, ..Default::default() };
        let t0 = Instant::now();
        self.read_pieces(prompt)?;
        let mut out: Vec<u32> = Vec::with_capacity(max_new + 8);
        if max_new == 0 {
            self.ctx.synchronize()?;
            st.base.time_to_first_token_s = t0.elapsed().as_secs_f64();
            return Ok((out, st));
        }
        let mut tok = self.argmax_last()?;
        st.base.time_to_first_token_s = t0.elapsed().as_secs_f64();
        out.push(tok);
        let mut history: Vec<u32> = prompt.to_vec();
        history.push(tok);
        let t1 = Instant::now();
        'gen: while out.len() < max_new && !stop.contains(&tok) {
            let room = max_new - out.len();
            let mut kk = k.min(room);
            if self.kvc8 {
                // 2026-11-30: a kvc8 K group is quantized when its last position (p + 1 multiple of 128) is stored.
                // Only `tok` (position seq_len) is certain in a verify step, so no draft may land on that position,
                // or a rejected draft would be quantized into the group (S.1: tokens identical to greedy with kvc8).
                // never let a verify step reach the group's last position (it would close the group with drafts),
                // nor run past it: at seq_len % 128 == 127 no drafts (2026-12-05: the old `close > seq_len` test let
                // drafts into the next group there, overwriting the open ring rows when they were rejected)
                let close = self.seq_len / 128 * 128 + 127;
                kk = kk.min(close.saturating_sub(self.seq_len + 1));
            }
            let drafts = if kk > 0 && self.spec_arch_ok() { drafter.propose(&history, kk)? } else { Vec::new() };
            let drafts: Vec<u32> = drafts.into_iter().take(kk).filter(|&d| (d as usize) < self.config.vocab).collect();
            if drafts.is_empty() {
                // nothing to check: a normal decode step
                self.step(&[tok], None)?;
                tok = self.argmax_last()?;
                st.plain_steps += 1;
                out.push(tok);
                history.push(tok);
                continue;
            }
            let mut inp = Vec::with_capacity(drafts.len() + 1);
            inp.push(tok);
            inp.extend_from_slice(&drafts);
            self.spec_save()?;
            let a = self.verify(&inp)?;
            st.verify_calls += 1;
            st.drafted += drafts.len();
            let mut n = 0;
            while n < drafts.len() && drafts[n] == a[n] {
                n += 1;
            }
            st.accepted += n;
            // tok and the n accepted drafts are now in the KV cache
            self.spec_settle(&inp, n + 1)?;
            let mut new: Vec<u32> = drafts[..n].to_vec();
            new.push(a[n]);
            for &x in &new {
                out.push(x);
                history.push(x);
                tok = x;
                if stop.contains(&x) || out.len() >= max_new {
                    break 'gen;
                }
            }
        }
        if stop.contains(&tok) {
            st.base.stopped_on_eos = true;
        }
        out.truncate(max_new);
        st.base.decode_s = t1.elapsed().as_secs_f64();
        st.base.generated_tokens = out.len();
        let steps = out.len().saturating_sub(1);
        st.base.decode_tokens_per_s = if st.base.decode_s > 0.0 { steps as f64 / st.base.decode_s } else { 0.0 };
        Ok((out, st))
    }

    /// Continue the current sequence (multi-turn chat with KV reuse): keep its first `keep` tokens, append `tokens`
    /// (at least one; prefilled in chunks), then generate up to `max_new` tokens. `think` bounds a thinking block: once
    /// `budget` tokens were generated inside it, `force` (closing text) is appended and the answer follows. `on_token`
    /// sees each returned token with `forced` = appended by the budget; returning false stops. The KV cache afterwards
    /// holds `stats.seq_len` tokens: the kept + fed tokens and every returned token but the unfed last one.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_generate(&mut self, keep: usize, tokens: &[u32], max_new: usize, sampling: Sampling, stop: &[u32],
                             think: Option<&ThinkBudget>, on_token: &mut dyn FnMut(u32, bool) -> bool)
                             -> Result<(Vec<u32>, ContinueStats)> {
        let con = self.next_con.take();     // first of all: a call that fails must not leave it to the next one
        if tokens.is_empty() {
            return Err(RuntimeError::Input("continue_generate: no tokens to feed".into()));
        }
        self.check_rewind(keep, "continue_generate: keep")?;
        self.validate(tokens)?;
        let force_len = think.map_or(0, |t| t.force.len());
        if let Some(t) = think {
            if !t.force.is_empty() {
                self.validate(&t.force)?;
            }
            if t.force.len() + 1 > self.opts.prefill_chunk {
                return Err(RuntimeError::Input("continue_generate: think force text longer than prefill_chunk".into()));
            }
        }
        // the last returned token is never fed: keep + fed + (max_new - 1) + forced <= max_tokens
        let need = keep + tokens.len() + max_new.saturating_sub(1) + force_len;
        if need > self.opts.max_tokens {
            return Err(RuntimeError::Input(format!(
                "continue_generate: {keep} kept + {} fed + {max_new} new (+{force_len} forced) exceeds max_tokens = {}",
                tokens.len(),
                self.opts.max_tokens
            )));
        }
        let t0 = Instant::now();
        self.moe_guests_switch(true)?;
        self.moe_loans_fill()?;      // between answers only (moe_loans_low)
        self.moe_conv_start(keep)?;
        self.rewind_to(keep, "continue_generate: keep")?;
        let mut st = ContinueStats { reused_tokens: keep, prompt_tokens: tokens.len(), ..Default::default() };
        let mut sp = Sampler::new(sampling, self.config.vocab, &self.anti_loop);
        sp.con = con;
        self.feed_turn(tokens)?;
        let mut out = Vec::with_capacity(max_new.min(1 << 16));
        if max_new == 0 {
            self.ctx.synchronize()?;
            st.time_to_first_token_s = t0.elapsed().as_secs_f64();
            st.seq_len = self.seq_len;
            return Ok((out, st));
        }
        let mut in_think = think.is_some_and(|t| t.open);
        let mut think_done = false;
        let mut guard = LoopGuard::new(&self.anti_loop);
        let max_strikes = self.anti_loop.max_strikes;
        let mut strikes = 0usize;
        let mut placed = false;      // moe_follow: once, after the first token is out
        let mut tok = self.draw(&mut sp)?;
        st.time_to_first_token_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut pending: Vec<u32> = Vec::with_capacity(force_len + 1);
        loop {
            out.push(tok);
            sp.commit(tok, false);
            pending.clear();
            pending.push(tok);
            let mut forced = false;
            if let Some(tb) = think {
                if in_think {
                    if tok == tb.end {
                        in_think = false;
                        think_done = true;
                    } else {
                        st.think_tokens += 1;
                    }
                } else if !think_done && tb.start == Some(tok) {
                    in_think = true;
                    st.think_tokens += 1;
                }
                if in_think && st.think_tokens >= tb.budget && !stop.contains(&tok) && out.len() < max_new {
                    forced = true;
                    in_think = false;
                    think_done = true;
                    st.think_forced = true;
                }
            }
            let mut loop_stop = false;
            if !forced && guard.hit(&out) {
                st.loops += 1;
                if in_think && think.is_some_and(|tb| !tb.force.is_empty()) && !stop.contains(&tok) && out.len() < max_new {
                    forced = true;
                    in_think = false;
                    think_done = true;
                    st.loop_closed_think = true;
                } else {
                    strikes += 1;
                    sp.boost();
                    loop_stop = max_strikes > 0 && strikes >= max_strikes;
                }
            }
            if !on_token(tok, false) {
                st.cancelled = true;
                break;
            }
            if stop.contains(&tok) {
                st.stopped_on_eos = true;
                break;
            }
            if loop_stop {
                st.loop_stopped = true;
                break;
            }
            if forced {
                let tb = think.expect("forced implies think");
                let room = max_new - out.len();
                for &f in tb.force.iter().take(room) {
                    out.push(f);
                    sp.commit(f, true);
                    pending.push(f);
                    on_token(f, true);
                }
            }
            if out.len() >= max_new {
                break;
            }
            if !std::mem::replace(&mut placed, true) {
                self.moe_follow()?;
            }
            self.moe_loans_tick()?;
            let ts = Instant::now();
            self.moe_shift()?;
            if moe_trace() {
                let mut s = self.moe_heat.borrow_mut();
                s.t.0 += ts.elapsed().as_secs_f64();
                s.t.1 += 1;
                if s.t.1 == 50 {
                    eprintln!("[moe shift] {:.0} us per step, {:.1} moved per step", s.t.0 / 50.0 * 1e6, s.moved as f64 / 50.0);
                    (s.t, s.moved) = ((0.0, 0), 0);
                }
            }
            self.step(&pending, None)?;
            tok = self.draw(&mut sp)?;
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        st.generated_tokens = out.len();
        let steps = out.len().saturating_sub(1);
        st.decode_tokens_per_s = if st.decode_s > 0.0 { steps as f64 / st.decode_s } else { 0.0 };
        st.seq_len = self.seq_len;
        Ok((out, st))
    }

    /// 2026-11-29: [`Engine::continue_generate`] with speculative decoding (opt-in; chat `speculative=`). `history` is
    /// the whole token sequence the call starts from (the kept prefix followed by `tokens`); the drafter sees it plus
    /// every returned token. Each round the drafter proposes up to `k` (<= 7) tokens after the last returned one and one
    /// verify step scores them all. Acceptance is the speculative-sampling rule for a deterministic drafter (n-gram or
    /// a greedy draft engine): draft d is kept with probability p(d) under exactly the distribution the plain call would
    /// sample from (presence penalty of the tokens so far, temperature, top-k, min-p, top-p); on a rejection the token is
    /// drawn from p with d removed (renormalized); when every draft is kept the next token is drawn from the last row.
    /// So the output distribution equals `continue_generate`'s (the random draws differ); with greedy settings the
    /// tokens are the same (verify rows = decode-step logits bit for bit, data_1130 E). Thinking budget, stop tokens,
    /// cancellation and the KV-cache contract are those of `continue_generate`; tokens of a round after a stop / forced
    /// close are dropped from the cache again (with kvc8 no draft lands on a group-closing position, as generate_spec).
    #[allow(clippy::too_many_arguments)]
    pub fn continue_generate_spec(&mut self, keep: usize, tokens: &[u32], max_new: usize, sampling: Sampling,
                                  stop: &[u32], think: Option<&ThinkBudget>, on_token: &mut dyn FnMut(u32, bool) -> bool,
                                  history: &[u32], k: usize, drafter: &mut dyn Drafter)
                                  -> Result<(Vec<u32>, ContinueStats)> {
        let con = self.next_con.take();     // first of all, as in continue_generate
        if tokens.is_empty() {
            return Err(RuntimeError::Input("continue_generate_spec: no tokens to feed".into()));
        }
        self.check_rewind(keep, "continue_generate_spec: keep")?;
        if history.len() != keep + tokens.len() || history[keep..] != *tokens {
            return Err(RuntimeError::Input("continue_generate_spec: history must be the kept prefix + tokens".into()));
        }
        self.validate(tokens)?;
        let force_len = think.map_or(0, |t| t.force.len());
        if let Some(t) = think {
            if !t.force.is_empty() {
                self.validate(&t.force)?;
            }
            if t.force.len() + 1 > self.opts.prefill_chunk {
                return Err(RuntimeError::Input("continue_generate_spec: think force text longer than prefill_chunk".into()));
            }
        }
        let need = keep + tokens.len() + max_new.saturating_sub(1) + force_len;
        if need > self.opts.max_tokens {
            return Err(RuntimeError::Input(format!(
                "continue_generate_spec: {keep} kept + {} fed + {max_new} new (+{force_len} forced) exceeds max_tokens = {}",
                tokens.len(),
                self.opts.max_tokens
            )));
        }
        let k = k.clamp(1, 7);
        let use_mtp = drafter.mtp() && self.mtp.is_some();
        let mut spec_ok = self.ctx.has_q8_mt() && (self.spec_arch_ok() || use_mtp);
        if let Some(m) = self.mtp.as_mut() {
            m.track = use_mtp;
        }
        let r = self.continue_generate_spec_in(keep, tokens, max_new, sampling, stop, think, on_token, history, k, drafter,
                                               use_mtp, &mut spec_ok, con);
        if let Some(m) = self.mtp.as_mut() {
            m.track = false;
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn continue_generate_spec_in(&mut self, keep: usize, tokens: &[u32], max_new: usize, sampling: Sampling,
                                 stop: &[u32], think: Option<&ThinkBudget>, on_token: &mut dyn FnMut(u32, bool) -> bool,
                                 history: &[u32], k: usize, drafter: &mut dyn Drafter, use_mtp: bool,
                                 spec_ok: &mut bool, con: Option<Constrained>) -> Result<(Vec<u32>, ContinueStats)> {
        let force_len = think.map_or(0, |t| t.force.len());
        // back-off: after a round whose drafts were all rejected, `skip` plain steps without drafting (1, 2, 4 .. 16;
        // reset after a round that kept a draft). A verify step costs more than a decode step, so long runs of rejected
        // drafts would be slower than plain decoding. Draft choice depends only on past tokens: exactness unchanged.
        let (mut skip, mut backoff) = (0usize, 1usize);
        let no_backoff = match std::env::var("ATSE_SPEC_BACKOFF").ok().as_deref().map(str::trim) {
            Some("0") => true,
            Some(_) => false,
            None => use_mtp,      // 12-29: experts too: with the limit of draft_pmin a pause only loses good drafts
        };
        let t0 = Instant::now();
        self.moe_guests_switch(true)?;
        self.moe_loans_fill()?;      // between answers only (moe_loans_low)
        self.moe_conv_start(keep)?;
        self.rewind_to(keep, "continue_generate_spec: keep")?;
        let mut st = ContinueStats { reused_tokens: keep, prompt_tokens: tokens.len(), ..Default::default() };
        let mut sp = Sampler::new(sampling, self.config.vocab, &self.anti_loop);
        sp.con = con;       // 12-28: answers with a format (JSON) draft too
        self.feed_turn(tokens)?;
        // Hybrid: position before the last verify step and the tokens of it that were kept (for a later cut-back)
        let mut last_round: (usize, Vec<u32>, bool) = (0, Vec::new(), false);   // .2: with per-token snapshots
        let mut out = Vec::with_capacity(max_new.min(1 << 16));
        if max_new == 0 {
            self.ctx.synchronize()?;
            st.time_to_first_token_s = t0.elapsed().as_secs_f64();
            st.seq_len = self.seq_len;
            return Ok((out, st));
        }
        let mut hist: Vec<u32> = history.to_vec();
        let mut in_think = think.is_some_and(|t| t.open);
        let mut think_done = false;
        let mut guard = LoopGuard::new(&self.anti_loop);
        let max_strikes = self.anti_loop.max_strikes;
        let mut strikes = 0usize;
        let mut placed = false;      // moe_follow: once, after the first token is out
        let mut tok = self.draw(&mut sp)?;
        sp.commit(tok, false);
        st.time_to_first_token_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        // decided tokens to return, in order; all but the last are already in the KV cache
        let mut queue: Vec<u32> = vec![tok];
        let mut pending: Vec<u32> = Vec::with_capacity(force_len + 1);
        'outer: loop {
            let nq = queue.len();
            let mut end = false;
            let mut forced = false;
            let mut used = nq;
            for (i, &t) in queue.iter().enumerate() {
                tok = t;
                out.push(tok);
                hist.push(tok);
                if let Some(tb) = think {
                    if in_think {
                        if tok == tb.end {
                            in_think = false;
                            think_done = true;
                        } else {
                            st.think_tokens += 1;
                        }
                    } else if !think_done && tb.start == Some(tok) {
                        in_think = true;
                        st.think_tokens += 1;
                    }
                    if in_think && st.think_tokens >= tb.budget && !stop.contains(&tok) && out.len() < max_new {
                        forced = true;
                        in_think = false;
                        think_done = true;
                        st.think_forced = true;
                    }
                }
                let mut loop_stop = false;
                if !forced && guard.hit(&out) {
                    st.loops += 1;
                    if in_think && think.is_some_and(|tb| !tb.force.is_empty()) && !stop.contains(&tok) && out.len() < max_new {
                        forced = true;
                        in_think = false;
                        think_done = true;
                        st.loop_closed_think = true;
                    } else {
                        strikes += 1;
                        sp.boost();
                        loop_stop = max_strikes > 0 && strikes >= max_strikes;
                    }
                }
                if !on_token(tok, false) {
                    st.cancelled = true;
                    end = true;
                } else if stop.contains(&tok) {
                    st.stopped_on_eos = true;
                    end = true;
                } else if loop_stop {
                    st.loop_stopped = true;
                    end = true;
                }
                if end || forced || out.len() >= max_new {
                    used = i + 1;
                    end = end || (!forced && out.len() >= max_new);
                    break;
                }
            }
            // tokens of this round after the last returned one were fed by the verify step: drop them again
            if used < nq {
                if self.hyb.is_some() {
                    // the recurrent state cannot be cut: back to the state before the verify step, then the kept
                    // tokens again (cache = p0 + used tokens: the verified token and the first used - 1 of the queue)
                    let (p0, kept, snaps) = std::mem::take(&mut last_round);
                    self.seq_len = p0;
                    if snaps {
                        // 12-21: such a round saves nothing before the step (spec_restore would bring back the state of
                        // the answer's first round, and the next turn went on from it): its own snapshots hold the state
                        self.snap_settle(p0, kept.len(), used)?;
                    } else {
                        self.spec_restore()?;
                        self.refeed(&kept[..used])?;
                    }
                } else {
                    self.truncate(self.seq_len - (nq - used))?;
                }
            }
            if end {
                break 'outer;
            }
            if !std::mem::replace(&mut placed, true) {
                self.moe_follow()?;
            }
            pending.clear();
            pending.push(tok);
            if forced {
                let tb = think.expect("forced implies think");
                let room = max_new - out.len();
                for &f in tb.force.iter().take(room) {
                    out.push(f);
                    hist.push(f);
                    pending.push(f);
                    on_token(f, true);
                    sp.commit(f, true);
                }
                if out.len() >= max_new {
                    break;
                }
                self.step(&pending, None)?;
                tok = self.draw(&mut sp)?;
                sp.commit(tok, false);
                queue = vec![tok];
                continue;
            }
            self.moe_loans_tick()?;
            let ts = Instant::now();
            self.moe_shift()?;
            if moe_trace() {
                let mut s = self.moe_heat.borrow_mut();
                s.t.0 += ts.elapsed().as_secs_f64();
                s.t.1 += 1;
                if s.t.1 == 50 {
                    eprintln!("[moe shift] {:.0} us per step, {:.1} moved per step", s.t.0 / 50.0 * 1e6, s.moved as f64 / 50.0);
                    (s.t, s.moved) = ((0.0, 0), 0);
                }
            }
            // a verify round: drafts after `tok` (the last returned token, not yet in the cache)
            let mut kk = k.min(max_new - out.len()).min(self.opts.max_tokens.saturating_sub(self.seq_len + 1));
            if self.kvc8 {
                // never let a verify step reach the group's last position (it would close the group with drafts),
                // nor run past it: at seq_len % 128 == 127 no drafts (2026-12-05: the old `close > seq_len` test let
                // drafts into the next group there, overwriting the open ring rows when they were rejected)
                let close = self.seq_len / 128 * 128 + 127;
                kk = kk.min(close.saturating_sub(self.seq_len + 1));
            }
            // no verify step over a token where experts change places (SHIFT_EVERY), whatever its drafts come from
            let edge = {
                let s = self.moe_heat.borrow();
                if s.on { s.every - 1 - self.seq_len % s.every } else { usize::MAX }
            };
            kk = kk.min(edge);
            if skip > 0 {
                skip -= 1;
                kk = 0;
            }
            let tm = mtp_time();
            let tq = if tm { self.ctx.synchronize()?; Some(Instant::now()) } else { None };
            let mut drafts: Vec<u32> = if *spec_ok && kk > 0 && use_mtp {
                // S2.3: repeated text first (hist ends with `tok`), else the MTP head
                let mut look = Vec::new();
                let mut gate = false;
                if let Some((n, lk, g)) = spec_lookup_env() {
                    gate = g;
                    let room = lk.min(max_new - out.len())
                        .min(self.opts.max_tokens.saturating_sub(self.seq_len + 1));
                    let room = if self.kvc8 {
                        room.min((self.seq_len / 128 * 128 + 127).saturating_sub(self.seq_len + 1))
                    } else {
                        room
                    }.min(edge);
                    if room >= 2 {
                        look = NgramDrafter { max_n: n, min_n: n }.propose(&hist, room)?;
                    }
                }
                look.retain(|&d| (d as usize) < self.config.vocab);
                if look.len() >= 2 && !gate {
                    st.lookup_rounds += 1;
                    look
                } else {
                    let md: Vec<u32> = self.mtp_draft(tok, kk)?.into_iter().take(kk)
                        .filter(|&d| (d as usize) < self.config.vocab).collect();
                    let agree = spec_lookup_agree().min(md.len()).max(1);
                    if look.len() >= 2 && md.len() >= agree && md[..agree] == look[..agree] && look.len() > md.len() {
                        st.lookup_rounds += 1;
                        look
                    } else {
                        md
                    }
                }
            } else if *spec_ok && kk > 0 {
                drafter.propose(&hist, kk)?.into_iter().take(kk).filter(|&d| (d as usize) < self.config.vocab).collect()
            } else {
                Vec::new()
            };
            if let Some(c) = sp.con.as_mut().filter(|c| *spec_ok && c.active()) {
                // 12-28: also in a pause after rejected drafts (kk = 0): forced text costs no guess
                let room = 7.min(max_new - out.len()).min(self.opts.max_tokens.saturating_sub(self.seq_len + 1));
                let room = if self.kvc8 { room.min((self.seq_len / 128 * 128 + 127).saturating_sub(self.seq_len + 1)) } else { room }.min(edge);
                if c.drafts(&mut drafts, room) {
                    st.format_rounds += 1;
                }
            }
            if drafts.is_empty() {
                self.step(&[tok], None)?;
                tok = self.draw(&mut sp)?;
                sp.commit(tok, false);
                st.plain_steps += 1;
                queue = vec![tok];
                continue;
            }
            let mut inp = Vec::with_capacity(drafts.len() + 1);
            inp.push(tok);
            inp.extend_from_slice(&drafts);
            let tmark = |i: usize, me: &Self| -> Result<()> {
                if let Some(t0) = tq {
                    me.ctx.synchronize()?;
                    let mut g = MTP_T.lock().expect("timer");
                    g[i] += t0.elapsed().as_secs_f64();
                }
                Ok(())
            };
            tmark(0, self)?;
            // S2: with per-token snapshots the verify step itself keeps what a rollback needs (no save, no re-run)
            let use_snap = st.verify_calls > 0 && inp.len() - 1 <= tok_snap_n(&self.config) && self.ensure_tok_snap()?;
            if use_snap {
                self.tok_snap_on.set(true);
            } else {
                self.spec_save()?;
            }
            tmark(1, self)?;
            let p0 = self.seq_len;
            let vr = self.verify(&inp);
            self.tok_snap_on.set(false);
            let am = match vr {
                Ok(a) => { tmark(2, self)?; a }
                Err(_) if st.verify_calls == 0 => {
                    // this model / backend cannot run a verify step (e.g. no q8 decode path): plain decoding from
                    // here on; the verify step did not advance the sequence, so the plain step overwrites its KV rows
                    // (hybrid: its recurrent state may have advanced: restored first)
                    self.spec_restore()?;
                    *spec_ok = false;
                    self.step(&[tok], None)?;
                    tok = self.draw(&mut sp)?;
                    sp.commit(tok, false);
                    st.plain_steps += 1;
                    queue = vec![tok];
                    continue;
                }
                Err(e) => return Err(e),
            };
            st.verify_calls += 1;
            st.drafted += drafts.len();
            let t = inp.len();
            let rows = if sp.gpu() { None } else { Some(self.last_verify_logits(t)?) };
            let vocab = self.config.vocab;
            let mut new: Vec<u32> = Vec::with_capacity(t);
            for j in 0..t {
                let next = match &rows {
                    None => {
                        // greedy: the verify row's argmax is the decode step's token
                        if j < drafts.len() && am[j] == drafts[j] {
                            sp.note(drafts[j]);
                            new.push(drafts[j]);
                            if sp.commit_starts_format(drafts[j]) {
                                break;
                            }
                            continue;
                        }
                        am[j]
                    }
                    Some(l) => {
                        let dist = sp.dist(&l[j * vocab..(j + 1) * vocab]);
                        if j < drafts.len() {
                            let d = drafts[j];
                            let p = dist.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
                            if p > 0.0 && next_rand(&mut sp.rng) < p {
                                sp.note(d);
                                new.push(d);
                                if sp.commit_starts_format(d) {
                                    break;
                                }
                                continue;
                            }
                            draw_from(&dist, Some(d), &mut sp.rng)
                        } else {
                            draw_from(&dist, None, &mut sp.rng)
                        }
                    }
                };
                sp.note(next);
                sp.commit(next, false);
                new.push(next);
                break;
            }
            st.accepted += new.len() - 1;
            // 12-24: a dense model drafts again at once: a round of 4 tokens costs ~1.5 plain steps there and keeps ~2.5
            // tokens, so plain steps after a rejected round only lose time (ATSE_SPEC_BACKOFF=1 / 0 forces either)
            if new.len() == 1 && no_backoff {
                skip = 0;
            } else if new.len() == 1 {
                skip = backoff;
                backoff = (backoff * 2).min(16);
            } else {
                backoff = 1;
            }
            // tok and the kept drafts are now in the cache; the last of `new` is not
            if use_snap {
                self.snap_settle(p0, inp.len(), new.len())?;
            } else {
                self.spec_settle(&inp, new.len())?;
            }
            tmark(3, self)?;
            if tq.is_some() {
                MTP_T.lock().expect("timer")[4] += 1.0;
            }
            last_round = (p0, inp[..new.len()].to_vec(), use_snap);
            queue = new;
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        st.generated_tokens = out.len();
        let steps = out.len().saturating_sub(1);
        st.decode_tokens_per_s = if st.decode_s > 0.0 { steps as f64 / st.decode_s } else { 0.0 };
        st.seq_len = self.seq_len;
        Ok((out, st))
    }

    /// Generate up to `max_new` tokens after `prompt` (starts a fresh sequence).
    pub fn generate(&mut self, prompt: &[u32], max_new: usize, sampling: Sampling, stop: &[u32]) -> Result<(Vec<u32>, GenerateStats)> {
        self.validate(prompt)?;
        if prompt.len() + max_new > self.opts.max_tokens {
            return Err(RuntimeError::Input(format!("prompt + max_new exceeds max_tokens = {}", self.opts.max_tokens)));
        }
        self.reset();
        let mut rng = sampling.seed();
        let mut sp = Sampler::new(sampling, self.config.vocab, &self.anti_loop);
        let nucleus = matches!(sampling, Sampling::Nucleus { .. });
        let t0 = Instant::now();
        self.read_pieces(prompt)?;
        let mut out = Vec::with_capacity(max_new);
        let mut stats = GenerateStats { prompt_tokens: prompt.len(), ..Default::default() };
        if max_new == 0 {
            self.ctx.synchronize()?;
            stats.time_to_first_token_s = t0.elapsed().as_secs_f64();
            return Ok((out, stats));
        }
        let mut tok = if nucleus { self.draw(&mut sp)? } else { self.sample(true, sampling, &mut rng)? };
        stats.time_to_first_token_s = t0.elapsed().as_secs_f64();
        out.push(tok);
        let t1 = Instant::now();
        while out.len() < max_new {
            if stop.contains(&tok) {
                stats.stopped_on_eos = true;
                break;
            }
            self.step(&[tok], None)?;
            tok = if nucleus { self.draw(&mut sp)? } else { self.sample(true, sampling, &mut rng)? };
            out.push(tok);
        }
        if !stats.stopped_on_eos && stop.contains(&tok) {
            stats.stopped_on_eos = true;
        }
        stats.decode_s = t1.elapsed().as_secs_f64();
        stats.generated_tokens = out.len();
        let steps = out.len().saturating_sub(1);
        stats.decode_tokens_per_s = if stats.decode_s > 0.0 { steps as f64 / stats.decode_s } else { 0.0 };
        Ok((out, stats))
    }
}

fn next_rand(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Sampling state of one generate call: the RNG and the tokens generated so far (presence penalty, DRY).
/// One sequence's sampler for [`Engine::decode_batch_sample`] (sampling kind, its random state, the tokens seen for
/// the presence penalty and DRY).
pub struct BatchSampler(Sampler);

impl BatchSampler {
    pub fn new(s: Sampling, vocab: usize, anti_loop: &AntiLoop) -> BatchSampler {
        BatchSampler(Sampler::new(s, vocab, anti_loop))
    }

    /// 12-20: from now on (or once token `after` has been generated) only tokens `c` allows are sampled.
    pub fn constrain(&mut self, c: Box<dyn TokenConstraint>, after: Option<u32>) {
        self.0.con = Some(Constrained::new(c, after));
    }

    pub fn constrained(&self) -> bool {
        self.0.con.is_some()
    }

    /// 12-20: the token that was really emitted; `forced` = put in by the caller, not sampled.
    pub fn commit(&mut self, tok: u32, forced: bool) {
        self.0.commit(tok, forced);
    }

    /// Samples the first token from host logits (the prompt's last position) and notes it.
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        self.0.sample_host(logits)
    }
}

/// 12-20: decides which tokens may come next in one answer (a JSON schema, for example).
pub trait TokenConstraint: Send {
    /// One bit per token id, 32 to a word, lowest first; ids past the end are not allowed.
    fn allowed(&mut self) -> std::result::Result<Vec<u32>, String>;
    /// `token` was generated.
    fn took(&mut self, token: u32) -> std::result::Result<(), String>;
    /// 12-28: tokens that spell the only text that may come next (drafts: checked like any other; may be empty).
    fn forced(&mut self) -> Vec<u32> {
        Vec::new()
    }
    /// 12-28: how many of `tokens`, in order, may come next. Changes nothing.
    fn fits(&mut self, _tokens: &[u32]) -> usize {
        0
    }
}

struct Constrained {
    c: Box<dyn TokenConstraint>,
    /// not in force before this token (the end of the thinking)
    after: Option<u32>,
    mask: Vec<u32>,
}

impl Constrained {
    fn new(c: Box<dyn TokenConstraint>, after: Option<u32>) -> Constrained {
        let mut x = Constrained { c, after, mask: Vec::new() };
        x.refresh();
        x
    }

    /// The allowed tokens for the next position. A failure lifts the constraint: the answer goes on, and the log says so.
    fn refresh(&mut self) {
        self.mask = self.c.allowed().unwrap_or_else(|e| {
            eprintln!("atse: the answer's format is not enforced any more: {e}");
            Vec::new()
        });
    }

    fn active(&self) -> bool {
        self.after.is_none() && !self.mask.is_empty()
    }

    /// 12-28: drafts for the next positions. What the format forces comes first: it is right unless the model splits the
    /// text into other tokens. The model's own drafts are used when they go on from it or nothing is forced; they end
    /// where they leave the format. Returns true when the forced text was taken.
    fn drafts(&mut self, own: &mut Vec<u32>, room: usize) -> bool {
        let mut must = self.c.forced();
        must.truncate(room);
        let n = self.c.fits(&must);
        must.truncate(n);
        let n = self.c.fits(own);
        own.truncate(n);
        if must.is_empty() || (own.len() >= must.len() && own[..must.len()] == must[..]) {
            return false;
        }
        *own = must;
        true
    }

    fn commit(&mut self, tok: u32, forced: bool) {
        if self.after.is_some() {
            if self.after == Some(tok) {
                self.after = None;
            }
        } else if !forced && self.active() {
            match self.c.took(tok) {
                Ok(()) => self.refresh(),
                Err(e) => {
                    eprintln!("atse: the answer's format is not enforced any more: {e}");
                    self.mask.clear();
                }
            }
        }
    }

    fn apply(&self, logits: &mut [f32]) {
        for (w, part) in logits.chunks_mut(32).enumerate() {
            let bits = self.mask.get(w).copied().unwrap_or(0);
            if bits != u32::MAX {
                for (j, x) in part.iter_mut().enumerate() {
                    if bits >> j & 1 == 0 {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
}

struct Sampler {
    /// 12-20: see [`BatchSampler::constrain`]
    con: Option<Constrained>,
    s: Sampling,
    rng: u64,
    seen: Vec<u32>,
    mark: Vec<bool>,
    /// 2026-12-09: every noted token in order and the DRY settings (multiplier raised by the loop detector).
    hist: Vec<u32>,
    al: AntiLoop,
}

impl Sampler {
    fn new(s: Sampling, vocab: usize, al: &AntiLoop) -> Sampler {
        let pen = matches!(s, Sampling::Nucleus { presence_penalty, .. } if presence_penalty != 0.0);
        Sampler { con: None, s, rng: s.seed(), seen: Vec::new(), mark: if pen { vec![false; vocab] } else { Vec::new() },
                  hist: Vec::new(), al: al.clone() }
    }

    fn note(&mut self, tok: u32) {
        self.hist.push(tok);
        if let Some(m) = self.mark.get_mut(tok as usize) {
            if !*m {
                *m = true;
                self.seen.push(tok);
            }
        }
    }

    /// Host sampling of one logits row (penalties, then the sampling kind); notes the token.
    fn sample_host(&mut self, logits: &mut [f32]) -> u32 {
        self.penalize(logits);
        let tok = match self.s {
            Sampling::Nucleus { temperature, top_k, top_p, min_p, .. } => {
                sample_nucleus(logits, temperature, top_k, top_p, min_p, &mut self.rng)
            }
            Sampling::TopK { temperature, k, .. } => sample_top_k(logits, temperature, k, &mut self.rng),
            Sampling::Greedy => sample_top_k(logits, 0.0, 0, &mut self.rng),
        };
        self.note(tok);
        tok
    }

    /// Notes a token chosen by the GPU argmax ([`Sampler::sample_host`] notes its own).
    fn note_if_gpu(&mut self, tok: u32) {
        if self.gpu() {
            self.note(tok);
        }
    }

    /// The next token is the GPU argmax (greedy, no penalty on the host).
    fn gpu(&self) -> bool {
        self.s.on_gpu() && self.al.dry_multiplier <= 0.0 && !self.con.as_ref().is_some_and(Constrained::active)
    }

    fn commit(&mut self, tok: u32, forced: bool) {
        if let Some(con) = &mut self.con {
            con.commit(tok, forced);
        }
    }

    /// 12-28: [`Sampler::commit`] of a token decided in a verify round; true when the format starts to apply after it
    /// (the end of the thinking): the round ends there, the rows after it were not read with the format in mind.
    fn commit_starts_format(&mut self, tok: u32) -> bool {
        let waits = |s: &Sampler| s.con.as_ref().is_some_and(|c| c.after.is_some());
        let before = waits(self);
        self.commit(tok, false);
        before && !waits(self)
    }

    /// Presence penalty (nucleus), DRY and the tokens a constraint forbids, on host logits.
    fn penalize(&self, l: &mut [f32]) {
        if let Sampling::Nucleus { presence_penalty, .. } = self.s {
            if presence_penalty != 0.0 {
                for &t in &self.seen {
                    l[t as usize] -= presence_penalty;
                }
            }
        }
        for (t, p) in dry_penalties(&self.hist, &self.al) {
            if let Some(x) = l.get_mut(t as usize) {
                *x -= p;
            }
        }
        if let Some(con) = self.con.as_ref().filter(|c| c.active()) {
            con.apply(l);
        }
    }

    /// Loop outside thinking: raise DRY (x boost; `boost` when it was off).
    fn boost(&mut self) {
        let b = self.al.boost.max(1.0);
        self.al.dry_multiplier = if self.al.dry_multiplier > 0.0 { self.al.dry_multiplier * b } else { b };
    }

    /// 2026-11-29 (speculative sampling): the distribution `Engine::draw` samples from for these logits, as
    /// (token, probability) pairs: presence penalty of the tokens noted so far, then the sampling kind's selection.
    fn dist(&self, logits: &[f32]) -> Vec<(u32, f64)> {
        let mut l = logits.to_vec();
        self.penalize(&mut l);
        match self.s {
            Sampling::Nucleus { temperature, top_k, top_p, min_p, .. } => nucleus_dist(&l, temperature, top_k, top_p, min_p),
            Sampling::TopK { temperature, k, .. } => nucleus_dist(&l, temperature, k, 1.0, 0.0),
            Sampling::Greedy => nucleus_dist(&l, 0.0, 0, 1.0, 0.0),
        }
    }
}

/// 2026-11-29: one draw from `dist` (probabilities summing to 1), with `exclude` removed and the rest renormalized
/// (the residual distribution of speculative sampling after a rejected deterministic draft).
fn draw_from(dist: &[(u32, f64)], exclude: Option<u32>, rng: &mut u64) -> u32 {
    let total: f64 = dist.iter().filter(|x| Some(x.0) != exclude).map(|x| x.1).sum();
    if total <= 0.0 {
        return dist.iter().find(|x| Some(x.0) != exclude).or(dist.first()).map_or(0, |x| x.0);
    }
    let mut r = next_rand(rng) * total;
    let mut last = dist[0].0;
    for &(t, p) in dist.iter().filter(|x| Some(x.0) != exclude) {
        if r < p {
            return t;
        }
        r -= p;
        last = t;
    }
    last
}

/// 2026-11-29: the candidate set and probabilities of [`sample_nucleus`] (same selection: top-k or the 25 x
/// temperature window, min-p, then top-p; temperature <= 0 or top-k 1: the argmax with probability 1).
pub fn nucleus_dist(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> Vec<(u32, f64)> {
    match nucleus_select(logits, temperature, top_k, top_p, min_p) {
        Err(t) => vec![(t, 1.0)],
        Ok((cand, w)) => {
            let total: f64 = w.iter().sum();
            cand.iter().zip(&w).map(|(c, &x)| (c.1, x / total)).collect()
        }
    }
}

/// The candidates of [`sample_nucleus`] (descending logit order) and their unnormalized weights (min-p and top-p
/// applied); None = the argmax (temperature <= 0, top-k 1, no candidate). Shared with [`nucleus_dist`] (2026-11-29).
fn nucleus_select(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> std::result::Result<(Vec<(f32, u32)>, Vec<f64>), u32> {
    let argmax = || logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
    if temperature <= 0.0 || top_k == 1 {
        return Err(argmax());
    }
    let mut cand: Vec<(f32, u32)> = Vec::new();
    if top_k > 0 && top_k < logits.len() {
        // running top-k: replace the current minimum (rare after the first few thousand logits)
        cand.reserve(top_k);
        let (mut mn, mut mi) = (f32::NEG_INFINITY, 0usize);
        for (i, &l) in logits.iter().enumerate() {
            if l.is_nan() {
                continue;
            }
            if cand.len() < top_k {
                cand.push((l, i as u32));
                if cand.len() == top_k {
                    (mi, mn) = cand.iter().enumerate().map(|(j, c)| (j, c.0)).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                }
            } else if l > mn {
                cand[mi] = (l, i as u32);
                (mi, mn) = cand.iter().enumerate().map(|(j, c)| (j, c.0)).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            }
        }
    } else {
        let mx = logits.iter().copied().filter(|x| !x.is_nan()).fold(f32::NEG_INFINITY, f32::max);
        let cut = mx - 25.0 * temperature;
        cand.extend(logits.iter().enumerate().filter(|(_, &l)| l >= cut).map(|(i, &l)| (l, i as u32)));
    }
    if cand.is_empty() {
        return Err(argmax());
    }
    cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mx = cand[0].0 as f64;
    let mut w: Vec<f64> = cand.iter().map(|c| ((c.0 as f64 - mx) / temperature as f64).exp()).collect();
    // min-p: relative to the top probability (w[0] = 1)
    let mut n = w.len();
    if min_p > 0.0 {
        n = w.iter().take_while(|&&x| x >= min_p as f64).count().max(1);
    }
    // top-p over the (sorted) survivors
    if top_p > 0.0 && top_p < 1.0 {
        let total: f64 = w[..n].iter().sum();
        let mut acc = 0.0;
        let mut m = 0;
        while m < n {
            acc += w[m];
            m += 1;
            if acc >= top_p as f64 * total {
                break;
            }
        }
        n = m.max(1);
    }
    w.truncate(n);
    Ok((cand, w))
}

/// Temperature, top-k, min-p and top-p sampling on host logits (see [`Sampling::Nucleus`]). One pass selects the
/// candidates: the k largest logits (k > 0), else every logit within 25 x temperature of the maximum (the rest
/// has probability < e^-25 each); only the candidates are sorted.
pub fn sample_nucleus(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, min_p: f32, rng: &mut u64) -> u32 {
    let (cand, w) = match nucleus_select(logits, temperature, top_k, top_p, min_p) {
        Ok(x) => x,
        Err(t) => return t,
    };
    let n = w.len();
    let total: f64 = w.iter().sum();
    let mut r = next_rand(rng) * total;
    for (j, &wi) in w.iter().enumerate() {
        if r < wi {
            return cand[j].1;
        }
        r -= wi;
    }
    cand[n - 1].1
}

/// Temperature + top-k sampling on host logits (k = 0: full vocabulary).
pub fn sample_top_k(logits: &[f32], temperature: f32, k: usize, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    if k > 0 && k < logits.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(k);
    }
    let mx = idx.iter().map(|&i| logits[i]).fold(f32::MIN, f32::max) as f64;
    let w: Vec<f64> = idx.iter().map(|&i| ((logits[i] as f64 - mx) / temperature as f64).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut r = next_rand(rng) * total;
    for (j, &wi) in w.iter().enumerate() {
        r -= wi;
        if r <= 0.0 {
            return idx[j] as u32;
        }
    }
    *idx.last().unwrap() as u32
}

/// Device form of an NRA linear (docs/formats/NRA_EXECUTION.md): the stored bit fields
/// (`words`, byte-identical to the payload prefix) and the LS16 fields decoded to f32
/// (`aux`: SSF/SSFG r, c, table[, modifier table]; SBE c, alpha).
/// 2026-11-29: the tensor's level table lies on the int8 grid the q8 / MMQ kernels use (tphi = max |phi| / 127;
/// every level within 0.05 of an int8 step of a multiple of tphi): true for g8 files, false for the fixed tables.
fn nra_table_int8_exact(t: &atse_nra::NraTensor) -> bool {
    if t.params.is_dot() {
        return true;   // no level table: no residual table either
    }
    match &t.fields {
        atse_nra::Fields::Ssf { table, .. } => {
            let tmax = table.values.iter().fold(0f32, |m, &v| m.max(v.abs()));
            if tmax <= 0.0 {
                return false;
            }
            let tphi = tmax / 127.0;
            table.values.iter().all(|&v| (v - tphi * (v / tphi).round()).abs() <= 0.05 * tphi)
        }
        _ => false,
    }
}

pub fn nra_device_fields(t: &atse_nra::NraTensor) -> Result<(Vec<u8>, Vec<u8>)> {
    use atse_nra::{ls16, Fields};
    let mut words = Vec::new();
    let mut aux: Vec<f32> = Vec::new();
    let push_words = |w: &[u32], out: &mut Vec<u8>| out.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    match &t.fields {
        Fields::Ssf { codes, mods, r, c, table } => {
            push_words(codes, &mut words);
            push_words(mods, &mut words);
            aux.extend(r.iter().map(|&u| ls16::decode(u)));
            aux.extend(c.iter().map(|&u| ls16::decode(u)));
            aux.extend_from_slice(&table.values);
            if !mods.is_empty() {
                aux.extend((0..16u8).map(ls16::modifier));
            }
        }
        Fields::Sbe { planes, alpha, c } => {
            push_words(planes, &mut words);
            aux.extend(c.iter().map(|&u| ls16::decode(u)));
            aux.extend(alpha.iter().map(|&u| ls16::decode(u)));
        }
        Fields::Ecsq { .. } => return Err(RuntimeError::Unsupported("ECSQ is not executed on the GPU in spec v0.1".into())),
    }
    Ok((words, aux.iter().flat_map(|v| v.to_le_bytes()).collect()))
}

/// Arena bytes of an NRA tensor (its device buffers of >= 256 KiB), without parsing the payload.
fn nra_device_bytes(t: &atse_format::TensorEntry) -> Option<u64> {
    let p = atse_format::NraParams::decode(&t.encoding_params).ok()?;
    let (&k, lead) = t.shape.split_last()?;
    let n = atse_core::checked_numel(lead)? as usize;
    if p.kind == atse_format::NraKind::Ecsq {
        let fixed = p.layout(&t.shape).ok()?.total;
        let streams = t.raw_size - fixed;
        let blocks = p.ecsq_blocks(n as u64);
        let il = if p.lanes != 0 { Context::arena_part(2048 + 4096) } else { 0 };
        return Some(il + Context::arena_part(streams.max(4)) + Context::arena_part((blocks + 1) * 8)
            + Context::arena_part(((n + k as usize + 1) * 4) as u64));
    }
    let q = atse_cuda::NraSpec::of_file(p.kind as u8, p.bits, p.group as usize, p.is_dot());
    Some(Context::arena_part(q.word_bytes(n, k as usize)) + Context::arena_part((q.aux_len(n, k as usize) * 4) as u64))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_sigmoid_routing() {
        // 2 tokens, 4 experts, top-2. The correction bias makes expert 3 win the choice for token 0 although its score
        // is lower than expert 1's; the weights are still the raw sigmoid scores, renormalized.
        let lg = [2.0f32, 1.0, -1.0, 0.0, /* token 1 */ -2.0, 0.5, 3.0, 0.0];
        let corr = [0.0f32, 0.0, 0.0, 0.5];
        let sg = |x: f32| 1.0 / (1.0 + (-x).exp());
        let per = route_sigmoid(&lg, &corr, 2, 2, true, 1.0);
        // token 0: s = [.881, .731, .269, .5]; choice = [.881, .731, .269, 1.0] -> experts 3, 0
        let s0 = sg(2.0) + sg(0.0);
        assert_eq!(per[3][0].0, 0);
        assert!((per[3][0].1 - sg(0.0) / s0).abs() < 1e-6);
        assert!((per[0][0].1 - sg(2.0) / s0).abs() < 1e-6);
        assert!(per[1].iter().all(|p| p.0 != 0));
        // token 1: choice = [.119, .622, .953, 1.0] -> experts 3, 2
        let s1 = sg(3.0) + sg(0.0);
        assert!(per[2].iter().any(|p| p.0 == 1 && (p.1 - sg(3.0) / s1).abs() < 1e-6));
        assert!(per[3].iter().any(|p| p.0 == 1));
        assert_eq!(per.iter().map(Vec::len).sum::<usize>(), 4);
        // without renormalization, with a scaling factor
        let raw = route_sigmoid(&lg, &corr, 1, 2, false, 2.5);
        assert!((raw[0][0].1 - 2.5 * sg(2.0)).abs() < 1e-6);
    }

    #[test]
    fn moe_softmax_routing() {
        // 2 tokens, 4 experts, top-2: renormalized softmax = softmax over the two chosen logits
        let lg = [2.0f32, 1.0, -1.0, 0.0, /* token 1 */ 0.5, 0.5, 3.0, -4.0];
        let per = route_softmax(&lg, 4, 2, 2, true);
        let w0 = 1.0 / (1.0 + (-1.0f32).exp()); // e^2 / (e^2 + e^1)
        assert!(per[0].iter().any(|p| p.0 == 0 && (p.1 - w0).abs() < 1e-6));
        assert!(per[1].iter().any(|p| p.0 == 0 && (p.1 - (1.0 - w0)).abs() < 1e-6));
        // token 1: expert 2, then the tie 0 / 1 goes to the lower index
        let w1 = 1.0 / (1.0 + (-2.5f32).exp());
        assert!(per[2].iter().any(|p| p.0 == 1 && (p.1 - w1).abs() < 1e-6));
        assert!(per[0].iter().any(|p| p.0 == 1) && per[1].iter().all(|p| p.0 != 1));
        assert_eq!(per.iter().map(Vec::len).sum::<usize>(), 4);
        // without renormalization: the plain softmax probabilities
        let raw = route_softmax(&lg, 4, 1, 2, false);
        let z: f32 = [2.0f32, 1.0, -1.0, 0.0].iter().map(|x| x.exp()).sum();
        assert!((raw[0][0].1 - 2.0f32.exp() / z).abs() < 1e-6);
    }

    #[test]
    fn dry_and_loop_guard() {
        assert_eq!(z_array(&[1, 2, 1, 2, 1]), vec![5, 0, 3, 0, 1]);
        let a = AntiLoop { dry_multiplier: 1.0, dry_base: 2.0, dry_allowed_length: 2, ..Default::default() };
        // ... 7 8 9 | ... 7 8 -> 9 is penalized for a 2-token match: 1 * 2^0
        let p = dry_penalties(&[7, 8, 9, 1, 7, 8], &a);
        assert_eq!(p, vec![(9, 1.0)]);
        // 3-token match: 2^1
        let p = dry_penalties(&[6, 7, 8, 9, 6, 7, 8], &a);
        assert_eq!(p, vec![(9, 2.0)]);
        // a breaker in the tail cuts the match below the allowed length
        let b = AntiLoop { dry_breakers: vec![7], ..a.clone() };
        assert!(dry_penalties(&[6, 7, 8, 9, 6, 7, 8], &b).is_empty());
        // off
        assert!(dry_penalties(&[1, 2, 1, 2], &AntiLoop::default()).is_empty());
        // periodic tail: 3 copies of a 4-token phrase, 12 >= detect_len
        let mut g = LoopGuard::new(&AntiLoop { detect_len: 12, ..Default::default() });
        let mut out = vec![50, 51, 52];
        for _ in 0..3 {
            out.extend_from_slice(&[1, 2, 3, 4]);
        }
        assert!(g.hit(&out));
        // checking restarts after the hit
        assert!(!g.hit(&out));
        // non-repeating text never hits
        let mut g = LoopGuard::new(&AntiLoop { detect_len: 12, detect_long: 8, ..Default::default() });
        let v: Vec<u32> = (0..200).collect();
        assert!(!g.hit(&v));
        // a verbatim long repeat (not back to back) hits with detect_long
        let mut w: Vec<u32> = (0..20).collect();
        w.extend(100..110);
        w.extend(0..8);
        assert!(g.hit(&w));
    }

    #[test]
    fn nucleus_sampling() {
        let logits = [0.0f32, 5.0, 4.0, -1.0, 4.5];
        let mut rng = 7u64;
        assert_eq!(sample_nucleus(&logits, 0.0, 0, 1.0, 0.0, &mut rng), 1);
        assert_eq!(sample_nucleus(&logits, 1.0, 1, 1.0, 0.0, &mut rng), 1);
        let mut counts = [0usize; 5];
        for _ in 0..20000 {
            counts[sample_nucleus(&logits, 1.0, 3, 1.0, 0.0, &mut rng) as usize] += 1;
        }
        assert_eq!((counts[0], counts[3]), (0, 0)); // top-3 = {1, 4, 2}
        // softmax over {5, 4.5, 4}: p(1) = 0.506
        assert!((counts[1] as f64 / 20000.0 - 0.506).abs() < 0.02, "{counts:?}");
        // top-p 0.5: only token 1 (0.506 >= 0.5 of the mass)
        for _ in 0..200 {
            assert_eq!(sample_nucleus(&logits, 1.0, 0, 0.5, 0.0, &mut rng), 1);
        }
        // min-p 0.7: keeps 1 (1.0) and 4 (e^-0.5 = 0.61 < 0.7 -> dropped): only 1
        for _ in 0..200 {
            assert_eq!(sample_nucleus(&logits, 1.0, 0, 1.0, 0.7, &mut rng), 1);
        }
        // min-p 0.5 keeps {1, 4}
        let mut seen4 = false;
        for _ in 0..2000 {
            let t = sample_nucleus(&logits, 1.0, 0, 1.0, 0.5, &mut rng);
            assert!(t == 1 || t == 4);
            seen4 |= t == 4;
        }
        assert!(seen4);
    }

    #[test]
    fn top_k_sampling() {
        let logits = [0.0f32, 10.0, 9.0, -5.0];
        let mut rng = 42;
        assert_eq!(sample_top_k(&logits, 0.0, 0, &mut rng), 1);
        for _ in 0..200 {
            let t = sample_top_k(&logits, 1.0, 2, &mut rng);
            assert!(t == 1 || t == 2);
        }
        let mut counts = [0; 4];
        for _ in 0..2000 {
            counts[sample_top_k(&logits, 1.0, 0, &mut rng) as usize] += 1;
        }
        assert!(counts[1] > counts[2] && counts[2] > counts[0]);
    }
    /// 2026-11-29: nucleus_dist is the distribution sample_nucleus draws from (support and frequencies), and the
    /// speculative acceptance rule (keep draft d with p(d), else a draw from p without d) reproduces p for every d.
    #[test]
    fn speculative_sampling_rule() {
        let logits: Vec<f32> = (0..40).map(|i| ((i * 37 % 23) as f32) * 0.31 - 2.0).collect();
        let cfgs = [(1.0f32, 0usize, 1.0f32, 0.0f32), (0.7, 8, 1.0, 0.0), (0.6, 20, 0.9, 0.0), (1.0, 0, 1.0, 0.05),
                    (0.6, 20, 0.95, 0.0)];
        for (ci, &(temp, top_k, top_p, min_p)) in cfgs.iter().enumerate() {
            let dist = nucleus_dist(&logits, temp, top_k, top_p, min_p);
            let tot: f64 = dist.iter().map(|x| x.1).sum();
            assert!((tot - 1.0).abs() < 1e-9);
            let n = 200_000;
            let mut rng = 99u64 + ci as u64;
            let mut freq = vec![0usize; logits.len()];
            for _ in 0..n {
                freq[sample_nucleus(&logits, temp, top_k, top_p, min_p, &mut rng) as usize] += 1;
            }
            for (t, &f) in freq.iter().enumerate() {
                let p = dist.iter().find(|x| x.0 == t as u32).map_or(0.0, |x| x.1);
                if p == 0.0 {
                    assert_eq!(f, 0, "cfg {ci}: token {t} sampled but outside nucleus_dist");
                }
                assert!((f as f64 / n as f64 - p).abs() < 0.006, "cfg {ci}: token {t}: {} vs {p}", f as f64 / n as f64);
            }
            // the rule, for drafts inside and outside the candidate set
            for d in [dist[0].0, dist[dist.len() / 2].0, 39u32] {
                let mut fr = vec![0usize; logits.len()];
                for _ in 0..n {
                    let pd = dist.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
                    let t = if pd > 0.0 && next_rand(&mut rng) < pd { d } else { draw_from(&dist, Some(d), &mut rng) };
                    fr[t as usize] += 1;
                }
                for &(t, p) in &dist {
                    let f = fr[t as usize] as f64 / n as f64;
                    assert!((f - p).abs() < 0.006, "cfg {ci} draft {d}: token {t}: {f} vs {p}");
                }
            }
        }
        assert_eq!(nucleus_dist(&logits, 0.0, 0, 1.0, 0.0).len(), 1);
    }
}
    
impl Drop for Engine {
    /// X5: keep this user's routing statistics (personal hot set).
    fn drop(&mut self) {
        if let Some(l) = &self.moe_learn {
            l.borrow_mut().save();
        }
    }
}

#[cfg(test)]
mod host_embed_tests {
    use super::HostEmbedQ;

    /// 12-27: a 6-bit table in system RAM: rows read on the CPU, and rows gathered for the GPU, hold the table's codes and scales.
    #[test]
    fn six_bit_rows() {
        let (vocab, k, group) = (5usize, 64usize, 32usize);
        let code = |r: usize, j: usize| ((r * 37 + j * 11) % 64) as u32;
        let scale = |r: usize, g: usize| 0.25f32 * (1 + r + 3 * g) as f32;
        let mut payload = Vec::new();
        for r in 0..vocab {
            for q in 0..k / 4 {
                let v = (0..4).fold(0u32, |a, i| a | code(r, 4 * q + i) << (6 * i));
                payload.extend_from_slice(&v.to_le_bytes()[..3]);
            }
        }
        let q_bytes = payload.len();
        for r in 0..vocab {
            (0..k / group).for_each(|g| payload.extend_from_slice(&half::f16::from_f32(scale(r, g)).to_le_bytes()));
        }
        let t = HostEmbedQ { scale_bytes: payload.len() - q_bytes, payload, q_bytes, k, group, bits: 6, sym: true };
        let read = |t: &HostEmbedQ, r: usize| {
            let mut b = Vec::new();
            t.row(r, &mut b);
            b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect::<Vec<_>>()
        };
        for r in 0..vocab {
            for (j, v) in read(&t, r).into_iter().enumerate() {
                assert_eq!(v, (code(r, j) as i32 - 32) as f32 * scale(r, j / group), "row {r} column {j}");
            }
        }
        // the gathered table is laid out like the stored one, so it can be read the same way
        let ids = [3i32, 0, 3, 4];
        let small = t.small(&ids, vocab).unwrap();
        let (qb, sb) = (ids.len() * k * 6 / 8, ids.len() * k / group * 2);
        assert_eq!(small.len(), t.small_bytes(ids.len()));
        assert_eq!((small.len() - 4 * ids.len(), qb % 2), ((qb + sb).next_multiple_of(4), 0));
        let g = HostEmbedQ { payload: small, q_bytes: qb, scale_bytes: sb, k, group, bits: 6, sym: true };
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(read(&g, i), read(&t, id as usize));
        }
        assert!(t.small(&[5], vocab).is_err());
    }
}
