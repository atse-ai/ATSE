//! ATSE Runtime: native transformer inference over ATSE storage and the
//! CUDA backend.
//!
//! Scope (Phase 7): decoder-only Llama / Mistral / Qwen3 models, batch 1,
//! greedy or temperature / top-k sampling, on one CUDA device.
//!
//! Execution strategy, chosen from Phase 6 measurements:
//! - Weights are uploaded **as stored**: BF16 stays BF16; quantized payloads
//!   stay quantized in VRAM (no decompression to BF16).
//! - Decode (1 token): quantized layers use the fused `qgemv` kernel (3.4–3.9×
//!   faster than BF16 cuBLAS for INT4); BF16 layers use cuBLAS.
//! - Prefill (many tokens): quantized layers are dequantized tile-by-tile
//!   (one layer at a time) into a shared BF16 scratch buffer and multiplied
//!   with cuBLAS, because the fused kernel loses to cuBLAS at m ≥ 8.
//! - Activations / residual stream in f32; KV cache in f32.

mod config;
mod engine;
mod moe_cpu;
mod pictures;
mod row_file;
mod serve;
pub mod vision;

pub use config::{Arch, Hybrid, ModelConfig, Yarn};
pub use engine::{dry_penalties, nra_device_fields, sample_nucleus, AntiLoop, ContinueStats, Drafter, EcsqExec, Engine, EngineDrafter, EngineOptions, GenerateStats, mtp_time_report, MtpDrafter, NgramDrafter, ProfileReport, Sampling, SeqState, SpecStats, ThinkBudget, TokenConstraint, BatchSampler, KV_PAGE, MAX_BATCH};
pub use moe_cpu::cpu_info as moe_cpu_info;
pub use serve::{Event, Finish, GenParams, Scheduler, MAX_USERS};

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Cuda(#[from] atse_cuda::CudaError),
    #[error(transparent)]
    Storage(#[from] atse_storage::StorageError),
    #[error(transparent)]
    Shards(#[from] atse_shards::ShardError),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("invalid input: {0}")]
    Input(String),
}

pub type Result<T> = std::result::Result<T, RuntimeError>;
