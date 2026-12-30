//! ATSE on any GPU: a portable inference engine for `.atse` models over wgpu (Vulkan, DX12, Metal), for AMD, Intel,
//! NVIDIA and Apple GPUs.
//!
//! This crate is separate from the CUDA engine (`crates/atse-runtime` + `cuda/`): it reads the same model files
//! through the same format crates, and changes nothing in them. The CUDA engine stays the fast path on NVIDIA cards.

pub mod config;
pub mod engine;
pub mod gpu;
pub mod model;
pub mod sample;
pub mod selftest;
pub mod shaders;
pub mod shaders_hybrid;
pub mod worker;

pub use config::{Arch, ModelConfig, Yarn};
pub use engine::{ContinueStats, Engine, GenerateStats, Options, Think};
pub use sample::Sampling;

#[derive(Debug, Clone)]
pub struct Error(String);

impl Error {
    pub fn msg(s: impl Into<String>) -> Error {
        Error(s.into())
    }

    pub fn from_string(s: String) -> Error {
        Error(s)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
