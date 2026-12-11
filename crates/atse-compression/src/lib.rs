//! ATSE Compression Engine.
//!
//! - [`codec`]: lossless per-block byte codecs (zstd, lz4, byte-shuffle+zstd).
//! - [`quant`]: group-wise affine INT8 / INT4 quantization (lossy) with
//!   explicit error metrics.
//!
//! This crate is pure computation: no I/O, no knowledge of files. The
//! storage engine calls it per block; converters call it per tensor.

pub mod codec;
pub mod quant;
pub mod vq;

#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum CompressionError {
    #[error("corrupt {codec} block: {detail}")]
    Corrupt { codec: &'static str, detail: String },
    #[error("cannot quantize: {0}")]
    Quantize(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, CompressionError>;

/// Number of worker threads used for parallel work.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}
