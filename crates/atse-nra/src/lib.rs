//! ATSE-NRA — Neural Representation Architecture (research, spec v0.1).
//!
//! **Not a stable format.** See `docs/formats/NRA_BINARY_FORMAT.md`.
//! This crate implements the stored representation and its CPU execution.
//!
//! - [`ls16`]: 16-bit logarithmic scale code.
//! - [`states`]: symmetric state maps; [`tables`]: the frozen spec tables.
//! - [`pack`]: LSB-first, row-aligned bit packing.
//! - [`tensor`]: parse / serialize / validate / reconstruct NRA payloads.
//! - [`arith`]: matrix–vector products computed from the stored states
//!   (bucket accumulation, sign-sum tables, integer-state dot products) —
//!   no reconstructed weight matrix is built.

pub mod arith;
pub mod ecsq_il;
pub mod ls16;
pub mod pack;
pub mod states;
pub mod tables;
pub mod tensor;

pub use atse_format::{NraKind, NraParams};
pub use tensor::{Fields, NraTensor};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum NraError {
    #[error("invalid NRA payload: {0}")]
    Invalid(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, NraError>;

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(NraError::Invalid(msg.into()))
}

/// Reconstruct a stored NRA tensor in its logical dtype (an explicit, lossy-by-design
/// conversion used by readers; execution paths use [`arith`] instead).
pub fn decode_dense(dtype: atse_core::DType, shape: &[u64], params: NraParams, payload: &[u8]) -> Result<Vec<u8>> {
    let t = NraTensor::parse(params, shape, payload)?;
    let v = t.decode_f32()?;
    atse_compression::quant::from_f32(dtype, &v).map_err(|e| NraError::Unsupported(e.to_string()))
}
