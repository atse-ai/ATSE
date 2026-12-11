//! ATSE-NF (research): experimental neural-network weight encodings.
//!
//! **Not a stable API.** The exact exponent codec is specified in
//! `docs/formats/NF_FORMAT_SPEC.md`.
//!
//! - [`rans`]: static rANS entropy coder for small alphabets.
//! - [`exact`]: ATSE-NF Exact: lossless float coding (exponent entropy
//!   coding, raw sign+mantissa, independent blocks, raw fallback).

pub mod exact;
pub mod rans;
