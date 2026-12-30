//! ATSE binary format (see `FORMAT_SPEC.md` at the repository root).
//!
//! This crate is pure: it encodes, decodes and structurally validates byte
//! buffers and performs no I/O. File access lives in `atse-storage`.
//!
//! File layout (v1):
//!
//! ```text
//! [ header: 128 B ][ pad ][ data region: aligned blocks ][ index ]
//! ```

mod error;
mod header;
mod index;
mod nra;
mod quant;
mod validate;
mod vq;
mod wire;

pub use error::{FormatError, Result};
pub use header::{Flags, Header, HEADER_SIZE, MAGIC, MAX_ALIGNMENT, VERSION_MAJOR, VERSION_MINOR};
pub use index::{
    BlockEntry, Codec, Encoding, Index, TensorEntry, BLOCK_HASH_SIZE, BLOCK_RECORD_SIZE, INDEX_MAGIC,
    MAX_METADATA_KEY_LEN, MAX_METADATA_VALUE_LEN, MAX_NAME_LEN,
};
pub use quant::{UNEVEN5, quantizable_dtype, QuantLayout, QuantParams, QUANT_PARAMS_LEN};
pub use nra::{TABLE_DOT, ecsq_header_bytes, NraKind, NraLayout, NraParams, ECSQ_LANES, NRA_PARAMS_LEN, NRA_PARAMS_VERSION,
             NRA_PARAMS_VERSION_LANES};
pub use validate::validate;
pub use vq::{VqLayout, VqParams, VQ_PARAMS_LEN};

/// Round `x` up to a multiple of `align` (a power of two). `None` on overflow.
pub fn align_up(x: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    Some(x.checked_add(align - 1)? & !(align - 1))
}

#[cfg(test)]
mod tests {
    #[test]
    fn align_up_works() {
        assert_eq!(super::align_up(0, 64), Some(0));
        assert_eq!(super::align_up(1, 64), Some(64));
        assert_eq!(super::align_up(128, 64), Some(128));
        assert_eq!(super::align_up(u64::MAX, 64), None);
    }
}
