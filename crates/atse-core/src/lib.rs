//! Shared core types for ATSE.
//!
//! This crate is dependency-free and contains only vocabulary types used by
//! every other subsystem (format, storage, compression, runtime).

mod dtype;

pub use dtype::DType;

/// Number of elements described by `shape`, or `None` on overflow.
///
/// A rank-0 tensor (empty shape) is a scalar and has one element.
pub fn checked_numel(shape: &[u64]) -> Option<u64> {
    shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
}

/// Logical byte size of a dense tensor, or `None` on overflow.
pub fn checked_byte_size(dtype: DType, shape: &[u64]) -> Option<u64> {
    checked_numel(shape)?.checked_mul(dtype.size_bytes() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numel_and_size() {
        assert_eq!(checked_numel(&[]), Some(1));
        assert_eq!(checked_numel(&[2, 3, 4]), Some(24));
        assert_eq!(checked_numel(&[0, 7]), Some(0));
        assert_eq!(checked_numel(&[u64::MAX, 2]), None);
        assert_eq!(checked_byte_size(DType::BF16, &[4096, 4096]), Some(4096 * 4096 * 2));
        assert_eq!(checked_byte_size(DType::F32, &[u64::MAX / 2]), None);
    }
}
