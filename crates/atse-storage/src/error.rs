use std::io;
use std::path::PathBuf;

use atse_format::FormatError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error on {path}: {source}")]
    Io { path: PathBuf, #[source] source: io::Error },

    #[error("{path}: {source}")]
    Format { path: PathBuf, #[source] source: FormatError },

    #[error("{path}: index hash mismatch (index is corrupted)")]
    IndexHashMismatch { path: PathBuf },

    #[error("tensor '{0}' not found")]
    TensorNotFound(String),

    #[error("tensor '{name}': range [{offset}, +{len}) is outside tensor of {size} bytes")]
    OutOfRange { name: String, offset: u64, len: u64, size: u64 },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("tensor '{tensor}' block {block}: {detail}")]
    CorruptBlock { tensor: String, block: usize, detail: String },

    #[error("writer is unusable after an earlier error")]
    WriterPoisoned,

    #[error("platform limitation: {0}")]
    Unsupported(String),
}

impl StorageError {
    pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> StorageError {
        let path = path.into();
        move |source| StorageError::Io { path, source }
    }
}

pub type Result<T> = std::result::Result<T, StorageError>;
