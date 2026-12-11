use std::path::{Path, PathBuf};

use atse_shards::ShardError;
use atse_storage::StorageError;

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("I/O error on {}: {source}", path.display())]
    Io { path: PathBuf, #[source] source: std::io::Error },
    #[error("invalid source {}: {detail}", path.display())]
    Source { path: PathBuf, detail: String },
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Shards(#[from] ShardError),
    #[error("{0}")]
    Unsupported(String),
}

impl ConvertError {
    pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> ConvertError + '_ {
        move |source| ConvertError::Io { path: path.to_path_buf(), source }
    }
}

pub type Result<T> = std::result::Result<T, ConvertError>;
