//! ATSE storage engine: streaming writer and memory-mapped reader.
//!
//! ```no_run
//! use atse_core::DType;
//! use atse_storage::{AtseFile, AtseWriter, WriterOptions};
//!
//! let mut w = AtseWriter::create("model.atse", WriterOptions::default())?;
//! w.add_metadata("atse.source", "example")?;
//! w.add_tensor("w", DType::F32, &[2, 2], &[0u8; 16])?;
//! w.finish()?;
//!
//! let f = AtseFile::open("model.atse")?;
//! let bytes = f.tensor_data("w")?;   // zero-copy borrow of the mapping
//! assert!(f.verify().is_ok());
//! # Ok::<(), atse_storage::StorageError>(())
//! ```

mod error;
mod reader;
mod writer;

pub use error::{Result, StorageError};
pub use reader::{AtseFile, VerifyReport};
pub use writer::{AtseWriter, WriterOptions};
