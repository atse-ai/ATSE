//! Text in, text out on the ATSE engine, for the C library (../c) and everything built on it.
//!
//! The behaviour follows the Python server (python/atse_local/server): same chat templates, same tokens, same thinking
//! budget, same continuous batching. Requests are the JSON of OpenAI's chat completions, so one format serves every language.

mod cublas;
mod model;
mod profile;
mod request;
mod text;

/// Requests a program may answer at the same time, all its models together, without the paid version. More may wait.
pub const FREE_AT_ONCE: usize = 8;

pub use cublas::{prepare, prepare_progress, use_libraries_in};
pub use model::{Model, Options, Piece, Stream};
pub use request::Request;

/// What went wrong, as a program can tell the cases apart ([`Kind`]) and as a person can read it.
#[derive(Debug, Clone)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The request or an option is wrong: sending it again gives the same error.
    Invalid,
    /// More requests at once than the free version allows.
    License,
    /// Too many requests are waiting: try again later.
    Busy,
    /// The model, the card or the engine failed.
    Engine,
}

impl Error {
    pub fn new(kind: Kind, message: impl Into<String>) -> Error {
        Error { kind, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Error {
        Error::new(Kind::Invalid, message)
    }

    fn engine(e: impl std::fmt::Display) -> Error {
        Error::new(Kind::Engine, e.to_string())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The NVIDIA cards the engine can see.
pub fn devices() -> Result<serde_json::Value> {
    let cuda = cublas::gpu()?;
    let n = cuda.device_count().map_err(Error::engine)?;
    let all = (0..n).map(|i| cuda.device_info(i)).collect::<std::result::Result<Vec<_>, _>>().map_err(Error::engine)?;
    Ok(all
        .iter()
        .map(|d| {
            serde_json::json!({
                "index": d.index, "name": d.name, "memory": d.total_mem_bytes, "free_memory": d.free_mem_bytes,
                "compute_capability": format!("{}.{}", d.compute_capability.0, d.compute_capability.1),
            })
        })
        .collect())
}
