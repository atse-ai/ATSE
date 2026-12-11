//! ATSE Memory Engine: budgets, caching, prefetch, streaming, placement.
//!
//! - [`budget`]: thread-safe byte budgets with RAII reservations.
//! - [`cache`]: byte-capacity block cache (LRU or scan-resistant SLRU).
//! - [`loader`]: block-level loader over a (sharded) model with background
//!   prefetch; raw blocks come zero-copy from the mapping, compressed blocks
//!   are decoded once and cached.
//! - [`stream`]: double-buffered streaming of tensor groups under a budget.
//! - [`plan`]: VRAM placement planning that accounts for KV cache,
//!   activations and runtime overhead before any weight is placed.
//! - [`sys`]: system memory monitoring.

pub mod budget;
pub mod cache;
pub mod loader;
pub mod plan;
pub mod stream;
pub mod sys;

pub use budget::{MemoryBudget, Reservation};
pub use cache::{BlockCache, CacheStats, EvictionPolicy};
pub use loader::{BlockData, Loader, LoaderStats};
pub use stream::{GroupStream, LoadedGroup};
