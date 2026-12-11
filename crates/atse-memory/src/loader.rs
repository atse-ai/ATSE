//! Block-level tensor loader with a decoded-block cache and background prefetch.
//!
//! - Raw (uncompressed) blocks are served straight from the memory map:
//!   caching them would only duplicate the OS page cache. Prefetching a raw
//!   block touches its pages so a later read does not wait on the SSD.
//! - Compressed blocks are decoded once and kept in the [`BlockCache`].

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use atse_format::Codec;
use atse_shards::ShardedModel;
use atse_storage::{AtseFile, Result, StorageError};

use crate::budget::MemoryBudget;
use crate::cache::{BlockCache, CacheStats, EvictionPolicy};

/// (shard index, tensor index within shard, block index)
pub type BlockKey = (u32, u32, u32);

/// Bytes of one decoded block: either borrowed from the mapping or cached.
pub enum BlockData {
    Mapped { file: Arc<AtseFile>, offset: usize, len: usize, name: Arc<str> },
    Cached(Arc<[u8]>),
}

impl Deref for BlockData {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            BlockData::Cached(a) => a,
            BlockData::Mapped { file, offset, len, name } => {
                // Raw block: the range was validated when the file was opened.
                match file.read_range(name, *offset as u64, *len as u64).expect("validated range") {
                    std::borrow::Cow::Borrowed(s) => s,
                    std::borrow::Cow::Owned(_) => unreachable!("raw blocks are borrowed"),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LoaderStats {
    pub cache: CacheStats,
    pub prefetch_jobs: u64,
    pub prefetch_pages_touched: u64,
    pub decoded_blocks: u64,
}

struct Shared {
    model: Arc<ShardedModel>,
    index: HashMap<String, (u32, u32)>,
    cache: BlockCache<BlockKey>,
    inflight: Mutex<HashSet<BlockKey>>,
    pending: Mutex<u64>,
    done: Condvar,
    stats: Mutex<LoaderStats>,
}

pub struct Loader {
    shared: Arc<Shared>,
    tx: Option<Sender<BlockKey>>,
    workers: Vec<JoinHandle<()>>,
}

impl Loader {
    pub fn new(model: Arc<ShardedModel>, cache_bytes: u64, policy: EvictionPolicy, budget: Option<MemoryBudget>, threads: usize) -> Self {
        let mut index = HashMap::new();
        for (si, shard) in model.shards.iter().enumerate() {
            for (ti, t) in shard.tensors().iter().enumerate() {
                index.insert(t.name.clone(), (si as u32, ti as u32));
            }
        }
        let shared = Arc::new(Shared {
            model,
            index,
            cache: BlockCache::new(cache_bytes, policy, budget),
            inflight: Mutex::new(HashSet::new()),
            pending: Mutex::new(0),
            done: Condvar::new(),
            stats: Mutex::new(LoaderStats::default()),
        });
        let (tx, rx) = channel::<BlockKey>();
        let rx = Arc::new(Mutex::new(rx));
        let workers = (0..threads.max(1))
            .map(|_| {
                let rx = rx.clone();
                let sh = shared.clone();
                std::thread::spawn(move || loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok(key) = job else { break };
                    let _ = sh.fetch(key, true);
                    sh.inflight.lock().unwrap().remove(&key);
                    let mut p = sh.pending.lock().unwrap();
                    *p -= 1;
                    if *p == 0 {
                        sh.done.notify_all();
                    }
                })
            })
            .collect();
        Loader { shared, tx: Some(tx), workers }
    }

    pub fn model(&self) -> &Arc<ShardedModel> {
        &self.shared.model
    }

    fn key(&self, name: &str) -> Result<(u32, u32)> {
        self.shared.index.get(name).copied().ok_or_else(|| StorageError::TensorNotFound(name.to_owned()))
    }

    /// Decoded bytes of block `block` of tensor `name`.
    pub fn block(&self, name: &str, block: usize) -> Result<BlockData> {
        let (s, t) = self.key(name)?;
        self.shared.fetch((s, t, block as u32), false)
    }

    /// Copy a whole tensor's raw stream into a new buffer, block by block.
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>> {
        let (s, t) = self.key(name)?;
        let entry = &self.shared.model.shards[s as usize].tensors()[t as usize];
        let mut out = Vec::with_capacity(entry.raw_size as usize);
        for b in 0..entry.blocks.len() {
            out.extend_from_slice(&self.shared.fetch((s, t, b as u32), false)?);
        }
        Ok(out)
    }

    /// Schedule every block of `names` for background loading. Returns
    /// immediately; use [`Self::wait_prefetch`] to block until done.
    pub fn prefetch(&self, names: &[&str]) -> Result<usize> {
        let mut n = 0;
        for name in names {
            let (s, t) = self.key(name)?;
            let blocks = self.shared.model.shards[s as usize].tensors()[t as usize].blocks.len();
            for b in 0..blocks {
                let key = (s, t, b as u32);
                if self.shared.cache.contains(&key) || !self.shared.inflight.lock().unwrap().insert(key) {
                    continue;
                }
                *self.shared.pending.lock().unwrap() += 1;
                self.tx.as_ref().unwrap().send(key).expect("workers alive");
                n += 1;
            }
        }
        self.shared.stats.lock().unwrap().prefetch_jobs += n as u64;
        Ok(n)
    }

    pub fn wait_prefetch(&self) {
        let mut p = self.shared.pending.lock().unwrap();
        while *p > 0 {
            p = self.shared.done.wait(p).unwrap();
        }
    }

    pub fn stats(&self) -> LoaderStats {
        LoaderStats { cache: self.shared.cache.stats(), ..*self.shared.stats.lock().unwrap() }
    }
}

impl Shared {
    fn fetch(&self, key: BlockKey, prefetching: bool) -> Result<BlockData> {
        let (s, t, b) = key;
        let file = &self.model.shards[s as usize];
        let entry = &file.tensors()[t as usize];
        let blk = entry.blocks.get(b as usize).ok_or_else(|| StorageError::InvalidArgument(format!("block {b} out of range")))?;
        let offset = b as u64 * entry.block_size;
        if blk.codec == Codec::Raw {
            if prefetching {
                // Fault the pages in from storage now (one byte per 4 KiB page).
                let data = file.read_range(&entry.name, offset, blk.raw_size)?;
                let mut acc = 0u8;
                for p in data.iter().step_by(4096) {
                    acc = acc.wrapping_add(*p);
                }
                std::hint::black_box(acc);
                self.stats.lock().unwrap().prefetch_pages_touched += blk.raw_size.div_ceil(4096);
            }
            return Ok(BlockData::Mapped { file: file.clone(), offset: offset as usize, len: blk.raw_size as usize, name: entry.name.as_str().into() });
        }
        if let Some(v) = self.cache.get(&key) {
            return Ok(BlockData::Cached(v));
        }
        let mut buf = vec![0u8; blk.raw_size as usize];
        file.read_into(&entry.name, offset, &mut buf)?;
        self.stats.lock().unwrap().decoded_blocks += 1;
        let arc: Arc<[u8]> = buf.into();
        self.cache.insert(key, arc.clone());
        Ok(BlockData::Cached(arc))
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.tx.take(); // closes the channel; workers exit
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
