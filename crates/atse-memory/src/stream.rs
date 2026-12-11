//! Double-buffered streaming of tensor groups (e.g. transformer layers).
//!
//! A background thread loads group *i+1 … i+lookahead* while the consumer
//! works on group *i*. Each loaded group holds a [`Reservation`] against a
//! budget, so streamed data never exceeds the budget: the producer blocks
//! until the consumer drops earlier groups. With `lookahead = 1` this is
//! classic double buffering.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use atse_storage::{Result, StorageError};

use crate::budget::{MemoryBudget, Reservation};
use crate::loader::Loader;

pub struct LoadedGroup {
    pub index: usize,
    pub tensors: Vec<(String, Vec<u8>)>,
    /// Time the producer spent loading this group.
    pub load_time: Duration,
    _reservation: Reservation,
}

impl LoadedGroup {
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|(_, v)| v.len() as u64).sum()
    }
}

pub struct GroupStream {
    rx: Receiver<Result<LoadedGroup>>,
    worker: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    /// Total time the consumer spent blocked waiting for data.
    pub stall: Duration,
}

impl GroupStream {
    pub fn new(loader: Arc<Loader>, groups: Vec<Vec<String>>, lookahead: usize, budget: MemoryBudget) -> Self {
        let (tx, rx) = sync_channel::<Result<LoadedGroup>>(lookahead.max(1) - 1);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = stop.clone();
        let worker = std::thread::spawn(move || {
            for (i, names) in groups.into_iter().enumerate() {
                let res = (|| {
                    let size: u64 = names
                        .iter()
                        .map(|n| loader.model().shard_of(n).and_then(|s| s.tensor(n)).map(|t| t.raw_size))
                        .sum::<Option<u64>>()
                        .ok_or_else(|| StorageError::TensorNotFound(names.join(",")))?;
                    if size > budget.limit() {
                        return Err(StorageError::InvalidArgument(format!("group {i} needs {size} bytes > budget {}", budget.limit())));
                    }
                    // Wait for the consumer to release earlier groups.
                    let reservation = loop {
                        if let Some(r) = budget.try_reserve(size) {
                            break r;
                        }
                        if stop_w.load(Ordering::Acquire) {
                            return Err(StorageError::InvalidArgument("stream dropped".into()));
                        }
                        std::thread::sleep(Duration::from_micros(200));
                    };
                    let t0 = Instant::now();
                    // Decode the group's tensors in parallel: LLM layer tensors are
                    // often a single block each, so per-tensor parallelism is what
                    // keeps cores busy.
                    let tensors = std::thread::scope(|sc| {
                        let hs: Vec<_> = names
                            .iter()
                            .map(|n| {
                                let loader = &loader;
                                sc.spawn(move || loader.read_tensor(n).map(|v| (n.clone(), v)))
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().expect("loader thread panicked")).collect::<Result<Vec<_>>>()
                    })?;
                    Ok(LoadedGroup { index: i, tensors, load_time: t0.elapsed(), _reservation: reservation })
                })();
                let failed = res.is_err();
                if tx.send(res).is_err() || failed {
                    break;
                }
            }
        });
        GroupStream { rx, worker: Some(worker), stop, stall: Duration::ZERO }
    }
}

impl Iterator for GroupStream {
    type Item = Result<LoadedGroup>;
    fn next(&mut self) -> Option<Self::Item> {
        let t0 = Instant::now();
        let r = self.rx.recv().ok();
        self.stall += t0.elapsed();
        r
    }
}

impl Drop for GroupStream {
    fn drop(&mut self) {
        // Tell the producer to stop waiting for budget, close the channel so a
        // pending send fails, then join.
        self.stop.store(true, Ordering::Release);
        drop(std::mem::replace(&mut self.rx, sync_channel(0).1));
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
