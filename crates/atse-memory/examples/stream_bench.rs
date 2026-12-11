//! Measure double-buffered layer streaming against serial load-then-compute.
//!
//! `cargo run --release -p atse-memory --example stream_bench -- <model.atse> [compute_ms]`
//!
//! Groups tensors by `layers.<i>.`; "compute" is a busy-wait of `compute_ms`
//! per layer standing in for kernels. Run it on a compressed file (`codec=auto`)
//! so loading has real decode cost; note the OS page cache is warm, so this
//! measures decode + copy overlap, not SSD latency.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use atse_memory::{EvictionPolicy, GroupStream, Loader, MemoryBudget};
use atse_shards::ShardedModel;

fn busy(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: stream_bench <model.atse> [compute_ms]")?;
    let compute = Duration::from_secs_f64(args.next().map(|s| s.parse()).transpose()?.unwrap_or(20.0) / 1000.0);
    let model = Arc::new(ShardedModel::open(std::path::Path::new(&path))?);

    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for n in model.tensor_names() {
        if let Some(rest) = n.split("layers.").nth(1) {
            if let Some(i) = rest.split('.').next().and_then(|s| s.parse().ok()) {
                groups.entry(i).or_default().push(n.to_owned());
            }
        }
    }
    let groups: Vec<Vec<String>> = groups.into_values().collect();
    let group_bytes: Vec<u64> = groups
        .iter()
        .map(|g| g.iter().map(|n| model.shard_of(n).unwrap().tensor(n).unwrap().raw_size).sum())
        .collect();
    let max_group = *group_bytes.iter().max().unwrap_or(&0);
    let total: u64 = group_bytes.iter().sum();
    println!("{} layers, {:.1} MiB total, largest layer {:.1} MiB, compute {:?}/layer",
        groups.len(), total as f64 / 1048576.0, max_group as f64 / 1048576.0, compute);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    // (a) serial: load layer, then compute, no cache.
    let loader = Arc::new(Loader::new(model.clone(), 0, EvictionPolicy::Lru, None, threads));
    let t0 = Instant::now();
    let mut load_time = Duration::ZERO;
    for g in &groups {
        let tl = Instant::now();
        for n in g {
            std::hint::black_box(loader.read_tensor(n)?);
        }
        load_time += tl.elapsed();
        busy(compute);
    }
    let serial = t0.elapsed();
    println!("serial          : {:>8.1} ms  (load {:.1} ms + compute {:.1} ms)",
        serial.as_secs_f64() * 1e3, load_time.as_secs_f64() * 1e3, (serial - load_time).as_secs_f64() * 1e3);

    // (b) streamed with lookahead 1 (double buffering) and 2.
    for lookahead in [1usize, 2] {
        let budget = MemoryBudget::new("stream", max_group * (lookahead as u64 + 1));
        let t0 = Instant::now();
        let mut stream = GroupStream::new(loader.clone(), groups.clone(), lookahead, budget.clone());
        for g in stream.by_ref() {
            let g = g?;
            busy(compute);
            drop(g);
        }
        let dt = t0.elapsed();
        println!("stream (ahead {lookahead}): {:>8.1} ms  (consumer stalled {:.1} ms, peak buffered {:.1} MiB)",
            dt.as_secs_f64() * 1e3, stream.stall.as_secs_f64() * 1e3, budget.peak() as f64 / 1048576.0);
    }

    // (c) decoded-block cache: second pass with a cache that holds everything.
    let cached = Loader::new(model.clone(), total * 2, EvictionPolicy::Slru, None, threads);
    for g in &groups {
        for n in g {
            cached.read_tensor(n)?;
        }
    }
    let t0 = Instant::now();
    for g in &groups {
        for n in g {
            std::hint::black_box(cached.read_tensor(n)?);
        }
    }
    let s = cached.stats();
    println!("cached 2nd pass : {:>8.1} ms load-only (hit rate {:.1}%, {:.1} MiB cached)",
        t0.elapsed().as_secs_f64() * 1e3, s.cache.hit_rate() * 100.0, s.cache.bytes as f64 / 1048576.0);
    Ok(())
}
