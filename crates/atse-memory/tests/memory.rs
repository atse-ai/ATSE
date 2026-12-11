use std::sync::Arc;

use atse_compression::codec::CodecPolicy;
use atse_core::DType;
use atse_format::Codec;
use atse_memory::{EvictionPolicy, GroupStream, Loader, MemoryBudget};
use atse_shards::ShardedModel;
use atse_storage::{AtseWriter, WriterOptions};

fn data(seed: u8, n: usize) -> Vec<u8> {
    (0..n).map(|i| ((i / 3) as u8).wrapping_add(seed)).collect()
}

fn build(dir: &std::path::Path, codec: CodecPolicy) -> std::path::PathBuf {
    let p = dir.join(format!("m-{}.atse", matches!(codec, CodecPolicy::Raw)));
    let mut w = AtseWriter::create(&p, WriterOptions { alignment: 64, block_size: 4096, codec, ..WriterOptions::default() }).unwrap();
    for l in 0..6u8 {
        w.add_tensor(&format!("layers.{l}.w"), DType::BF16, &[5000], &data(l, 10_000)).unwrap();
        w.add_tensor(&format!("layers.{l}.b"), DType::F32, &[10], &data(l + 100, 40)).unwrap();
    }
    w.finish().unwrap();
    p
}

#[test]
fn loader_caches_decoded_blocks_and_prefetches() {
    let dir = tempfile::tempdir().unwrap();
    for policy in [CodecPolicy::Raw, CodecPolicy::Fixed(Codec::Zstd)] {
        let model = Arc::new(ShardedModel::open(&build(dir.path(), policy)).unwrap());
        let budget = MemoryBudget::new("cache", 1 << 20);
        let loader = Loader::new(model, 1 << 20, EvictionPolicy::Slru, Some(budget.clone()), 4);
        assert_eq!(loader.read_tensor("layers.2.w").unwrap(), data(2, 10_000));
        let first = loader.stats();
        assert_eq!(loader.read_tensor("layers.2.w").unwrap(), data(2, 10_000));
        let second = loader.stats();
        if policy == CodecPolicy::Raw {
            assert_eq!(second.decoded_blocks, 0, "raw blocks come from the mapping");
            assert_eq!(budget.used(), 0);
        } else {
            assert_eq!(first.decoded_blocks, 3);
            assert_eq!(second.decoded_blocks, 3, "second read served from cache");
            assert_eq!(second.cache.hits, 3);
            assert!(budget.used() > 0);
        }
        let jobs = loader.prefetch(&["layers.4.w", "layers.5.w"]).unwrap();
        assert_eq!(jobs, 6);
        loader.wait_prefetch();
        let s = loader.stats();
        if policy == CodecPolicy::Raw {
            assert!(s.prefetch_pages_touched >= 6);
        } else {
            assert_eq!(s.decoded_blocks, 9);
            let before = loader.stats().decoded_blocks;
            assert_eq!(&*loader.block("layers.5.w", 1).unwrap(), &data(5, 10_000)[4096..8192]);
            assert_eq!(loader.stats().decoded_blocks, before, "prefetched block must be a cache hit");
        }
        assert!(loader.read_tensor("missing").is_err());
    }
}

#[test]
fn stream_double_buffers_under_budget() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(ShardedModel::open(&build(dir.path(), CodecPolicy::Fixed(Codec::Zstd))).unwrap());
    let loader = Arc::new(Loader::new(model, 1 << 20, EvictionPolicy::Lru, None, 2));
    let groups: Vec<Vec<String>> = (0..6).map(|l| vec![format!("layers.{l}.w"), format!("layers.{l}.b")]).collect();
    let group_bytes = 10_040u64;
    // Room for exactly two groups: the one being consumed + the one being prefetched.
    let budget = MemoryBudget::new("stream", 2 * group_bytes);
    let mut seen = 0;
    for g in GroupStream::new(loader.clone(), groups.clone(), 1, budget.clone()) {
        let g = g.unwrap();
        assert_eq!(g.index, seen);
        assert_eq!(g.tensors[0].1, data(seen as u8, 10_000));
        assert_eq!(g.bytes(), group_bytes);
        assert!(budget.used() <= 2 * group_bytes);
        std::thread::sleep(std::time::Duration::from_millis(2)); // "compute"
        seen += 1;
    }
    assert_eq!(seen, 6);
    assert!(budget.peak() <= 2 * group_bytes);

    // A group larger than the budget is an error, not a hang.
    let tiny = MemoryBudget::new("tiny", 100);
    let mut s = GroupStream::new(loader.clone(), groups.clone(), 1, tiny);
    assert!(s.next().unwrap().is_err());

    // Dropping a stream while holding a group must not deadlock.
    let budget = MemoryBudget::new("hold", group_bytes);
    let mut s = GroupStream::new(loader, groups, 2, budget);
    let held = s.next().unwrap().unwrap();
    drop(s);
    drop(held);
}
