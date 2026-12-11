//! Byte-capacity block cache with pluggable eviction.
//!
//! Values are `Arc<[u8]>` (decoded block bytes), so readers keep using a block
//! after it is evicted; eviction only drops the cache's own reference. The
//! cache accounts its bytes against an optional [`MemoryBudget`].

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use crate::budget::{MemoryBudget, Reservation};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Least-recently-used.
    Lru,
    /// Segmented LRU: new entries enter a probation segment; a second hit
    /// promotes them to a protected segment (~80% of capacity). One-off scans
    /// (e.g. streaming every layer once) only churn the probation segment, so
    /// frequently reused blocks survive. Scan-resistant.
    Slru,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    /// Inserts rejected because a single value exceeds capacity or the budget is exhausted.
    pub rejected: u64,
    pub bytes: u64,
    pub entries: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 { 0.0 } else { self.hits as f64 / n as f64 }
    }
}

struct Entry {
    value: Arc<[u8]>,
    _reservation: Option<Reservation>,
    tick: u64,
    protected: bool,
}

struct Inner<K> {
    map: HashMap<K, Entry>,
    tick: u64,
    bytes: u64,
    protected_bytes: u64,
    stats: CacheStats,
}

pub struct BlockCache<K> {
    capacity: u64,
    policy: EvictionPolicy,
    budget: Option<MemoryBudget>,
    inner: Mutex<Inner<K>>,
}

impl<K: Eq + Hash + Clone> BlockCache<K> {
    pub fn new(capacity: u64, policy: EvictionPolicy, budget: Option<MemoryBudget>) -> Self {
        BlockCache {
            capacity,
            policy,
            budget,
            inner: Mutex::new(Inner { map: HashMap::new(), tick: 0, bytes: 0, protected_bytes: 0, stats: CacheStats::default() }),
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn get(&self, key: &K) -> Option<Arc<[u8]>> {
        let mut g = self.inner.lock().unwrap();
        g.tick += 1;
        let tick = g.tick;
        let promote_limit = self.capacity * 4 / 5;
        let mut promoted = 0;
        let hit = g.map.get_mut(key).map(|e| {
            e.tick = tick;
            if self.policy == EvictionPolicy::Slru && !e.protected {
                e.protected = true;
                promoted = e.value.len() as u64;
            }
            e.value.clone()
        });
        if hit.is_some() {
            g.stats.hits += 1;
            g.protected_bytes += promoted;
            // Keep the protected segment bounded: demote its LRU entries.
            while g.protected_bytes > promote_limit {
                let victim = g.map.iter().filter(|(_, e)| e.protected).min_by_key(|(_, e)| e.tick).map(|(k, _)| k.clone());
                let Some(k) = victim else { break };
                let e = g.map.get_mut(&k).unwrap();
                e.protected = false;
                let n = e.value.len() as u64;
                g.protected_bytes -= n;
            }
        } else {
            g.stats.misses += 1;
        }
        hit
    }

    pub fn contains(&self, key: &K) -> bool {
        self.inner.lock().unwrap().map.contains_key(key)
    }

    /// Insert (or replace) a value, evicting as needed. Returns false if the
    /// value cannot be cached (larger than capacity, or budget exhausted).
    pub fn insert(&self, key: K, value: Arc<[u8]>) -> bool {
        let n = value.len() as u64;
        let mut g = self.inner.lock().unwrap();
        if n > self.capacity {
            g.stats.rejected += 1;
            return false;
        }
        if let Some(old) = g.map.remove(&key) {
            g.bytes -= old.value.len() as u64;
            if old.protected {
                g.protected_bytes -= old.value.len() as u64;
            }
        }
        while g.bytes + n > self.capacity {
            if !self.evict_one(&mut g) {
                break;
            }
        }
        let reservation = match &self.budget {
            None => None,
            Some(b) => loop {
                if let Some(r) = b.try_reserve(n) {
                    break Some(r);
                }
                if !self.evict_one(&mut g) {
                    g.stats.rejected += 1;
                    return false;
                }
            },
        };
        g.tick += 1;
        let tick = g.tick;
        g.map.insert(key, Entry { value, _reservation: reservation, tick, protected: false });
        g.bytes += n;
        g.stats.inserts += 1;
        true
    }

    fn evict_one(&self, g: &mut Inner<K>) -> bool {
        // Victim: LRU among probation entries first (SLRU), else global LRU.
        let pick = |protected: Option<bool>| {
            g.map
                .iter()
                .filter(|(_, e)| protected.is_none_or(|p| e.protected == p))
                .min_by_key(|(_, e)| e.tick)
                .map(|(k, _)| k.clone())
        };
        let victim = match self.policy {
            EvictionPolicy::Lru => pick(None),
            EvictionPolicy::Slru => pick(Some(false)).or_else(|| pick(Some(true))),
        };
        let Some(k) = victim else { return false };
        let e = g.map.remove(&k).unwrap();
        g.bytes -= e.value.len() as u64;
        if e.protected {
            g.protected_bytes -= e.value.len() as u64;
        }
        g.stats.evictions += 1;
        true
    }

    pub fn stats(&self) -> CacheStats {
        let g = self.inner.lock().unwrap();
        CacheStats { bytes: g.bytes, entries: g.map.len() as u64, ..g.stats }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap();
        g.map.clear();
        g.bytes = 0;
        g.protected_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(n: usize) -> Arc<[u8]> {
        vec![0u8; n].into()
    }

    #[test]
    fn lru_evicts_least_recent() {
        let c = BlockCache::new(300, EvictionPolicy::Lru, None);
        for k in 0..3 {
            assert!(c.insert(k, v(100)));
        }
        c.get(&0); // 1 is now LRU
        assert!(c.insert(3, v(100)));
        assert!(c.contains(&0) && !c.contains(&1) && c.contains(&2) && c.contains(&3));
        assert!(!c.insert(9, v(301)), "larger than capacity");
        let s = c.stats();
        assert_eq!((s.bytes, s.entries, s.evictions, s.rejected), (300, 3, 1, 1));
    }

    #[test]
    fn slru_resists_scans() {
        // Hot set of 4 blocks reused every round, plus a one-off scan of 40 blocks.
        let run = |policy| {
            let c = BlockCache::new(1000, policy, None);
            for round in 0..20u64 {
                for hot in 0..4u64 {
                    if c.get(&hot).is_none() {
                        c.insert(hot, v(100));
                    }
                }
                for s in 0..2u64 {
                    let k = 1000 + round * 2 + s;
                    if c.get(&k).is_none() {
                        c.insert(k, v(100));
                    }
                }
                // A long one-off scan each 5 rounds.
                if round % 5 == 4 {
                    for s in 0..40u64 {
                        let k = 10_000 + round * 100 + s;
                        if c.get(&k).is_none() {
                            c.insert(k, v(100));
                        }
                    }
                }
            }
            c.stats()
        };
        let lru = run(EvictionPolicy::Lru);
        let slru = run(EvictionPolicy::Slru);
        assert!(slru.hits > lru.hits, "slru {slru:?} vs lru {lru:?}");
    }

    #[test]
    fn budget_is_respected_and_released() {
        let b = MemoryBudget::new("cache", 250);
        let c = BlockCache::new(10_000, EvictionPolicy::Lru, Some(b.clone()));
        for k in 0..10 {
            assert!(c.insert(k, v(100)));
            assert!(b.used() <= 250);
        }
        assert_eq!(c.stats().entries, 2);
        c.clear();
        assert_eq!(b.used(), 0);
    }
}
