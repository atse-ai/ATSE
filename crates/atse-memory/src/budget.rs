//! Thread-safe byte budgets with RAII reservations.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Debug)]
struct Inner {
    name: String,
    limit: u64,
    used: AtomicU64,
    peak: AtomicU64,
}

/// A named byte budget (e.g. "host-cache", "vram"). Cloning shares the budget.
#[derive(Debug, Clone)]
pub struct MemoryBudget(Arc<Inner>);

/// Bytes reserved from a [`MemoryBudget`]; released on drop.
#[derive(Debug)]
pub struct Reservation {
    budget: MemoryBudget,
    bytes: u64,
}

impl MemoryBudget {
    pub fn new(name: impl Into<String>, limit: u64) -> Self {
        MemoryBudget(Arc::new(Inner { name: name.into(), limit, used: AtomicU64::new(0), peak: AtomicU64::new(0) }))
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn limit(&self) -> u64 {
        self.0.limit
    }

    pub fn used(&self) -> u64 {
        self.0.used.load(Ordering::Acquire)
    }

    pub fn available(&self) -> u64 {
        self.limit().saturating_sub(self.used())
    }

    /// Highest `used` value observed.
    pub fn peak(&self) -> u64 {
        self.0.peak.load(Ordering::Acquire)
    }

    /// Reserve `bytes` if they fit, atomically.
    pub fn try_reserve(&self, bytes: u64) -> Option<Reservation> {
        let mut cur = self.0.used.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.0.limit {
                return None;
            }
            match self.0.used.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.0.peak.fetch_max(next, Ordering::AcqRel);
                    return Some(Reservation { budget: self.clone(), bytes });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Reservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.0.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_release_peak_and_concurrency() {
        let b = MemoryBudget::new("t", 100);
        let r1 = b.try_reserve(60).unwrap();
        assert!(b.try_reserve(50).is_none());
        let r2 = b.try_reserve(40).unwrap();
        assert_eq!((b.used(), b.available()), (100, 0));
        drop(r1);
        assert_eq!(b.used(), 40);
        drop(r2);
        assert_eq!((b.used(), b.peak()), (0, 100));
        assert!(b.try_reserve(u64::MAX).is_none());

        let b = MemoryBudget::new("c", 1000);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..10_000 {
                        if let Some(r) = b.try_reserve(7) {
                            assert!(b.used() <= 1000);
                            drop(r);
                        }
                    }
                });
            }
        });
        assert_eq!(b.used(), 0);
        assert!(b.peak() <= 1000);
    }
}
