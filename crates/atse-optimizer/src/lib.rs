//! ATSE Optimizer: choose a storage scheme per tensor under a byte budget.
//!
//! Input: for each tensor, candidate schemes with their stored size and a
//! measured error. Output: one candidate per tensor that minimizes the total
//! error with total bytes ≤ budget (a multiple-choice knapsack).
//!
//! Method: for each tensor, keep the lower convex hull of its (bytes, error)
//! points. Start every tensor at its smallest candidate, then repeatedly take
//! the hull step with the best error reduction per added byte that still fits.
//! For convex per-tensor curves this greedy is optimal up to the last step
//! (the classic Lagrangian relaxation result); unit tests check it against
//! brute force on small instances.
//!
//! The error measure is up to the caller. `atse.optimize` uses
//! `numel · rel_l2²` (squared relative error mass), a weight-space proxy with
//! no calibration data; whether it predicts model quality is measured, not
//! assumed (docs/benchmarks).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub bytes: u64,
    pub error: f64,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OptimizeError {
    #[error("tensor {0} has no candidates")]
    NoCandidates(usize),
    #[error("budget {budget} bytes is below the minimum possible size {min} bytes")]
    Infeasible { budget: u64, min: u64 },
    #[error("candidate error must be finite and >= 0 (tensor {0})")]
    BadError(usize),
}

/// Indices (into each tensor's candidate list) of the lower convex hull,
/// ordered by increasing bytes and strictly decreasing error.
fn hull(c: &[Candidate]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..c.len()).collect();
    idx.sort_by(|&a, &b| c[a].bytes.cmp(&c[b].bytes).then(c[a].error.total_cmp(&c[b].error)));
    // Pareto filter: keep points that strictly reduce error.
    let mut pareto: Vec<usize> = Vec::new();
    for i in idx {
        if pareto.last().is_none_or(|&p| c[i].error < c[p].error && c[i].bytes > c[p].bytes) {
            pareto.push(i);
        } else if let Some(&p) = pareto.last() {
            if c[i].bytes == c[p].bytes && c[i].error < c[p].error {
                *pareto.last_mut().unwrap() = i;
            }
        }
    }
    // Lower convex hull (monotone chain on the Pareto set).
    let mut h: Vec<usize> = Vec::new();
    for i in pareto {
        while h.len() >= 2 {
            let (a, b) = (h[h.len() - 2], h[h.len() - 1]);
            let cross = (c[b].bytes as f64 - c[a].bytes as f64) * (c[i].error - c[a].error)
                - (c[b].error - c[a].error) * (c[i].bytes as f64 - c[a].bytes as f64);
            if cross <= 0.0 {
                h.pop();
            } else {
                break;
            }
        }
        h.push(i);
    }
    h
}

#[derive(PartialEq)]
struct Step {
    gain: f64, // error reduction per byte
    tensor: usize,
}
impl Eq for Step {}
impl PartialOrd for Step {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Step {
    fn cmp(&self, o: &Self) -> Ordering {
        self.gain.total_cmp(&o.gain).then(o.tensor.cmp(&self.tensor))
    }
}

/// Choose one candidate per tensor minimizing Σ error subject to Σ bytes ≤ budget.
pub fn allocate(tensors: &[Vec<Candidate>], budget: u64) -> Result<Vec<usize>, OptimizeError> {
    let mut hulls = Vec::with_capacity(tensors.len());
    for (t, c) in tensors.iter().enumerate() {
        if c.is_empty() {
            return Err(OptimizeError::NoCandidates(t));
        }
        if c.iter().any(|x| !x.error.is_finite() || x.error < 0.0) {
            return Err(OptimizeError::BadError(t));
        }
        hulls.push(hull(c));
    }
    let mut pos = vec![0usize; tensors.len()];
    let mut used: u64 = hulls.iter().zip(tensors).map(|(h, c)| c[h[0]].bytes).sum();
    if used > budget {
        return Err(OptimizeError::Infeasible { budget, min: used });
    }
    let step_of = |t: usize, p: usize| -> Option<Step> {
        let h = &hulls[t];
        let (a, b) = (&tensors[t][*h.get(p)?], &tensors[t][*h.get(p + 1)?]);
        Some(Step { gain: (a.error - b.error) / (b.bytes - a.bytes) as f64, tensor: t })
    };
    let mut heap: BinaryHeap<Step> = (0..tensors.len()).filter_map(|t| step_of(t, 0)).collect();
    while let Some(Step { tensor: t, .. }) = heap.pop() {
        let h = &hulls[t];
        let extra = tensors[t][h[pos[t] + 1]].bytes - tensors[t][h[pos[t]]].bytes;
        if used + extra > budget {
            continue; // this tensor's next step no longer fits; others still may
        }
        used += extra;
        pos[t] += 1;
        if let Some(s) = step_of(t, pos[t]) {
            heap.push(s);
        }
    }
    Ok(pos.iter().zip(&hulls).map(|(&p, h)| h[p]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(bytes: u64, error: f64) -> Candidate {
        Candidate { bytes, error }
    }

    fn total(t: &[Vec<Candidate>], pick: &[usize]) -> (u64, f64) {
        pick.iter().enumerate().fold((0, 0.0), |(b, e), (i, &p)| (b + t[i][p].bytes, e + t[i][p].error))
    }

    fn brute(t: &[Vec<Candidate>], budget: u64) -> f64 {
        let mut best = f64::INFINITY;
        let mut idx = vec![0usize; t.len()];
        loop {
            let (b, e) = total(t, &idx);
            if b <= budget {
                best = best.min(e);
            }
            let mut i = 0;
            loop {
                if i == t.len() {
                    return best;
                }
                idx[i] += 1;
                if idx[i] < t[i].len() {
                    break;
                }
                idx[i] = 0;
                i += 1;
            }
        }
    }

    #[test]
    fn respects_budget_and_prefers_cheap_error_reduction() {
        // Tensor 0 gains a lot from more bytes; tensor 1 barely.
        let t = vec![vec![c(100, 10.0), c(200, 1.0)], vec![c(100, 10.0), c(200, 9.0)]];
        let pick = allocate(&t, 300).unwrap();
        assert_eq!(pick, vec![1, 0]);
        assert_eq!(allocate(&t, 200).unwrap(), vec![0, 0]);
        assert_eq!(allocate(&t, 1000).unwrap(), vec![1, 1]);
        assert!(matches!(allocate(&t, 150), Err(OptimizeError::Infeasible { .. })));
    }

    #[test]
    fn dominated_and_non_convex_points_are_skipped() {
        let t = vec![vec![c(100, 10.0), c(150, 9.9), c(200, 1.0), c(300, 2.0)]];
        let h = hull(&t[0]);
        assert_eq!(h, vec![0, 2], "150-byte point is above the hull, 300-byte point is dominated");
        assert_eq!(allocate(&t, 1000).unwrap(), vec![2]);
    }

    #[test]
    fn near_optimal_vs_brute_force() {
        let mut x = 7u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..200 {
            // Convex-ish curves like quantization: error falls ~4x per doubling of bits.
            let t: Vec<Vec<Candidate>> = (0..5)
                .map(|_| {
                    let size = 50 + rnd() % 200;
                    let sens = 1.0 + (rnd() % 100) as f64;
                    vec![c(size * 4, sens), c(size * 5, sens * 0.6), c(size * 8, sens * 0.06)]
                })
                .collect();
            let min: u64 = t.iter().map(|v| v[0].bytes).sum();
            let max: u64 = t.iter().map(|v| v[2].bytes).sum();
            let budget = min + rnd() % (max - min + 1);
            let pick = allocate(&t, budget).unwrap();
            let (b, e) = total(&t, &pick);
            assert!(b <= budget);
            let opt = brute(&t, budget);
            // Greedy on hulls is optimal up to the last item that did not fit.
            let slack = t.iter().map(|v| v[0].error).fold(0.0, f64::max);
            assert!(e <= opt + slack + 1e-9, "greedy {e} vs optimum {opt}");
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        assert_eq!(allocate(&[vec![]], 10), Err(OptimizeError::NoCandidates(0)));
        assert_eq!(allocate(&[vec![c(1, f64::NAN)]], 10), Err(OptimizeError::BadError(0)));
    }
}
