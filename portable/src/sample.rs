//! Token sampling on the CPU: greedy, or temperature with top-k / top-p / min-p.

#[derive(Debug, Clone)]
pub struct Sampling {
    /// <= 0: greedy.
    pub temperature: f32,
    /// 0: no limit.
    pub top_k: usize,
    /// 1: no limit.
    pub top_p: f32,
    /// 0: no limit.
    pub min_p: f32,
    pub seed: u64,
}

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1 }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

/// xorshift64*: uniform in [0, 1).
pub fn next_rand(state: &mut u64) -> f64 {
    let mut x = (*state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

pub fn sample(logits: &[f32], s: &Sampling, rng: &mut u64) -> u32 {
    if s.is_greedy() {
        return argmax(logits);
    }
    let mut cand: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
    let k = if s.top_k == 0 { cand.len() } else { s.top_k.min(cand.len()) };
    if k < cand.len() {
        cand.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        cand.truncate(k);
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mx = cand[0].0;
    let mut probs: Vec<f64> = cand.iter().map(|&(v, _)| (((v - mx) / s.temperature) as f64).exp()).collect();
    let sum: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    // min-p relative to the most likely token, then the top-p nucleus (always keeps the first)
    let floor = s.min_p as f64 * probs[0];
    let mut keep = 0;
    let mut cum = 0.0;
    for &p in &probs {
        if keep > 0 && (p < floor || cum >= s.top_p as f64) {
            break;
        }
        cum += p;
        keep += 1;
    }
    let total: f64 = probs[..keep].iter().sum();
    let mut r = next_rand(rng) * total;
    for i in 0..keep {
        r -= probs[i];
        if r <= 0.0 {
            return cand[i].1;
        }
    }
    cand[keep - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_nucleus() {
        let l = [0.0, 3.0, 1.0, 2.9];
        assert_eq!(sample(&l, &Sampling::greedy(), &mut 1), 1);
        // top-p small: only the most likely token survives
        let s = Sampling { temperature: 1.0, top_k: 0, top_p: 0.01, min_p: 0.0, seed: 7 };
        let mut rng = 7;
        assert!((0..50).all(|_| sample(&l, &s, &mut rng) == 1));
        // top-k 2: only tokens 1 and 3
        let s = Sampling { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: 7 };
        let got: std::collections::HashSet<u32> = (0..200).map(|_| sample(&l, &s, &mut rng)).collect();
        assert_eq!(got, [1, 3].into_iter().collect());
    }
}
