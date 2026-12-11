//! Static rANS (range Asymmetric Numeral Systems, Duda 2013) for small
//! alphabets (≤ 256 symbols), 12-bit probability precision, 32-bit state,
//! byte-wise renormalization. One self-contained stream per block.
//!
//! Stream layout: `[n_syms: u16] [(sym: u8, freq: u16) × n_syms] [state: u32] [bytes…]`
//! The frequency table is stored per block so blocks decode independently
//! (random access). Bytes are written in reverse (rANS encodes backwards)
//! and stored so the decoder reads forwards.

pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RansError {
    #[error("corrupt rANS stream: {0}")]
    Corrupt(&'static str),
}

/// Quantize counts to frequencies summing to PROB_SCALE, keeping every
/// present symbol at frequency ≥ 1.
pub fn normalize(counts: &[u64; 256]) -> [u32; 256] {
    let total: u64 = counts.iter().sum();
    let mut f = [0u32; 256];
    if total == 0 {
        return f;
    }
    let mut sum = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            f[i] = ((c as u128 * PROB_SCALE as u128 / total as u128) as u32).max(1);
            sum += f[i];
        }
    }
    // Fix rounding: adjust the most frequent symbols (largest freq first).
    let mut order: Vec<usize> = (0..256).filter(|&i| f[i] > 0).collect();
    order.sort_by(|&a, &b| f[b].cmp(&f[a]));
    let mut i = 0;
    while sum != PROB_SCALE {
        let s = order[i % order.len()];
        if sum > PROB_SCALE {
            if f[s] > 1 {
                f[s] -= 1;
                sum -= 1;
            }
        } else {
            f[s] += 1;
            sum += 1;
        }
        i += 1;
    }
    f
}

pub fn encode(symbols: &[u8], out: &mut Vec<u8>) {
    let mut counts = [0u64; 256];
    for &s in symbols {
        counts[s as usize] += 1;
    }
    let freq = normalize(&counts);
    let mut cum = [0u32; 257];
    for i in 0..256 {
        cum[i + 1] = cum[i] + freq[i];
    }
    let present: Vec<u8> = (0..=255u8).filter(|&s| freq[s as usize] > 0).collect();
    out.extend_from_slice(&(present.len() as u16).to_le_bytes());
    for &s in &present {
        out.push(s);
        out.extend_from_slice(&(freq[s as usize] as u16).to_le_bytes());
    }
    let mut state: u32 = RANS_L;
    let mut rev: Vec<u8> = Vec::with_capacity(symbols.len() / 2 + 16);
    for &s in symbols.iter().rev() {
        let (f, c) = (freq[s as usize], cum[s as usize]);
        let x_max = ((RANS_L >> PROB_BITS) << 8) * f;
        while state >= x_max {
            rev.push(state as u8);
            state >>= 8;
        }
        state = ((state / f) << PROB_BITS) + (state % f) + c;
    }
    out.extend_from_slice(&state.to_le_bytes());
    out.extend(rev.iter().rev());
}

/// Decode exactly `out.len()` symbols from `buf`; returns bytes consumed.
pub fn decode(buf: &[u8], out: &mut [u8]) -> Result<usize, RansError> {
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> Result<&[u8], RansError> {
        let s = buf.get(*p..*p + n).ok_or(RansError::Corrupt("truncated"))?;
        *p += n;
        Ok(s)
    };
    let n_syms = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap()) as usize;
    if n_syms == 0 && !out.is_empty() || n_syms > 256 {
        return Err(RansError::Corrupt("bad symbol count"));
    }
    let mut freq = [0u32; 256];
    for _ in 0..n_syms {
        let t = take(&mut p, 3)?;
        freq[t[0] as usize] = u16::from_le_bytes([t[1], t[2]]) as u32;
    }
    if n_syms > 0 && freq.iter().sum::<u32>() != PROB_SCALE {
        return Err(RansError::Corrupt("frequencies do not sum to scale"));
    }
    let mut cum = [0u32; 257];
    let mut slot = vec![0u8; PROB_SCALE as usize];
    for i in 0..256 {
        cum[i + 1] = cum[i] + freq[i];
        for x in cum[i]..cum[i + 1] {
            slot[x as usize] = i as u8;
        }
    }
    let mut state = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap());
    let mask = PROB_SCALE - 1;
    for o in out.iter_mut() {
        let x = state & mask;
        let s = slot[x as usize];
        *o = s;
        state = freq[s as usize] * (state >> PROB_BITS) + x - cum[s as usize];
        while state < RANS_L {
            let b = *buf.get(p).ok_or(RansError::Corrupt("truncated payload"))?;
            state = (state << 8) | b as u32;
            p += 1;
        }
    }
    if state != RANS_L {
        return Err(RansError::Corrupt("final state mismatch"));
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(sym: &[u8]) -> usize {
        let mut enc = Vec::new();
        encode(sym, &mut enc);
        let mut dec = vec![0u8; sym.len()];
        let used = decode(&enc, &mut dec).unwrap();
        assert_eq!(used, enc.len());
        assert_eq!(dec, sym);
        enc.len()
    }

    #[test]
    fn roundtrips_and_compresses_skewed_data() {
        let mut x = 1u32;
        let skewed: Vec<u8> = (0..100_000)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = x >> 24;
                if r < 200 { 120 } else if r < 240 { 121 } else { (r & 7) as u8 + 100 }
            })
            .collect();
        let n = roundtrip(&skewed);
        assert!(n < skewed.len() / 4, "{n} bytes");
        roundtrip(&[]);
        roundtrip(&[7]);
        roundtrip(&vec![9u8; 5000]);
        let all: Vec<u8> = (0..=255).cycle().take(70_000).collect();
        roundtrip(&all);
    }

    #[test]
    fn detects_corruption() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 7) as u8).collect();
        let mut enc = Vec::new();
        encode(&data, &mut enc);
        let mut dec = vec![0u8; data.len()];
        assert!(decode(&enc[..enc.len() - 5], &mut dec).is_err());
        let mut bad = enc.clone();
        let last = bad.len() - 3;
        bad[last] ^= 0x55;
        let r = decode(&bad, &mut dec);
        assert!(r.is_err() || dec != data, "corruption must not silently reproduce data");
    }
}
