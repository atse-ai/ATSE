//! Bit packing (BINARY_FORMAT §3): element j of a row occupies bits
//! [j·b, j·b + b) of the row's u32 word sequence, LSB-first, and may straddle
//! two words. Every row starts on a word boundary.

#[inline]
pub fn words_per_row(cols: usize, bits: u32) -> usize {
    (cols * bits as usize).div_ceil(32)
}

pub fn pack_row(codes: &[u8], bits: u32, out: &mut [u32]) {
    debug_assert!((1..=8).contains(&bits));
    out.fill(0);
    for (j, &c) in codes.iter().enumerate() {
        let c = c as u32 & ((1u32 << bits) - 1);
        let p = j * bits as usize;
        let (w, o) = (p / 32, (p % 32) as u32);
        out[w] |= c << o;
        if o + bits > 32 {
            out[w + 1] |= c >> (32 - o);
        }
    }
}

#[inline]
pub fn get(row: &[u32], j: usize, bits: u32) -> u32 {
    let p = j * bits as usize;
    let (w, o) = (p / 32, (p % 32) as u32);
    let mut v = row[w] >> o;
    if o + bits > 32 {
        v |= row[w + 1] << (32 - o);
    }
    v & ((1u32 << bits) - 1)
}

pub fn pack_matrix(codes: &[u8], rows: usize, cols: usize, bits: u32) -> Vec<u32> {
    let wpr = words_per_row(cols, bits);
    let mut out = vec![0u32; rows * wpr];
    for i in 0..rows {
        pack_row(&codes[i * cols..(i + 1) * cols], bits, &mut out[i * wpr..(i + 1) * wpr]);
    }
    out
}

pub fn words_to_bytes(w: &[u32], out: &mut Vec<u8>) {
    for x in w {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn u16s_to_bytes(w: &[u16], out: &mut Vec<u8>) {
    for x in w {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn bytes_to_words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

pub fn bytes_to_u16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
}
