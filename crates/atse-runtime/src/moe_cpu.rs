//! X5 (2026-12-14): cold MoE experts kept in system RAM and run by the CPU (GPU/RAM expert split).
//!
//! An expert's three NRA matrices (b3 / b4, SSF or SSF-G) stay in the engine's device layout (codes, then the 4-bit
//! group modifiers; aux = r[n], c[k], the 2^bits levels, 16 modifier values; see `nra_device_fields`). The product
//! follows the GPU q8 kernels (kernels/nra.cu `q8_body_b3` / `k_moe_*`): x * c quantized to int8 per 32-block, the
//! levels to int8 (phi8 = rn(phi / tphi), tphi = max|phi| / 127), int32 block sums, an f32 factor per block (x scale
//! times the group modifier), times r_i * tphi.
//!
//! Activations are stored per 32-block in the order the AVX2 code decoder produces (`perm`), so a block needs no
//! shuffle of the codes: b3 = four 8-code windows shifted per 32-bit lane and packed, b4 = low / high nibbles.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// One matrix of a host expert.
pub struct HostNra {
    words: Vec<u32>,
    aux: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    ssfg: bool,
    group: usize,
    wpr: usize,
    mpr: usize,
    lv8: [i8; 16],
    tphi: f32,
    /// the original device fields, for staging uploads (prefill on the GPU)
    pub kind: u8,
}

impl HostNra {
    /// From the device fields of `nra_device_fields` (words, aux bytes). b3 / b4, SSF (1) / SSF-G (2), k % 32 == 0.
    pub fn new(words: &[u8], aux: &[u8], n: usize, k: usize, kind: u8, bits: u8, group: usize) -> Result<HostNra, String> {
        if !(bits == 3 || bits == 4) || !(kind == 1 || kind == 2) || k % 32 != 0 || (kind == 2 && (group == 0 || group % 32 != 0)) {
            return Err(format!("host expert: b3 / b4 SSF / SSFG with k % 32 == 0 only (kind {kind}, bits {bits}, k {k})"));
        }
        let wpr = k * bits as usize / 32;
        let mpr = if kind == 2 { ((k / group) * 4).div_ceil(32) } else { 0 };
        let words: Vec<u32> = words.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let aux: Vec<f32> = aux.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let lv = 1usize << bits;
        if words.len() != n * (wpr + mpr) || aux.len() != n + k + lv + if kind == 2 { 16 } else { 0 } {
            return Err(format!("host expert: field sizes do not match [{n}, {k}] b{bits}"));
        }
        let levels = &aux[n + k..n + k + lv];
        let tmax = levels.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let tphi = tmax / 127.0;
        let mut lv8 = [0i8; 16];
        for (d, &v) in lv8.iter_mut().zip(levels) {
            *d = if tphi > 0.0 { (v / tphi).round_ties_even() as i8 } else { 0 };
        }
        Ok(HostNra { words, aux, n, k, bits, ssfg: kind == 2, group, wpr, mpr, lv8, tphi, kind })
    }

    pub fn bytes(&self) -> usize {
        self.words.len() * 4 + self.aux.len() * 4
    }

    pub fn group_size(&self) -> usize {
        self.group
    }

    /// Device-layout words / aux bytes (staging uploads).
    pub fn words_bytes(&self) -> &[u8] {
        // SAFETY: u32 slice reinterpreted as its bytes (little-endian host, as the device layout)
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.words.len() * 4) }
    }

    pub fn aux_bytes(&self) -> &[u8] {
        // SAFETY: f32 slice reinterpreted as its bytes
        unsafe { std::slice::from_raw_parts(self.aux.as_ptr().cast(), self.aux.len() * 4) }
    }

    fn c(&self) -> &[f32] {
        &self.aux[self.n..self.n + self.k]
    }

    fn modv(&self, e: usize) -> f32 {
        self.aux[self.n + self.k + (1 << self.bits) + e]
    }

    /// x (k values) times c, quantized per 32-block in this matrix's decode order.
    fn quant(&self, x: &[f32], q: &mut [i8], s: &mut [f32]) {
        quant_perm(x, Some(self.c()), self.bits, q, s);
    }

    /// y[i - r0] for rows r0..r1 with the quantized input (q, s).
    fn rows(&self, r0: usize, r1: usize, q: &[i8], s: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if simd() {
            // SAFETY: AVX2 + FMA checked at run time (simd()).
            unsafe { rows_avx2(self, r0, r1, q, s, y) };
            return;
        }
        rows_scalar(self, r0, r1, q, s, y);
    }

    /// Rows r0..r1 for up to TILE tokens at once (each weight block decoded once per tile): y[j * (r1 - r0) + i - r0]
    /// for token j of `xs` (quantized inputs).
    fn rows_tile(&self, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
        debug_assert!(xs.len() <= TILE);
        #[cfg(target_arch = "x86_64")]
        if vnni512() && (self.k / 32) % 2 == 0 && (!self.ssfg || self.group % 64 == 0) {
            // SAFETY: AVX-512 F / BW / VNNI checked at run time.
            unsafe { rows_tile_vnni512(self, r0, r1, xs, y) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if simd() {
            // SAFETY: AVX2 + FMA checked at run time (simd()).
            unsafe { rows_tile_avx2(self, r0, r1, xs, y) };
            return;
        }
        let w = r1 - r0;
        for (j, (q, s)) in xs.iter().enumerate() {
            rows_scalar(self, r0, r1, q, s, &mut y[j * w..(j + 1) * w]);
        }
    }

    #[inline]
    fn gfac(&self, i: usize, b: usize) -> f32 {
        if self.ssfg {
            let gi = b * 32 / self.group;
            let mods = &self.words[self.n * self.wpr + i * self.mpr..];
            self.modv(((mods[gi / 8] >> (4 * (gi % 8))) & 15) as usize)
        } else {
            1.0
        }
    }

    #[inline]
    fn block_factor(&self, i: usize, b: usize, s: &[f32]) -> f32 {
        if self.ssfg {
            let gi = b * 32 / self.group;
            let mods = &self.words[self.n * self.wpr + i * self.mpr..];
            let e = (mods[gi / 8] >> (4 * (gi % 8))) & 15;
            self.modv(e as usize) * s[b]
        } else {
            s[b]
        }
    }
}

/// One routed expert in RAM.
pub struct HostExpert {
    pub g: HostNra,
    pub u: HostNra,
    pub d: HostNra,
}

impl HostExpert {
    pub fn bytes(&self) -> usize {
        self.g.bytes() + self.u.bytes() + self.d.bytes()
    }
}

/// Code index at decode position p of a 32-block.
fn perm(bits: u8, p: usize) -> usize {
    if bits == 4 {
        if p < 16 { 2 * p } else { 2 * (p - 16) + 1 }
    } else {
        let (l, q) = (p / 16, p % 16);
        8 * (q / 4) + 4 * l + q % 4
    }
}

fn perm_table(bits: u8) -> &'static [u8; 32] {
    static P3: OnceLock<[u8; 32]> = OnceLock::new();
    static P4: OnceLock<[u8; 32]> = OnceLock::new();
    let f = |b| {
        let mut t = [0u8; 32];
        for (p, v) in t.iter_mut().enumerate() {
            *v = perm(b, p) as u8;
        }
        t
    };
    if bits == 4 { P4.get_or_init(|| f(4)) } else { P3.get_or_init(|| f(3)) }
}

/// v = x (* c) per 32-block: s = max|v| / 127, q[p] = rn(v[perm(p)] / s).
fn quant_perm(x: &[f32], c: Option<&[f32]>, bits: u8, q: &mut [i8], s: &mut [f32]) {
    let pt = perm_table(bits);
    let mut v = [0f32; 32];
    for b in 0..x.len() / 32 {
        for (j, vj) in v.iter_mut().enumerate() {
            let col = b * 32 + j;
            *vj = x[col] * c.map_or(1.0, |c| c[col]);
        }
        let amax = v.iter().fold(0f32, |m, &a| m.max(a.abs()));
        let sc = amax / 127.0;
        s[b] = sc;
        for p in 0..32 {
            q[b * 32 + p] = if sc > 0.0 { (v[pt[p] as usize] / sc).round_ties_even() as i8 } else { 0 };
        }
    }
}

fn rows_scalar(m: &HostNra, r0: usize, r1: usize, q: &[i8], s: &[f32], y: &mut [f32]) {
    let pt = perm_table(m.bits);
    let b = m.bits as usize;
    let wpb = b; // words per 32-block (3 or 4)
    for i in r0..r1 {
        let row = &m.words[i * m.wpr..(i + 1) * m.wpr];
        let mut acc = 0f32;
        for blk in 0..m.k / 32 {
            let w = &row[blk * wpb..blk * wpb + wpb];
            let mut v: u128 = 0;
            for (t, &x) in w.iter().enumerate() {
                v |= (x as u128) << (32 * t);
            }
            let mut isum = 0i32;
            for p in 0..32 {
                let code = ((v >> (b * pt[p] as usize)) & ((1 << b) - 1)) as usize;
                isum += m.lv8[code] as i32 * q[blk * 32 + p] as i32;
            }
            acc += m.block_factor(i, blk, s) * isum as f32;
        }
        y[i - r0] = m.aux[i] * m.tphi * acc;
    }
}

#[cfg(target_arch = "x86_64")]
fn simd() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("ATSE_MOE_CPU_SCALAR").map_or(true, |v| v != "1")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2(m: &HostNra, r0: usize, r1: usize, q: &[i8], s: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut lt = [0i8; 32];
    lt[..16].copy_from_slice(&m.lv8);
    lt[16..].copy_from_slice(&m.lv8);
    let tbl = _mm256_loadu_si256(lt.as_ptr().cast());
    let sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    let m7 = _mm256_set1_epi32(7);
    let m15 = _mm_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let kb = m.k / 32;
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mut acc = _mm256_setzero_ps();
        for blk in 0..kb {
            let codes = if m.bits == 3 {
                let w = row.add(blk * 3);
                let (w0, w1, w2) = (*w, *w.add(1), *w.add(2));
                let a = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0 as i32), sh), m7);
                let b = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w0 >> 24) | (w1 << 8)) as i32), sh), m7);
                let c = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w1 >> 16) | (w2 << 16)) as i32), sh), m7);
                let d = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((w2 >> 8) as i32), sh), m7);
                _mm256_packus_epi16(_mm256_packus_epi32(a, b), _mm256_packus_epi32(c, d))
            } else {
                let v = _mm_loadu_si128(row.add(blk * 4).cast());
                let lo = _mm_and_si128(v, m15);
                let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m15);
                _mm256_set_m128i(hi, lo)
            };
            let lv = _mm256_shuffle_epi8(tbl, codes);
            let xv = _mm256_loadu_si256(q.as_ptr().add(blk * 32).cast());
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(lv, lv), _mm256_sign_epi8(xv, lv));
            let p32 = _mm256_madd_epi16(p16, ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(m.block_factor(i, blk, s)), acc);
        }
        let h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        y[i - r0] = m.aux[i] * m.tphi * _mm_cvtss_f32(h);
    }
}

/// Tokens per multi-token row tile.
const TILE: usize = 8;

#[cfg(target_arch = "x86_64")]
fn vnni512() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| {
        simd() && std::env::var("ATSE_MOE_CPU_AVX512").map_or(true, |v| v != "0")
            && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vbmi")
    })
}

/// vpermb byte indices and vpmultishiftqb bit offsets that unpack two b3 blocks (24 bytes) into 64 codes in decode
/// order: each output qword takes the 8 bytes from the lowest byte its 8 codes touch.
fn b3_vbmi_tables() -> &'static ([u8; 64], [u8; 64]) {
    static T: OnceLock<([u8; 64], [u8; 64])> = OnceLock::new();
    T.get_or_init(|| {
        let (mut idx, mut shf) = ([0u8; 64], [0u8; 64]);
        for q in 0..8 {
            let (blk, qq) = (q / 4, q % 4);
            let codes: Vec<usize> = (qq * 8..qq * 8 + 8).map(|p| perm(3, p)).collect();
            let base = 3 * codes.iter().min().unwrap() / 8;
            for b in 0..8 {
                idx[q * 8 + b] = (blk * 12 + base + b).min(23) as u8;
                let sh = 3 * codes[b] - 8 * base;
                assert!(sh + 3 <= 64 && blk * 12 + base + (sh + 2) / 8 <= 23);
                shf[q * 8 + b] = sh as u8;
            }
        }
        (idx, shf)
    })
}

/// 32 codes of one b3 block (3 words) in decode order (see `perm`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn b3_codes(wp: *const u32) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    let m7 = _mm256_set1_epi32(7);
    let (w0, w1, w2) = (*wp, *wp.add(1), *wp.add(2));
    let a = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0 as i32), sh), m7);
    let b = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w0 >> 24) | (w1 << 8)) as i32), sh), m7);
    let c = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w1 >> 16) | (w2 << 16)) as i32), sh), m7);
    let d = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((w2 >> 8) as i32), sh), m7);
    _mm256_packus_epi16(_mm256_packus_epi32(a, b), _mm256_packus_epi32(c, d))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn b4_codes(wp: *const u32) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let m15 = _mm_set1_epi8(15);
    let v = _mm_loadu_si128(wp.cast());
    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m15), _mm_and_si128(v, m15))
}

/// AVX-512 VNNI rows for up to TILE tokens: two 32-blocks per 512-bit step (vpdpbusd on |level| and the
/// sign-adjusted activations), the activation scales pre-broadcast per block pair, the group modifier once per group.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,avx2,fma")]
unsafe fn rows_tile_vnni512(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let nt = xs.len();
    let kb = m.k / 32;
    let np = kb / 2;
    // per token: [pair][16] scales (8 lanes block 2p, 8 lanes block 2p+1)
    let mut sv = vec![0f32; nt * np * 16];
    for (j, (_, s)) in xs.iter().enumerate() {
        for p in 0..np {
            let d = &mut sv[(j * np + p) * 16..(j * np + p + 1) * 16];
            d[..8].fill(s[2 * p]);
            d[8..].fill(s[2 * p + 1]);
        }
    }
    let mut lt = [0i8; 64];
    for c in 0..4 {
        lt[c * 16..c * 16 + 16].copy_from_slice(&m.lv8);
    }
    let tbl = _mm512_loadu_si512(lt.as_ptr().cast());
    let zero = _mm512_setzero_si512();
    let (ti, ts) = b3_vbmi_tables();
    let (vidx, vshf) = (_mm512_loadu_si512(ti.as_ptr().cast()), _mm512_loadu_si512(ts.as_ptr().cast()));
    let m7 = _mm512_set1_epi8(7);
    let gp = if m.ssfg { m.group / 64 } else { np }; // block pairs per group
    let ng = np / gp;
    let w = r1 - r0;
    let wpb = m.bits as usize; // words per block
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mods = m.words.as_ptr().add(m.n * m.wpr + i * m.mpr);
        let mut acc = [_mm512_setzero_ps(); TILE];
        for g in 0..ng {
            let mut ag = [_mm512_setzero_ps(); TILE];
            for p in g * gp..(g + 1) * gp {
                let codes = if m.bits == 3 {
                    let raw = _mm512_maskz_loadu_epi8(0xFF_FFFF, row.add(2 * p * 3).cast());
                    _mm512_and_si512(_mm512_multishift_epi64_epi8(vshf, _mm512_permutexvar_epi8(vidx, raw)), m7)
                } else {
                    let (c0, c1) = (b4_codes(row.add(2 * p * wpb)), b4_codes(row.add((2 * p + 1) * wpb)));
                    _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1)
                };
                let lv = _mm512_shuffle_epi8(tbl, codes);
                let alv = _mm512_abs_epi8(lv);
                let neg = _mm512_movepi8_mask(lv);
                for j in 0..nt {
                    let xv = _mm512_loadu_si512(xs.get_unchecked(j).0.as_ptr().add(p * 64).cast());
                    let sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                    let d = _mm512_dpbusd_epi32(zero, alv, sx);
                    let sc = _mm512_loadu_ps(sv.as_ptr().add((j * np + p) * 16));
                    ag[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sc, ag[j]);
                }
            }
            let gm = if m.ssfg { m.modv(((*mods.add(g / 8) >> (4 * (g % 8))) & 15) as usize) } else { 1.0 };
            let gv = _mm512_set1_ps(gm);
            for j in 0..nt {
                acc[j] = _mm512_fmadd_ps(ag[j], gv, acc[j]);
            }
        }
        let f = m.aux[i] * m.tphi;
        for j in 0..nt {
            y[j * w + i - r0] = f * _mm512_reduce_add_ps(acc[j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_tile_avx2(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let nt = xs.len();
    let mut lt = [0i8; 32];
    lt[..16].copy_from_slice(&m.lv8);
    lt[16..].copy_from_slice(&m.lv8);
    let tbl = _mm256_loadu_si256(lt.as_ptr().cast());
    let sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    let m7 = _mm256_set1_epi32(7);
    let m15 = _mm_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let kb = m.k / 32;
    let w = r1 - r0;
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mut acc = [_mm256_setzero_ps(); TILE];
        for blk in 0..kb {
            let codes = if m.bits == 3 {
                let wp = row.add(blk * 3);
                let (w0, w1, w2) = (*wp, *wp.add(1), *wp.add(2));
                let a = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0 as i32), sh), m7);
                let b = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w0 >> 24) | (w1 << 8)) as i32), sh), m7);
                let c = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(((w1 >> 16) | (w2 << 16)) as i32), sh), m7);
                let d = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((w2 >> 8) as i32), sh), m7);
                _mm256_packus_epi16(_mm256_packus_epi32(a, b), _mm256_packus_epi32(c, d))
            } else {
                let v = _mm_loadu_si128(row.add(blk * 4).cast());
                _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m15), _mm_and_si128(v, m15))
            };
            let lv = _mm256_shuffle_epi8(tbl, codes);
            let alv = _mm256_sign_epi8(lv, lv);
            let g = m.gfac(i, blk);
            for (j, (q, s)) in xs.iter().enumerate() {
                let xv = _mm256_loadu_si256(q.as_ptr().add(blk * 32).cast());
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(alv, _mm256_sign_epi8(xv, lv)), ones);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(g * *s.get_unchecked(blk)), acc[j]);
            }
        }
        let f = m.aux[i] * m.tphi;
        for (j, a) in acc.iter().enumerate().take(nt) {
            let h = _mm_add_ps(_mm256_castps256_ps128(*a), _mm256_extractf128_ps(*a, 1));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
            y[j * w + i - r0] = f * _mm_cvtss_f32(h);
        }
    }
}

// ---------------------------------------------------------------------------------------------- thread pool

type JobFn = dyn Fn(usize) + Sync;

#[derive(Clone, Copy)]
struct JobPtr(*const JobFn);
// SAFETY: the pointee is Sync and outlives every task of its epoch (Pool::run waits for all of them).
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

struct Shared {
    /// (epoch << 32) | next task index
    slot: AtomicU64,
    epoch: AtomicU64,
    done: AtomicUsize,
    job: Mutex<(u64, Option<JobPtr>, usize, bool)>,
    cv: Condvar,
    spin: std::time::Duration,
}

/// Persistent workers for the per-layer expert work (thread spawns per call would cost more than the work).
pub struct Pool {
    sh: Arc<Shared>,
    workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// one caller at a time
    lock: Mutex<()>,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let spin_us = std::env::var("ATSE_MOE_CPU_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(2000u64);
        let sh = Arc::new(Shared {
            slot: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: Mutex::new((0, None, 0, false)),
            cv: Condvar::new(),
            spin: std::time::Duration::from_micros(spin_us),
        });
        let workers = threads.saturating_sub(1);
        let handles = (0..workers)
            .map(|_| {
                let sh = sh.clone();
                std::thread::Builder::new().name("atse-moe-cpu".into()).spawn(move || worker(sh)).expect("moe cpu worker")
            })
            .collect();
        Pool { sh, workers, handles, lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// f(0..n) on the workers and the calling thread; returns when every task has finished.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.workers == 0 || n == 1 {
            (0..n).for_each(f);
            return;
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &self.sh;
        // SAFETY: lifetime erased; every task of this epoch completes before run returns (done == n below).
        let ptr = JobPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const JobFn>(f as *const (dyn Fn(usize) + Sync + '_))
        });
        let ep;
        {
            let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
            ep = (j.0 + 1) & 0xffff_ffff;
            *j = (ep, Some(ptr), n, false);
            sh.done.store(0, Ordering::Relaxed);
            sh.slot.store(ep << 32, Ordering::Release);
            sh.epoch.store(ep, Ordering::Release);
        }
        sh.cv.notify_all();
        take_tasks(sh, ep, n, ptr);
        while sh.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
    }
}

fn take_tasks(sh: &Shared, ep: u64, n: usize, f: JobPtr) {
    loop {
        let v = sh.slot.load(Ordering::Acquire);
        if v >> 32 != ep || (v & 0xffff_ffff) as usize >= n {
            return;
        }
        if sh.slot.compare_exchange_weak(v, v + 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            // SAFETY: task (v & mask) of epoch ep is claimed by this thread only; the job lives until done == n.
            unsafe { (*f.0)((v & 0xffff_ffff) as usize) };
            sh.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn worker(sh: Arc<Shared>) {
    let mut seen = 0u64;
    loop {
        let t0 = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            if sh.epoch.load(Ordering::Acquire) != seen {
                break;
            }
            spins += 1;
            if spins % 256 != 0 || t0.elapsed() < sh.spin {
                std::hint::spin_loop();
                continue;
            }
            let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
            while j.0 == seen && !j.3 {
                j = sh.cv.wait(j).unwrap_or_else(|e| e.into_inner());
            }
            if j.3 {
                return;
            }
            break;
        }
        let (ep, f, n, stop) = *sh.job.lock().unwrap_or_else(|e| e.into_inner());
        if stop {
            return;
        }
        seen = ep;
        if let Some(f) = f {
            take_tasks(&sh, ep, n, f);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut j = self.sh.job.lock().unwrap_or_else(|e| e.into_inner());
            j.3 = true;
            self.sh.epoch.store(u64::MAX, Ordering::Release);
        }
        self.sh.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// The process-wide expert pool: ATSE_MOE_CPU_THREADS, default the physical cores (logical / 2) minus one for the
/// GPU driver thread, at least 1.
pub fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |v| v.get());
        let def = (logical / 2).saturating_sub(1).max(1);
        let n = std::env::var("ATSE_MOE_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(def).max(1);
        Pool::new(n)
    })
}

/// X5: what the CPU expert kernels use on this machine: (name, value) pairs for `atse-local doctor`.
pub fn cpu_info() -> Vec<(&'static str, String)> {
    let logical = std::thread::available_parallelism().map_or(0, |v| v.get());
    let mut v = vec![("logical_cpus", logical.to_string())];
    #[cfg(target_arch = "x86_64")]
    {
        v.push(("avx2", is_x86_feature_detected!("avx2").to_string()));
        v.push(("fma", is_x86_feature_detected!("fma").to_string()));
        v.push(("avx512f", is_x86_feature_detected!("avx512f").to_string()));
        v.push(("avx512vnni", is_x86_feature_detected!("avx512vnni").to_string()));
        v.push(("expert_kernel", if simd() { "avx2" } else { "scalar" }.to_string()));
    }
    #[cfg(not(target_arch = "x86_64"))]
    v.push(("expert_kernel", "scalar".to_string()));
    let def = (logical / 2).saturating_sub(1).max(1);
    let n = std::env::var("ATSE_MOE_CPU_THREADS").ok().and_then(|x| x.parse().ok()).unwrap_or(def).max(1);
    v.push(("expert_threads", n.to_string()));
    v
}

// ---------------------------------------------------------------------------------------------- expert step

struct SyncPtr(*mut f32);
// SAFETY: tasks write disjoint ranges.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// Rows per gate / up task and per down task.
const GU_ROWS: usize = 64;
const DN_ROWS: usize = 64;

/// out[t][h] = sum over `slots` (token, expert, routing weight) of w * down(silu(gate x) * up x). out is overwritten
/// (zero for tokens without a slot). x: [t][h]. Slots are grouped by expert, so a prompt step decodes each weight
/// block once per TILE tokens routed to that expert.
pub fn experts(pool: &Pool, x: &[f32], h: usize, inter: usize, t: usize, slots: &[(usize, &HostExpert, f32)], out: &mut [f32]) {
    out[..t * h].fill(0.0);
    if slots.is_empty() {
        return;
    }
    let ns = slots.len();
    // groups of slots by expert (address), each split in tiles of <= TILE slots
    let mut order: Vec<usize> = (0..ns).collect();
    order.sort_by_key(|&s| (slots[s].1 as *const HostExpert as usize, s));
    let mut tiles: Vec<&[usize]> = Vec::new();
    {
        let mut a = 0;
        while a < ns {
            let e = slots[order[a]].1 as *const HostExpert;
            let mut b = a;
            while b < ns && b - a < TILE && std::ptr::eq(slots[order[b]].1, e) {
                b += 1;
            }
            tiles.push(&order[a..b]);
            a = b;
        }
    }
    let ph0 = std::time::Instant::now();
    // phase 1: x * c quantized per (slot, part) -> xq[slot][part]
    let kb = h / 32;
    let mut xq = vec![0i8; ns * 2 * h];
    let mut xsc = vec![0f32; ns * 2 * kb];
    {
        let (qp, sp) = (SyncPtr(xq.as_mut_ptr().cast()), SyncPtr(xsc.as_mut_ptr()));
        let (qp, sp) = (&qp, &sp);
        pool.run(ns * 2, &|task| {
            let (s, part) = (task / 2, task % 2);
            let (tok, ex, _) = slots[s];
            let m = if part == 0 { &ex.g } else { &ex.u };
            // SAFETY: disjoint (slot, part) ranges
            let q = unsafe { std::slice::from_raw_parts_mut((qp.0 as *mut i8).add(task * h), h) };
            let sc = unsafe { std::slice::from_raw_parts_mut(sp.0.add(task * kb), kb) };
            m.quant(&x[tok * h..(tok + 1) * h], q, sc);
        });
    }
    let ph1 = std::time::Instant::now();
    // phase 2: gate / up rows per (tile, part, row chunk) -> gu[slot][part][inter]
    let mut gu = vec![0f32; ns * 2 * inter];
    let gch = inter.div_ceil(GU_ROWS);
    {
        let gp = SyncPtr(gu.as_mut_ptr());
        let (gp, xq, xsc, tiles) = (&gp, &xq, &xsc, &tiles);
        pool.run(tiles.len() * 2 * gch, &|task| {
            let (ti, rest) = (task / (2 * gch), task % (2 * gch));
            let (part, ch) = (rest / gch, rest % gch);
            let tile = tiles[ti];
            let ex = slots[tile[0]].1;
            let m = if part == 0 { &ex.g } else { &ex.u };
            let xs: Vec<(&[i8], &[f32])> = tile.iter()
                .map(|&s| (&xq[(s * 2 + part) * h..(s * 2 + part + 1) * h], &xsc[(s * 2 + part) * kb..(s * 2 + part + 1) * kb]))
                .collect();
            let (r0, r1) = (ch * GU_ROWS, ((ch + 1) * GU_ROWS).min(inter));
            let mut y = [0f32; TILE * GU_ROWS];
            m.rows_tile(r0, r1, &xs, &mut y);
            for (j, &s) in tile.iter().enumerate() {
                // SAFETY: disjoint rows [r0, r1) of (slot, part)
                let dst = unsafe { std::slice::from_raw_parts_mut(gp.0.add((s * 2 + part) * inter + r0), r1 - r0) };
                dst.copy_from_slice(&y[j * (r1 - r0)..(j + 1) * (r1 - r0)]);
            }
        });
    }
    let ph2 = std::time::Instant::now();
    // phase 3: a = silu(g) u w, quantized for the down matrix -> aq[slot]
    let ib = inter / 32;
    let mut aq = vec![0i8; ns * inter];
    let mut asc = vec![0f32; ns * ib];
    {
        let (qp, sp) = (SyncPtr(aq.as_mut_ptr().cast()), SyncPtr(asc.as_mut_ptr()));
        let (qp, sp, gu) = (&qp, &sp, &gu);
        pool.run(ns, &|s| {
            let (_, ex, w) = slots[s];
            let g = &gu[s * 2 * inter..s * 2 * inter + inter];
            let u = &gu[s * 2 * inter + inter..(s + 1) * 2 * inter];
            let a: Vec<f32> = (0..inter).map(|j| g[j] / (1.0 + (-g[j]).exp()) * u[j] * w).collect();
            // SAFETY: disjoint slot ranges
            let q = unsafe { std::slice::from_raw_parts_mut((qp.0 as *mut i8).add(s * inter), inter) };
            let sc = unsafe { std::slice::from_raw_parts_mut(sp.0.add(s * ib), ib) };
            quant_perm(&a, Some(ex.d.c()), ex.d.bits, q, sc);
        });
    }
    let ph3 = std::time::Instant::now();
    // phase 4: down rows per row chunk, every tile; summed into out[token]
    let dch = h.div_ceil(DN_ROWS);
    let op = SyncPtr(out.as_mut_ptr());
    let (op, aq, asc, tiles) = (&op, &aq, &asc, &tiles);
    pool.run(dch, &|ch| {
        let (r0, r1) = (ch * DN_ROWS, ((ch + 1) * DN_ROWS).min(h));
        let w = r1 - r0;
        let mut y = [0f32; TILE * DN_ROWS];
        for tile in tiles.iter() {
            let ex = slots[tile[0]].1;
            let xs: Vec<(&[i8], &[f32])> = tile.iter()
                .map(|&s| (&aq[s * inter..(s + 1) * inter], &asc[s * ib..(s + 1) * ib]))
                .collect();
            ex.d.rows_tile(r0, r1, &xs, &mut y);
            for (j, &s) in tile.iter().enumerate() {
                let tok = slots[s].0;
                // SAFETY: rows [r0, r1) belong to this task only
                let dst = unsafe { std::slice::from_raw_parts_mut(op.0.add(tok * h + r0), w) };
                for (o, v) in dst.iter_mut().zip(&y[j * w..(j + 1) * w]) {
                    *o += v;
                }
            }
        }
    });    if std::env::var("ATSE_MOE_CPU_PHASES").is_ok() {
        let e = ph3.elapsed().as_secs_f64() * 1e3;
        eprintln!("phases ms: quant {:.2} gu {:.2} act {:.2} down {e:.2}", (ph1 - ph0).as_secs_f64() * 1e3,
                  (ph2 - ph1).as_secs_f64() * 1e3, (ph3 - ph2).as_secs_f64() * 1e3);
    }
}

// these tests encode their matrices with the NRA encoder, which is not part of the public repository
#[cfg(all(test, any()))]
mod tests {
    use super::*;
    use atse_nra::fit::{fit_ssf, FitOptions};

    fn matrix(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n * k)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
            })
            .collect()
    }

    fn host(n: usize, k: usize, bits: u8, group: Option<usize>, seed: u64) -> (HostNra, atse_nra::NraTensor) {
        let w = matrix(n, k, seed);
        let t = fit_ssf(&w, n, k, bits, 1, group, &FitOptions::default()).unwrap();
        let (wd, ad) = crate::nra_device_fields(&t).unwrap();
        let kind = if group.is_some() { 2 } else { 1 };
        (HostNra::new(&wd, &ad, n, k, kind, bits, group.unwrap_or(0)).unwrap(), t)
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    #[test]
    fn rows_match_reference_and_scalar() {
        for (bits, group) in [(3u8, Some(128usize)), (4, Some(128)), (3, None), (4, None)] {
            let (n, k) = (96, 512);
            let (m, t) = host(n, k, bits, group, bits as u64 * 7 + group.is_some() as u64);
            let x = matrix(1, k, 99);
            let mut yref = vec![0f32; n];
            atse_nra::arith::matvec(&t, &x, &mut yref, 1).unwrap();
            let mut q = vec![0i8; k];
            let mut s = vec![0f32; k / 32];
            m.quant(&x, &mut q, &mut s);
            let mut ys = vec![0f32; n];
            rows_scalar(&m, 0, n, &q, &s, &mut ys);
            let mut yv = vec![0f32; n];
            m.rows(0, n, &q, &s, &mut yv);
            let (es, ev) = (rel(&ys, &yref), rel(&yv, &ys));
            eprintln!("b{bits} g{group:?}: scalar vs f32 ref {es:.5}, simd vs scalar {ev:.2e}");
            assert!(es < 0.02, "int8 path too far from the reference: {es}");
            assert!(ev < 1e-5, "simd differs from scalar: {ev}");
        }
    }

    #[test]
    fn tile_matches_scalar() {
        for (bits, group) in [(3u8, Some(128usize)), (4, Some(128)), (3, None), (3, Some(32))] {
            let (n, k) = (40, 512);
            let (m, _) = host(n, k, bits, group, 3 + bits as u64);
            let toks: Vec<(Vec<i8>, Vec<f32>)> = (0..7).map(|j| {
                let x = matrix(1, k, 50 + j);
                let mut q = vec![0i8; k];
                let mut s = vec![0f32; k / 32];
                m.quant(&x, &mut q, &mut s);
                (q, s)
            }).collect();
            let xs: Vec<(&[i8], &[f32])> = toks.iter().map(|(q, s)| (q.as_slice(), s.as_slice())).collect();
            let mut y = vec![0f32; 7 * 30];
            m.rows_tile(5, 35, &xs, &mut y);
            for (j, (q, s)) in toks.iter().enumerate() {
                let mut r = vec![0f32; 30];
                rows_scalar(&m, 5, 35, q, s, &mut r);
                let e = rel(&y[j * 30..(j + 1) * 30], &r);
                assert!(e < 1e-5, "b{bits} g{group:?} token {j}: {e}");
            }
        }
    }

    /// Real 35B-A3B expert shapes: one decode step (4 cold slots) and one 512-token prompt chunk (~2,800 slots).
    #[test]
    #[ignore]
    fn bench_real_shapes() {
        let (h, inter) = (2048, 512);
        let exps: Vec<HostExpert> = (0..64).map(|e| HostExpert {
            g: host(inter, h, 3, Some(128), 1000 + e).0,
            u: host(inter, h, 3, Some(128), 2000 + e).0,
            d: host(h, inter, 3, Some(128), 3000 + e).0,
        }).collect();
        let p = pool();
        for (t, per_tok) in [(1usize, 4usize), (512, 5)] {
            let x = matrix(t, h, 7);
            let slots: Vec<(usize, &HostExpert, f32)> = (0..t).flat_map(|tok| (0..per_tok).map(move |j| (tok, (tok * 7 + j * 13) % 64, 0.2f32)))
                .map(|(tok, e, w)| (tok, &exps[e], w)).collect();
            let mut out = vec![0f32; t * h];
            experts(p, &x, h, inter, t, &slots, &mut out);
            let reps = if t == 1 { 200 } else { 5 };
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                experts(p, &x, h, inter, t, &slots, &mut out);
            }
            let dt = t0.elapsed().as_secs_f64() / reps as f64;
            let gmac = slots.len() as f64 * 3.0 * (h * inter) as f64 / dt / 1e9;
            eprintln!("t {t} slots {}: {:.3} ms, {gmac:.0} GMAC/s, {} threads", slots.len(), dt * 1e3, p.threads());
        }
    }

    #[test]
    fn expert_step_matches_dense() {
        let (h, inter) = (256, 128);
        let mk = |seed| {
            let (g, gt) = host(inter, h, 3, Some(128), seed);
            let (u, ut) = host(inter, h, 3, Some(128), seed + 1);
            let (d, dt) = host(h, inter, 3, Some(128), seed + 2);
            (HostExpert { g, u, d }, [gt, ut, dt])
        };
        let (e0, t0) = mk(10);
        let (e1, t1) = mk(20);
        let t = 2;
        let x = matrix(t, h, 5);
        let slots = vec![(0usize, &e0, 0.7f32), (0, &e1, 0.3), (1, &e1, 1.0)];
        let mut out = vec![0f32; t * h];
        let p = Pool::new(4);
        experts(&p, &x, h, inter, t, &slots, &mut out);
        // dense reference
        let mut refo = vec![0f32; t * h];
        for &(tok, ex, w) in &slots {
            let tt = if std::ptr::eq(ex, &e0) { &t0 } else { &t1 };
            let xr = &x[tok * h..(tok + 1) * h];
            let (mut g, mut u, mut y) = (vec![0f32; inter], vec![0f32; inter], vec![0f32; h]);
            atse_nra::arith::matvec(&tt[0], xr, &mut g, 1).unwrap();
            atse_nra::arith::matvec(&tt[1], xr, &mut u, 1).unwrap();
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u * w).collect();
            atse_nra::arith::matvec(&tt[2], &a, &mut y, 1).unwrap();
            for (o, v) in refo[tok * h..(tok + 1) * h].iter_mut().zip(&y) {
                *o += v;
            }
        }
        let e = rel(&out, &refo);
        eprintln!("expert step vs dense: {e:.5}");
        assert!(e < 0.03, "{e}");
        // pool reuse across many epochs
        for _ in 0..200 {
            experts(&p, &x, h, inter, t, &slots, &mut out);
        }
        assert!(rel(&out, &refo) < 0.03);
    }
}
