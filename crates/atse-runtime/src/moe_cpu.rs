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

use atse_format::UNEVEN5;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// X5c: host storage of an expert part: its own Vec, or a slice of the layer's page-locked block (moved there by
/// `HostExpert::pin_into`, so prompt chunks copy the layer to the GPU at full speed; the block outlives the expert).
pub enum HBuf<T: Copy> {
    Own(Vec<T>),
    Pin(*const T, usize),
}

// SAFETY: Pin points at page-locked memory owned by the MoE layer next to the expert and never written after pinning
unsafe impl<T: Copy + Send> Send for HBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for HBuf<T> {}

impl<T: Copy> std::ops::Deref for HBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            HBuf::Own(v) => v,
            // SAFETY: see the Send / Sync note
            HBuf::Pin(p, n) => unsafe { std::slice::from_raw_parts(*p, *n) },
        }
    }
}

impl<T: Copy> HBuf<T> {
    /// Copy into `dst` (aligned for T, room for the slice) and read from there from now on.
    unsafe fn pin_to(&mut self, dst: *mut u8) {
        let n = self.len();
        unsafe { std::ptr::copy_nonoverlapping(self.as_ptr(), dst.cast::<T>(), n) };
        if let HBuf::Own(v) = self {
            release_resident(v.as_ptr().cast());
        }
        *self = HBuf::Pin(dst.cast::<T>(), n);
    }
}

/// A kernel compiled for each number of inputs, 1 ..= TILE (8).
#[cfg(target_arch = "x86_64")]
macro_rules! by_inputs {
    ($f:ident, $m:expr, $a:expr, $b:expr, $xs:expr, $y:expr) => {
        match $xs.len() {
            0 => (),
            1 => $f::<1>($m, $a, $b, $xs, $y),
            2 => $f::<2>($m, $a, $b, $xs, $y),
            3 => $f::<3>($m, $a, $b, $xs, $y),
            4 => $f::<4>($m, $a, $b, $xs, $y),
            5 => $f::<5>($m, $a, $b, $xs, $y),
            6 => $f::<6>($m, $a, $b, $xs, $y),
            7 => $f::<7>($m, $a, $b, $xs, $y),
            n => {
                debug_assert_eq!(n, TILE);
                $f::<8>($m, $a, $b, $xs, $y)
            }
        }
    };
}

/// The sum of eight floats.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)))
}

/// One matrix of a host expert.
pub struct HostNra {
    words: HBuf<u32>,
    aux: HBuf<f32>,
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
    /// 12-27: codes are the 4-bit dot trellis's (12-bit windows, no level table); kind / group as stored (SSFG, 32)
    pub dot: bool,
}

/// The trellis: weight e of a 32-block = the sum of the four signed bytes of (nibbles e, e + 1, e + 2 mod 32) * DOT_A, over 128.
const DOT_A: u32 = 0x8fee_93dd;

impl HostNra {
    /// From the device fields of `nra_device_fields` (words, aux bytes). b3 / b4, SSF (1) / SSF-G (2), k % 32 == 0.
    pub fn new(words: &[u8], aux: &[u8], n: usize, k: usize, kind: u8, bits: u8, group: usize) -> Result<HostNra, String> {
        Self::with_dot(words, aux, n, k, kind, bits, group, false)
    }

    /// 12-27: as `new`; `dot`: the codes are the dot trellis's (4 bits, SSF-G, groups of 32).
    #[allow(clippy::too_many_arguments)]
    pub fn with_dot(words: &[u8], aux: &[u8], n: usize, k: usize, kind: u8, bits: u8, group: usize, dot: bool) -> Result<HostNra, String> {
        if dot && !(bits == 4 && kind == 2 && group == 32) {
            return Err(format!("host expert: the dot trellis takes 4 bits in groups of 32 (kind {kind}, bits {bits}, group {group})"));
        }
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
        let tphi = if dot { 1.0 / 128.0 } else { tmax / 127.0 };
        let mut lv8 = [0i8; 16];
        for (d, &v) in lv8.iter_mut().zip(levels) {
            *d = if tphi > 0.0 && !dot { (v / tphi).round_ties_even() as i8 } else { 0 };
        }
        keep_resident(words.as_ptr().cast(), words.len() * 4);
        keep_resident(aux.as_ptr().cast(), aux.len() * 4);
        let (words, aux) = (HBuf::Own(words), HBuf::Own(aux));
        Ok(HostNra { words, aux, n, k, bits, ssfg: kind == 2, group, wpr, mpr, lv8, tphi, kind, dot })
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
        if self.dot { quant_natural(x, self.c(), q, s) } else { quant_perm(x, Some(self.c()), self.bits, q, s) }
    }

    /// y[i - r0] for rows r0..r1 with the quantized input (q, s).
    fn rows(&self, r0: usize, r1: usize, q: &[i8], s: &[f32], y: &mut [f32]) {
        if self.dot {
            return dot_rows(self, r0, r1, &[(q, s)], y);
        }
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
        if self.dot {
            return dot_rows(self, r0, r1, xs, y);
        }
        #[cfg(target_arch = "x86_64")]
        if vnni512() && (self.k / 32) % 2 == 0 && (!self.ssfg || self.group % 64 == 0) {
            // SAFETY: AVX-512 F / BW / VNNI checked at run time.
            unsafe { by_inputs!(rows_tile_vnni512, self, r0, r1, xs, y) };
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
    pub g: HostMat,
    pub u: HostMat,
    pub d: HostMat,
}

impl HostExpert {
    /// X5c: move the six device parts to `base` (page-locked), laid out as the GPU staging slot: each part 256-byte
    /// aligned in the order g, u, d (words / codes, then aux / scales). 6-bit codes are read up to 32 bytes past their
    /// end (AVX2 unpack): the next part follows within the block.
    ///
    /// # Safety
    /// `base` must be 256-byte aligned with room for the slot and outlive the expert.
    pub unsafe fn pin_into(&mut self, base: *mut u8) {
        let al = |b: usize| (b + 255) & !255;
        let mut p = base;
        for m in [&mut self.g, &mut self.u, &mut self.d] {
            let [a, b] = m.dev_parts();
            unsafe {
                match m {
                    HostMat::Nra(x) => {
                        x.words.pin_to(p);
                        x.aux.pin_to(p.add(al(a)));
                    }
                    HostMat::Bf16(x) => x.w.pin_to(p),
                    HostMat::Q6(x) => {
                        // codes without the host padding (the slot's next part is readable)
                        let mut c = HBuf::Own(x.codes[..a].to_vec());
                        c.pin_to(p);
                        release_resident(x.codes.as_ptr().cast());
                        x.codes = c;
                        x.scales16.pin_to(p.add(al(a)));
                    }
                }
                p = p.add(al(a) + al(b));
            }
        }
    }

    pub fn bytes(&self) -> usize {
        self.g.bytes() + self.u.bytes() + self.d.bytes()
    }
}

/// Q6d (2026-12-14): an expert matrix: NRA or symmetric 6-bit, groups of 128 (Q3, 2026-12-15: or 5-bit).
pub enum HostMat {
    Nra(HostNra),
    Q6(HostQ6),
    /// R (12-18): dense bf16 rows (the lossless files); correct, not fast
    Bf16(HostBf16),
}

impl HostMat {
    pub fn n(&self) -> usize {
        match self { HostMat::Nra(m) => m.n, HostMat::Q6(m) => m.n, HostMat::Bf16(m) => m.n }
    }

    pub fn k(&self) -> usize {
        match self { HostMat::Nra(m) => m.k, HostMat::Q6(m) => m.k, HostMat::Bf16(m) => m.k }
    }

    pub fn bytes(&self) -> usize {
        match self {
            HostMat::Nra(m) => m.bytes(),
            HostMat::Q6(m) => m.codes.len() + m.scales.len() * 4,
            HostMat::Bf16(m) => m.w.len() * 2,
        }
    }

    pub fn as_nra(&self) -> Option<&HostNra> {
        match self { HostMat::Nra(m) => Some(m), _ => None }
    }

    /// X5c: byte sizes of the two device parts (NRA: words, aux; 6-bit: codes, f16 scales).
    pub fn dev_parts(&self) -> [usize; 2] {
        match self {
            HostMat::Nra(m) => [m.words_bytes().len(), m.aux_bytes().len()],
            HostMat::Q6(m) => [m.code_bytes(), m.n * (m.k / m.group) * 2],
            HostMat::Bf16(m) => [m.n * m.k * 2, 0],
        }
    }

    /// X5c: format bits as the device expert table stores them (3 / 4 NRA, 5 / 6 = symmetric 5- / 6-bit g128).
    pub fn dev_gcode(&self) -> u64 {
        // 12-18: scale-group code for the device table (engine.rs moe_gcode): 0 for NRA and g128
        match self { HostMat::Q6(m) => crate::engine::moe_gcode(m.group), _ => 0 }
    }

    pub fn dev_bits(&self) -> u8 {
        match self { HostMat::Nra(m) => if m.dot { crate::engine::MOE_FMT_DOT4 } else { m.bits }, HostMat::Q6(m) => if m.uneven { crate::engine::MOE_FMT_Q5U } else { m.bits }, HostMat::Bf16(_) => 16 }
    }

    /// X5c: the two device parts' bytes (see dev_parts).
    pub fn dev_bytes(&self) -> [&[u8]; 2] {
        match self {
            HostMat::Nra(m) => [m.words_bytes(), m.aux_bytes()],
            HostMat::Q6(m) => [m.dev_codes(), m.dev_scales()],
            HostMat::Bf16(m) => [m.bytes(), &[]],
        }
    }

    /// The input a (k values) quantized for this matrix: NRA with its column scale and code order, 6-bit in natural
    /// order.
    fn quant_act(&self, a: &[f32], q: &mut [i8], s: &mut [f32]) {
        match self {
            HostMat::Nra(m) => m.quant(a, q, s),
            HostMat::Q6(_) | HostMat::Bf16(_) => quant_plain(a, q, s),
        }
    }

    fn rows_tile(&self, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
        match self {
            HostMat::Nra(m) => m.rows_tile(r0, r1, xs, y),
            HostMat::Q6(m) => m.rows_tile(r0, r1, xs, y),
            HostMat::Bf16(m) => m.rows_tile(r0, r1, xs, y),
        }
    }

    /// cpu_f32: rows r0..r1 times f32 x (5- / 6-bit and bf16 only).
    fn rows_f32(&self, r0: usize, r1: usize, x: &[f32], y: &mut [f32]) {
        match self {
            HostMat::Q6(m) => m.rows_f32(r0, r1, x, y),
            HostMat::Bf16(m) => m.rows_f32(r0, r1, x, y),
            HostMat::Nra(_) => unreachable!("cpu_f32 takes 5- / 6-bit and bf16 experts only"),
        }
    }
}

/// R (2026-12-18): a dense bf16 expert matrix [n][k] (the lossless files), as stored; the device staging copies the
/// same bytes (expert table format 16, nra.cu bf16_dot32).
pub struct HostBf16 {
    w: HBuf<u16>,
    pub n: usize,
    pub k: usize,
}

impl HostBf16 {
    pub fn new(bytes: &[u8], n: usize, k: usize) -> Result<HostBf16, String> {
        if bytes.len() != n * k * 2 || k % 32 != 0 {
            return Err(format!("host bf16 matrix: [{n}, {k}] needs k % 32 == 0 and {} bytes, got {}", n * k * 2, bytes.len()));
        }
        let w: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        keep_resident(w.as_ptr().cast(), w.len() * 2);
        Ok(HostBf16 { w: HBuf::Own(w), n, k })
    }

    /// The stored bytes (n * k * 2, little-endian bf16).
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: u16 slice viewed as its bytes (little-endian targets)
        unsafe { std::slice::from_raw_parts(self.w.as_ptr().cast::<u8>(), self.w.len() * 2) }
    }

    #[inline]
    fn wf(v: u16) -> f32 {
        f32::from_bits(u32::from(v) << 16)
    }

    /// As HostQ6::rows_tile: int8 activations with one scale per 32 columns (the GPU kernels' input), f32 weights.
    fn rows_tile(&self, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
        let (w, kb) = (r1 - r0, self.k / 32);
        for i in r0..r1 {
            let row = &self.w[i * self.k..(i + 1) * self.k];
            for (j, (q, s)) in xs.iter().enumerate() {
                let mut acc = 0f32;
                for b in 0..kb {
                    let d: f32 = row[b * 32..b * 32 + 32].iter().zip(&q[b * 32..b * 32 + 32])
                        .map(|(&a, &x)| Self::wf(a) * f32::from(x)).sum();
                    acc += s[b] * d;
                }
                y[j * w + i - r0] = acc;
            }
        }
    }

    /// y[i - r0] = row i . x (f32 x), rows r0..r1.
    fn rows_f32(&self, r0: usize, r1: usize, x: &[f32], y: &mut [f32]) {
        for i in r0..r1 {
            let row = &self.w[i * self.k..(i + 1) * self.k];
            let acc: f64 = row.chunks_exact(32).zip(x.chunks_exact(32))
                .map(|(r, v)| f64::from(r.iter().zip(v).map(|(&a, &b)| Self::wf(a) * b).sum::<f32>())).sum();
            y[i - r0] = acc as f32;
        }
    }
}

/// Symmetric 6-bit matrix, groups of 128 (FORMAT_SPEC 4.5.2: codes q + 32 packed 4 per 3 bytes little-endian, code e
/// of a 16-code unit at bit 6e; then f16 scales [n][k / 128]). Q3 (2026-12-15): or 5-bit (bits = 5: per 32-block
/// 16 bytes of low nibbles, codes j and j + 16 in byte j, then a little-endian u32 of high bits; codes q + 16).
/// 12-21: or 5-bit with uneven levels (atse_format::UNEVEN5).
pub struct HostQ6 {
    /// n * k * bits / 8 bytes + 32 bytes of padding (the 6-bit AVX2 unpack reads 16 bytes from byte 12 of each block)
    codes: HBuf<u8>,
    scales: Vec<f32>,
    /// X5c: the file's f16 scales, for staging the matrix to the GPU
    scales16: HBuf<u8>,
    pub n: usize,
    pub k: usize,
    /// 5 or 6
    pub bits: u8,
    /// 12-21: 5-bit codes with uneven levels
    pub uneven: bool,
    /// 12-17: columns per scale: 128 (the released files), 64 or 32
    pub group: usize,
    /// log2(group / 32): scale of 32-block b is scales[i * (k / group) + (b >> gsh)]
    gsh: u32,
}

impl HostQ6 {
    pub fn new(payload: &[u8], n: usize, k: usize, bits: u8) -> Result<HostQ6, String> {
        Self::with_group(payload, n, k, bits, 128)
    }

    /// 12-17: as `new`, with groups of 32, 64 or 128 columns per scale.
    pub fn with_group(payload: &[u8], n: usize, k: usize, bits: u8, group: usize) -> Result<HostQ6, String> {
        Self::with_levels(payload, n, k, bits, group, false)
    }

    /// 12-21: as `with_group`; `uneven`: 5-bit codes of atse_format::UNEVEN5.
    pub fn with_levels(payload: &[u8], n: usize, k: usize, bits: u8, group: usize, uneven: bool) -> Result<HostQ6, String> {
        if uneven && bits != 5 {
            return Err(format!("host {bits}-bit matrix: uneven levels are 5-bit"));
        }
        let cb = n * k * bits as usize / 8;
        if !matches!(group, 32 | 64 | 128) {
            return Err(format!("host {bits}-bit matrix: group {group} (32, 64 or 128)"));
        }
        let ng = n * (k / group);
        if !(bits == 5 || bits == 6) || k % 128 != 0 || payload.len() != cb + ng * 2 {
            return Err(format!("host {bits}-bit matrix: [{n}, {k}] needs k % 128 == 0 and {} payload bytes, got {}",
                               cb + ng * 2, payload.len()));
        }
        let mut codes = Vec::with_capacity(cb + 32);
        codes.extend_from_slice(&payload[..cb]);
        codes.resize(cb + 32, 0);
        let scales: Vec<f32> = payload[cb..].chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        keep_resident(codes.as_ptr(), codes.len());
        keep_resident(scales.as_ptr().cast(), scales.len() * 4);
        Ok(HostQ6 { codes: HBuf::Own(codes), scales, scales16: HBuf::Own(payload[cb..].to_vec()), n, k, bits, uneven, group,
                    gsh: (group / 32).trailing_zeros() })
    }

    /// Code bytes of the matrix (n * k * bits / 8).
    pub fn code_bytes(&self) -> usize {
        self.n * self.k * self.bits as usize / 8
    }

    /// X5c: the device layout's codes (code_bytes, without the host padding).
    pub fn dev_codes(&self) -> &[u8] {
        &self.codes[..self.code_bytes()]
    }

    /// X5c: the device layout's scales (f16, one per row and 128 columns, as in the file).
    pub fn dev_scales(&self) -> &[u8] {
        &self.scales16
    }

    /// The 32 codes (q - 32, 5-bit: q - 16) of block b of row i.
    fn block_scalar(&self, i: usize, b: usize) -> [i8; 32] {
        let mut out = [0i8; 32];
        if self.bits == 5 {
            let p = (i * self.k + b * 32) / 32 * 20;
            let c = &self.codes[p..p + 20];
            let hi = u32::from_le_bytes([c[16], c[17], c[18], c[19]]);
            if self.uneven {
                for (j, d) in out.iter_mut().enumerate() {
                    let v = UNEVEN5[usize::from((c[j / 2] >> (4 * (j % 2))) & 15)] as i8;
                    *d = if (hi >> j) & 1 == 1 { -v } else { v };
                }
                return out;
            }
            for (j, d) in out.iter_mut().enumerate() {
                *d = (((c[j % 16] >> (4 * (j / 16))) & 15) | (((hi >> j) & 1) as u8) << 4) as i8 - 16;
            }
            return out;
        }
        let base = (i * self.k + b * 32) / 4 * 3;
        for (m, o) in out.chunks_exact_mut(4).enumerate() {
            let p = base + 3 * m;
            let v = u32::from(self.codes[p]) | u32::from(self.codes[p + 1]) << 8 | u32::from(self.codes[p + 2]) << 16;
            for (e, d) in o.iter_mut().enumerate() {
                *d = ((v >> (6 * e)) & 63) as i8 - 32;
            }
        }
        out
    }

    fn rows_tile(&self, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if simd() {
            // SAFETY: AVX2 checked at run time (simd()); codes are padded for the 16-byte loads
            unsafe {
                if self.uneven {
                    by_inputs!(q5u_rows_tile_avx2, self, r0, r1, xs, y)
                } else if self.bits == 5 {
                    by_inputs!(q5_rows_tile_avx2, self, r0, r1, xs, y)
                } else {
                    by_inputs!(q6_rows_tile_avx2, self, r0, r1, xs, y)
                }
            };
            return;
        }
        let (w, kb, gpr) = (r1 - r0, self.k / 32, self.k / self.group);
        for i in r0..r1 {
            let mut acc = [0f32; TILE];
            for b in 0..kb {
                let c = self.block_scalar(i, b);
                let ws = self.scales[i * gpr + (b >> self.gsh)];
                for (j, (q, s)) in xs.iter().enumerate() {
                    let isum: i32 = c.iter().zip(&q[b * 32..b * 32 + 32]).map(|(&a, &x)| i32::from(a) * i32::from(x)).sum();
                    acc[j] += ws * s[b] * isum as f32;
                }
            }
            for j in 0..xs.len() {
                y[j * w + i - r0] = acc[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6_rows_tile_avx2<const NX: usize>(m: &HostQ6, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(NX, xs.len());
    let (w, kb, gpr) = (r1 - r0, m.k / 32, m.k / m.group);
    let shuf = _mm256_setr_epi8(0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128,
                                0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128);
    let (m0, m1, m2, m3) = (_mm256_set1_epi32(0x3F), _mm256_set1_epi32(0x3F00), _mm256_set1_epi32(0x3F_0000),
                            _mm256_set1_epi32(0x3F00_0000));
    let (c32, ones) = (_mm256_set1_epi8(32), _mm256_set1_epi16(1));
    for i in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NX];
        for b in 0..kb {
            let p = m.codes.as_ptr().add((i * m.k + b * 32) / 4 * 3);
            let lo = _mm_loadu_si128(p.cast());
            let hi = _mm_loadu_si128(p.add(12).cast());
            let d = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf);
            let c = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(d, m0), _mm256_and_si256(_mm256_slli_epi32::<2>(d), m1)),
                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32::<4>(d), m2), _mm256_and_si256(_mm256_slli_epi32::<6>(d), m3)));
            let wv = _mm256_sub_epi8(c, c32);
            let wa = _mm256_sign_epi8(wv, wv);
            let ws = *m.scales.get_unchecked(i * gpr + (b >> m.gsh));
            for (j, a) in acc.iter_mut().enumerate() {
                let (q, s) = *xs.get_unchecked(j);
                let xv = _mm256_loadu_si256(q.as_ptr().add(b * 32).cast());
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)), ones);
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(ws * *s.get_unchecked(b)), *a);
            }
        }
        for (j, v) in acc.iter().enumerate() {
            y[j * w + i - r0] = sum8(*v);
        }
    }
}

/// Q3: 5-bit rows (bits == 5), as q6_rows_tile_avx2: low nibbles from 16 bytes, high bits from the block's u32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q5_rows_tile_avx2<const NX: usize>(m: &HostQ6, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(NX, xs.len());
    let (w, kb, gpr) = (r1 - r0, m.k / 32, m.k / m.group);
    let nib = _mm_set1_epi8(15);
    // high bit j -> byte j: broadcast the u32, byte j takes byte j / 8 of it, then test bit j % 8
    let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let (c16, ones) = (_mm256_set1_epi8(16), _mm256_set1_epi16(1));
    for i in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NX];
        for b in 0..kb {
            let p = m.codes.as_ptr().add((i * m.k + b * 32) / 32 * 20);
            let v = _mm_loadu_si128(p.cast());
            let lo = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(v), nib), _mm_and_si128(v, nib));
            let hb = (p.add(16) as *const u32).read_unaligned();
            let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(hb as i32), spread);
            let hi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitm), bitm), c16);
            let wv = _mm256_sub_epi8(_mm256_or_si256(lo, hi), c16);
            let wa = _mm256_sign_epi8(wv, wv);
            let ws = *m.scales.get_unchecked(i * gpr + (b >> m.gsh));
            for (j, a) in acc.iter_mut().enumerate() {
                let (q, s) = *xs.get_unchecked(j);
                let xv = _mm256_loadu_si256(q.as_ptr().add(b * 32).cast());
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)), ones);
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(ws * *s.get_unchecked(b)), *a);
            }
        }
        for (j, v) in acc.iter().enumerate() {
            y[j * w + i - r0] = sum8(*v);
        }
    }
}

/// 12-21: 5-bit rows with uneven levels: the index picks a magnitude (<= 127, so the 16-bit pair sums cannot overflow), the sign bit
/// goes to the activation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q5u_rows_tile_avx2<const NX: usize>(m: &HostQ6, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(NX, xs.len());
    let (w, kb, gpr) = (r1 - r0, m.k / 32, m.k / m.group);
    let nib = _mm_set1_epi8(15);
    // high bit j -> byte j: broadcast the u32, byte j takes byte j / 8 of it, then test bit j % 8
    let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bitm = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let ones = _mm256_set1_epi16(1);
    let lev = _mm256_broadcastsi128_si256(_mm_loadu_si128(UNEVEN5.as_ptr().cast()));
    for i in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NX];
        for b in 0..kb {
            let p = m.codes.as_ptr().add((i * m.k + b * 32) / 32 * 20);
            let v = _mm_loadu_si128(p.cast());
            let (e, o) = (_mm_and_si128(v, nib), _mm_and_si128(_mm_srli_epi16::<4>(v), nib));
            let wa = _mm256_shuffle_epi8(lev, _mm256_set_m128i(_mm_unpackhi_epi8(e, o), _mm_unpacklo_epi8(e, o)));
            let hb = (p.add(16) as *const u32).read_unaligned();
            let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(hb as i32), spread);
            let neg = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitm), bitm);
            let ws = *m.scales.get_unchecked(i * gpr + (b >> m.gsh));
            for (j, a) in acc.iter_mut().enumerate() {
                let (q, s) = *xs.get_unchecked(j);
                let xv = _mm256_loadu_si256(q.as_ptr().add(b * 32).cast());
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg)), ones);
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(ws * *s.get_unchecked(b)), *a);
            }
        }
        for (j, v) in acc.iter().enumerate() {
            y[j * w + i - r0] = sum8(*v);
        }
    }
}

/// v per 32-block in natural order: s = max|v| / 127, q = rn(v / s) (the input of a 6-bit matrix).
fn quant_plain(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    for b in 0..x.len() / 32 {
        let v = &x[b * 32..b * 32 + 32];
        let amax = v.iter().fold(0f32, |m, &a| m.max(a.abs()));
        let sc = amax / 127.0;
        s[b] = sc;
        let qb = &mut q[b * 32..b * 32 + 32];
        if sc > 0.0 {
            qb.iter_mut().zip(v).for_each(|(d, &a)| *d = rne(a / sc) as i8);
        } else {
            qb.fill(0);
        }
    }
}

// ---------------------------------------------------------------------------------------------- resident memory

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetProcessWorkingSetSize(h: isize, min: *mut usize, max: *mut usize) -> i32;
    fn SetProcessWorkingSetSizeEx(h: isize, min: usize, max: usize, flags: u32) -> i32;
    fn VirtualLock(p: *const std::ffi::c_void, n: usize) -> i32;
    fn VirtualUnlock(p: *const std::ffi::c_void, n: usize) -> i32;
    fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
}

#[cfg(windows)]
#[repr(C)]
struct MemStatus {
    len: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page: u64,
    avail_page: u64,
    total_virt: u64,
    avail_virt: u64,
    avail_ext: u64,
}

/// 12-20: how much memory may be page-locked for the GPU: Windows refuses past about half of the RAM less 1.3 GB, and the
/// driver needs some of that itself (with 0.8 GB left kernel launches failed, with 1.4 GB they ran). No such limit elsewhere.
pub fn pin_limit() -> u64 {
    #[cfg(windows)]
    {
        let mut m = MemStatus { len: std::mem::size_of::<MemStatus>() as u32, load: 0, total_phys: 0, avail_phys: 0,
                                total_page: 0, avail_page: 0, total_virt: 0, avail_virt: 0, avail_ext: 0 };
        // SAFETY: m is a properly sized MEMORYSTATUSEX
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return (m.total_phys / 2).saturating_sub(5 << 29);
        }
    }
    u64::MAX
}

/// Bytes of physical memory available now (None when unknown).
pub fn avail_phys() -> Option<u64> {
    #[cfg(windows)]
    {
        let mut m = MemStatus { len: std::mem::size_of::<MemStatus>() as u32, load: 0, total_phys: 0, avail_phys: 0,
                                total_page: 0, avail_page: 0, total_virt: 0, avail_virt: 0, avail_ext: 0 };
        // SAFETY: m is a properly sized MEMORYSTATUSEX
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some(m.avail_phys);
        }
    }
    // Linux (MemAvailable) and macOS (free + inactive + speculative pages): the shared system query
    #[cfg(not(windows))]
    if let Some(m) = atse_memory::sys::system_memory() {
        return Some(m.available_bytes);
    }
    None
}

#[cfg(unix)]
extern "C" {
    fn mlock(p: *const std::ffi::c_void, n: usize) -> i32;
    fn munlock(p: *const std::ffi::c_void, n: usize) -> i32;
}

/// The buffers keep_resident locked: address -> bytes.
static RESIDENT: Mutex<std::collections::BTreeMap<usize, usize>> = Mutex::new(std::collections::BTreeMap::new());

/// 12-20: undo keep_resident for a buffer about to be freed (its expert moved to a page-locked block). Without it the
/// process's minimum working set still counted the old copy: Windows refused to page-lock more once old + new copies
/// reached ~24 of 32 GB, and the load of a split with > 12 GB of cold experts failed.
fn release_resident(p: *const u8) {
    let Some(n) = RESIDENT.lock().unwrap_or_else(|e| e.into_inner()).remove(&(p as usize)) else { return };
    #[cfg(windows)]
    // SAFETY: plain Win32 calls on this process and a live buffer of n bytes
    unsafe {
        VirtualUnlock(p.cast(), n);
        let h = GetCurrentProcess();
        let (mut lo, mut hi) = (0usize, 0usize);
        if GetProcessWorkingSetSize(h, &mut lo, &mut hi) != 0 {
            SetProcessWorkingSetSizeEx(h, lo.saturating_sub(n + 65536).max(1 << 20), hi, 0);
        }
    }
    #[cfg(unix)]
    // SAFETY: munlock on a live buffer of n bytes
    unsafe {
        munlock(p.cast(), n);
    }
    #[cfg(not(any(windows, unix)))]
    let _ = n;
}

/// 1a (2026-12-14): keep an expert buffer in physical memory. Windows trims a process's working set (the 35B Quality
/// file on a 16 GB card kept ~1.8 of its 2.7 GB of RAM experts resident); a trimmed expert faults ~400 pages back on
/// its next use, which was the slow tail of the CPU expert step (p90 ~5-9x the median). Windows: the working-set
/// minimum grows by the buffer and the buffer is locked (VirtualLock); Unix: mlock. Off: ATSE_MOE_CPU_LOCK=0.
/// Failure (limits, low memory) only costs speed: reported once. Locked memory stays >= 3 GB under the physical
/// memory that was available at the first call, so the OS and other programs keep room (a 16 GB-RAM PC with a
/// 6 GB GPU locks ~10 GB for the Small 35B file); experts past that stay pageable.
fn keep_resident(p: *const u8, n: usize) {
    static ON: OnceLock<bool> = OnceLock::new();
    static BUDGET: OnceLock<u64> = OnceLock::new();
    static LOCKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static LOCK: Mutex<()> = Mutex::new(());
    if n == 0 || !*ON.get_or_init(|| std::env::var("ATSE_MOE_CPU_LOCK").map_or(true, |v| v.trim() != "0")) {
        return;
    }
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let budget = *BUDGET.get_or_init(|| avail_phys().map_or(u64::MAX, |a| a.saturating_sub(3 << 30)));
    if LOCKED.load(std::sync::atomic::Ordering::Relaxed) + n as u64 > budget {
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[atse] MoE experts in system RAM: only part of them locked in memory (keeping 3 GB free for \
                       the system); the rest may be paged out");
        }
        return;
    }
    #[cfg(windows)]
    // SAFETY: plain Win32 calls on this process and a live buffer of n bytes
    let ok = unsafe {
        let h = GetCurrentProcess();
        let (mut lo, mut hi) = (0usize, 0usize);
        GetProcessWorkingSetSize(h, &mut lo, &mut hi) != 0
            && SetProcessWorkingSetSizeEx(h, lo + n + 65536, hi.max(lo + n + (64 << 20)), 0) != 0
            && VirtualLock(p.cast(), n) != 0
    };
    #[cfg(unix)]
    // SAFETY: mlock on a live buffer of n bytes
    let ok = unsafe { mlock(p.cast(), n) == 0 };
    #[cfg(not(any(windows, unix)))]
    let ok = true;
    if ok {
        LOCKED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        RESIDENT.lock().unwrap_or_else(|e| e.into_inner()).insert(p as usize, n);
    } else if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[atse] MoE experts in system RAM could not be locked in memory ({}); the CPU expert step may be \
                   slower when the OS pages them out", std::io::Error::last_os_error());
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

/// Round half to even for |x| < 2^22, as `f32::round_ties_even` (default rounding mode). 1a (2026-12-14): the
/// baseline x86-64 target has no SSE4.1 `roundps`, so `round_ties_even` was a library call per value (~15 us per
/// decode step for the expert inputs); this form vectorizes.
#[inline(always)]
fn rne(x: f32) -> f32 {
    const M: f32 = 12_582_912.0; // 1.5 * 2^23
    (x + M) - M
}

/// v = x (* c) per 32-block: s = max|v| / 127, q[p] = rn(v[perm(p)] / s).
fn quant_perm(x: &[f32], c: Option<&[f32]>, bits: u8, q: &mut [i8], s: &mut [f32]) {
    let pt = perm_table(bits);
    let mut v = [0f32; 32];
    let mut r = [0f32; 32];
    for b in 0..x.len() / 32 {
        let xb = &x[b * 32..b * 32 + 32];
        match c {
            Some(c) => v.iter_mut().zip(xb.iter().zip(&c[b * 32..b * 32 + 32])).for_each(|(d, (a, m))| *d = a * m),
            None => v.copy_from_slice(xb),
        }
        let amax = v.iter().fold(0f32, |m, &a| m.max(a.abs()));
        let sc = amax / 127.0;
        s[b] = sc;
        let qb = &mut q[b * 32..b * 32 + 32];
        if sc > 0.0 {
            r.iter_mut().zip(&v).for_each(|(d, &a)| *d = rne(a / sc));
            for (p, d) in qb.iter_mut().enumerate() {
                *d = r[pt[p] as usize] as i8;
            }
        } else {
            qb.fill(0);
        }
    }
}

/// v = x * c per 32-block, rounded as [`quant_perm`] does, in natural order (the trellis's kernels).
fn quant_natural(x: &[f32], c: &[f32], q: &mut [i8], s: &mut [f32]) {
    let mut v = [0f32; 32];
    for (b, sb) in s.iter_mut().enumerate().take(x.len() / 32) {
        v.iter_mut().zip(x[b * 32..b * 32 + 32].iter().zip(&c[b * 32..b * 32 + 32])).for_each(|(d, (a, m))| *d = a * m);
        let sc = v.iter().fold(0f32, |m, &a| m.max(a.abs())) / 127.0;
        *sb = sc;
        q[b * 32..b * 32 + 32].iter_mut().zip(&v).for_each(|(d, &a)| *d = if sc > 0.0 { rne(a / sc) as i8 } else { 0 });
    }
}

/// 12-27, the 4-bit dot trellis: rows r0..r1 for up to TILE inputs, exact weights and int32 block sums (as the card's one-word
/// kernel): y[j * (r1 - r0) + i - r0].
fn dot_rows(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    // tests only, ATSE_DOT_CPU=9: reads the rows and calculates nothing: how fast an expert could be with a free calculation
    if cfg!(test) && dot_kernel() == 9 {
        let w = r1 - r0;
        for i in r0..r1 {
            let (a, b) = (&m.words[i * m.wpr..(i + 1) * m.wpr], &m.words[m.n * m.wpr + i * m.mpr..m.n * m.wpr + (i + 1) * m.mpr]);
            let v = a.iter().chain(b).step_by(8).fold(0u32, |z, &x| z ^ x);
            (0..xs.len()).for_each(|j| y[j * w + i - r0] = (v & 255) as f32 * 1e-3);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: the CPU's features are checked at run time.
        unsafe {
            match (dot_kernel(), vnni512()) {
                (0, true) => dot_rows_vnni512(m, r0, r1, xs, y),
                (0, false) | (2, _) => dot_rows_avx2(m, r0, r1, xs, y),
                (1, true) => by_inputs!(dot_rows16_vnni512, m, r0, r1, xs, y),
                _ => by_inputs!(dot_rows16_avx2, m, r0, r1, xs, y),
            }
        };
        return;
    }
    dot_rows_scalar(m, r0, r1, xs, y);
}

/// ATSE_DOT_CPU: 1 (default) the kernels of 12-28, 0 those of 12-27; 2 / 3: the AVX2 ones, old / new.
fn dot_kernel() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("ATSE_DOT_CPU").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

fn dot_rows_scalar(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    let w = r1 - r0;
    for i in r0..r1 {
        let row = &m.words[i * m.wpr..(i + 1) * m.wpr];
        for (j, (q, s)) in xs.iter().enumerate() {
            let mut acc = 0f32;
            for b in 0..m.k / 32 {
                let nib = |e: usize| (row[b * 4 + (e & 31) / 8] >> (4 * (e & 7))) & 15;
                let isum: i32 = (0..32).map(|e| {
                    let p = (nib(e) | nib(e + 1) << 4 | nib(e + 2) << 8).wrapping_mul(DOT_A);
                    p.to_le_bytes().iter().map(|&v| i32::from(v as i8)).sum::<i32>() * i32::from(q[b * 32 + e])
                }).sum();
                acc += m.block_factor(i, b, s) * isum as f32;
            }
            y[j * w + i - r0] = m.aux[i] * m.tphi * acc;
        }
    }
}

/// Byte indices that put the two bytes holding window e of a block (nibbles e .. e + 2) at the bottom of 32-bit lane e.
fn dot_windows() -> &'static [[u8; 16]; 8] {
    static T: OnceLock<[[u8; 16]; 8]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0x80u8; 16]; 8];
        for e in 0..32 {
            t[e / 4][(e % 4) * 4] = (e / 2) as u8;
            t[e / 4][(e % 4) * 4 + 1] = ((e / 2 + 1) % 16) as u8;
        }
        t
    })
}

/// The inputs widened to 32-bit lanes with a zero upper half (what the pairwise 16-bit products take).
fn dot_inputs(xs: &[(&[i8], &[f32])], k: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(xs.len() * k);
    for (q, _) in xs {
        v.extend(q[..k].iter().map(|&b| i32::from(b) & 0xFFFF));
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,fma")]
unsafe fn dot_rows_vnni512(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let (kb, w, nx) = (m.k / 32, r1 - r0, xs.len());
    let x4 = dot_inputs(xs, m.k);
    let t = dot_windows().as_ptr().cast::<u8>();
    let (p0, p1) = (_mm512_loadu_si512(t.cast()), _mm512_loadu_si512(t.add(64).cast()));
    let (sh, m12, a) = (_mm512_set1_epi64(4 << 32), _mm512_set1_epi32(0xFFF), _mm512_set1_epi32(DOT_A as i32));
    let (one, zero) = (_mm512_set1_epi8(1), _mm512_setzero_si512());
    let mt: [f32; 16] = std::array::from_fn(|e| m.modv(e));
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mods = m.words.as_ptr().add(m.n * m.wpr + i * m.mpr);
        _mm_prefetch::<_MM_HINT_T0>(row.add(m.wpr).cast());
        let mut acc = [_mm512_setzero_ps(); TILE];
        for b in 0..kb {
            let c = _mm512_broadcast_i32x4(_mm_loadu_si128(row.add(b * 4).cast()));
            // the table's upper lane bytes are 0x80: permutexvar takes the low 6 bits (byte 0), cleared by m12
            let win = |p| _mm512_dpbusd_epi32(zero, one,
                _mm512_mullo_epi32(_mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(p, c), sh), m12), a));
            let (w0, w1) = (win(p0), win(p1));
            let gm = mt[((*mods.add(b / 8) >> (4 * (b % 8))) & 15) as usize];
            for (j, (_, s)) in xs.iter().enumerate() {
                let xp = x4.as_ptr().add(j * m.k + b * 32);
                let d = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(zero, w0, _mm512_loadu_si512(xp.cast())), w1,
                                            _mm512_loadu_si512(xp.add(16).cast()));
                acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(gm * *s.get_unchecked(b)), acc[j]);
            }
        }
        for (j, v) in acc.iter().enumerate().take(nx) {
            y[j * w + i - r0] = m.aux[i] * m.tphi * _mm512_reduce_add_ps(*v);
        }
    }
}

/// 12-28: one row's block factors, 16 blocks at a time: f[j][b - b0] = modulator(b) * s_j[b].
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn dot_factors512(mods: *const u32, b0: usize, n: usize, mt: std::arch::x86_64::__m512, xs: &[(&[i8], &[f32])], f: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    let lo = *mods.add(b0 / 8) as i32;
    let hi = if n > 8 { *mods.add(b0 / 8 + 1) as i32 } else { 0 };
    let v = _mm512_mask_set1_epi32(_mm512_set1_epi32(lo), 0xFF00, hi);
    // permutexvar takes the low 4 bits of each lane
    let ix = _mm512_srlv_epi32(v, _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28));
    let g = _mm512_permutexvar_ps(ix, mt);
    let k = (0xFFFFu32 >> (16 - n)) as u16;
    for (d, (_, s)) in f.iter_mut().zip(xs) {
        _mm512_storeu_ps(d.as_mut_ptr(), _mm512_mul_ps(g, _mm512_maskz_loadu_ps(k, s.as_ptr().add(b0))));
    }
}

/// 12-28: as [`dot_rows_vnni512`] with the weights in 16-bit lanes (32 per register) and the factors of 16 blocks at once.
/// NX = xs.len() as a constant: the running sums stay in registers (with a variable count they went through memory every
/// block, which made the 12-27 kernels wait ~12 cycles per block instead of ~5).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,fma")]
unsafe fn dot_rows16_vnni512<const NX: usize>(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let (kb, w) = (m.k / 32, r1 - r0);
    debug_assert_eq!(NX, xs.len());
    let x2 = dot_inputs16(xs, m.k);
    let t: [u8; 64] = std::array::from_fn(|i| ((i / 4 + i % 2) % 16) as u8);
    let sh = _mm512_set1_epi32(4 << 16);
    let perm = _mm512_loadu_si512(t.as_ptr().cast());
    let (m12, al, ah) = (_mm512_set1_epi16(0xFFF), _mm512_set1_epi16(DOT_A as i16), _mm512_set1_epi16((DOT_A >> 16) as i16));
    let (one, zero) = (_mm512_set1_epi8(1), _mm512_setzero_si512());
    let mt: [f32; 16] = std::array::from_fn(|e| m.modv(e));
    let mt = _mm512_loadu_ps(mt.as_ptr());
    let mut f = [[0f32; 16]; NX];
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mods = m.words.as_ptr().add(m.n * m.wpr + i * m.mpr);
        let mut acc = [_mm512_setzero_ps(); NX];
        for b0 in (0..kb).step_by(16) {
            let n = (kb - b0).min(16);
            dot_factors512(mods, b0, n, mt, xs, &mut f);
            for b in b0..b0 + n {
                let p = row.add(b * 4);
                let c = _mm512_broadcast_i32x4(_mm_loadu_si128(p.cast()));
                let v = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(perm, c), sh), m12);
                // v * A mod 2^32 in two halves, then the sum of its four signed bytes
                let lo = _mm512_mullo_epi16(v, al);
                let hi = _mm512_add_epi16(_mm512_mulhi_epu16(v, al), _mm512_mullo_epi16(v, ah));
                let wv = _mm512_add_epi16(_mm512_maddubs_epi16(one, lo), _mm512_maddubs_epi16(one, hi));
                for j in 0..NX {
                    let d = _mm512_dpwssd_epi32(zero, wv, _mm512_loadu_si512(x2.as_ptr().add(j * m.k + b * 32).cast()));
                    let a = acc.get_unchecked_mut(j);
                    *a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(*f.get_unchecked(j).get_unchecked(b - b0)), *a);
                }
            }
        }
        for (j, v) in acc.iter().enumerate() {
            y[j * w + i - r0] = m.aux[i] * m.tphi * _mm512_reduce_add_ps(*v);
        }
    }
}

fn dot_inputs16(xs: &[(&[i8], &[f32])], k: usize) -> Vec<i16> {
    let mut v = Vec::with_capacity(xs.len() * k);
    for (q, _) in xs {
        v.extend(q[..k].iter().map(|&b| i16::from(b)));
    }
    v
}

/// 12-28: as [`dot_rows_avx2`] with the weights in 16-bit lanes (processors without AVX-512).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows16_avx2<const NX: usize>(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let (kb, w) = (m.k / 32, r1 - r0);
    debug_assert_eq!(NX, xs.len());
    let x2 = dot_inputs16(xs, m.k);
    let t: [u8; 64] = std::array::from_fn(|i| ((i / 4 + i % 2) % 16) as u8);
    let p: [__m256i; 2] = std::array::from_fn(|h| _mm256_loadu_si256(t.as_ptr().add(32 * h).cast()));
    let (m12, al, ah) = (_mm256_set1_epi16(0xFFF), _mm256_set1_epi16(DOT_A as i16), _mm256_set1_epi16((DOT_A >> 16) as i16));
    let one = _mm256_set1_epi8(1);
    let mt: [f32; 16] = std::array::from_fn(|e| m.modv(e));
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mods = m.words.as_ptr().add(m.n * m.wpr + i * m.mpr);
        let mut acc = [_mm256_setzero_ps(); NX];
        for b in 0..kb {
            let q = row.add(b * 4);
            let c = _mm256_broadcastsi128_si256(_mm_loadu_si128(q.cast()));
            let win = |ph: __m256i| {
                let v = _mm256_shuffle_epi8(c, ph);
                let v = _mm256_and_si256(_mm256_blend_epi16::<0xAA>(v, _mm256_srli_epi16::<4>(v)), m12);
                let lo = _mm256_mullo_epi16(v, al);
                let hi = _mm256_add_epi16(_mm256_mulhi_epu16(v, al), _mm256_mullo_epi16(v, ah));
                _mm256_add_epi16(_mm256_maddubs_epi16(one, lo), _mm256_maddubs_epi16(one, hi))
            };
            let (w0, w1) = (win(p[0]), win(p[1]));
            let gm = mt[((*mods.add(b / 8) >> (4 * (b % 8))) & 15) as usize];
            for (j, a) in acc.iter_mut().enumerate() {
                let s = xs.get_unchecked(j).1;
                let xp = x2.as_ptr().add(j * m.k + b * 32);
                let d = _mm256_add_epi32(_mm256_madd_epi16(w0, _mm256_loadu_si256(xp.cast())),
                                         _mm256_madd_epi16(w1, _mm256_loadu_si256(xp.add(16).cast())));
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(gm * *s.get_unchecked(b)), *a);
            }
        }
        for (j, v) in acc.iter().enumerate() {
            let h = _mm_add_ps(_mm256_castps256_ps128(*v), _mm256_extractf128_ps::<1>(*v));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            y[j * w + i - r0] = m.aux[i] * m.tphi * _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows_avx2(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let (kb, w, nx) = (m.k / 32, r1 - r0, xs.len());
    let x4 = dot_inputs(xs, m.k);
    let t = dot_windows().as_ptr().cast::<u8>();
    let p: [__m256i; 4] = std::array::from_fn(|h| _mm256_loadu_si256(t.add(32 * h).cast()));
    let (sh, m12, a) = (_mm256_set1_epi64x(4 << 32), _mm256_set1_epi32(0xFFF), _mm256_set1_epi32(DOT_A as i32));
    let (one8, one16) = (_mm256_set1_epi8(1), _mm256_set1_epi16(1));
    let mt: [f32; 16] = std::array::from_fn(|e| m.modv(e));
    for i in r0..r1 {
        let row = m.words.as_ptr().add(i * m.wpr);
        let mods = m.words.as_ptr().add(m.n * m.wpr + i * m.mpr);
        let mut acc = [_mm256_setzero_ps(); TILE];
        for b in 0..kb {
            let c = _mm256_broadcastsi128_si256(_mm_loadu_si128(row.add(b * 4).cast()));
            let mut wv = [_mm256_setzero_si256(); 4];
            for (d, &ph) in wv.iter_mut().zip(&p) {
                let v = _mm256_mullo_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(c, ph), sh), m12), a);
                *d = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, v), one16);
            }
            let gm = mt[((*mods.add(b / 8) >> (4 * (b % 8))) & 15) as usize];
            for (j, (_, s)) in xs.iter().enumerate() {
                let xp = x4.as_ptr().add(j * m.k + b * 32);
                let mut d = _mm256_setzero_si256();
                for (h, &v) in wv.iter().enumerate() {
                    d = _mm256_add_epi32(d, _mm256_madd_epi16(v, _mm256_loadu_si256(xp.add(8 * h).cast())));
                }
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(gm * *s.get_unchecked(b)), acc[j]);
            }
        }
        for (j, v) in acc.iter().enumerate().take(nx) {
            let h = _mm_add_ps(_mm256_castps256_ps128(*v), _mm256_extractf128_ps::<1>(*v));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            y[j * w + i - r0] = m.aux[i] * m.tphi * _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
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
unsafe fn rows_tile_vnni512<const NX: usize>(m: &HostNra, r0: usize, r1: usize, xs: &[(&[i8], &[f32])], y: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(NX, xs.len());
    let kb = m.k / 32;
    let np = kb / 2;
    // per token: [pair][16] scales (8 lanes block 2p, 8 lanes block 2p+1)
    let mut sv = vec![0f32; NX * np * 16];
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
        let mut acc = [_mm512_setzero_ps(); NX];
        for g in 0..ng {
            let mut ag = [_mm512_setzero_ps(); NX];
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
                for j in 0..NX {
                    let xv = _mm512_loadu_si512(xs.get_unchecked(j).0.as_ptr().add(p * 64).cast());
                    let sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                    let d = _mm512_dpbusd_epi32(zero, alv, sx);
                    let sc = _mm512_loadu_ps(sv.as_ptr().add((j * np + p) * 16));
                    ag[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sc, ag[j]);
                }
            }
            let gm = if m.ssfg { m.modv(((*mods.add(g / 8) >> (4 * (g % 8))) & 15) as usize) } else { 1.0 };
            let gv = _mm512_set1_ps(gm);
            for j in 0..NX {
                acc[j] = _mm512_fmadd_ps(ag[j], gv, acc[j]);
            }
        }
        let f = m.aux[i] * m.tphi;
        for j in 0..NX {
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

/// A job's fat pointer as two words, so workers read it from atomics (no lock per call). 1a (2026-12-14): the old
/// mutex every worker took after each new epoch plus an unconditional condvar notify cost ~10 us per `run`.
fn job_words(p: JobPtr) -> [usize; 2] {
    // SAFETY: a `*const dyn Trait` is two words (data, vtable)
    unsafe { std::mem::transmute::<*const JobFn, [usize; 2]>(p.0) }
}

fn job_from(w: [usize; 2]) -> JobPtr {
    // SAFETY: inverse of job_words; only dereferenced after the task claim proves the epoch (and so the job) is live
    JobPtr(unsafe { std::mem::transmute::<[usize; 2], *const JobFn>(w) })
}

/// Claim word: epoch (24 bits) << 40 | task count (20 bits) << 20 | next task index (20 bits). The count travels
/// with the epoch, so a successful claim always sees the count of the job it claims from.
const IDX_BITS: u32 = 20;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;
const EP_MASK: u64 = (1 << 24) - 1;

struct Shared {
    slot: AtomicU64,
    epoch: AtomicU64,
    done: AtomicUsize,
    /// the current job's fat pointer words, written before `epoch` is published. A worker may read the next job's
    /// words while it is being published, but it only calls the job after claiming a task of the epoch it read, and
    /// that claim fails once the epoch's tasks are all taken (which happens before the next job is written).
    job_data: AtomicUsize,
    job_vt: AtomicUsize,
    /// workers blocked on `cv` (only those need a notify)
    sleepers: AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    spin: std::time::Duration,
}

/// Persistent workers for the per-layer expert work (thread spawns per call would cost more than the work).
pub struct Pool {
    sh: Arc<Shared>,
    workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// one caller at a time; holds the last epoch
    call: Mutex<u64>,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let spin_us = std::env::var("ATSE_MOE_CPU_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(2000u64);
        let sh = Arc::new(Shared {
            slot: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job_data: AtomicUsize::new(0),
            job_vt: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            stop: std::sync::atomic::AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            spin: std::time::Duration::from_micros(spin_us),
        });
        let workers = threads.saturating_sub(1);
        let pin = pin_plan(workers);
        let handles = (0..workers)
            .map(|i| {
                let sh = sh.clone();
                let cpu = pin.as_ref().map(|p| p[i]);
                std::thread::Builder::new().name("atse-moe-cpu".into()).spawn(move || {
                    if let Some(c) = cpu {
                        pin_current_thread(c);
                    }
                    worker(sh)
                }).expect("moe cpu worker")
            })
            .collect();
        Pool { sh, workers, handles, call: Mutex::new(0) }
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
        let mut last = self.call.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &self.sh;
        // SAFETY: lifetime erased; every task of this epoch completes before run returns (done == n below).
        let ptr = JobPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const JobFn>(f as *const (dyn Fn(usize) + Sync + '_))
        });
        assert!((n as u64) < IDX_MASK, "moe cpu pool: too many tasks ({n})");
        let ep = (*last + 1) & EP_MASK;
        *last = ep;
        let w = job_words(ptr);
        sh.done.store(0, Ordering::Relaxed);
        sh.job_data.store(w[0], Ordering::Relaxed);
        sh.job_vt.store(w[1], Ordering::Relaxed);
        sh.slot.store(ep << 40 | (n as u64) << IDX_BITS, Ordering::Release);
        sh.epoch.store(ep, Ordering::SeqCst);
        if sh.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            sh.cv.notify_all();
        }
        take_tasks(sh, ep, ptr);
        while sh.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
    }
}

/// 12-17: which logical CPU each worker is pinned to, or None (the OS places them). Measured 12-16 (Ryzen 9 7900):
/// unpinned, the same decode step took 141-176 us of CPU expert time per layer in some server starts and 172-223 in
/// others. Modes (ATSE_MOE_CPU_PIN):
/// - `1`: worker i on logical CPU (i + 1) * ATSE_MOE_CPU_PIN_STRIDE (default 2: SMT siblings are adjacent on Windows
///   and Linux), one physical core each, core 0 left to the engine thread and the OS.
/// - `ccd` (12-18 task 3): every worker on one CCD (L3 domain): logical CPUs 1 .. ATSE_MOE_CCD_CPUS - 1 (default half
///   the logical CPUs, the 7900's CCD 0 with its SMT siblings), so the workers share one L3 and never cross the fabric.
/// - `ccd1`: the same on the second CCD (logical CPUs ATSE_MOE_CCD_CPUS ..), leaving CCD 0 to the engine thread.
/// - a list such as `2,4,6` or `12-23` or `1-11:2` (start-end[:step]): exactly these CPUs, in order.
fn pin_plan(workers: usize) -> Option<Vec<usize>> {
    let mode = std::env::var("ATSE_MOE_CPU_PIN").unwrap_or_default();
    let mode = mode.trim();
    if mode.is_empty() || mode == "0" || workers == 0 {
        return None;
    }
    let logical = std::thread::available_parallelism().map_or(0, |v| v.get()).min(64);
    let env_num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let plan = match pin_plan_for(mode, workers, logical, env_num("ATSE_MOE_CPU_PIN_STRIDE"), env_num("ATSE_MOE_CCD_CPUS")) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[atse] ATSE_MOE_CPU_PIN={mode}: {e}: not pinned");
            return None;
        }
    };
    eprintln!("[atse] MoE CPU workers pinned to logical CPUs {plan:?}");
    Some(plan)
}

/// pin_plan without the environment (tests): the CPU of each of `workers` workers for `mode` on `logical` CPUs.
fn pin_plan_for(mode: &str, workers: usize, logical: usize, stride: Option<usize>, ccd: Option<usize>)
    -> Result<Vec<usize>, String> {
    let ccd = ccd.unwrap_or(logical / 2).max(1);
    let plan: Vec<usize> = match mode {
        "1" => {
            let st = stride.unwrap_or(2).max(1);
            (0..workers).map(|i| (i + 1) * st).collect()
        }
        "ccd" | "ccd0" => (1..ccd).take(workers).collect(),
        "ccd1" => (ccd..(2 * ccd).min(logical)).take(workers).collect(),
        list => {
            let mut v = Vec::new();
            for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let (range, step) = part.split_once(':').unwrap_or((part, "1"));
                let step: usize = step.parse().map_err(|_| format!("bad step in '{part}'"))?;
                let (a, b) = range.split_once('-').unwrap_or((range, range));
                let a: usize = a.trim().parse().map_err(|_| format!("bad CPU in '{part}'"))?;
                let b: usize = b.trim().parse().map_err(|_| format!("bad CPU in '{part}'"))?;
                if step == 0 || b < a {
                    return Err(format!("bad range '{part}'"));
                }
                v.extend((a..=b).step_by(step));
            }
            v.truncate(workers);
            v
        }
    };
    if plan.len() < workers {
        return Err(format!("{workers} workers but only {} CPUs in the plan", plan.len()));
    }
    if let Some(&c) = plan.iter().find(|&&c| c >= logical) {
        return Err(format!("CPU {c} is not below {logical} logical CPUs"));
    }
    Ok(plan)
}

#[cfg(windows)]
fn pin_current_thread(cpu: usize) {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
    }
    // SAFETY: plain Win32 calls on the current thread's pseudo handle
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) };
}

#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    // SAFETY: pid 0 = the calling thread; the mask outlives the call
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
}

#[cfg(not(any(windows, target_os = "linux")))]
fn pin_current_thread(_cpu: usize) {}  // macOS: no thread affinity API; the OS places the workers

fn take_tasks(sh: &Shared, ep: u64, f: JobPtr) {
    loop {
        let v = sh.slot.load(Ordering::Acquire);
        let (n, i) = ((v >> IDX_BITS) & IDX_MASK, v & IDX_MASK);
        if v >> 40 != ep || i >= n {
            return;
        }
        if sh.slot.compare_exchange_weak(v, v + 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            // SAFETY: task i of epoch ep (count n from the same word) is claimed by this thread only; the job lives
            // until done == n.
            unsafe { (*f.0)(i as usize) };
            sh.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn worker(sh: Arc<Shared>) {
    let mut seen = 0u64;
    loop {
        let t0 = std::time::Instant::now();
        let mut spins = 0u32;
        while sh.epoch.load(Ordering::Acquire) == seen {
            spins = spins.wrapping_add(1);
            if spins % 256 != 0 || t0.elapsed() < sh.spin {
                std::hint::spin_loop();
                continue;
            }
            let mut g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            sh.sleepers.fetch_add(1, Ordering::SeqCst);
            while sh.epoch.load(Ordering::SeqCst) == seen && !sh.stop.load(Ordering::SeqCst) {
                g = sh.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            sh.sleepers.fetch_sub(1, Ordering::SeqCst);
            break;
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        let ep = sh.epoch.load(Ordering::Acquire);
        seen = ep;
        let f = job_from([sh.job_data.load(Ordering::Acquire), sh.job_vt.load(Ordering::Acquire)]);
        take_tasks(&sh, ep, f);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::SeqCst);
        self.sh.epoch.store(u64::MAX, Ordering::SeqCst);         // != any 24-bit epoch
        {
            let _g = self.sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.sh.cv.notify_all();
        }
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

/// T3 (2026-12-16): ATSE_MOE_CPU_F32=1 runs 5- / 6-bit CPU experts with f32 activations (no int8 quantization of x or
/// of silu(g) u w): a slow reference to measure what the int8 activations cost in KL (the GPU kernels quantize the
/// same way as the default CPU path). NRA matrices keep the int8 path.
fn cpu_f32() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let on = std::env::var("ATSE_MOE_CPU_F32").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!("[atse] ATSE_MOE_CPU_F32=1: 5/6-bit CPU experts with f32 activations (reference, slow)");
        }
        on
    })
}

impl HostQ6 {
    /// y[i - r0] = row i . x (f32 x, no activation quantization), rows r0..r1.
    fn rows_f32(&self, r0: usize, r1: usize, x: &[f32], y: &mut [f32]) {
        let (kb, gpr) = (self.k / 32, self.k / self.group);
        for i in r0..r1 {
            let mut acc = 0f64;
            for b in 0..kb {
                let c = self.block_scalar(i, b);
                let xs = &x[b * 32..b * 32 + 32];
                let d: f32 = c.iter().zip(xs).map(|(&a, &v)| f32::from(a) * v).sum();
                acc += f64::from(self.scales[i * gpr + (b >> self.gsh)] * d);
            }
            y[i - r0] = acc as f32;
        }
    }
}

/// experts() with f32 activations for 5- / 6-bit experts (cpu_f32): per slot gate / up rows in chunks, then
/// a = silu(g) u w, then the down rows summed into out[token]. out is zeroed by the caller.
fn experts_f32(pool: &Pool, x: &[f32], h: usize, inter: usize, slots: &[(usize, &HostExpert, f32)], out: &mut [f32]) {
    let ns = slots.len();
    let mut gu = vec![0f32; ns * 2 * inter];
    let gch = inter.div_ceil(GU_ROWS);
    {
        let gp = SyncPtr(gu.as_mut_ptr());
        let gp = &gp;
        pool.run(ns * 2 * gch, &|task| {
            let (s, rest) = (task / (2 * gch), task % (2 * gch));
            let (part, ch) = (rest / gch, rest % gch);
            let (tok, ex, _) = slots[s];
            // the caller checked every matrix of every slot is 5- / 6-bit or bf16
            let m = if part == 0 { &ex.g } else { &ex.u };
            let (r0, r1) = (ch * GU_ROWS, ((ch + 1) * GU_ROWS).min(inter));
            // SAFETY: disjoint rows [r0, r1) of (slot, part)
            let dst = unsafe { std::slice::from_raw_parts_mut(gp.0.add((s * 2 + part) * inter + r0), r1 - r0) };
            m.rows_f32(r0, r1, &x[tok * h..(tok + 1) * h], dst);
        });
    }
    let act: Vec<f32> = (0..ns).flat_map(|s| {
        let w = slots[s].2;
        let (g, u) = (&gu[s * 2 * inter..s * 2 * inter + inter], &gu[s * 2 * inter + inter..(s + 1) * 2 * inter]);
        (0..inter).map(move |j| g[j] / (1.0 + (-g[j]).exp()) * u[j] * w)
    }).collect();
    let dch = h.div_ceil(DN_ROWS);
    let op = SyncPtr(out.as_mut_ptr());
    let (op, act) = (&op, &act);
    pool.run(dch, &|ch| {
        let (r0, r1) = (ch * DN_ROWS, ((ch + 1) * DN_ROWS).min(h));
        let mut y = [0f32; DN_ROWS];
        for (s, &(tok, ex, _)) in slots.iter().enumerate() {
            let m = &ex.d;
            m.rows_f32(r0, r1, &act[s * inter..(s + 1) * inter], &mut y[..r1 - r0]);
            // SAFETY: rows [r0, r1) belong to this task only
            let dst = unsafe { std::slice::from_raw_parts_mut(op.0.add(tok * h + r0), r1 - r0) };
            dst.iter_mut().zip(&y[..r1 - r0]).for_each(|(o, v)| *o += v);
        }
    });
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// 12-19 (U0): a buffer of the expert step, kept for the next one instead of freed. The step needs five of 30-100 KB per
/// layer; with some heap layouts Windows gives such blocks back to the system and commits them again each time (page
/// faults, ~70 us per allocation, ~150 us per layer), which made MTP verify steps 1.6x slower on some files. The content is
/// initialized but unspecified (what the previous step left).
pub struct Scratch(Vec<f32>);

/// Larger buffers (long prompt chunks) are freed: 4 MB.
const SCRATCH_KEEP: usize = 1 << 20;

impl Scratch {
    pub fn f32(n: usize) -> Scratch {
        let mut v = SCRATCH.with(|s| s.borrow_mut().pop()).unwrap_or_default();
        v.resize(n, 0.0);
        Scratch(v)
    }

    /// At least n bytes, read and written as i8 ([`Scratch::as_i8`]).
    fn bytes(n: usize) -> Scratch {
        Self::f32(n.div_ceil(4))
    }

    fn as_i8(&self) -> &[i8] {
        // SAFETY: i8 has alignment 1 and no invalid bit patterns; the range is the buffer's own memory
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 4) }
    }
}

impl std::ops::Deref for Scratch {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        if v.capacity() <= SCRATCH_KEEP {
            // try_with: the thread may be exiting
            let _ = SCRATCH.try_with(|s| {
                let mut s = s.borrow_mut();
                if s.len() < 16 {
                    s.push(v);
                }
            });
        }
    }
}

// ------------------------------------------------------------------------ guessing the next layer's experts (12-31)

/// Logical CPUs that share one L3 cache (CPUID), 0 = unknown.
fn l3_share() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        let v = __cpuid(0);
        let leaf = if v.ebx == 0x6874_7541 { 0x8000_001d } else if v.ebx == 0x756e_6547 { 4 } else { return 0 };
        if __cpuid(leaf & 0x8000_0000).eax < leaf {
            return 0;
        }
        for i in 0..8 {
            let r = __cpuid_count(leaf, i);
            match (r.eax & 31, r.eax >> 5 & 7) {
                (0, _) => break,
                (_, 3) => return (r.eax >> 14 & 0xfff) as usize + 1,
                _ => {}
            }
        }
    }
    0
}

/// Caches the workers are spread over, and logical CPUs per cache. The tasks of a row range always go to the same cache first, so
/// what [`Guess::fetch`] read ahead is found there. One cache: no difference.
fn sides() -> (usize, usize) {
    static V: OnceLock<(usize, usize)> = OnceLock::new();
    *V.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(1, |v| v.get());
        // ATSE_MOE_L3: logical CPUs per L3 cache, for tests (0: as one cache)
        let share = std::env::var("ATSE_MOE_L3").ok().and_then(|v| v.trim().parse().ok()).unwrap_or_else(l3_share);
        if share == 0 || share >= logical { (1, logical.max(1)) } else { (logical.div_ceil(share).min(8), share) }
    })
}

fn current_cpu() -> usize {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcessorNumber() -> u32;
        }
        // SAFETY: plain Win32 call
        unsafe { GetCurrentProcessorNumber() as usize }
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_getcpu() -> i32;
        }
        // SAFETY: plain libc call
        unsafe { sched_getcpu().max(0) as usize }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// Tasks 0 .. n shared out by cache: cache s starts with its own stretch and then helps the others.
struct Split {
    next: [AtomicUsize; 8],
    n: usize,
    k: usize,
    share: usize,
}

impl Split {
    fn new(n: usize) -> Split {
        let (k, share) = sides();
        Split { next: std::array::from_fn(|s| AtomicUsize::new(n * s.min(k) / k)), n, k, share }
    }

    fn side(&self) -> usize {
        if self.k == 1 { 0 } else { (current_cpu() / self.share).min(self.k - 1) }
    }

    /// One task for this thread; None when all are taken. `help`: also other caches' tasks.
    fn take(&self, help: bool) -> Option<usize> {
        let s = self.side();
        for d in 0..if help { self.k } else { 1 } {
            let q = (s + d) % self.k;
            let end = self.n * (q + 1) / self.k;
            if self.next[q].load(Ordering::Relaxed) < end {
                let i = self.next[q].fetch_add(1, Ordering::Relaxed);
                if i < end {
                    return Some(i);
                }
            }
        }
        None
    }
}

/// f(0..n), every task once, each by the cache its number belongs to if that one has time.
fn run_split(pool: &Pool, n: usize, f: &(dyn Fn(usize) + Sync)) {
    if sides().0 == 1 || pool.threads() == 1 {
        return pool.run(n, f);
    }
    let q = Split::new(n);
    // n calls and n tasks: a call finds every stretch empty only if n other calls have taken one
    pool.run(n, &|_| f(q.take(true).expect("as many tasks as calls")));
}

/// Reads bytes into this core's cache; false: `stop` came.
#[inline]
fn warm(b: &[u8], stop: &dyn Fn() -> bool) -> bool {
    for c in b.chunks(4096) {
        if stop() {
            return false;
        }
        let mut x = 0u8;
        for l in c.iter().step_by(64) {
            // SAFETY: a valid reference; volatile so that the read is not removed
            x ^= unsafe { std::ptr::read_volatile(l) };
        }
        std::hint::black_box(x);
    }
    true
}

impl HostMat {
    /// The bytes rows_tile reads for rows r0 .. r1 (codes, then scales).
    fn row_bytes(&self, r0: usize, r1: usize) -> [&[u8]; 2] {
        fn cut(b: &[u8], n: usize, r0: usize, r1: usize) -> &[u8] {
            let w = b.len() / n.max(1);
            &b[r0 * w..r1 * w]
        }
        match self {
            HostMat::Nra(m) => {
                let w = m.words_bytes();
                let (a, b) = w.split_at((m.n * m.wpr * 4).min(w.len()));
                [cut(a, m.n, r0, r1), cut(b, m.n, r0, r1)]
            }
            HostMat::Q6(m) => {
                // SAFETY: f32 slice reinterpreted as its bytes
                let s = unsafe { std::slice::from_raw_parts(m.scales.as_ptr().cast::<u8>(), m.scales.len() * 4) };
                [cut(m.dev_codes(), m.n, r0, r1), cut(s, m.n, r0, r1)]
            }
            HostMat::Bf16(m) => [cut(m.bytes(), self.n(), r0, r1), &[]],
        }
    }
}

/// A layer's router in 8 bits (one scale a row), to guess the layer's experts from the input of the layer before it. The guess only
/// decides what is read into the cache early: results never depend on it.
pub struct Guess {
    w: Vec<i8>,
    s: Vec<f32>,
    h: usize,
}

impl Guess {
    /// w: router weights [experts][h].
    pub fn new(w: &[f32], h: usize) -> Guess {
        let (mut q, mut s) = (Vec::with_capacity(w.len()), Vec::with_capacity(w.len() / h));
        for r in w.chunks_exact(h) {
            let m = r.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) / 127.0;
            s.push(m);
            q.extend(r.iter().map(|v| (v / m).round() as i8));
        }
        Guess { w: q, s, h }
    }

    fn dot(w: &[i8], x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if simd() {
            // SAFETY: checked above
            return unsafe { dot_i8_f32(w, x) };
        }
        w.iter().zip(x).map(|(&a, &b)| a as f32 * b).sum()
    }

    /// The likeliest experts of `cold` for the t rows of x, best first, at most `most`.
    pub fn rank(&self, pool: &Pool, x: &[f32], t: usize, cold: &(dyn Fn(usize) -> bool + Sync), most: usize) -> Vec<usize> {
        let (h, ne) = (self.h, self.s.len());
        let mut y = vec![0f32; t * ne];
        let yp = SyncPtr(y.as_mut_ptr());
        let yp = &yp;
        const PART: usize = 16;
        pool.run(ne.div_ceil(PART), &|p| {
            for e in p * PART..((p + 1) * PART).min(ne) {
                for r in 0..t {
                    let v = Self::dot(&self.w[e * h..(e + 1) * h], &x[r * h..(r + 1) * h]) * self.s[e];
                    // SAFETY: entry (r, e) belongs to this task only
                    unsafe { *yp.0.add(r * ne + e) = v };
                }
            }
        });
        let mut p = vec![0f32; ne];
        for r in y.chunks_exact(ne) {
            let m = r.iter().fold(f32::MIN, |m, &v| m.max(v));
            let e: Vec<f32> = r.iter().map(|v| (v - m).exp()).collect();
            let z = 1.0 / e.iter().sum::<f32>();
            p.iter_mut().zip(&e).for_each(|(a, b)| *a += b * z);
        }
        let mut o: Vec<usize> = (0..ne).filter(|&e| cold(e)).collect();
        let n = most.min(o.len());
        if n > 0 && n < o.len() {
            o.select_nth_unstable_by(n - 1, |&a, &b| p[b].total_cmp(&p[a]));
        }
        o.truncate(n);
        o.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
        o
    }

    /// Reads the guessed experts into the caches of the cores that will compute their rows, until `stop`. Returns the parts read.
    pub fn fetch(pool: &Pool, ex: &[&HostExpert], stop: &(dyn Fn() -> bool + Sync)) -> usize {
        let k = sides().0;
        // per cache: experts in order, each one's stretch of the gate, up and down rows in parts as the tasks of `experts`
        let mut parts: Vec<Vec<(&HostMat, usize, usize)>> = vec![Vec::new(); k];
        for e in ex {
            for (m, rows) in [(&e.g, GU_ROWS), (&e.u, GU_ROWS), (&e.d, DN_ROWS)] {
                let n = m.n().div_ceil(rows);
                for (s, v) in parts.iter_mut().enumerate() {
                    v.extend((n * s / k..n * (s + 1) / k).map(|c| (m, c * rows, ((c + 1) * rows).min(m.n()))));
                }
            }
        }
        let next: Vec<AtomicUsize> = (0..k).map(|_| AtomicUsize::new(0)).collect();
        let (read, share) = (AtomicUsize::new(0), sides().1);
        pool.run(pool.threads(), &|_| {
            let s = if k == 1 { 0 } else { (current_cpu() / share).min(k - 1) };
            while let Some(&(m, r0, r1)) = parts[s].get(next[s].fetch_add(1, Ordering::Relaxed)) {
                if !m.row_bytes(r0, r1).into_iter().all(|b| warm(b, stop)) {
                    return;
                }
                read.fetch_add(1, Ordering::Relaxed);
            }
        });
        read.into_inner()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len().min(x.len()) / 32 * 32;
    let mut a = [_mm256_setzero_ps(); 4];
    for i in (0..n).step_by(32) {
        for (j, a) in a.iter_mut().enumerate() {
            let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(w.as_ptr().add(i + j * 8).cast())));
            *a = _mm256_fmadd_ps(c, _mm256_loadu_ps(x.as_ptr().add(i + j * 8)), *a);
        }
    }
    sum8(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])))
        + w[n..].iter().zip(&x[n..]).map(|(&a, &b)| a as f32 * b).sum::<f32>()
}

/// out[t][h] = sum over `slots` (token, expert, routing weight) of w * down(silu(gate x) * up x). out is overwritten
/// (zero for tokens without a slot). x: [t][h]. Slots are grouped by expert, so a prompt step decodes each weight
/// block once per TILE tokens routed to that expert.
pub fn experts(pool: &Pool, x: &[f32], h: usize, inter: usize, t: usize, slots: &[(usize, &HostExpert, f32)], out: &mut [f32]) {
    out[..t * h].fill(0.0);
    if slots.is_empty() {
        return;
    }
    if cpu_f32() && slots.iter().all(|s| [&s.1.g, &s.1.u, &s.1.d].iter().all(|m| matches!(m, HostMat::Q6(_) | HostMat::Bf16(_)))) {
        experts_f32(pool, x, h, inter, slots, out);
        return;
    }
    let ns = slots.len();
    // groups of slots by expert (address), each split in tiles of <= TILE slots
    // T3 (2026-12-16): keyed by the expert's first slot, not its address (heap addresses differ per process; phase 4
    // used to sum in tile order, which changed the result from run to run: KL on ref_96 0.02252 vs 0.02349, same
    // settings). Phase 4 now sums in slot order, so this order only groups the work.
    let mut first: std::collections::HashMap<usize, usize> = std::collections::HashMap::with_capacity(ns);
    for (s, sl) in slots.iter().enumerate() {
        first.entry(sl.1 as *const HostExpert as usize).or_insert(s);
    }
    let mut order: Vec<usize> = (0..ns).collect();
    order.sort_by_key(|&s| (first[&(slots[s].1 as *const HostExpert as usize)], s));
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
    // 1a (2026-12-14): with few slots (decode, small batches) the input / activation quantization is ~1 us of work:
    // done on this thread instead of a pool round trip
    let small = ns <= 8;
    let run_small = |n: usize, f: &(dyn Fn(usize) + Sync)| if small { (0..n).for_each(f) } else { pool.run(n, f) };
    let ph0 = std::time::Instant::now();
    // phase 1: x * c quantized per (slot, part) -> xq[slot][part]
    let kb = h / 32;
    let mut xq = Scratch::bytes(ns * 2 * h);
    let mut xsc = Scratch::f32(ns * 2 * kb);
    let dbg = std::env::var("ATSE_MOE_CPU_PHASES").is_ok();
    let ph0a = std::time::Instant::now();
    let tmax: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();   // U0: per phase: slowest task, last start
    let note = |ph: usize, t0: std::time::Instant, base: std::time::Instant| {
        tmax[ph * 2].fetch_max(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        tmax[ph * 2 + 1].fetch_max((t0 - base).as_nanos() as u64, Ordering::Relaxed);
    };
    {
        let (qp, sp) = (SyncPtr(xq.as_mut_ptr().cast()), SyncPtr(xsc.as_mut_ptr()));
        let (qp, sp) = (&qp, &sp);
        run_small(ns * 2, &|task| {
            let tt = std::time::Instant::now();
            let (s, part) = (task / 2, task % 2);
            let (tok, ex, _) = slots[s];
            let m = if part == 0 { &ex.g } else { &ex.u };
            // SAFETY: disjoint (slot, part) ranges
            let q = unsafe { std::slice::from_raw_parts_mut((qp.0 as *mut i8).add(task * h), h) };
            let sc = unsafe { std::slice::from_raw_parts_mut(sp.0.add(task * kb), kb) };
            m.quant_act(&x[tok * h..(tok + 1) * h], q, sc);
            if dbg { note(0, tt, ph0a); }
        });
    }
    let ph1 = std::time::Instant::now();
    // phase 2: gate / up rows per (tile, part, row chunk) -> gu[slot][part][inter]
    let mut gu = Scratch::f32(ns * 2 * inter);
    let gch = inter.div_ceil(GU_ROWS);
    let ph1a = std::time::Instant::now();
    {
        let gp = SyncPtr(gu.as_mut_ptr());
        let (gp, xq, xsc, tiles) = (&gp, xq.as_i8(), &xsc, &tiles);
        // numbered by rows first: a cache keeps the same rows of every expert (run_split)
        run_split(pool, tiles.len() * 2 * gch, &|task| {
            let tt = std::time::Instant::now();
            let (ch, rest) = (task / (2 * tiles.len()), task % (2 * tiles.len()));
            let (ti, part) = (rest / 2, rest % 2);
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
            if dbg { note(1, tt, ph1a); }
        });
    }
    let ph2 = std::time::Instant::now();
    // phase 3: a = silu(g) u w, quantized for the down matrix -> aq[slot]
    let ib = inter / 32;
    let mut aq = Scratch::bytes(ns * inter);
    let mut asc = Scratch::f32(ns * ib);
    {
        let (qp, sp) = (SyncPtr(aq.as_mut_ptr().cast()), SyncPtr(asc.as_mut_ptr()));
        let (qp, sp, gu) = (&qp, &sp, &gu);
        run_small(ns, &|s| {
            let (_, ex, w) = slots[s];
            let g = &gu[s * 2 * inter..s * 2 * inter + inter];
            let u = &gu[s * 2 * inter + inter..(s + 1) * 2 * inter];
            let a: Vec<f32> = (0..inter).map(|j| g[j] / (1.0 + (-g[j]).exp()) * u[j] * w).collect();
            // SAFETY: disjoint slot ranges
            let q = unsafe { std::slice::from_raw_parts_mut((qp.0 as *mut i8).add(s * inter), inter) };
            let sc = unsafe { std::slice::from_raw_parts_mut(sp.0.add(s * ib), ib) };
            ex.d.quant_act(&a, q, sc);
        });
    }
    let ph3 = std::time::Instant::now();
    // phase 4: down rows per row chunk, every tile; summed into out[token]
    let dch = h.div_ceil(DN_ROWS);
    let op = SyncPtr(out.as_mut_ptr());
    let (op, aq, asc, tiles) = (&op, aq.as_i8(), &asc, &tiles);
    run_split(pool, dch, &|ch| {
        let (r0, r1) = (ch * DN_ROWS, ((ch + 1) * DN_ROWS).min(h));
        let w = r1 - r0;
        let mut y = [0f32; TILE * DN_ROWS];
        // T5 (2026-12-16): each slot's rows kept, then summed into out[token] in slot order (the token's routing order),
        // so a token's sum does not depend on the other tokens of the step: a verify step of MTP drafts gives the
        // same bits as one-token decoding (exact speculative decoding), in every process.
        let mut ys = vec![0f32; ns * w];
        for tile in tiles.iter() {
            let ex = slots[tile[0]].1;
            let xs: Vec<(&[i8], &[f32])> = tile.iter()
                .map(|&s| (&aq[s * inter..(s + 1) * inter], &asc[s * ib..(s + 1) * ib]))
                .collect();
            ex.d.rows_tile(r0, r1, &xs, &mut y);
            for (j, &s) in tile.iter().enumerate() {
                ys[s * w..(s + 1) * w].copy_from_slice(&y[j * w..(j + 1) * w]);
            }
        }
        for (s, sl) in slots.iter().enumerate() {
            // SAFETY: rows [r0, r1) belong to this task only
            let dst = unsafe { std::slice::from_raw_parts_mut(op.0.add(sl.0 * h + r0), w) };
            for (o, v) in dst.iter_mut().zip(&ys[s * w..(s + 1) * w]) {
                *o += v;
            }
        }
    });
    if std::env::var("ATSE_MOE_CPU_PHASES").is_ok() {
        let e = ph3.elapsed().as_secs_f64() * 1e6;
        eprintln!("phases us: slots {ns} quant {:.1} gu {:.1} act {:.1} down {e:.1}", (ph1 - ph0).as_secs_f64() * 1e6,
                  (ph2 - ph1).as_secs_f64() * 1e6, (ph3 - ph2).as_secs_f64() * 1e6);
        let q = slots.iter().filter(|s| matches!(s.1.g, HostMat::Q6(_))).count();
        let us = |i: usize| tmax[i].load(Ordering::Relaxed) as f64 / 1e3;
        eprintln!("phase2 us: t {t} tiles {} q5gate {q} alloc1 {:.1} alloc2 {:.1} task1 {:.1} start1 {:.1} task2 {:.1} start2 {:.1}",
                  tiles.len(), (ph0a - ph0).as_secs_f64() * 1e6, (ph1a - ph1).as_secs_f64() * 1e6, us(0), us(1), us(2), us(3));
    }
}

#[cfg(test)]
mod pin_tests {
    #[test]
    fn pin_plans() {
        assert_eq!(super::pin_plan_for("1", 3, 24, None, None).unwrap(), vec![2, 4, 6]);
        assert_eq!(super::pin_plan_for("ccd", 5, 24, None, None).unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(super::pin_plan_for("ccd1", 3, 24, None, None).unwrap(), vec![12, 13, 14]);
        assert!(super::pin_plan_for("ccd", 12, 24, None, None).is_err());   // 11 CPUs on CCD 0 besides CPU 0
        assert_eq!(super::pin_plan_for("1-11:2,12", 7, 24, None, None).unwrap(), vec![1, 3, 5, 7, 9, 11, 12]);
        assert!(super::pin_plan_for("2,30", 2, 24, None, None).is_err());
        assert!(super::pin_plan_for("x", 1, 24, None, None).is_err());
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

    #[test]
    fn rne_matches_round_ties_even() {
        for i in -140_000..=140_000 {
            let x = i as f32 / 1000.0;
            for v in [x, x + 0.0005, -0.5 + i as f32 / 1000.0] {
                assert_eq!(rne(v), v.round_ties_even(), "{v}");
            }
        }
        for h in -300..=300 {
            let v = h as f32 + 0.5;                                       // exact halves go to even
            assert_eq!(rne(v), v.round_ties_even(), "{v}");
        }
    }

    /// 1a: back-to-back jobs of varying size (decode-like 2..40 tasks, some single-task and sleeping gaps): every
    /// task of every job runs exactly once, none past the job's count.
    #[test]
    fn pool_runs_every_task_once() {
        let pool = Pool::new(8);
        let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        for r in 0..200_000usize {
            let n = 1 + (r * 7919) % 40;
            pool.run(n, &|i| {
                assert!(i < n, "task {i} of {n}");
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, h) in hits.iter().enumerate().take(41) {
                assert_eq!(h.swap(0, Ordering::Relaxed), usize::from(i < n), "run {r}: task {i} of {n}");
            }
            if r % 50_000 == 49_999 {
                std::thread::sleep(std::time::Duration::from_millis(5));   // workers go to sleep and must wake up
            }
        }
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

    /// 12-27: the trellis on the CPU: every version against a plain product with the decoded weights.
    #[test]
    fn dot_trellis_matches_decoded_weights() {
        let (n, k) = (40, 512);
        let p = atse_format::NraParams { kind: atse_format::NraKind::SsfGroup, bits: 4, table: atse_format::TABLE_DOT, group: 32, row_block: 0, lanes: 0 };
        let r = matrix(1, n * k, 5);
        let codes: Vec<u8> = r.iter().map(|v| (v.to_bits() >> 7 & 15) as u8).collect();
        let mods: Vec<u8> = r[..n * k / 32].iter().map(|v| (v.to_bits() >> 11 & 15) as u8).collect();
        let f = |n: usize, o: usize| -> Vec<u16> { (0..n).map(|i| atse_nra::ls16::encode(0.3 + ((i * 37 + o) % 1000) as f64 / 700.0)).collect() };
        let t = atse_nra::NraTensor::ssf(p, n, k, &codes, Some(&mods), f(n, 3), f(k, 11), None).unwrap();
        let (wd, ad) = crate::nra_device_fields(&t).unwrap();
        let m = HostNra::with_dot(&wd, &ad, n, k, 2, 4, 32, true).unwrap();
        assert!(HostNra::with_dot(&wd, &ad, n, k, 2, 4, 128, true).is_err());
        let w = t.decode_f32().unwrap();
        let toks: Vec<(Vec<f32>, Vec<i8>, Vec<f32>)> = (0..7).map(|j| {
            let x = matrix(1, k, 50 + j);
            let (mut q, mut s) = (vec![0i8; k], vec![0f32; k / 32]);
            m.quant(&x, &mut q, &mut s);
            let xr = (0..k).map(|c| f32::from(q[c]) * s[c / 32] / m.c()[c]).collect();
            (xr, q, s)
        }).collect();
        let xs: Vec<(&[i8], &[f32])> = toks.iter().map(|(_, q, s)| (&q[..], &s[..])).collect();
        let (r0, r1) = (5, 35);
        let refr: Vec<f32> = toks.iter().flat_map(|(x, _, _)| {
            (r0..r1).map(|i| (0..k).map(|c| f64::from(w[i * k + c]) * f64::from(x[c])).sum::<f64>() as f32).collect::<Vec<_>>()
        }).collect();
        let mut y = vec![0f32; 7 * (r1 - r0)];
        dot_rows_scalar(&m, r0, r1, &xs, &mut y);
        assert!(rel(&y, &refr) < 2e-6, "plain: {}", rel(&y, &refr));
        #[cfg(target_arch = "x86_64")]
        for v in 0..4 {
            if !(if v % 2 == 0 { simd() } else { vnni512() }) { eprintln!("version {v}: not on this CPU"); continue; }
            y.fill(0.0);
            // SAFETY: features checked above
            unsafe {
                match v {
                    0 => dot_rows_avx2(&m, r0, r1, &xs, &mut y),
                    1 => dot_rows_vnni512(&m, r0, r1, &xs, &mut y),
                    2 => by_inputs!(dot_rows16_avx2, &m, r0, r1, &xs, &mut y),
                    _ => by_inputs!(dot_rows16_vnni512, &m, r0, r1, &xs, &mut y),
                }
            };
            assert!(rel(&y, &refr) < 2e-6, "version {v}: {}", rel(&y, &refr));
            for nx in 1..7 {
                let mut few = vec![0f32; nx * (r1 - r0)];
                m.rows_tile(r0, r1, &xs[..nx], &mut few);
                assert!(rel(&few, &refr[..nx * (r1 - r0)]) < 2e-6, "{nx} inputs");
            }
            let mut one = vec![0f32; r1 - r0];
            m.rows(r0, r1, xs[3].0, xs[3].1, &mut one);
            assert!(rel(&one, &refr[3 * (r1 - r0)..4 * (r1 - r0)]) < 2e-6);
        }
    }

    /// 12-28: Qwen4's expert shapes in the trellis: a decode step's and a verify step's work, out of a small set (cache) and a
    /// large one (RAM). DOT_EXPERTS=1200 (2 GB), ATSE_DOT_CPU, ATSE_MOE_CPU_THREADS.
    #[test]
    #[ignore]
    fn bench_dot() {
        let (h, inter) = (2048usize, 512usize);
        let ne: usize = std::env::var("DOT_EXPERTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1200);
        let mut z = 88172645463325252u64;
        let kind = std::env::var("DOT_KIND").unwrap_or_default();       // empty: the trellis; q5u q6: plain; b3 b4: tables
        let mut mat = |n: usize, k: usize| {
            if kind.starts_with('q') {
                let (bits, g) = if kind == "q6" { (6usize, 128usize) } else { (5, 32) };
                let mut b: Vec<u8> = (0..n * k * bits / 64).flat_map(|_| { z ^= z << 13; z ^= z >> 7; z ^= z << 17; z.to_le_bytes() }).collect();
                b.extend((0..n * k / g).flat_map(|i| half::f16::from_f32(0.01 + (i % 7) as f32 * 0.001).to_le_bytes()));
                return HostMat::Q6(HostQ6::with_levels(&b, n, k, bits as u8, g, kind == "q5u").unwrap());
            }
            if kind.starts_with('b') {
                let bits = if kind == "b3" { 3usize } else { 4 };
                let nw = n * (k * bits / 32 + (k / 128).div_ceil(8));
                let words: Vec<u8> = (0..nw / 2 + 1).flat_map(|_| { z ^= z << 13; z ^= z >> 7; z ^= z << 17; z.to_le_bytes() }).take(nw * 4).collect();
                let aux: Vec<u8> = (0..n + k + (1 << bits) + 16).flat_map(|i| (0.5f32 + (i % 7) as f32 * 0.1).to_le_bytes()).collect();
                return HostMat::Nra(HostNra::new(&words, &aux, n, k, 2, bits as u8, 128).unwrap());
            }
            let nw = n * (k / 8 + (k / 32).div_ceil(8));
            let words: Vec<u8> = (0..nw / 2 + 1).flat_map(|_| { z ^= z << 13; z ^= z >> 7; z ^= z << 17; z.to_le_bytes() }).take(nw * 4).collect();
            let aux: Vec<u8> = (0..n + k + 32).flat_map(|i| (0.5f32 + (i % 7) as f32 * 0.1).to_le_bytes()).collect();
            HostMat::Nra(HostNra::with_dot(&words, &aux, n, k, 2, 4, 32, true).unwrap())
        };
        let exps: Vec<HostExpert> = (0..ne).map(|_| HostExpert { g: mat(inter, h), u: mat(inter, h), d: mat(h, inter) }).collect();
        let mb = exps[0].bytes() as f64 / 1e6;
        let p = pool();
        for set in if std::env::var("DOT_RAM").is_ok() { vec![ne] } else { vec![24usize, ne] } {
            for (t, ns) in [(1usize, 5usize), (4, 24)] {
                let x = matrix(t, h, 7);
                let mut out = vec![0f32; t * h];
                let mut us = Vec::new();
                for r in 0..240usize {
                    let slots: Vec<(usize, &HostExpert, f32)> = (0..ns).map(|j| (j % t, &exps[(r * ns + j) % set], 0.2f32)).collect();
                    let t0 = std::time::Instant::now();
                    experts(p, &x, h, inter, t, &slots, &mut out);
                    us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                us.sort_by(f64::total_cmp);
                let v = us[us.len() / 2];
                eprintln!("dot kernel {kind}{} threads {} | {} experts, {t} words, {ns} slots: {v:.0} us, {:.1} us per slot, {:.0} GB/s", dot_kernel(), p.threads(),
                          set, v / ns as f64, mb * ns as f64 / v * 1e6 / 1e3);
            }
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
    /// cargo test --release -p atse-runtime bench_read_ahead -- --ignored --nocapture: 12 experts of one step out of 1.5 GB, some of them read ahead.
    #[test]
    #[ignore]
    fn bench_read_ahead() {
        let (h, inter, n) = (2048usize, 512usize, 900usize);
        let codes = |a: usize, b: usize, s: usize| -> HostMat {
            let mut p: Vec<u8> = (0..a * b * 5 / 8).map(|i| (i * 31 + s * 7) as u8).collect();
            p.extend((0..a * (b / 128)).flat_map(|_| half::f16::from_f32(0.01).to_le_bytes()));
            HostMat::Q6(HostQ6::new(&p, a, b, 5).unwrap())
        };
        let ex: Vec<HostExpert> = (0..n).map(|i| HostExpert { g: codes(inter, h, i), u: codes(inter, h, i + 1), d: codes(h, inter, i + 2) }).collect();
        let x: Vec<f32> = (0..4 * h).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let (pool, mut out) = (pool(), vec![0f32; 4 * h]);
        println!("L3 shared by {} CPUs, sides {:?}, {} threads", l3_share(), sides(), pool.threads());
        for ahead in [0usize, 3, 6, 12, 0, 3, 6, 12] {
            let (mut us, mut rd) = (Vec::new(), Vec::new());
            for r in 0..n / 12 {
                let pick: Vec<&HostExpert> = (0..12).map(|j| &ex[(r * 12 + j) % n]).collect();
                let slots: Vec<(usize, &HostExpert, f32)> = pick.iter().enumerate().map(|(j, e)| (j % 4, *e, 0.1)).collect();
                let t = std::time::Instant::now();
                Guess::fetch(pool, &pick[..ahead], &|| false);
                rd.push(t.elapsed().as_secs_f64() * 1e6);
                let t = std::time::Instant::now();
                experts(pool, &x, h, inter, 4, &slots, &mut out);
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            us.sort_by(f64::total_cmp);
            rd.sort_by(f64::total_cmp);
            println!("{ahead:2} of 12 read ahead in {:.0} us: the step takes {:.0} us", rd[rd.len() / 2], us[us.len() / 2]);
        }
    }

    #[test]
    #[ignore]
    fn bench_real_shapes() {
        let (h, inter) = (2048, 512);
        let exps: Vec<HostExpert> = (0..64).map(|e| HostExpert {
            g: HostMat::Nra(host(inter, h, 3, Some(128), 1000 + e).0),
            u: HostMat::Nra(host(inter, h, 3, Some(128), 2000 + e).0),
            d: HostMat::Nra(host(h, inter, 3, Some(128), 3000 + e).0),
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

    /// Symmetric 6-bit g128 payload of w [n][k] (as the file format) and its dequantized values.
    fn q5_payload(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        q5_payload_g(w, n, k, 128)
    }

    fn q5_payload_g(w: &[f32], n: usize, k: usize, gs: usize) -> (Vec<u8>, Vec<f32>) {
        let mut codes = vec![0u8; n * k / 8 * 5];
        let mut scales = Vec::new();
        let mut deq = vec![0f32; n * k];
        for i in 0..n {
            for g in 0..k / gs {
                let v = &w[i * k + g * gs..i * k + g * gs + gs];
                let amax = v.iter().fold(0f32, |m, &a| m.max(a.abs()));
                let sh = half::f16::from_f32(amax / 15.0);
                let s = sh.to_f32();
                scales.extend_from_slice(&sh.to_le_bytes());
                for (j, &a) in v.iter().enumerate() {
                    let q = if s > 0.0 { (a / s).round().clamp(-16.0, 15.0) as i32 } else { 0 };
                    let idx = i * k + g * gs + j;
                    deq[idx] = q as f32 * s;
                    let (blk, e) = (idx / 32 * 20, idx % 32);
                    let c = (q + 16) as u8;
                    codes[blk + e % 16] |= (c & 15) << (4 * (e / 16));
                    codes[blk + 16 + e / 8] |= (c >> 4) << (e % 8);
                }
            }
        }
        codes.extend_from_slice(&scales);
        (codes, deq)
    }

    fn q6_payload(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        q6_payload_g(w, n, k, 128)
    }

    fn q6_payload_g(w: &[f32], n: usize, k: usize, gs: usize) -> (Vec<u8>, Vec<f32>) {
        let mut codes = vec![0u8; n * k / 4 * 3];
        let mut scales = Vec::new();
        let mut deq = vec![0f32; n * k];
        for i in 0..n {
            for g in 0..k / gs {
                let v = &w[i * k + g * gs..i * k + g * gs + gs];
                let amax = v.iter().fold(0f32, |m, &a| m.max(a.abs()));
                let sh = half::f16::from_f32(amax / 31.0);
                let s = sh.to_f32();
                scales.extend_from_slice(&sh.to_le_bytes());
                for (j, &a) in v.iter().enumerate() {
                    let q = if s > 0.0 { (a / s).round().clamp(-32.0, 31.0) as i32 } else { 0 };
                    let idx = i * k + g * gs + j;
                    deq[idx] = q as f32 * s;
                    let bit = idx * 6;
                    let code = (q + 32) as u32;
                    for b in 0..6 {
                        if code >> b & 1 == 1 {
                            codes[(bit + b) / 8] |= 1 << ((bit + b) % 8);
                        }
                    }
                }
            }
        }
        codes.extend_from_slice(&scales);
        (codes, deq)
    }

    #[test]
    fn q6_rows_match_dense() {
        q_rows_match_dense(6);
    }

    #[test]
    fn q5_rows_match_dense() {
        q_rows_match_dense(5);
    }

    // T3: the f32 reference rows equal the dequantized matrix times x (no activation quantization)
    #[test]
    fn q_rows_f32_match_dense() {
        for bits in [5u8, 6] {
            let (n, k) = (24, 256);
            let w = matrix(n, k, 3);
            let (payload, deq) = if bits == 5 { q5_payload(&w, n, k) } else { q6_payload(&w, n, k) };
            let m = HostQ6::new(&payload, n, k, bits).unwrap();
            let x = matrix(1, k, 4);
            let mut y = vec![0f32; n - 4];
            m.rows_f32(4, n, &x, &mut y);
            for i in 4..n {
                let r: f64 = (0..k).map(|j| f64::from(deq[i * k + j]) * f64::from(x[j])).sum();
                assert!((f64::from(y[i - 4]) - r).abs() <= 1e-4 * r.abs().max(1e-2), "bits {bits} row {i}: {} vs {r}", y[i - 4]);
            }
        }
    }

    fn q_rows_match_dense(bits: u8) {
        q_rows_match_dense_g(bits, 128);
    }

    // 12-19 (U0): the expert step reuses its buffers; what an earlier, larger step left in them must not change a result
    #[test]
    fn expert_step_ignores_old_scratch() {
        let (n, k) = (128, 256);
        let mk = |seed: u64| {
            let m = |a: usize, b: usize, s: u64| HostMat::Q6(HostQ6::with_group(&q5_payload_g(&matrix(a, b, s), a, b, 64).0, a, b, 5, 64).unwrap());
            HostExpert { g: m(n, k, seed), u: m(n, k, seed + 1), d: m(k, n, seed + 2) }
        };
        let (e0, e1) = (mk(1), mk(11));
        let pool = Pool::new(3);
        let x = matrix(4, k, 99);
        let small = [(0usize, &e0, 0.7f32), (0, &e1, 0.3)];
        let big: Vec<(usize, &HostExpert, f32)> = (0..4).flat_map(|t| [(t, &e0, 0.6f32), (t, &e1, 0.4), (t, &e0, 0.2)]).collect();
        let run = |slots: &[(usize, &HostExpert, f32)]| {
            let mut y = vec![f32::NAN; 4 * k];
            experts(&pool, &x, k, n, 4, slots, &mut y);
            y.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        };
        let first = run(&small);
        let b1 = run(&big);
        drop(Scratch(vec![f32::NAN; 1 << 16]));
        assert_eq!(first, run(&small));
        assert_eq!(b1, run(&big));
        assert!(b1.iter().all(|b| f32::from_bits(*b).is_finite()));
    }

    // 12-17: groups of 64 / 32 (scale of 32-block b = scales[i * (k / g) + (b >> gsh)]), SIMD == scalar == dense
    #[test]
    fn q_rows_small_groups_match_dense() {
        for bits in [5u8, 6] {
            for g in [32usize, 64] {
                q_rows_match_dense_g(bits, g);
            }
        }
        // finer groups lower the reconstruction error on the same matrix
        let (n, k) = (32, 384);
        let w = matrix(n, k, 11);
        let err = |g| -> f64 {
            let (_, d) = q5_payload_g(&w, n, k, g);
            w.iter().zip(&d).map(|(a, b)| f64::from(a - b).powi(2)).sum()
        };
        assert!(err(32) < err(64) && err(64) < err(128));
        assert!(HostQ6::with_group(&q5_payload_g(&w, n, k, 64).0, n, k, 5, 48).is_err());
        assert!(HostQ6::with_group(&q5_payload_g(&w, n, k, 64).0, n, k, 5, 128).is_err(), "wrong size for g128");
    }

    // 12-21: uneven 5-bit levels: SIMD == scalar == the file decoder's values, and extreme codes cannot overflow
    #[test]
    fn q5_uneven_rows_match_dense() {
        for (gs, full) in [(32usize, false), (64, false), (32, true)] {
            let (n, k) = (40usize, 512usize);
            let mut r = 77u64;
            let mut payload: Vec<u8> = (0..n * k / 8 * 5).map(|_| { r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                                                    if full { 0xFF } else { (r >> 33) as u8 } }).collect();
            payload.extend((0..n * k / gs).flat_map(|j| half::f16::from_f32(1e-3 + j as f32 * 1e-6).to_le_bytes()));
            let p = atse_format::QuantParams { bits: 5, symmetric: true, group_size: gs as u32, sub6: false, uneven: true };
            let deq = atse_compression::quant::dequantize_f32(&[n as u64, k as u64], p, &payload).unwrap();
            let m = HostQ6::with_levels(&payload, n, k, 5, gs, true).unwrap();
            for i in 0..n {
                for b in 0..k / 32 {
                    let (c, s) = (m.block_scalar(i, b), m.scales[i * (k / gs) + b / (gs / 32)]);
                    for e in 0..32 {
                        assert_eq!(f32::from(c[e]) * s, deq[i * k + b * 32 + e]);
                    }
                }
            }
            let q: Vec<i8> = (0..k).map(|j| if full { -127 } else { ((j * 37) % 255) as i32 as i16 as i8 }).map(|v| v.max(-127)).collect();
            let sx: Vec<f32> = (0..k / 32).map(|b| 0.01 + b as f32 * 1e-3).collect();
            let mut y = vec![0f32; n];
            let want: Vec<f32> = (0..n).map(|i| (0..k / 32).fold(0f32, |a, b| {
                let isum: i32 = m.block_scalar(i, b).iter().zip(&q[b * 32..]).map(|(&c, &v)| i32::from(c) * i32::from(v)).sum();
                a + m.scales[i * (k / gs) + b / (gs / 32)] * sx[b] * isum as f32
            })).collect();
            HostMat::Q6(m).rows_tile(0, n, &[(&q, &sx)], &mut y);
            for (a, b) in y.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "simd {a} vs scalar {b}");
            }
        }
        assert!(HostQ6::with_levels(&[0; 8], 1, 128, 6, 32, true).is_err());
    }

    #[test]
    fn bf16_rows_match_dense() {
        // R (12-18): bf16 expert rows: tile (int8 input) and f32 paths vs the dense f64 sum of the bf16 values
        let (n, k) = (24, 256);
        let w = matrix(n, k, 21);
        let bytes: Vec<u8> = w.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
        let m = HostBf16::new(&bytes, n, k).unwrap();
        assert_eq!(m.bytes(), &bytes[..]);
        let wb: Vec<f32> = w.iter().map(|v| half::bf16::from_f32(*v).to_f32()).collect();
        let x = matrix(2, k, 4);
        let mut yf = vec![0f32; n];
        m.rows_f32(0, n, &x[..k], &mut yf);
        let mut q = vec![0i8; 2 * k];
        let mut sc = vec![0f32; 2 * k / 32];
        for t in 0..2 {
            quant_plain(&x[t * k..(t + 1) * k], &mut q[t * k..(t + 1) * k], &mut sc[t * k / 32..(t + 1) * k / 32]);
        }
        let xs: Vec<(&[i8], &[f32])> = (0..2).map(|t| (&q[t * k..(t + 1) * k], &sc[t * k / 32..(t + 1) * k / 32])).collect();
        let mut yt = vec![0f32; 2 * (n - 3)];
        HostMat::Bf16(HostBf16::new(&bytes, n, k).unwrap()).rows_tile(3, n, &xs, &mut yt);
        for i in 0..n {
            let r: f64 = (0..k).map(|c| f64::from(wb[i * k + c]) * f64::from(x[c])).sum();
            let sz: f64 = (0..k).map(|c| f64::from(wb[i * k + c] * x[c]).abs()).sum();
            assert!((f64::from(yf[i]) - r).abs() <= 1e-5 * sz + 1e-6, "f32 row {i}");
            if i >= 3 {
                // int8 activations: about 1/254 of each term
                assert!((f64::from(yt[i - 3]) - r).abs() <= 0.01 * sz, "tile row {i}");
            }
        }
        let dq: Vec<f32> = (0..k).map(|c| q[k + c] as f32 * sc[k / 32 + c / 32]).collect();
        for i in 3..n {
            let r: f32 = (0..k).map(|c| wb[i * k + c] * dq[c]).sum();
            assert!((yt[(n - 3) + i - 3] - r).abs() <= 1e-4 * r.abs().max(1.0), "tile token 1 row {i}");
        }
        assert!(HostBf16::new(&bytes[..10], n, k).is_err());
    }

    fn q_rows_match_dense_g(bits: u8, gs: usize) {
        let (n, k) = (40, 384);
        let w = matrix(n, k, 5);
        let (payload, deq) = if bits == 5 { q5_payload_g(&w, n, k, gs) } else { q6_payload_g(&w, n, k, gs) };
        let m = HostQ6::with_group(&payload, n, k, bits, gs).unwrap();
        for i in [0, 7, 39] {
            for b in [0, 5, 11] {
                let c = m.block_scalar(i, b);
                let s = m.scales[i * (k / gs) + b / (gs / 32)];
                for e in 0..32 {
                    assert_eq!(c[e] as f32 * s, deq[i * k + b * 32 + e]);
                }
            }
        }
        let x = matrix(3, k, 9);
        let mut q = vec![0i8; 3 * k];
        let mut sc = vec![0f32; 3 * k / 32];
        for t in 0..3 {
            quant_plain(&x[t * k..(t + 1) * k], &mut q[t * k..(t + 1) * k], &mut sc[t * k / 32..(t + 1) * k / 32]);
        }
        let xs: Vec<(&[i8], &[f32])> = (0..3).map(|t| (&q[t * k..(t + 1) * k], &sc[t * k / 32..(t + 1) * k / 32])).collect();
        let mut y = vec![0f32; 3 * n];
        // the scalar path gives the same sums as the SIMD one
        let mut y0 = vec![0f32; 3 * n];
        for i in 0..n {
            for b in 0..k / 32 {
                let c = m.block_scalar(i, b);
                let ws = m.scales[i * (k / gs) + b / (gs / 32)];
                for (t, (qq, ss)) in xs.iter().enumerate() {
                    let isum: i32 = c.iter().zip(&qq[b * 32..b * 32 + 32]).map(|(&a, &v)| i32::from(a) * i32::from(v)).sum();
                    y0[t * n + i] += ws * ss[b] * isum as f32;
                }
            }
        }
        HostMat::Q6(m).rows_tile(0, n, &xs, &mut y);
        for (a, b) in y.iter().zip(&y0) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "simd {a} vs scalar {b}");
        }
        for t in 0..3 {
            for i in 0..n {
                let r: f32 = (0..k).map(|j| deq[i * k + j] * x[t * k + j]).sum();
                let norm: f32 = (0..k).map(|j| (deq[i * k + j] * x[t * k + j]).abs()).sum();
                assert!((y[t * n + i] - r).abs() <= 0.02 * norm + 1e-4, "t {t} i {i}: {} vs {r}", y[t * n + i]);
            }
        }
    }

    #[test]
    fn expert_step_matches_dense() {
        let (h, inter) = (256, 128);
        let mk = |seed| {
            let (g, gt) = host(inter, h, 3, Some(128), seed);
            let (u, ut) = host(inter, h, 3, Some(128), seed + 1);
            let (d, dt) = host(h, inter, 3, Some(128), seed + 2);
            (HostExpert { g: HostMat::Nra(g), u: HostMat::Nra(u), d: HostMat::Nra(d) }, [gt, ut, dt])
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
