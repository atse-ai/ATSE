//! Safe Rust bindings to the optional ATSE CUDA backend (`atse_cuda.dll` /
//! `libatse_cuda.so`, C ABI v2: `cuda/include/atse_cuda.h`).
//!
//! The library is loaded **at runtime**, so the Rust workspace never needs
//! the CUDA toolkit to build, and a binary works (CPU-only) on machines
//! without NVIDIA drivers: [`Cuda::load`] simply returns an error.
//!
//! Safety model: every kernel wrapper takes [`DView`]s (device pointer + byte
//! length, created only by bounds-checked slicing of a [`DeviceBuffer`]) and
//! checks that each view is large enough for the shapes passed to the kernel
//! before launching. Device memory is freed when the last owner drops.

// Kernel wrappers deliberately mirror the C signatures (shapes as arguments).
#![allow(clippy::too_many_arguments)]

mod ffi;
pub mod hc;
mod nvml;
pub mod vision;

use std::ffi::{c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ffi::{Api, PoolStats, RawDeviceInfo};

/// Parameters of a VQ-encoded matrix (FORMAT_SPEC §4.5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VqSpec {
    pub dim: usize,
    pub index_bits: u8,
    pub group: usize,
    /// Residual codebook stages (1 = plain VQ).
    pub stages: usize,
}

/// V format of the kvc8 launches (atse_cuda_kvc8_v_bits), mirrored host side for the size checks.
static KVC8_VBITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(8);

/// GPU kind of the dot trellis (12-25): the storage of SSFG b4 group 32, codes read as 12-bit windows (nra.cu).
/// With 5 bits: the planar b5 layout ([`nra_b5_planar`]), the weight's own fifth bit on top of its window.
pub const KIND_DOT: u8 = 18;

/// ATSE-NRA weight parameters for the GPU kernels (docs/formats/NRA_EXECUTION.md).
/// kind: 1 SSF, 2 SSFG, 3 SBE; `bits` = code width or SBE planes; `group` = SSFG modifier group (else 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NraSpec {
    pub kind: u8,
    pub bits: u8,
    pub group: usize,
}

impl NraSpec {
    /// Bytes of the stored bit fields uploaded to the device (`words`).
    pub fn word_bytes(&self, rows: usize, cols: usize) -> u64 {
        let b = self.bits as usize;
        let kind = self.base_kind();
        if kind == 3 {
            (b * rows * (cols / 32) * 4) as u64
        } else {
            let codes = rows * (cols * b).div_ceil(32) * 4;
            let mods = if kind == 2 { rows * (cols / self.group * 4).div_ceil(32) * 4 } else { 0 };
            (codes + mods) as u64
        }
    }

    /// f32 entries of the decoded `aux` fields.
    pub fn aux_len(&self, rows: usize, cols: usize) -> usize {
        match self.base_kind() {
            3 => cols + rows * self.bits as usize,
            2 => rows + cols + (1 << self.bits) + 16,
            _ => rows + cols + (1 << self.bits),
        }
    }

    /// The file kind (1 SSF, 2 SSFG, 3 SBE, 4 ECSQ); kinds 9 / 10 are the GPU-only planar b5 layouts of SSF / SSFG
    /// (Gen 1, opt-in ATSE_B5_PLANAR=1; see [`nra_b5_planar`]).
    pub fn base_kind(&self) -> u8 {
        match self.kind {
            KIND_DOT => 2,
            9.. => self.kind - 8,
            k => k,
        }
    }

    /// Spec of a file tensor. `dot`: the dot trellis (table 5), GPU-only kind 18.
    pub fn of_file(kind: u8, bits: u8, group: usize, dot: bool) -> NraSpec {
        NraSpec { kind: if dot { KIND_DOT } else { kind }, bits, group }
    }

    /// b4 with a level table (the packed layout, kinds 1 / 2).
    pub fn table_b4(&self) -> bool {
        self.bits == 4 && self.kind < 8
    }

    /// Runs in the int8 decode kernels for one or several tokens: b4, planar b5 or the dot trellis.
    pub fn q8_any(&self) -> bool {
        self.table_b4() || self.kind == KIND_DOT || (self.bits == 5 && self.kind >= 8)
    }
}

/// Gen 1 (opt-in ATSE_B5_PLANAR=1): lossless relayout of the device `words` of an SSF / SSFG b5 tensor (codes
/// rows x cols*5/32 u32, then the SSFG modifiers, unchanged) into the planar layout of kinds 9 / 10: per row a 4-bit
/// plane (cols/8 u32, code j at bits 4*(j%8) of word j/8, as b4) then a bit-4 plane (cols/32 u32, bit j%32 of word
/// j/32). The row stride (cols*5/32 words) is unchanged. Requires cols % 32 == 0.
pub fn nra_b5_planar(words: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols % 32 == 0, "planar b5 needs cols % 32 == 0");
    let wpr = cols * 5 / 32;
    let w: Vec<u32> = words.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out = w.clone();
    for i in 0..rows {
        let row = &w[i * wpr..(i + 1) * wpr];
        let dst = &mut out[i * wpr..(i + 1) * wpr];
        dst.fill(0);
        for j in 0..cols {
            let (p, o) = ((j * 5) / 32, (j * 5) % 32);
            let mut q = row[p] >> o;
            if o + 5 > 32 {
                q |= row[p + 1] << (32 - o);
            }
            let q = q & 31;
            dst[j / 8] |= (q & 15) << (4 * (j % 8));
            dst[cols / 8 + j / 32] |= (q >> 4) << (j % 32);
        }
    }
    out.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("CUDA backend error ({status}): {message}")]
pub struct CudaError {
    /// `atse_cuda_status` code; -1 = library could not be loaded.
    pub status: i32,
    pub message: String,
}

pub type Result<T> = std::result::Result<T, CudaError>;

/// Status codes from the C ABI.
pub mod status {
    pub const NO_DEVICE: i32 = 1;
    pub const INVALID_ARG: i32 = 2;
    pub const OUT_OF_MEMORY: i32 = 5;
}

fn bad(msg: impl Into<String>) -> CudaError {
    CudaError { status: status::INVALID_ARG, message: msg.into() }
}

/// The loaded backend library.
/// One matrix of a grouped ECSQ-IL GEMV ([`Context::ecsq_il_gemv_group`]).
#[derive(Clone, Copy)]
pub struct EcsqPart {
    pub streams: DView,
    pub offsets: DView,
    pub tbl: DView,
    pub aux: DView,
    pub y: DView,
    pub rows: usize,
    pub row_block: usize,
}

/// Kernel variant of the fused ECSQ-IL GEMV (ABI v9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcsqFused {
    /// Each decoded symbol is multiplied inside the rANS loop (no tile at all).
    Registers = 0,
    /// Each row is decoded into shared memory, then a separate dot-product loop runs.
    RowTile = 1,
}

/// K side of a KV compression emulation scheme ([`KvFakeQuant`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFqK {
    /// K stays f16.
    None,
    /// Per row (head and position), groups of `group` consecutive values (0 = the whole row).
    Rows { group: usize },
    /// Per channel over groups of `tokens` positions (KIVI-style K), quantized when a group closes.
    Channels { tokens: usize },
}

/// KV compression emulation scheme (2026-11-28, [`Context::kv_fakequant`], engine switch `ATSE_KV_FQ`): the values a
/// compressed KV cache would return, written back into the f16 cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFakeQuant {
    pub k: KvFqK,
    pub k_bits: usize,
    /// 0 = V stays f16.
    pub v_bits: usize,
    /// Values per V group within a row (0 = the whole row).
    pub v_group: usize,
    /// The newest `resid` positions stay f16.
    pub resid: usize,
    /// Min / max range with an offset (else symmetric amax).
    pub asym: bool,
    /// Randomized Hadamard rotation over head_dim of each K row (row mode) / V row before quantizing (2026-11-29).
    pub rot_k: bool,
    pub rot_v: bool,
    /// Non-uniform (Gaussian Lloyd-Max) levels for the row-quantized K / V, 2..4 bits (2026-11-29).
    pub nuq: bool,
    /// K per channel quantized before RoPE (2026-11-29; unscaled RoPE only).
    pub pre: bool,
}

impl KvFakeQuant {
    /// Parse `k=row:BITS[:GROUP]|chan:BITS:TOKENS|none, v=BITS[:GROUP]|none, r=RESID, asym=0|1` (comma separated, any
    /// order; defaults: K and V untouched, r = 0, asym = 0), or the preset `row8` (the ATSE_KV8 scheme). 2026-11-29:
    /// `rot=k|v|kv|none` (Hadamard rotation of rows; K only in row mode), `nuq=0|1` (non-uniform levels, row modes,
    /// <= 4 bits), `pre=0|1` (K per channel before RoPE).
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        let mut q = KvFakeQuant {
            k: KvFqK::None, k_bits: 0, v_bits: 0, v_group: 0, resid: 0, asym: false, rot_k: false, rot_v: false,
            nuq: false, pre: false,
        };
        if s.trim() == "row8" {
            return Ok(KvFakeQuant { k: KvFqK::Rows { group: 0 }, k_bits: 8, v_bits: 8, ..q });
        }
        let num = |x: &str, what: &str| x.parse::<usize>().map_err(|_| format!("ATSE_KV_FQ: bad {what} {x:?} in {s:?}"));
        for item in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let (key, val) = item.split_once('=').ok_or_else(|| format!("ATSE_KV_FQ: expected key=value, got {item:?}"))?;
            let parts: Vec<&str> = val.split(':').collect();
            match key.trim() {
                "k" => match parts.as_slice() {
                    ["none"] => q.k = KvFqK::None,
                    ["row", b] => (q.k, q.k_bits) = (KvFqK::Rows { group: 0 }, num(b, "bits")?),
                    ["row", b, g] => (q.k, q.k_bits) = (KvFqK::Rows { group: num(g, "group")? }, num(b, "bits")?),
                    ["chan", b, t] => (q.k, q.k_bits) = (KvFqK::Channels { tokens: num(t, "tokens")? }, num(b, "bits")?),
                    _ => return Err(format!("ATSE_KV_FQ: bad k={val:?} (row:B[:G] | chan:B:T | none)")),
                },
                "v" => match parts.as_slice() {
                    ["none"] => q.v_bits = 0,
                    [b] => (q.v_bits, q.v_group) = (num(b, "bits")?, 0),
                    [b, g] => (q.v_bits, q.v_group) = (num(b, "bits")?, num(g, "group")?),
                    _ => return Err(format!("ATSE_KV_FQ: bad v={val:?} (B[:G] | none)")),
                },
                "r" => q.resid = num(val, "r")?,
                "asym" => q.asym = num(val, "asym")? != 0,
                "rot" => match val.trim() {
                    "none" => (q.rot_k, q.rot_v) = (false, false),
                    "k" => (q.rot_k, q.rot_v) = (true, false),
                    "v" => (q.rot_k, q.rot_v) = (false, true),
                    "kv" => (q.rot_k, q.rot_v) = (true, true),
                    _ => return Err(format!("ATSE_KV_FQ: bad rot={val:?} (k | v | kv | none)")),
                },
                "nuq" => q.nuq = num(val, "nuq")? != 0,
                "pre" => q.pre = num(val, "pre")? != 0,
                k => return Err(format!("ATSE_KV_FQ: unknown key {k:?}")),
            }
        }
        for b in [(q.k != KvFqK::None).then_some(q.k_bits), (q.v_bits > 0).then_some(q.v_bits)].into_iter().flatten() {
            if !(2..=8).contains(&b) {
                return Err(format!("ATSE_KV_FQ: bits must be 2..8, got {b}"));
            }
        }
        let chan = matches!(q.k, KvFqK::Channels { .. });
        if q.rot_k && !matches!(q.k, KvFqK::Rows { .. }) {
            return Err("ATSE_KV_FQ: rot=k needs k=row".into());
        }
        if q.rot_v && q.v_bits == 0 {
            return Err("ATSE_KV_FQ: rot=v needs a quantized V".into());
        }
        if q.pre && !chan {
            return Err("ATSE_KV_FQ: pre=1 needs k=chan".into());
        }
        if q.nuq && (chan || (q.k != KvFqK::None && q.k_bits > 4) || q.v_bits > 4) {
            return Err("ATSE_KV_FQ: nuq=1 needs row modes with <= 4 bits".into());
        }
        Ok(q)
    }

    /// Bits per cached value including the scales (f16 scale + f16 offset per group when asym, f16 scale when sym),
    /// ignoring the f16 residual window: for reporting the size a packed cache of this scheme would have.
    pub fn bits_per_value(&self, head_dim: usize) -> (f64, f64) {
        let meta = if self.asym { 32.0 } else { 16.0 };
        let k = match self.k {
            KvFqK::None => 16.0,
            KvFqK::Rows { group } => self.k_bits as f64 + meta / (if group == 0 { head_dim } else { group }) as f64,
            KvFqK::Channels { tokens } => self.k_bits as f64 + meta / tokens as f64,
        };
        let v = if self.v_bits == 0 {
            16.0
        } else {
            self.v_bits as f64 + meta / (if self.v_group == 0 { head_dim } else { self.v_group }) as f64
        };
        (k, v)
    }
}

/// Bytes of the v9 ECSQ-IL device table ([`Context::ecsq_il_packed_table`]).
pub const ECSQ_IL_TABLE_BYTES: usize = 2048 + 4096 + 4 * 4096;

/// The loaded backend library.
pub struct Cuda {
    api: Api,
    path: PathBuf,
}

static GLOBAL: OnceLock<std::result::Result<Arc<Cuda>, CudaError>> = OnceLock::new();

impl Cuda {
    /// Load the backend once per process. Search order: `$ATSE_CUDA_LIB`,
    /// `<repo>/cuda/build/`, the executable's directory, the system search path.
    pub fn load() -> Result<Arc<Cuda>> {
        GLOBAL.get_or_init(|| Self::load_uncached().map(Arc::new)).clone()
    }

    fn candidates() -> Vec<PathBuf> {
        let name = if cfg!(windows) { "atse_cuda.dll" } else { "libatse_cuda.so" };
        let mut v = Vec::new();
        if let Ok(p) = std::env::var("ATSE_CUDA_LIB") {
            v.push(PathBuf::from(p));
        }
        v.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cuda/build").join(name));
        if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
            v.push(dir.join(name));
        }
        v.push(PathBuf::from(name));
        v
    }

    fn load_uncached() -> Result<Cuda> {
        let mut errors = Vec::new();
        for path in Self::candidates() {
            if path.components().count() > 1 && !path.exists() {
                continue;
            }
            match Api::load(&path) {
                Ok(api) => {
                    let v = unsafe { (api.abi_version)() };
                    if v != ffi::ABI_VERSION {
                        errors.push(format!("{}: ABI version {v}, expected {}", path.display(), ffi::ABI_VERSION));
                        continue;
                    }
                    return Ok(Cuda { api, path });
                }
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            }
        }
        Err(CudaError { status: -1, message: format!("ATSE CUDA backend not available ({})", errors.join("; ")) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn check(&self, s: i32) -> Result<()> {
        if s == 0 {
            return Ok(());
        }
        // SAFETY: returns a pointer to a thread-local NUL-terminated string
        // owned by the library, valid until the next call on this thread.
        let msg = unsafe { CStr::from_ptr((self.api.last_error)()) }.to_string_lossy().into_owned();
        Err(CudaError { status: s, message: msg })
    }

    /// (driver version, runtime version) as reported by CUDA, e.g. 13020.
    pub fn versions(&self) -> Result<(i32, i32)> {
        let (mut d, mut r) = (0, 0);
        self.check(unsafe { (self.api.versions)(&mut d, &mut r) })?;
        Ok((d, r))
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut n = 0;
        let s = unsafe { (self.api.device_count)(&mut n) };
        if s == status::NO_DEVICE {
            return Ok(0);
        }
        self.check(s)?;
        Ok(n)
    }

    pub fn device_info(&self, device: i32) -> Result<DeviceInfo> {
        let mut raw = RawDeviceInfo::default();
        self.check(unsafe { (self.api.device_info)(device, &mut raw) })?;
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }.to_string_lossy().into_owned();
        Ok(DeviceInfo {
            index: device,
            name,
            compute_capability: (raw.cc_major, raw.cc_minor),
            total_mem_bytes: raw.total_mem_bytes,
            free_mem_bytes: raw.free_mem_bytes,
            multiprocessors: raw.multiprocessors,
        })
    }

    /// Create a context (stream + cuBLAS + memory pool) on `device`.
    pub fn context(self: &Arc<Self>, device: i32) -> Result<Context> {
        let mut raw = std::ptr::null_mut();
        self.check(unsafe { (self.api.ctx_create)(device, &mut raw) })?;
        // M1: the recurrent-state element size the kernels of this build use (2 with ATSE_HYB_STATE16)
        let eb = self.api.hyb_state_elem_bytes.map_or(4, |f| unsafe { f() }.clamp(2, 4) as u64);
        HYB_STATE_ELEM.store(eb, std::sync::atomic::Ordering::Relaxed);
        let cc_major = self.device_info(device).map_or(0, |i| i.compute_capability.0);
        let mut info = RawDeviceInfo::default();
        let nvml = self.check(unsafe { (self.api.device_info)(device, &mut info) }).ok()
            .and_then(|_| nvml::Nvml::open(info.pci_bus_id, info.pci_device_id));
        Ok(Context(Arc::new(CtxInner { cuda: self.clone(), raw, device, cc_major, nvml })))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_mem_bytes: u64,
    pub free_mem_bytes: u64,
    pub multiprocessors: i32,
}

struct CtxInner {
    cuda: Arc<Cuda>,
    raw: *mut c_void,
    device: i32,
    cc_major: i32,
    /// 12-29: the driver's view of the card's memory (Windows)
    nvml: Option<nvml::Nvml>,
}

// SAFETY: the C context is only used through its own stream; the pool is
// mutex-protected in C++. We still expose `Context` as Send but not Sync so
// one thread drives a context at a time.
unsafe impl Send for CtxInner {}
unsafe impl Sync for CtxInner {}

impl Drop for CtxInner {
    fn drop(&mut self) {
        unsafe { (self.cuda.api.ctx_destroy)(self.raw) };
    }
}

/// A device context: one CUDA stream, one cuBLAS handle, one caching pool.
/// All operations are enqueued on the stream and are asynchronous unless
/// noted. Cloning is cheap and shares the context.
#[derive(Clone)]
pub struct Context(Arc<CtxInner>);

/// Owned device allocation from a context's pool; returned to the pool on drop.
pub struct DeviceBuffer {
    ctx: Context,
    ptr: u64,
    bytes: u64,
    /// 12-19: a part of another allocation (not freed on drop; keeps the whole alive)
    whole: Option<Arc<DeviceBuffer>>,
}

/// A bounds-checked window into a [`DeviceBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DView {
    ptr: u64,
    bytes: u64,
}

impl DView {
    /// A view of device memory not owned by an ATSE context (e.g. a PyTorch tensor's storage), for the explicit
    /// conversions. The engine never uses it.
    ///
    /// # Safety
    /// `ptr` must be a device allocation on the context's device with at least `bytes` bytes, alive and not
    /// written by other streams while the operation that receives the view runs.
    pub unsafe fn from_raw(ptr: u64, bytes: u64) -> DView {
        DView { ptr, bytes }
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn ptr(&self) -> u64 {
        self.ptr
    }
    /// Sub-view `[offset, offset + len)` (bytes), bounds-checked.
    pub fn slice(&self, offset: u64, len: u64) -> Result<DView> {
        match offset.checked_add(len) {
            Some(end) if end <= self.bytes => Ok(DView { ptr: self.ptr + offset, bytes: len }),
            _ => Err(bad(format!("view [{offset}, +{len}) exceeds {} bytes", self.bytes))),
        }
    }
    fn need(&self, bytes: u64, what: &str) -> Result<()> {
        if bytes > self.bytes {
            return Err(bad(format!("{what}: needs {bytes} bytes, view has {}", self.bytes)));
        }
        Ok(())
    }
}

impl DeviceBuffer {
    /// 12-19: bytes [offset, offset + len) of `whole` as a buffer of its own. Parts may overlap: the caller uses
    /// overlapping parts only in work that never needs both at once.
    pub fn part(whole: &Arc<DeviceBuffer>, offset: u64, len: u64) -> Result<DeviceBuffer> {
        let w = whole.view().slice(offset, len)?;
        Ok(DeviceBuffer { ctx: whole.ctx.clone(), ptr: w.ptr, bytes: w.bytes, whole: Some(whole.clone()) })
    }

    pub fn view(&self) -> DView {
        DView { ptr: self.ptr, bytes: self.bytes }
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Copy host bytes into the start of this buffer. Synchronizes, so the
    /// borrow of `src` ends when the copy is complete. For asynchronous
    /// transfers use [`PinnedBuffer::upload_async`].
    pub fn upload(&self, src: &[u8]) -> Result<()> {
        self.view().need(src.len() as u64, "upload")?;
        self.ctx.h2d(self.ptr, src)
    }
    /// Copy the start of this buffer into `dst` (synchronizes).
    pub fn download(&self, dst: &mut [u8]) -> Result<()> {
        self.view().need(dst.len() as u64, "download")?;
        self.ctx.d2h(dst, self.ptr)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.whole.is_some() {
            return;
        }
        let api = &self.ctx.0.cuda.api;
        unsafe { (api.free)(self.ctx.0.raw, self.ptr) };
    }
}

/// Page-locked host memory: enables truly asynchronous, full-bandwidth
/// host-to-device copies.
pub struct PinnedBuffer {
    cuda: Arc<Cuda>,
    ptr: *mut u8,
    len: usize,
    /// Set while an async upload may still be reading the buffer.
    pending: Option<Context>,
}

// SAFETY: plain host memory owned exclusively by this value.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(cuda: &Arc<Cuda>, len: usize) -> Result<PinnedBuffer> {
        let mut p = std::ptr::null_mut();
        cuda.check(unsafe { (cuda.api.host_alloc_pinned)(len as u64, &mut p) })?;
        Ok(PinnedBuffer { cuda: cuda.clone(), ptr: p.cast(), len, pending: None })
    }

    /// Start of the buffer (X5c: host experts live in pinned blocks and are read in place).
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// M1 (2026-12-16): start of the buffer for asynchronous device copies the caller orders itself (it must not read
    /// or write the bytes a pending copy uses until that copy's stream is synchronized).
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    fn wait(&mut self) -> Result<()> {
        if let Some(ctx) = self.pending.take() {
            ctx.synchronize()?;
        }
        Ok(())
    }

    /// Mutable access; waits for any in-flight upload from this buffer first.
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.wait()?;
        // SAFETY: `ptr` is a live allocation of `len` bytes owned by self, and
        // no device copy is reading it (waited above).
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }

    /// 12-20: enqueue a copy between this buffer at `off` and device memory, in the context's order; `save` = from the
    /// device. The bytes must not be looked at before [`Self::as_mut_slice`], which waits.
    pub fn copy_queued(&mut self, ctx: &Context, off: usize, dev: DView, save: bool) -> Result<()> {
        let n = dev.bytes() as usize;
        if off.checked_add(n).is_none_or(|end| end > self.len) {
            return Err(bad("copy_queued: outside the pinned buffer"));
        }
        // SAFETY: the range was checked; the memory lives until `drop`, which waits for the context (`pending`).
        unsafe {
            let p = self.ptr.add(off);
            ctx.check(if save {
                (ctx.api().memcpy_d2h)(ctx.raw(), p.cast(), dev.ptr, dev.bytes())
            } else {
                (ctx.api().memcpy_h2d)(ctx.raw(), dev.ptr, p.cast(), dev.bytes())
            })?;
        }
        self.pending = Some(ctx.clone());
        Ok(())
    }

    /// Enqueue an asynchronous copy of the first `dst.bytes()` bytes to the
    /// device. The buffer cannot be written until the copy completes
    /// (enforced by [`Self::as_mut_slice`]).
    pub fn upload_async(&mut self, ctx: &Context, dst: DView) -> Result<()> {
        if dst.bytes() as usize > self.len {
            return Err(bad("upload_async: view larger than pinned buffer"));
        }
        self.wait()?;
        ctx.check(unsafe { (ctx.api().memcpy_h2d)(ctx.raw(), dst.ptr, self.ptr.cast(), dst.bytes()) })?;
        self.pending = Some(ctx.clone());
        Ok(())
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let _ = self.wait();
        unsafe { (self.cuda.api.host_free_pinned)(self.ptr.cast()) };
    }
}

/// M1 (2026-12-12): bytes per recurrent-state element (set at context creation from the backend).
static HYB_STATE_ELEM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(4);

/// Element sizes used in shape checks.
const F32: u64 = 4;
const BF16: u64 = 2;
const I32: u64 = 4;

impl Context {
    fn api(&self) -> &Api {
        &self.0.cuda.api
    }
    fn check(&self, s: i32) -> Result<()> {
        self.0.cuda.check(s)
    }
    fn raw(&self) -> *mut c_void {
        self.0.raw
    }

    pub fn device(&self) -> i32 {
        self.0.device
    }

    /// ATSE_ALLOC_LOG=1 prints every device allocation with its source line (VRAM accounting).
    #[track_caller]
    pub fn alloc(&self, bytes: u64) -> Result<DeviceBuffer> {
        let mut ptr = 0u64;
        static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *LOG.get_or_init(|| std::env::var("ATSE_ALLOC_LOG").is_ok_and(|v| v.starts_with('1'))) {
            let l = std::panic::Location::caller();
            eprintln!("[alloc] {bytes} {}:{}", l.file(), l.line());
        }
        self.check(unsafe { (self.api().malloc)(self.raw(), bytes, &mut ptr) })?;
        Ok(DeviceBuffer { ctx: self.clone(), ptr, bytes, whole: None })
    }

    /// Allocate and upload in one step.
    pub fn upload(&self, data: &[u8]) -> Result<DeviceBuffer> {
        let b = self.alloc(data.len() as u64)?;
        b.upload(data)?;
        Ok(b)
    }

    /// Copy host bytes into a device view (synchronizes; bounds-checked).
    pub fn upload_into(&self, dst: DView, src: &[u8]) -> Result<()> {
        dst.need(src.len() as u64, "upload_into")?;
        self.h2d(dst.ptr, src)
    }

    /// X5c: page-locked host memory of `len` bytes.
    pub fn pinned(&self, len: usize) -> Result<PinnedBuffer> {
        PinnedBuffer::new(&self.0.cuda, len)
    }

    /// X5c: the DLL has the side copy stream (side_h2d / side_join).
    pub fn has_side_copy(&self) -> bool {
        self.api().side_h2d.is_some() && self.api().side_join.is_some()
    }

    /// X5c: copy `bytes` host bytes from `src` to `dst` on the side stream, after the work enqueued so far.
    ///
    /// # Safety
    /// `src` must be readable for `bytes` bytes, stay unchanged until the copy completes and be page-locked for overlap.
    pub unsafe fn side_h2d(&self, dst: DView, src: *const u8, bytes: u64) -> Result<()> {
        dst.need(bytes, "side_h2d")?;
        let f = self.api().side_h2d.ok_or_else(|| bad("side_h2d: not in this DLL"))?;
        self.check(unsafe { f(self.raw(), dst.ptr, src.cast(), bytes) })
    }

    /// 12-29: the DLL has the exchange with the processor inside a launch graph (moe_post / moe_take).
    pub fn has_moe_signal(&self) -> bool {
        self.api().moe_post.is_some() && self.api().moe_take.is_some()
    }

    /// 12-29: what `f` enqueues runs on branch `b` (0 or 1) beside the work enqueued after it, until [`Self::join`] (moe_b4_decode of a
    /// decode step joins before it reads the shared expert). The caller makes sure the two sides share no buffer they write.
    pub fn branch<E: From<CudaError>>(&self, b: usize, f: impl FnOnce() -> std::result::Result<(), E>) -> std::result::Result<(), E> {
        let (Some(fork), Some(unfork), Some(_)) = (self.api().fork, self.api().unfork, self.api().join) else { return f() };
        self.check(unsafe { fork(self.raw(), b as i32) })?;
        let r = f();
        self.check(unsafe { unfork(self.raw()) })?;
        r
    }

    /// The context stream goes on after every open branch.
    pub fn join(&self) -> Result<()> {
        self.api().join.map_or(Ok(()), |f| self.check(unsafe { f(self.raw()) }))
    }

    /// 12-29: [`Self::side_h2d`] for several copies at once.
    ///
    /// # Safety
    /// As [`Self::side_h2d`], for every (destination, source, bytes).
    pub unsafe fn side_h2d_many(&self, c: &[(DView, *const u8, u64)]) -> Result<()> {
        let Some(f) = self.api().side_h2d_many else {
            return c.iter().try_for_each(|&(d, s, n)| unsafe { self.side_h2d(d, s, n) });
        };
        c.iter().try_for_each(|(d, _, n)| d.need(*n, "side_h2d_many"))?;
        let d: Vec<u64> = c.iter().map(|x| x.0.ptr).collect();
        let s: Vec<*const std::ffi::c_void> = c.iter().map(|x| x.1.cast()).collect();
        let n: Vec<u64> = c.iter().map(|x| x.2).collect();
        self.check(unsafe { f(self.raw(), i32c(c.len())?, d.as_ptr(), s.as_ptr(), n.as_ptr()) })
    }

    /// 12-29: hand the launches so far to the card now, without waiting.
    pub fn flush(&self) -> Result<()> {
        self.api().flush.map_or(Ok(()), |f| self.check(unsafe { f(self.raw()) }))
    }

    /// 12-29: x [nx], w [ns], idx [ns] (32-bit words) to `host`, then `flag` (a u32 in page-locked memory) = 1.
    ///
    /// # Safety
    /// `host` and `flag` are page-locked memory of at least nx + 2 ns words / one word that outlives every launch, also from a graph.
    pub unsafe fn moe_post(&self, x: DView, w: DView, idx: DView, nx: usize, ns: usize, host: *mut u8, flag: *mut u8) -> Result<()> {
        let f = self.api().moe_post.ok_or_else(|| bad("moe_post: not in this DLL"))?;
        x.need(nx as u64 * F32, "moe_post x")?;
        w.need(ns as u64 * F32, "moe_post w")?;
        idx.need(ns as u64 * I32, "moe_post idx")?;
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, idx.ptr, i32c(nx)?, i32c(ns)?, host as u64, flag as u64) })
    }

    /// 12-29: waits for `flag` != 0; 2: o [n] += `host` [n]. After about a second it gives up and sets `late`.
    ///
    /// # Safety
    /// As [`Self::moe_post`].
    pub unsafe fn moe_take(&self, o: DView, host: *const u8, n: usize, flag: *const u8, late: *mut u8) -> Result<()> {
        let f = self.api().moe_take.ok_or_else(|| bad("moe_take: not in this DLL"))?;
        o.need(n as u64 * F32, "moe_take o")?;
        self.check(unsafe { f(self.raw(), o.ptr, host as u64, i32c(n)?, flag as u64, late as u64) })
    }

    /// 12-31: the DLL has side_mark / side_put / side_wait.
    pub fn has_side_ring(&self) -> bool {
        self.api().side_mark.is_some() && self.api().side_put.is_some() && self.api().side_wait.is_some()
    }

    /// 12-31: the [`Self::side_put`] copies after this wait for the work enqueued so far, not for what is enqueued later.
    pub fn side_mark(&self) -> Result<()> {
        let f = self.api().side_mark.ok_or_else(|| bad("side_mark: not in this DLL"))?;
        self.check(unsafe { f(self.raw()) })
    }

    /// 12-31: copy from half `half` (0 / 1) of a page-locked ring to `dst` on the side stream.
    ///
    /// # Safety
    /// As [`Self::side_h2d`]; that half stays unchanged until [`Self::side_wait`] returns.
    pub unsafe fn side_put(&self, dst: DView, src: *const u8, bytes: u64, half: usize) -> Result<()> {
        dst.need(bytes, "side_put")?;
        let f = self.api().side_put.ok_or_else(|| bad("side_put: not in this DLL"))?;
        self.check(unsafe { f(self.raw(), dst.ptr, src.cast(), bytes, half as i32) })
    }

    /// 12-31: wait on the host until the copies from this half are done.
    pub fn side_wait(&self, half: usize) -> Result<()> {
        let f = self.api().side_wait.ok_or_else(|| bad("side_wait: not in this DLL"))?;
        self.check(unsafe { f(self.raw(), half as i32) })
    }

    /// X5c: work enqueued after this waits for the side stream's copies.
    pub fn side_join(&self) -> Result<()> {
        let f = self.api().side_join.ok_or_else(|| bad("side_join: not in this DLL"))?;
        self.check(unsafe { f(self.raw()) })
    }

    /// X5c: copy host bytes into a device view in stream order, without waiting for the copy.
    ///
    /// # Safety
    /// `src` must stay alive and unchanged until the stream reaches the copy (e.g. weights owned by the engine).
    pub unsafe fn upload_into_nowait(&self, dst: DView, src: &[u8]) -> Result<()> {
        dst.need(src.len() as u64, "upload_into_nowait")?;
        self.check(unsafe { (self.api().memcpy_h2d)(self.raw(), dst.ptr, src.as_ptr().cast(), src.len() as u64) })
    }

    /// M1 (2026-12-16): copy `bytes` device bytes from `src` to host memory at `dst` in stream order, without waiting.
    ///
    /// # Safety
    /// `dst` must be writable for `bytes` bytes and not be touched until [`Self::synchronize`] returns; page-locked
    /// memory (a [`PinnedBuffer`]) makes the copy truly asynchronous.
    pub unsafe fn download_into_nowait(&self, dst: *mut u8, src: DView, bytes: u64) -> Result<()> {
        src.need(bytes, "download_into_nowait")?;
        self.check(unsafe { (self.api().memcpy_d2h)(self.raw(), dst.cast(), src.ptr, bytes) })
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<DeviceBuffer> {
        self.upload(bytemuck_f32(data))
    }

    pub fn upload_i32(&self, data: &[i32]) -> Result<DeviceBuffer> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload(&bytes)
    }

    pub fn download_f32(&self, v: DView, n: usize) -> Result<Vec<f32>> {
        v.need(n as u64 * F32, "download_f32")?;
        let mut bytes = vec![0u8; n * 4];
        self.d2h(&mut bytes, v.ptr)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// 12-19: as [`Self::download_f32`], into a buffer the caller keeps (no allocation).
    pub fn download_f32_into(&self, v: DView, out: &mut [f32]) -> Result<()> {
        v.need(out.len() as u64 * F32, "download_f32_into")?;
        // SAFETY: the bytes of an f32 slice; every bit pattern is a valid f32 (device and host are little-endian)
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        self.d2h(bytes, v.ptr)
    }

    pub fn download_i32(&self, v: DView, n: usize) -> Result<Vec<i32>> {
        v.need(n as u64 * I32, "download_i32")?;
        let mut bytes = vec![0u8; n * 4];
        self.d2h(&mut bytes, v.ptr)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect())
    }

    fn h2d(&self, dst: u64, src: &[u8]) -> Result<()> {
        self.check(unsafe { (self.api().memcpy_h2d)(self.raw(), dst, src.as_ptr().cast(), src.len() as u64) })?;
        // `src` is pageable host memory owned by the caller: wait until the
        // copy has consumed it before returning the borrow.
        self.synchronize()
    }

    fn d2h(&self, dst: &mut [u8], src: u64) -> Result<()> {
        self.check(unsafe { (self.api().memcpy_d2h)(self.raw(), dst.as_mut_ptr().cast(), src, dst.len() as u64) })?;
        self.synchronize()
    }

    pub fn copy(&self, dst: DView, src: DView) -> Result<()> {
        dst.need(src.bytes, "copy")?;
        self.check(unsafe { (self.api().memcpy_d2d)(self.raw(), dst.ptr, src.ptr, src.bytes) })
    }

    /// Copy `height` rows of `width` bytes between strided device views.
    pub fn copy_2d(&self, dst: DView, dpitch: u64, src: DView, spitch: u64, width: u64, height: u64) -> Result<()> {
        if height == 0 || width == 0 {
            return Ok(());
        }
        if width > dpitch || width > spitch {
            return Err(bad("copy_2d: width exceeds pitch"));
        }
        dst.need(dpitch * (height - 1) + width, "copy_2d dst")?;
        src.need(spitch * (height - 1) + width, "copy_2d src")?;
        self.check(unsafe { (self.api().memcpy2d_d2d)(self.raw(), dst.ptr, dpitch, src.ptr, spitch, width, height) })
    }

    pub fn memset(&self, dst: DView, value: u8) -> Result<()> {
        self.check(unsafe { (self.api().memset)(self.raw(), dst.ptr, value as i32, dst.bytes) })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.check(unsafe { (self.api().synchronize)(self.raw()) })
    }

    pub fn pool_stats(&self) -> Result<PoolStats> {
        let mut s = PoolStats::default();
        self.check(unsafe { (self.api().pool_stats)(self.raw(), &mut s) })?;
        Ok(s)
    }

    pub fn pool_trim(&self) -> Result<()> {
        self.check(unsafe { (self.api().pool_trim)(self.raw()) })
    }

    /// Reserve one device allocation from which later allocations >= 1 MiB are
    /// carved (see `atse_cuda_pool_reserve`). At most once per context.
    pub fn pool_reserve(&self, bytes: u64) -> Result<()> {
        self.check(unsafe { (self.api().pool_reserve)(self.raw(), bytes) })
    }

    /// Smallest request the pool takes from the reserved arena (mirrors kArenaMin in context.hpp).
    pub const ARENA_MIN: u64 = 256 << 10;

    /// Arena bytes of one request: its rounded size when the arena takes it, else 0.
    pub fn arena_part(bytes: u64) -> u64 {
        let r = Self::pool_round(bytes);
        if r >= Self::ARENA_MIN { r } else { 0 }
    }

    /// Size the pool rounds a request of `bytes` to (mirrors the C++ pool).
    pub fn pool_round(bytes: u64) -> u64 {
        if bytes <= 512 {
            return 512;
        }
        if bytes >= 1 << 20 {
            return bytes.div_ceil(65536) * 65536;
        }
        if bytes >= Self::ARENA_MIN {
            return bytes.div_ceil(4096) * 4096;
        }
        let p = bytes.next_power_of_two();
        let step = (p / 8).max(512);
        bytes.div_ceil(step) * step
    }

    /// (free, total) device memory in bytes.
    pub fn mem_info(&self) -> Result<(u64, u64)> {
        let (mut f, mut t) = (0, 0);
        self.check(unsafe { (self.api().mem_info)(self.raw(), &mut f, &mut t) })?;
        Ok((f, t))
    }

    /// 12-29: free device memory with other programs counted: the smaller of CUDA's number and the driver's. For plans
    /// that can use less (experts on the card, lent memory). A refusal to load keeps [`Self::mem_info`]: Windows can
    /// still move idle programs out of the way.
    pub fn mem_free_now(&self) -> Result<u64> {
        let (f, _) = self.mem_info()?;
        Ok(self.0.nvml.as_ref().and_then(|n| n.free()).map_or(f, |t| t.min(f)))
    }

    /// 12-29: a point in the context stream: [`Context::wait_mark`] returns once everything enqueued before it is done, while work
    /// enqueued after it goes on. Every mark must be waited for (that frees its events).
    pub fn mark(&self) -> Result<Mark> {
        let (mut a, mut b) = (0u64, 0u64);
        self.check(unsafe { (self.api().event_record)(self.raw(), &mut a) })?;
        self.check(unsafe { (self.api().event_record)(self.raw(), &mut b) })?;
        Ok(Mark(a, b))
    }

    pub fn wait_mark(&self, m: Mark) -> Result<()> {
        let mut ms = 0f32;
        self.check(unsafe { (self.api().event_elapsed)(self.raw(), m.0, m.1, &mut ms) })
    }

    /// Time a closure of enqueued work with CUDA events (synchronizes).
    pub fn time_ms(&self, f: impl FnOnce() -> Result<()>) -> Result<f32> {
        let (mut a, mut b) = (0, 0);
        self.check(unsafe { (self.api().event_record)(self.raw(), &mut a) })?;
        f()?;
        self.check(unsafe { (self.api().event_record)(self.raw(), &mut b) })?;
        let mut ms = 0f32;
        self.check(unsafe { (self.api().event_elapsed)(self.raw(), a, b, &mut ms) })?;
        Ok(ms)
    }

    // ---- dense ops ----------------------------------------------------------

    /// y[m,n] (f32) = x[m,k] (bf16) · w[n,k]ᵀ (bf16) + beta·y.
    pub fn gemm_bf16(&self, x: DView, w: DView, y: DView, m: usize, n: usize, k: usize, beta: f32) -> Result<()> {
        x.need((m * k) as u64 * BF16, "gemm x")?;
        w.need((n * k) as u64 * BF16, "gemm w")?;
        y.need((m * n) as u64 * F32, "gemm y")?;
        self.check(unsafe { (self.api().gemm_bf16)(self.raw(), x.ptr, w.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, beta) })
    }

    /// `gemm_bf16` into a column block of a wider row-major y: y[r * ldc + c] for r < m, c < n (ldc ≥ n).
    pub fn gemm_bf16_ldc(&self, x: DView, w: DView, y: DView, m: usize, n: usize, k: usize, ldc: usize,
                         beta: f32) -> Result<()> {
        if ldc < n {
            return Err(bad(format!("gemm_bf16_ldc: ldc {ldc} < n {n}")));
        }
        x.need((m * k) as u64 * BF16, "gemm x")?;
        w.need((n * k) as u64 * BF16, "gemm w")?;
        y.need((((m - 1) * ldc + n) as u64) * F32, "gemm y")?;
        self.check(unsafe {
            (self.api().gemm_bf16_ldc)(self.raw(), x.ptr, w.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, i32c(ldc)?, beta)
        })
    }

    /// y[m,n] (f32) = x[m,k] (f32) · w[n,k]ᵀ (bf16), for small m (no conversion of x).
    pub fn gemv_bf16(&self, x: DView, w: DView, y: DView, m: usize, n: usize, k: usize) -> Result<()> {
        x.need((m * k) as u64 * F32, "gemv x")?;
        w.need((n * k) as u64 * BF16, "gemv w")?;
        y.need((m * n) as u64 * F32, "gemv y")?;
        self.check(unsafe { (self.api().gemv_bf16)(self.raw(), x.ptr, w.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?) })
    }

    pub fn f32_to_bf16(&self, src: DView, dst: DView, n: usize) -> Result<()> {
        src.need(n as u64 * F32, "f32_to_bf16 src")?;
        dst.need(n as u64 * BF16, "f32_to_bf16 dst")?;
        self.check(unsafe { (self.api().f32_to_bf16)(self.raw(), src.ptr, dst.ptr, n as u64) })
    }

    pub fn bf16_to_f32(&self, src: DView, dst: DView, n: usize) -> Result<()> {
        src.need(n as u64 * BF16, "bf16_to_f32 src")?;
        dst.need(n as u64 * F32, "bf16_to_f32 dst")?;
        self.check(unsafe { (self.api().bf16_to_f32)(self.raw(), src.ptr, dst.ptr, n as u64) })
    }

    pub fn rmsnorm(&self, x: DView, w: DView, out: DView, rows: usize, cols: usize, eps: f32, out_bf16: bool) -> Result<()> {
        x.need((rows * cols) as u64 * F32, "rmsnorm x")?;
        w.need(cols as u64 * F32, "rmsnorm w")?;
        out.need((rows * cols) as u64 * if out_bf16 { BF16 } else { F32 }, "rmsnorm out")?;
        self.check(unsafe { (self.api().rmsnorm)(self.raw(), x.ptr, w.ptr, out.ptr, i32c(rows)?, i32c(cols)?, eps, out_bf16 as i32) })
    }

    pub fn rope(&self, x: DView, positions: DView, tokens: usize, heads: usize, head_dim: usize, theta: f32) -> Result<()> {
        x.need((tokens * heads * head_dim) as u64 * F32, "rope x")?;
        positions.need(tokens as u64 * I32, "rope positions")?;
        self.check(unsafe { (self.api().rope)(self.raw(), x.ptr, positions.ptr, i32c(tokens)?, i32c(heads)?, i32c(head_dim)?, theta) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(&self, k: DView, v: DView, k_cache: DView, v_cache: DView, positions: DView, tokens: usize,
                    kv_heads: usize, head_dim: usize, max_tokens: usize, host_positions: &[i32], kv_half: bool) -> Result<()> {
        let kv = (tokens * kv_heads * head_dim) as u64 * F32;
        k.need(kv, "kv_store k")?;
        v.need(kv, "kv_store v")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, kv_half);
        k_cache.need(cache, "kv_store k_cache")?;
        v_cache.need(cache, "kv_store v_cache")?;
        positions.need(tokens as u64 * I32, "kv_store positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        self.check(unsafe {
            (self.api().kv_store)(self.raw(), k.ptr, v.ptr, k_cache.ptr, v_cache.ptr, positions.ptr, i32c(tokens)?,
                                  i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?, kv_half as i32)
        })
    }

    /// True when the backend supports scaled RoPE ([`Self::set_rope_freqs`], optional symbol, 2026-11-28).
    pub fn has_rope_freqs(&self) -> bool {
        self.api().set_rope_freqs.is_some()
    }

    /// Scaled RoPE (YaRN) for every later rope / qk_norm_rope_kv launch on this context: `table` holds head_dim / 2
    /// f32 inverse frequencies and must outlive those launches; `mscale` multiplies cos and sin. `None` restores
    /// unscaled RoPE. Call before capturing CUDA graphs.
    pub fn set_rope_freqs(&self, table: Option<DView>, half: usize, mscale: f32) -> Result<()> {
        let f = self.api().set_rope_freqs.ok_or_else(|| bad("set_rope_freqs: not in this CUDA backend build (scaled RoPE)"))?;
        let ptr = match table {
            Some(t) => {
                t.need(half as u64 * F32, "rope table")?;
                t.ptr
            }
            None => 0,
        };
        // SAFETY: the table size is checked above; the library validates half / mscale.
        self.check(unsafe { f(self.raw(), ptr, i32c(half)?, mscale) })
    }

    /// True when the backend has the 8-bit per-channel-K KV cache (2026-11-29, `atse_cuda_kvc8_*`, optional symbols).
    pub fn has_kvc8(&self) -> bool {
        let a = self.api();
        a.kvc8_bytes.is_some() && a.kvc8_store.is_some() && a.kvc8_reopen.is_some() && a.kvc8_dequant.is_some()
            && a.kvc8_attention.is_some()
    }

    /// Bytes of each of the two buffers (K and V) of one layer of the 8-bit per-channel-K cache (cuda/kernels/kvc8.cu:
    /// u8 codes, f32 lo / scale per K channel and 128-position group, f16 ring of the open K group; V: u8 codes and
    /// f32 lo / scale per row; the K size, the larger, for both). head_dim 128.
    pub fn kvc8_bytes(kv_heads: usize, max_tokens: usize, head_dim: usize) -> u64 {
        let (kh, mt, d) = (kv_heads as u64, max_tokens as u64, head_dim as u64);
        kh * mt * d + 2 * kh * mt.div_ceil(128) * d * 4 + kh * 128 * d * 2
    }

    /// VRAM plan step 2 (2026-11-30): bytes of one layer's kvc8 V buffer with `bits`-bit V (8: the K size, as before;
    /// 4: 64 code bytes + 4 f16 (lo, s) pairs per row and head).
    pub fn kvc8_v_bytes(kv_heads: usize, max_tokens: usize, head_dim: usize, bits: u32) -> u64 {
        if bits == 4 {
            (kv_heads * max_tokens) as u64 * (head_dim as u64 / 2 + (head_dim as u64 / 32) * 4)
        } else {
            Self::kvc8_bytes(kv_heads, max_tokens, head_dim)
        }
    }

    /// The V format last set with [`Self::kvc8_v_bits`] in this process (8 unless set).
    pub fn kvc8_v_bits_current() -> u32 {
        KVC8_VBITS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the backend has the 4-bit V cache (atse_cuda_kvc8_v_bits / _v_bytes).
    pub fn has_kvc8_v4(&self) -> bool {
        self.api().kvc8_v_bits.is_some() && self.api().kvc8_v_bytes.is_some()
    }

    /// VRAM plan step 2: the V format (4 or 8) of the following kvc8 launches, process-wide (backend state). Checks
    /// that the backend's V size agrees with [`Self::kvc8_v_bytes`].
    pub fn kvc8_v_bits(&self, bits: u32) -> Result<()> {
        let (Some(set), Some(size)) = (self.api().kvc8_v_bits, self.api().kvc8_v_bytes) else {
            return if bits == 8 { Ok(()) } else { Err(bad("kvc8 4-bit V: not in this CUDA backend build")) };
        };
        // SAFETY: plain integer argument / arithmetic in the library.
        self.check(unsafe { set(bits as i32) })?;
        let got = unsafe { size(8, 4096, 128, bits as i32) };
        if got != Self::kvc8_v_bytes(8, 4096, 128, bits) {
            return Err(bad("kvc8_v_bits: the backend's V size differs from kvc8_v_bytes (rebuild atse_cuda)"));
        }
        KVC8_VBITS.store(bits, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The backend's own size of a kvc8 buffer (for the tests: must equal [`Self::kvc8_bytes`]).
    pub fn kvc8_bytes_backend(&self, kv_heads: usize, max_tokens: usize, head_dim: usize) -> Result<u64> {
        let f = self.api().kvc8_bytes.ok_or_else(|| bad("kvc8: not in this CUDA backend build"))?;
        // SAFETY: plain arithmetic in the library.
        Ok(unsafe { f(i32c(kv_heads)?, i32c(max_tokens)?, i32c(head_dim)?) })
    }

    /// Store rows of f32 `k` (normed, RoPE'd) and `v` for consecutive positions into the kvc8 buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn kvc8_store(&self, k: DView, v: DView, k_buf: DView, v_buf: DView, positions: DView, tokens: usize,
                      kv_heads: usize, head_dim: usize, max_tokens: usize, host_positions: &[i32]) -> Result<()> {
        let f = self.api().kvc8_store.ok_or_else(|| bad("kvc8: not in this CUDA backend build"))?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("kvc8_store: positions must be consecutive"));
        }
        let b = Self::kvc8_bytes(kv_heads, max_tokens, head_dim);
        k_buf.need(b, "kvc8_store k_buf")?;
        v_buf.need(Self::kvc8_v_bytes(kv_heads, max_tokens, head_dim, Self::kvc8_v_bits_current()), "kvc8_store v_buf")?;
        k.need((tokens * kv_heads * head_dim) as u64 * F32, "kvc8_store k")?;
        v.need((tokens * kv_heads * head_dim) as u64 * F32, "kvc8_store v")?;
        positions.need(tokens as u64 * I32, "kvc8_store positions")?;
        // SAFETY: sizes checked above.
        self.check(unsafe {
            f(self.raw(), k.ptr, v.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, i32c(tokens)?, i32c(kv_heads)?,
              i32c(head_dim)?, i32c(max_tokens)?)
        })
    }

    /// True when the backend has [`Self::attention_flash_tc_kvc8`] (2026-11-30).
    pub fn has_attention_flash_tc_kvc8(&self) -> bool {
        self.api().attention_flash_tc_kvc8.is_some()
    }

    /// Tensor-core prefill attention on the kvc8 buffers (2026-11-30): bit-identical to [`Self::kvc8_dequant`] +
    /// [`Self::attention_flash_tc`], without the f16 copy. Consecutive positions.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_tc_kvc8(&self, q: DView, k_buf: DView, v_buf: DView, positions: DView, out: DView,
                                   tokens: usize, heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize,
                                   host_positions: &[i32]) -> Result<()> {
        let f = self.api().attention_flash_tc_kvc8.ok_or_else(|| bad("attention_flash_tc_kvc8: not in this CUDA backend build"))?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("attention_flash_tc_kvc8: positions must be consecutive"));
        }
        if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(bad(format!("attention_flash_tc_kvc8: head_dim {head_dim} (needs 128), heads {heads} / {kv_heads}")));
        }
        let b = Self::kvc8_bytes(kv_heads, max_tokens, head_dim);
        k_buf.need(b, "attention_flash_tc_kvc8 k_buf")?;
        v_buf.need(Self::kvc8_v_bytes(kv_heads, max_tokens, head_dim, Self::kvc8_v_bits_current()), "attention_flash_tc_kvc8 v_buf")?;
        q.need((tokens * heads * head_dim) as u64 * F32, "attention_flash_tc_kvc8 q")?;
        out.need((tokens * heads * head_dim) as u64 * F32, "attention_flash_tc_kvc8 out")?;
        positions.need(tokens as u64 * I32, "attention_flash_tc_kvc8 positions")?;
        // SAFETY: sizes checked above; the library checks shape and alignment.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, out.ptr, i32c(tokens)?, i32c(heads)?,
              i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?)
        })
    }

    /// True when the backend has [`Self::kvc8_qkr`].
    pub fn has_kvc8_qkr(&self) -> bool {
        self.api().kvc8_qkr.is_some()
    }

    /// One token: the Qwen3 q / k norms and RoPE (q and k written back, as [`Self::qk_norm_rope_kv`]) and the kvc8
    /// store of k and `v` at `host_positions[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn kvc8_qkr(&self, q: DView, k: DView, v: DView, q_norm: DView, k_norm: DView, k_buf: DView, v_buf: DView,
                    positions: DView, heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize,
                    host_positions: &[i32], eps: f32, theta: f32) -> Result<()> {
        let f = self.api().kvc8_qkr.ok_or_else(|| bad("kvc8_qkr: not in this CUDA backend build"))?;
        check_positions(host_positions, 1, max_tokens)?;
        let b = Self::kvc8_bytes(kv_heads, max_tokens, head_dim);
        k_buf.need(b, "kvc8_qkr k_buf")?;
        v_buf.need(Self::kvc8_v_bytes(kv_heads, max_tokens, head_dim, Self::kvc8_v_bits_current()), "kvc8_qkr v_buf")?;
        q.need((heads * head_dim) as u64 * F32, "kvc8_qkr q")?;
        k.need((kv_heads * head_dim) as u64 * F32, "kvc8_qkr k")?;
        v.need((kv_heads * head_dim) as u64 * F32, "kvc8_qkr v")?;
        q_norm.need(head_dim as u64 * F32, "kvc8_qkr q_norm")?;
        k_norm.need(head_dim as u64 * F32, "kvc8_qkr k_norm")?;
        positions.need(I32, "kvc8_qkr positions")?;
        // SAFETY: sizes checked above; the library checks the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k.ptr, v.ptr, q_norm.ptr, k_norm.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, i32c(heads)?,
              i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?, eps, theta)
        })
    }

    /// After a truncation to a length inside closed K group `group`: its dequantized rows back into the ring.
    pub fn kvc8_reopen(&self, k_buf: DView, kv_heads: usize, head_dim: usize, max_tokens: usize, group: usize) -> Result<()> {
        let f = self.api().kvc8_reopen.ok_or_else(|| bad("kvc8: not in this CUDA backend build"))?;
        k_buf.need(Self::kvc8_bytes(kv_heads, max_tokens, head_dim), "kvc8_reopen k_buf")?;
        // SAFETY: size checked above; the library checks the group index.
        self.check(unsafe { f(self.raw(), k_buf.ptr, i32c(kv_heads)?, i32c(max_tokens)?, i32c(group)?) })
    }

    /// f16 copies of positions 0 .. n_ctx - 1 into `k_out` / `v_out` ([kv_heads][out_tokens][128] f16 caches).
    #[allow(clippy::too_many_arguments)]
    pub fn kvc8_dequant(&self, k_buf: DView, v_buf: DView, k_out: DView, v_out: DView, kv_heads: usize, head_dim: usize,
                        max_tokens: usize, out_tokens: usize, n_ctx: usize) -> Result<()> {
        let f = self.api().kvc8_dequant.ok_or_else(|| bad("kvc8: not in this CUDA backend build"))?;
        let b = Self::kvc8_bytes(kv_heads, max_tokens, head_dim);
        k_buf.need(b, "kvc8_dequant k_buf")?;
        v_buf.need(Self::kvc8_v_bytes(kv_heads, max_tokens, head_dim, Self::kvc8_v_bits_current()), "kvc8_dequant v_buf")?;
        let o = (kv_heads * out_tokens * head_dim) as u64 * 2;
        k_out.need(o, "kvc8_dequant k_out")?;
        v_out.need(o, "kvc8_dequant v_out")?;
        // SAFETY: sizes checked above; the library checks n_ctx against both sizes.
        self.check(unsafe {
            f(self.raw(), k_buf.ptr, v_buf.ptr, k_out.ptr, v_out.ptr, i32c(kv_heads)?, i32c(max_tokens)?,
              i32c(out_tokens)?, i32c(n_ctx)?)
        })
    }

    /// Single-token attention on the kvc8 buffers. `n_ctx` >= position + 1 fixes the launch shape (graph capture).
    #[allow(clippy::too_many_arguments)]
    pub fn kvc8_attention(&self, q: DView, k_buf: DView, v_buf: DView, positions: DView, out: DView, scratch: DView,
                          heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize, host_positions: &[i32],
                          n_ctx: usize) -> Result<()> {
        let f = self.api().kvc8_attention.ok_or_else(|| bad("kvc8: not in this CUDA backend build"))?;
        check_positions(host_positions, 1, max_tokens)?;
        if n_ctx < host_positions[0] as usize + 1 || n_ctx > max_tokens {
            return Err(bad(format!("kvc8_attention: n_ctx {n_ctx} vs position {}", host_positions[0])));
        }
        let b = Self::kvc8_bytes(kv_heads, max_tokens, head_dim);
        k_buf.need(b, "kvc8_attention k_buf")?;
        v_buf.need(Self::kvc8_v_bytes(kv_heads, max_tokens, head_dim, Self::kvc8_v_bits_current()), "kvc8_attention v_buf")?;
        q.need((heads * head_dim) as u64 * F32, "kvc8_attention q")?;
        out.need((heads * head_dim) as u64 * F32, "kvc8_attention out")?;
        scratch.need((heads * n_ctx.div_ceil(128) * 130) as u64 * F32, "kvc8_attention scratch")?;
        positions.need(I32, "kvc8_attention positions")?;
        // SAFETY: sizes checked above; the library checks the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, out.ptr, scratch.ptr, i32c(heads)?,
              i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?, i32c(n_ctx)?)
        })
    }

    /// True when the backend has [`Self::attention_flash_tc`] (2026-11-29, optional symbol).
    pub fn has_attention_flash_tc(&self) -> bool {
        self.api().attention_flash_tc.is_some()
    }

    /// Tensor-core flash prefill attention (2026-11-29, rule C.7): as [`Self::attention`] with an f16 cache and
    /// head_dim 128, through f16 mma (Q split into f16 hi + lo, P in f16, f32 accumulation); not bit-identical to it.
    /// No scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_tc(&self, q: DView, k_cache: DView, v_cache: DView, positions: DView, out: DView,
                              tokens: usize, heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize,
                              host_positions: &[i32]) -> Result<()> {
        let f = self.api().attention_flash_tc.ok_or_else(|| bad("attention_flash_tc: not in this CUDA backend build"))?;
        check_positions(host_positions, tokens, max_tokens)?;
        if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(bad(format!("attention_flash_tc: head_dim {head_dim} (needs 128), heads {heads} / {kv_heads}")));
        }
        q.need((tokens * heads * head_dim) as u64 * F32, "attention_flash_tc q")?;
        out.need((tokens * heads * head_dim) as u64 * F32, "attention_flash_tc out")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, true);
        k_cache.need(cache, "attention_flash_tc k_cache")?;
        v_cache.need(cache, "attention_flash_tc v_cache")?;
        positions.need(tokens as u64 * I32, "attention_flash_tc positions")?;
        // SAFETY: buffer sizes checked above; the library checks shape and alignment.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_cache.ptr, v_cache.ptr, positions.ptr, out.ptr, i32c(tokens)?, i32c(heads)?,
              i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?)
        })
    }

    /// True when the backend has [`Self::kv_fakequant`] (KV compression emulation, 2026-11-28, optional symbol).
    pub fn has_kv_fakequant(&self) -> bool {
        self.api().kv_fakequant.is_some()
    }

    /// KV compression emulation: quantize-dequantize, in place in the f16 cache, the rows just stored for
    /// `positions` (see [`KvFakeQuant`]). Call right after `kv_store` / `qk_norm_rope_kv` of the same tokens.
    #[allow(clippy::too_many_arguments)]
    /// `rope_theta` is used by `q.pre` (the un-RoPE / re-RoPE of K).
    pub fn kv_fakequant(&self, k_cache: DView, v_cache: DView, positions: DView, tokens: usize, kv_heads: usize,
                        head_dim: usize, max_tokens: usize, host_positions: &[i32], q: &KvFakeQuant,
                        rope_theta: f32) -> Result<()> {
        let f = self.api().kv_fakequant.ok_or_else(|| bad("kv_fakequant: not in this CUDA backend build (rebuild atse_cuda)"))?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, true);
        k_cache.need(cache, "kv_fakequant k_cache")?;
        v_cache.need(cache, "kv_fakequant v_cache")?;
        positions.need(tokens as u64 * I32, "kv_fakequant positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        let whole = |g: usize| if g == 0 { head_dim } else { g };
        let (km, kg) = match q.k {
            KvFqK::None => (0, 0),
            KvFqK::Rows { group } => (1, whole(group)),
            KvFqK::Channels { tokens } => (2, tokens),
        };
        let vg = if q.v_bits > 0 { whole(q.v_group) } else { 0 };
        // SAFETY: buffer sizes checked above; the library validates the scheme and shape.
        self.check(unsafe {
            f(self.raw(), k_cache.ptr, v_cache.ptr, positions.ptr, i32c(tokens)?, i32c(kv_heads)?, i32c(head_dim)?,
              i32c(max_tokens)?, km, i32c(q.k_bits)?, i32c(kg)?, i32c(q.v_bits)?, i32c(vg)?, i32c(q.resid)?,
              q.asym as i32, q.rot_k as i32 | (q.rot_v as i32) << 1 | (q.nuq as i32) << 2 | (q.pre as i32) << 3,
              rope_theta)
        })
    }

    /// True when the backend has [`Self::qk_norm_rope_kv`] (Gen 1, 2026-11-27, optional symbol).
    pub fn has_qk_norm_rope_kv(&self) -> bool {
        self.api().qk_norm_rope_kv.is_some()
    }

    /// Qwen3 q / k per-head RMSNorm, RoPE and KV store in one launch (optional symbol), bit-identical to
    /// rmsnorm(q), rmsnorm(k), rope(q), rope(k), kv_store. q and k are updated in place.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv(&self, q: DView, k: DView, v: DView, q_norm: DView, k_norm: DView, k_cache: DView, v_cache: DView,
                           positions: DView, tokens: usize, heads: usize, kv_heads: usize, head_dim: usize,
                           max_tokens: usize, host_positions: &[i32], eps: f32, theta: f32, kv_half: bool) -> Result<()> {
        let f = self.api().qk_norm_rope_kv.ok_or_else(|| bad("qk_norm_rope_kv: not in this CUDA backend build"))?;
        let kv = (tokens * kv_heads * head_dim) as u64 * F32;
        q.need((tokens * heads * head_dim) as u64 * F32, "qk_norm_rope_kv q")?;
        k.need(kv, "qk_norm_rope_kv k")?;
        v.need(kv, "qk_norm_rope_kv v")?;
        q_norm.need(head_dim as u64 * F32, "qk_norm_rope_kv q_norm")?;
        k_norm.need(head_dim as u64 * F32, "qk_norm_rope_kv k_norm")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, kv_half);
        k_cache.need(cache, "qk_norm_rope_kv k_cache")?;
        v_cache.need(cache, "qk_norm_rope_kv v_cache")?;
        positions.need(tokens as u64 * I32, "qk_norm_rope_kv positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        // SAFETY: buffer sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k.ptr, v.ptr, q_norm.ptr, k_norm.ptr, k_cache.ptr, v_cache.ptr, positions.ptr, i32c(tokens)?,
              i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?, eps, theta, kv_half as i32)
        })
    }

    /// Bytes of scratch needed by [`Self::attention`].
    pub fn attention_scratch_bytes(tokens: usize, heads: usize, head_dim: usize, n_ctx: usize) -> u64 {
        (heads * tokens * (2 * n_ctx + 2 * head_dim)) as u64 * F32
    }

    /// Bytes per KV-cache element for the chosen precision (2 for the "half" cache; see [`Self::kv_cache_bytes`] for the
    /// int8 cache of ATSE_KV8=1).
    pub fn kv_elem_bytes(kv_half: bool) -> u64 {
        if kv_half { 2 } else { F32 }
    }

    /// Gen 1 Track 1.3: true when the process runs with ATSE_KV8=1 (the backend reads the same variable): the "half"
    /// KV cache becomes int8 codes [kv_heads, max_tokens, head_dim] + f32 scales [kv_heads, max_tokens].
    pub fn kv8() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("ATSE_KV8").is_ok_and(|v| v == "1"))
    }

    /// Bytes of one K (or V) cache buffer: kv_heads x max_tokens x head_dim elements, or with ATSE_KV8=1 (half cache)
    /// int8 codes plus one f32 scale per head and position.
    pub fn kv_cache_bytes(kv_heads: usize, max_tokens: usize, head_dim: usize, kv_half: bool) -> u64 {
        if kv_half && Self::kv8() {
            (kv_heads * max_tokens * (head_dim + 4)) as u64
        } else {
            (kv_heads * max_tokens * head_dim) as u64 * Self::kv_elem_bytes(kv_half)
        }
    }

    /// Causal attention over the cache. `host_positions` must equal the device
    /// `positions` contents (used for bounds checks; positions < max_tokens).
    /// `n_ctx_bound`: fixed context bound for graph capture (None = derived
    /// from `host_positions`); must be >= max(position)+1 and <= max_tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&self, q: DView, k_cache: DView, v_cache: DView, positions: DView, out: DView, scratch: DView,
                     tokens: usize, heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize,
                     host_positions: &[i32], n_ctx_bound: Option<usize>, kv_half: bool) -> Result<()> {
        check_positions(host_positions, tokens, max_tokens)?;
        let need = *host_positions.iter().max().unwrap() as usize + 1;
        let n_ctx = n_ctx_bound.unwrap_or(need);
        if n_ctx < need || n_ctx > max_tokens {
            return Err(bad(format!("attention: n_ctx bound {n_ctx} not in [{need}, {max_tokens}]")));
        }
        q.need((tokens * heads * head_dim) as u64 * F32, "attention q")?;
        out.need((tokens * heads * head_dim) as u64 * F32, "attention out")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, kv_half);
        k_cache.need(cache, "attention k_cache")?;
        v_cache.need(cache, "attention v_cache")?;
        positions.need(tokens as u64 * I32, "attention positions")?;
        // The backend's opt-in flash prefill attention (ATSE_PREFILL_ATTN=f..., same predicate as in ops.cu) uses no
        // scratch, so the engine may pass more queries than the scratch was sized for; otherwise the check stands.
        let flash = tokens >= 2 && kv_half && head_dim == 128 && ((k_cache.ptr | v_cache.ptr | out.ptr) & 15) == 0
            && std::env::var("ATSE_PREFILL_ATTN").map_or(false, |v| v.starts_with('f'));
        if !flash {
            scratch.need(Self::attention_scratch_bytes(tokens, heads, head_dim, n_ctx), "attention scratch")?;
        }
        self.check(unsafe {
            (self.api().attention)(self.raw(), q.ptr, k_cache.ptr, v_cache.ptr, positions.ptr, out.ptr, scratch.ptr,
                                   i32c(tokens)?, i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?,
                                   i32c(n_ctx)?, kv_half as i32)
        })
    }

    pub fn silu_mul(&self, gate: DView, up: DView, out: DView, n: usize, out_bf16: bool) -> Result<()> {
        gate.need(n as u64 * F32, "silu_mul gate")?;
        up.need(n as u64 * F32, "silu_mul up")?;
        out.need(n as u64 * if out_bf16 { BF16 } else { F32 }, "silu_mul out")?;
        self.check(unsafe { (self.api().silu_mul)(self.raw(), gate.ptr, up.ptr, out.ptr, n as u64, out_bf16 as i32) })
    }

    // ---------------------------------------------------------------------------------------------- hybrid models

    /// The hybrid kernels are in this backend build.
    pub fn has_hyb(&self) -> bool {
        let a = self.api();
        a.hyb_qk_rope_kv.is_some() && a.hyb_attn_gate.is_some() && a.hyb_conv_silu.is_some() && a.hyb_l2norm_qk.is_some()
            && a.hyb_gbeta.is_some() && a.hyb_delta_rule.is_some() && a.hyb_gated_norm.is_some()
    }

    /// Gated full attention, before the attention itself: q (from the `[tokens][heads][2 d]` q | gate projection) and k
    /// RMSNorm per head (weights 1 + w), rotate-half RoPE on the first `rot_dim` dims, q written compact to `q_out`,
    /// k / v stored into the half caches.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_qk_rope_kv(&self, qg: DView, k: DView, v: DView, q_norm: DView, k_norm: DView, q_out: DView, k_cache: DView,
                          v_cache: DView, positions: DView, tokens: usize, heads: usize, kv_heads: usize, head_dim: usize,
                          rot_dim: usize, max_tokens: usize, host_positions: &[i32], eps: f32, theta: f32) -> Result<()> {
        let f = self.api().hyb_qk_rope_kv.ok_or_else(|| bad("hyb_qk_rope_kv: not in this CUDA backend build"))?;
        let kv = (tokens * kv_heads * head_dim) as u64 * F32;
        qg.need((tokens * heads * 2 * head_dim) as u64 * F32, "hyb_qk_rope_kv qg")?;
        k.need(kv, "hyb_qk_rope_kv k")?;
        v.need(kv, "hyb_qk_rope_kv v")?;
        q_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kv q_norm")?;
        k_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kv k_norm")?;
        q_out.need((tokens * heads * head_dim) as u64 * F32, "hyb_qk_rope_kv q_out")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, true);
        k_cache.need(cache, "hyb_qk_rope_kv k_cache")?;
        v_cache.need(cache, "hyb_qk_rope_kv v_cache")?;
        positions.need(tokens as u64 * I32, "hyb_qk_rope_kv positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        // SAFETY: buffer sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), qg.ptr, k.ptr, v.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr, k_cache.ptr, v_cache.ptr, positions.ptr,
              i32c(tokens)?, i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(rot_dim)?, i32c(max_tokens)?, eps, theta)
        })
    }

    /// `attn [tokens][heads * head_dim] *= sigmoid(gate)`, the gate half of the q projection `qg`.
    pub fn hyb_attn_gate(&self, attn: DView, qg: DView, tokens: usize, heads: usize, head_dim: usize) -> Result<()> {
        let f = self.api().hyb_attn_gate.ok_or_else(|| bad("hyb_attn_gate: not in this CUDA backend build"))?;
        attn.need((tokens * heads * head_dim) as u64 * F32, "hyb_attn_gate attn")?;
        qg.need((tokens * heads * 2 * head_dim) as u64 * F32, "hyb_attn_gate qg")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), attn.ptr, qg.ptr, i32c(tokens)?, i32c(heads)?, i32c(head_dim)?) })
    }

    /// Depthwise causal conv (kernel 4) + SiLU: `x`, `out` [tokens][channels], `w` [channels][4], `state` [3][channels].
    pub fn hyb_conv_silu(&self, x: DView, w: DView, state: DView, out: DView, tokens: usize, channels: usize) -> Result<()> {
        let f = self.api().hyb_conv_silu.ok_or_else(|| bad("hyb_conv_silu: not in this CUDA backend build"))?;
        x.need((tokens * channels) as u64 * F32, "hyb_conv_silu x")?;
        out.need((tokens * channels) as u64 * F32, "hyb_conv_silu out")?;
        w.need((channels * 4) as u64 * F32, "hyb_conv_silu w")?;
        state.need((channels * 3) as u64 * F32, "hyb_conv_silu state")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, state.ptr, out.ptr, i32c(tokens)?, i32c(channels)?) })
    }

    /// S2 (2026-12-12): true when the backend has the verify-step kernels with per-token state snapshots.
    pub fn has_hyb_snap(&self) -> bool {
        self.api().hyb_conv_silu_snap.is_some() && self.api().hyb_delta_rule_snap.is_some()
    }

    /// S2: [`Context::hyb_conv_silu`] that also writes the conv state after each token but the last into `snap`
    /// ([tokens - 1][3][channels] f32).
    pub fn hyb_conv_silu_snap(&self, x: DView, w: DView, state: DView, out: DView, tokens: usize, channels: usize, snap: DView)
        -> Result<()> {
        let f = self.api().hyb_conv_silu_snap.ok_or_else(|| bad("hyb_conv_silu_snap: not in this CUDA backend build"))?;
        x.need((tokens * channels) as u64 * F32, "hyb_conv_silu_snap x")?;
        out.need((tokens * channels) as u64 * F32, "hyb_conv_silu_snap out")?;
        w.need((channels * 4) as u64 * F32, "hyb_conv_silu_snap w")?;
        state.need((channels * 3) as u64 * F32, "hyb_conv_silu_snap state")?;
        snap.need((tokens.saturating_sub(1) * channels * 3) as u64 * F32, "hyb_conv_silu_snap snap")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, state.ptr, out.ptr, i32c(tokens)?, i32c(channels)?, snap.ptr) })
    }

    /// S2: the recurrent delta rule (the verify step's kernel) that also writes the state after each token but the
    /// last into `snap` ([tokens - 1] x [`Context::hyb_state_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_delta_rule_snap(&self, x: DView, gb: DView, state: DView, out: DView, tokens: usize, v_heads: usize,
                               k_heads: usize, channels: usize, v_dim: usize, out_stride: usize, snap: DView) -> Result<()> {
        let f = self.api().hyb_delta_rule_snap.ok_or_else(|| bad("hyb_delta_rule_snap: not in this CUDA backend build"))?;
        let sb = Self::hyb_state_bytes(v_heads, v_dim);
        state.need(sb, "hyb_delta_rule_snap state")?;
        snap.need(sb * tokens.saturating_sub(1) as u64, "hyb_delta_rule_snap snap")?;
        x.need((tokens * channels) as u64 * F32, "hyb_delta_rule_snap x")?;
        out.need(((tokens - 1) * out_stride + v_heads * v_dim) as u64 * F32, "hyb_delta_rule_snap out")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, gb.ptr, state.ptr, out.ptr, i32c(tokens)?, i32c(v_heads)?, i32c(k_heads)?,
                              i32c(channels)?, i32c(v_dim)?, i32c(out_stride)?, snap.ptr) })
    }

    /// L2-normalize the q and k heads (dk 128) of the conv output `x` [tokens][channels] in place.
    pub fn hyb_l2norm_qk(&self, x: DView, tokens: usize, k_heads: usize, channels: usize) -> Result<()> {
        let f = self.api().hyb_l2norm_qk.ok_or_else(|| bad("hyb_l2norm_qk: not in this CUDA backend build"))?;
        x.need((tokens * channels) as u64 * F32, "hyb_l2norm_qk x")?;
        // SAFETY: size checked above; the library validates channels >= 2 * k_heads * 128.
        self.check(unsafe { f(self.raw(), x.ptr, i32c(tokens)?, i32c(k_heads)?, i32c(channels)?) })
    }

    /// `gb [tokens][g | beta]` from `b`, `a` [tokens][v_heads].
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_gbeta(&self, b: DView, a: DView, a_log: DView, dt_bias: DView, gb: DView, tokens: usize, v_heads: usize)
                     -> Result<()> {
        let f = self.api().hyb_gbeta.ok_or_else(|| bad("hyb_gbeta: not in this CUDA backend build"))?;
        b.need((tokens * v_heads) as u64 * F32, "hyb_gbeta b")?;
        a.need((tokens * v_heads) as u64 * F32, "hyb_gbeta a")?;
        gb.need((tokens * 2 * v_heads) as u64 * F32, "hyb_gbeta gb")?;
        a_log.need(v_heads as u64 * F32, "hyb_gbeta a_log")?;
        dt_bias.need(v_heads as u64 * F32, "hyb_gbeta dt_bias")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), b.ptr, a.ptr, a_log.ptr, dt_bias.ptr, gb.ptr, i32c(tokens)?, i32c(v_heads)?) })
    }

    /// Bytes of the delta-rule state of one layer.
    pub fn hyb_state_bytes(v_heads: usize, v_dim: usize) -> u64 {
        (v_heads * v_dim * 128) as u64 * HYB_STATE_ELEM.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Recurrent gated delta rule over `tokens`; `x` is the normalized conv output [tokens][channels].
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_delta_rule(&self, x: DView, gb: DView, state: DView, out: DView, tokens: usize, v_heads: usize, k_heads: usize,
                          channels: usize, v_dim: usize, out_stride: usize) -> Result<()> {
        let f = self.api().hyb_delta_rule.ok_or_else(|| bad("hyb_delta_rule: not in this CUDA backend build"))?;
        x.need((tokens * channels) as u64 * F32, "hyb_delta_rule x")?;
        gb.need((tokens * 2 * v_heads) as u64 * F32, "hyb_delta_rule gb")?;
        state.need(Self::hyb_state_bytes(v_heads, v_dim), "hyb_delta_rule state")?;
        if out_stride < v_heads * v_dim || tokens == 0 {
            return Err(bad("hyb_delta_rule: out_stride < v_heads * v_dim, or no tokens"));
        }
        out.need(((tokens - 1) * out_stride + v_heads * v_dim) as u64 * F32, "hyb_delta_rule out")?;
        // SAFETY: sizes checked above; the library validates the shape (dk 128, channels).
        self.check(unsafe {
            f(self.raw(), x.ptr, gb.ptr, state.ptr, out.ptr, i32c(tokens)?, i32c(v_heads)?, i32c(k_heads)?, i32c(channels)?,
              i32c(v_dim)?, i32c(out_stride)?)
        })
    }

    /// Gated RMSNorm per value head, in place on `o` (row stride `stride`): `o = w * rmsnorm(o) * silu(z)`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_gated_norm(&self, o: DView, z: DView, w: DView, tokens: usize, v_heads: usize, v_dim: usize, stride: usize,
                          eps: f32) -> Result<()> {
        let f = self.api().hyb_gated_norm.ok_or_else(|| bad("hyb_gated_norm: not in this CUDA backend build"))?;
        if tokens == 0 {
            return Err(bad("hyb_gated_norm: no tokens"));
        }
        let n = ((tokens - 1) * stride + v_heads * v_dim) as u64 * F32;
        o.need(n, "hyb_gated_norm o")?;
        z.need(n, "hyb_gated_norm z")?;
        w.need(v_dim as u64 * F32, "hyb_gated_norm w")?;
        // SAFETY: sizes checked above.
        self.check(unsafe {
            f(self.raw(), o.ptr, z.ptr, w.ptr, i32c(tokens)?, i32c(v_heads)?, i32c(v_dim)?, i32c(stride)?, eps)
        })
    }

    /// [`Self::hyb_delta_rule`] with an explicit kernel: `mode` 0 = the backend's choice (ATSE_HYB_DELTA), 1 = the
    /// recurrent kernel (the decode step's arithmetic per token), 2 = the fp32 chunked form, 3 = the tensor-core
    /// chunked form. Falls back to [`Self::hyb_delta_rule`] for mode 0 / 1 on a backend without the symbol.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_delta_rule_mode(&self, x: DView, gb: DView, state: DView, out: DView, tokens: usize, v_heads: usize,
                               k_heads: usize, channels: usize, v_dim: usize, out_stride: usize, mode: i32) -> Result<()> {
        let Some(f) = self.api().hyb_delta_rule_mode else {
            if mode == 0 || tokens == 1 || (mode == 1 && std::env::var("ATSE_HYB_DELTA").is_err()) {
                return self.hyb_delta_rule(x, gb, state, out, tokens, v_heads, k_heads, channels, v_dim, out_stride);
            }
            return Err(bad("hyb_delta_rule_mode: not in this CUDA backend build"));
        };
        x.need((tokens * channels) as u64 * F32, "hyb_delta_rule x")?;
        gb.need((tokens * 2 * v_heads) as u64 * F32, "hyb_delta_rule gb")?;
        state.need(Self::hyb_state_bytes(v_heads, v_dim), "hyb_delta_rule state")?;
        if out_stride < v_heads * v_dim || tokens == 0 {
            return Err(bad("hyb_delta_rule: out_stride < v_heads * v_dim, or no tokens"));
        }
        out.need(((tokens - 1) * out_stride + v_heads * v_dim) as u64 * F32, "hyb_delta_rule out")?;
        // SAFETY: sizes checked above; the library validates the shape (dk 128, channels) and the mode.
        self.check(unsafe {
            f(self.raw(), x.ptr, gb.ptr, state.ptr, out.ptr, i32c(tokens)?, i32c(v_heads)?, i32c(k_heads)?, i32c(channels)?,
              i32c(v_dim)?, i32c(out_stride)?, mode)
        })
    }

    /// The hybrid 8-bit KV cache (head_dim 256, kernels/hybrid.cu, 2026-12-05) is in this backend build.
    pub fn has_hyb_kv8(&self) -> bool {
        let a = self.api();
        a.hyb_kv8_bytes.is_some() && a.hyb_qk_rope_kv8.is_some() && a.hyb_kv8_attn_decode.is_some()
            && a.hyb_kv8_dequant.is_some() && a.hyb_kv8_reopen.is_some() && a.hyb_attn_decode_scratch_bytes.is_some()
    }

    /// Rows per KV head of the 8-bit cache's f16 ring (Q8RG in kernels/q8_layout.cuh).
    pub const HYB_KV8_RING: u64 = 256;

    /// Bytes of one layer's K buffer of the hybrid 8-bit cache: u8 codes [kv_heads][max_tokens][256], f32 lo and
    /// scale [kv_heads][groups][256] (per channel and 128-position group), f16 ring [kv_heads][256][256] (the open group and
    /// the one before it: a step that crosses into the next group overwrites nothing earlier rows still need).
    pub fn hyb_kv8_k_bytes(kv_heads: usize, max_tokens: usize) -> u64 {
        let (kh, mt) = (kv_heads as u64, max_tokens as u64);
        kh * mt * 256 + 2 * kh * mt.div_ceil(128) * 256 * 4 + kh * Self::HYB_KV8_RING * 256 * 2
    }

    /// Bytes of one layer's V buffer of the hybrid 8-bit cache: u8 codes [kv_heads][max_tokens][256], then f32 lo and
    /// scale per row [kv_heads][max_tokens] each.
    pub fn hyb_kv8_v_bytes(kv_heads: usize, max_tokens: usize) -> u64 {
        let (kh, mt) = (kv_heads as u64, max_tokens as u64);
        kh * mt * 256 + 2 * kh * mt * 4
    }

    fn hyb_kv8_need(&self, k_buf: DView, v_buf: DView, kv_heads: usize, max_tokens: usize, what: &str) -> Result<()> {
        let f = self.api().hyb_kv8_bytes.ok_or_else(|| bad(format!("{what}: not in this CUDA backend build")))?;
        // SAFETY: pure size computations in the library.
        let (kb, vb) = unsafe { (f(i32c(kv_heads)?, i32c(max_tokens)?, 0), f(i32c(kv_heads)?, i32c(max_tokens)?, 1)) };
        if kb != Self::hyb_kv8_k_bytes(kv_heads, max_tokens) || vb != Self::hyb_kv8_v_bytes(kv_heads, max_tokens) {
            return Err(bad(format!("{what}: backend layout differs from this crate's (rebuild atse_cuda)")));
        }
        k_buf.need(kb, what)?;
        v_buf.need(vb, what)
    }

    /// [`Self::hyb_qk_rope_kv`] storing into the 8-bit cache: q / k norm + partial RoPE (q compact into `q_out`; the
    /// roped k is written back into `k`), then the K group close / ring rows and the 8-bit V rows.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_qk_rope_kv8(&self, qg: DView, k: DView, v: DView, q_norm: DView, k_norm: DView, q_out: DView, k_buf: DView,
                           v_buf: DView, positions: DView, tokens: usize, heads: usize, kv_heads: usize, head_dim: usize,
                           rot_dim: usize, max_tokens: usize, host_positions: &[i32], eps: f32, theta: f32) -> Result<()> {
        let f = self.api().hyb_qk_rope_kv8.ok_or_else(|| bad("hyb_qk_rope_kv8: not in this CUDA backend build"))?;
        if head_dim != 256 {
            return Err(bad("hyb_qk_rope_kv8: head_dim 256 only"));
        }
        let kv = (tokens * kv_heads * head_dim) as u64 * F32;
        qg.need((tokens * heads * 2 * head_dim) as u64 * F32, "hyb_qk_rope_kv8 qg")?;
        k.need(kv, "hyb_qk_rope_kv8 k")?;
        v.need(kv, "hyb_qk_rope_kv8 v")?;
        q_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kv8 q_norm")?;
        k_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kv8 k_norm")?;
        q_out.need((tokens * heads * head_dim) as u64 * F32, "hyb_qk_rope_kv8 q_out")?;
        self.hyb_kv8_need(k_buf, v_buf, kv_heads, max_tokens, "hyb_qk_rope_kv8 cache")?;
        positions.need(tokens as u64 * I32, "hyb_qk_rope_kv8 positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("hyb_qk_rope_kv8: positions must be consecutive"));
        }
        // SAFETY: buffer sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), qg.ptr, k.ptr, v.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr, k_buf.ptr, v_buf.ptr, positions.ptr,
              i32c(tokens)?, i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(rot_dim)?, i32c(max_tokens)?, eps, theta)
        })
    }

    /// Single-token attention on the hybrid 8-bit cache (split-K as [`Self::hyb_attn_decode`], same scratch size).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kv8_attn_decode(&self, q: DView, k_buf: DView, v_buf: DView, positions: DView, out: DView, scratch: DView,
                               heads: usize, kv_heads: usize, max_tokens: usize, n_ctx: usize) -> Result<()> {
        let f = self.api().hyb_kv8_attn_decode.ok_or_else(|| bad("hyb_kv8_attn_decode: not in this CUDA backend build"))?;
        q.need((heads * 256) as u64 * F32, "hyb_kv8_attn_decode q")?;
        out.need((heads * 256) as u64 * F32, "hyb_kv8_attn_decode out")?;
        self.hyb_kv8_need(k_buf, v_buf, kv_heads, max_tokens, "hyb_kv8_attn_decode cache")?;
        positions.need(I32, "hyb_kv8_attn_decode positions")?;
        let need = self.hyb_attn_decode_scratch_bytes(heads, n_ctx).ok_or_else(|| bad("hyb_kv8_attn_decode: no scratch size"))?;
        scratch.need(need, "hyb_kv8_attn_decode scratch")?;
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, out.ptr, scratch.ptr, i32c(heads)?, i32c(kv_heads)?,
              i32c(max_tokens)?, i32c(n_ctx)?)
        })
    }

    /// f16 copies [kv_heads][out_tokens][256] of positions 0 .. n_ctx - 1 of the hybrid 8-bit cache.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kv8_dequant(&self, k_buf: DView, v_buf: DView, k_out: DView, v_out: DView, kv_heads: usize, max_tokens: usize,
                           out_tokens: usize, n_ctx: usize) -> Result<()> {
        let f = self.api().hyb_kv8_dequant.ok_or_else(|| bad("hyb_kv8_dequant: not in this CUDA backend build"))?;
        self.hyb_kv8_need(k_buf, v_buf, kv_heads, max_tokens, "hyb_kv8_dequant cache")?;
        let o = (kv_heads * out_tokens * 256 * 2) as u64;
        k_out.need(o, "hyb_kv8_dequant k_out")?;
        v_out.need(o, "hyb_kv8_dequant v_out")?;
        // SAFETY: sizes checked above; the library validates n_ctx <= out_tokens, max_tokens.
        self.check(unsafe {
            f(self.raw(), k_buf.ptr, v_buf.ptr, k_out.ptr, v_out.ptr, i32c(kv_heads)?, i32c(max_tokens)?,
              i32c(out_tokens)?, i32c(n_ctx)?)
        })
    }

    /// After a rewind into closed K group `group` of the hybrid 8-bit cache: its rows back into the f16 ring.
    pub fn hyb_kv8_reopen(&self, k_buf: DView, kv_heads: usize, max_tokens: usize, group: usize) -> Result<()> {
        let f = self.api().hyb_kv8_reopen.ok_or_else(|| bad("hyb_kv8_reopen: not in this CUDA backend build"))?;
        k_buf.need(Self::hyb_kv8_k_bytes(kv_heads, max_tokens), "hyb_kv8_reopen k_buf")?;
        // SAFETY: size checked above; the library validates the group.
        self.check(unsafe { f(self.raw(), k_buf.ptr, i32c(kv_heads)?, i32c(max_tokens)?, i32c(group)?) })
    }

    // ------------------------------------------------------------------ long-context packed KV cache (2026-12-09)

    /// The long-context packed hybrid KV cache (kernels/hybrid_long.cu) is in this backend build.
    pub fn has_hyb_kvq(&self) -> bool {
        let a = self.api();
        a.hyb_qk_rope_kout.is_some() && a.hyb_kvq_bytes.is_some() && a.hyb_kvq_decode_scratch_bytes.is_some()
            && a.hyb_kvq_store.is_some() && a.hyb_kvq_attn_decode.is_some() && a.hyb_kvq_attn_prefill.is_some()
            && a.hyb_kvq_dequant.is_some() && a.hyb_kvq_reopen.is_some()
    }

    /// Bytes of one layer's (K, V) buffers of the packed cache with `kbits` / `vbits` (8 / 4 / 2; combinations k8v8
    /// k8v4 k4v4 k4v2 k2v2). None: not in this build or an unsupported combination.
    pub fn hyb_kvq_bytes(&self, kv_heads: usize, max_tokens: usize, kbits: u32, vbits: u32) -> Option<(u64, u64)> {
        let f = self.api().hyb_kvq_bytes?;
        let (kh, mt) = (i32::try_from(kv_heads).ok()?, i32::try_from(max_tokens).ok()?);
        // SAFETY: pure size computations in the library.
        let (k, v) = unsafe { (f(kh, mt, 0, kbits as i32, vbits as i32), f(kh, mt, 1, kbits as i32, vbits as i32)) };
        (k > 0 && v > 0).then_some((k, v))
    }

    /// Scratch bytes of [`Self::hyb_kvq_attn_decode`] with `nsplit` splits.
    pub fn hyb_kvq_decode_scratch_bytes(&self, heads: usize, nsplit: usize) -> Option<u64> {
        let f = self.api().hyb_kvq_decode_scratch_bytes?;
        // SAFETY: a pure size computation in the library.
        let b = unsafe { f(i32::try_from(heads).ok()?, i32::try_from(nsplit).ok()?) };
        (b > 0).then_some(b)
    }

    fn hyb_kvq_need(&self, k_buf: DView, v_buf: DView, kv_heads: usize, max_tokens: usize, kbits: u32, vbits: u32,
                    what: &str) -> Result<()> {
        let (kb, vb) = self.hyb_kvq_bytes(kv_heads, max_tokens, kbits, vbits)
            .ok_or_else(|| bad(format!("{what}: packed cache k{kbits}v{vbits} not in this CUDA backend build")))?;
        k_buf.need(kb, what)?;
        v_buf.need(vb, what)
    }

    /// q / k norm + partial RoPE only: q compact into `q_out`, the roped k written back into `k` (f32, in place).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_qk_rope_kout(&self, qg: DView, k: DView, q_norm: DView, k_norm: DView, q_out: DView, positions: DView,
                            tokens: usize, heads: usize, kv_heads: usize, head_dim: usize, rot_dim: usize, eps: f32,
                            theta: f32) -> Result<()> {
        let f = self.api().hyb_qk_rope_kout.ok_or_else(|| bad("hyb_qk_rope_kout: not in this CUDA backend build"))?;
        qg.need((tokens * heads * 2 * head_dim) as u64 * F32, "hyb_qk_rope_kout qg")?;
        k.need((tokens * kv_heads * head_dim) as u64 * F32, "hyb_qk_rope_kout k")?;
        q_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kout q_norm")?;
        k_norm.need(head_dim as u64 * F32, "hyb_qk_rope_kout k_norm")?;
        q_out.need((tokens * heads * head_dim) as u64 * F32, "hyb_qk_rope_kout q_out")?;
        positions.need(tokens as u64 * I32, "hyb_qk_rope_kout positions")?;
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), qg.ptr, k.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr, positions.ptr, i32c(tokens)?, i32c(heads)?,
              i32c(kv_heads)?, i32c(head_dim)?, i32c(rot_dim)?, eps, theta)
        })
    }

    /// Store roped k / v (f32 [tokens][kv_heads][256]) at consecutive positions into the packed cache.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kvq_store(&self, k: DView, v: DView, k_buf: DView, v_buf: DView, positions: DView, tokens: usize,
                         kv_heads: usize, max_tokens: usize, host_positions: &[i32], kbits: u32, vbits: u32) -> Result<()> {
        let f = self.api().hyb_kvq_store.ok_or_else(|| bad("hyb_kvq_store: not in this CUDA backend build"))?;
        let kv = (tokens * kv_heads * 256) as u64 * F32;
        k.need(kv, "hyb_kvq_store k")?;
        v.need(kv, "hyb_kvq_store v")?;
        self.hyb_kvq_need(k_buf, v_buf, kv_heads, max_tokens, kbits, vbits, "hyb_kvq_store cache")?;
        positions.need(tokens as u64 * I32, "hyb_kvq_store positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("hyb_kvq_store: positions must be consecutive"));
        }
        // SAFETY: sizes checked above; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), k.ptr, v.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, i32c(tokens)?, i32c(kv_heads)?,
              i32c(max_tokens)?, kbits as i32, vbits as i32)
        })
    }

    /// Single-token attention on the packed cache: `nsplit` blocks per KV head (scratch from
    /// [`Self::hyb_kvq_decode_scratch_bytes`]); the position is read on the device (graph-safe).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kvq_attn_decode(&self, q: DView, k_buf: DView, v_buf: DView, positions: DView, out: DView, scratch: DView,
                               heads: usize, kv_heads: usize, max_tokens: usize, nsplit: usize, kbits: u32,
                               vbits: u32) -> Result<()> {
        let f = self.api().hyb_kvq_attn_decode.ok_or_else(|| bad("hyb_kvq_attn_decode: not in this CUDA backend build"))?;
        q.need((heads * 256) as u64 * F32, "hyb_kvq_attn_decode q")?;
        out.need((heads * 256) as u64 * F32, "hyb_kvq_attn_decode out")?;
        self.hyb_kvq_need(k_buf, v_buf, kv_heads, max_tokens, kbits, vbits, "hyb_kvq_attn_decode cache")?;
        positions.need(I32, "hyb_kvq_attn_decode positions")?;
        let need = self.hyb_kvq_decode_scratch_bytes(heads, nsplit).ok_or_else(|| bad("hyb_kvq_attn_decode: no scratch size"))?;
        scratch.need(need, "hyb_kvq_attn_decode scratch")?;
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, out.ptr, scratch.ptr, i32c(heads)?, i32c(kv_heads)?,
              i32c(max_tokens)?, i32c(nsplit)?, kbits as i32, vbits as i32)
        })
    }

    /// 12-20: this DLL and device run [`Self::hyb_attn_prefill`] for that many query / KV heads.
    pub fn has_hyb_attn_prefill(&self, heads: usize, kv_heads: usize) -> bool {
        let a = self.api();
        match (a.hyb_attn_prefill_ok, a.hyb_attn_prefill) {
            // SAFETY: a live context; the function only reads device attributes
            (Some(ok), Some(_)) => unsafe { ok(self.raw(), heads as i32, kv_heads as i32) != 0 },
            _ => false,
        }
    }

    /// 12-20: causal attention of `tokens` queries (consecutive positions, already stored) over f16 K / V
    /// [kv_heads][max_tokens][256], tensor cores, no scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_attn_prefill(&self, q: DView, k: DView, v: DView, positions: DView, out: DView, tokens: usize, heads: usize,
                            kv_heads: usize, max_tokens: usize, host_positions: &[i32]) -> Result<()> {
        let f = self.api().hyb_attn_prefill.ok_or_else(|| bad("hyb_attn_prefill: not in this CUDA backend build"))?;
        q.need((tokens * heads * 256) as u64 * F32, "hyb_attn_prefill q")?;
        out.need((tokens * heads * 256) as u64 * F32, "hyb_attn_prefill out")?;
        k.need((kv_heads * max_tokens * 256 * 2) as u64, "hyb_attn_prefill k")?;
        v.need((kv_heads * max_tokens * 256 * 2) as u64, "hyb_attn_prefill v")?;
        positions.need(tokens as u64 * I32, "hyb_attn_prefill positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("hyb_attn_prefill: positions must be consecutive"));
        }
        // SAFETY: sizes checked above; the library validates the shape, the alignment and the device.
        self.check(unsafe {
            f(self.raw(), q.ptr, k.ptr, v.ptr, positions.ptr, out.ptr, i32c(tokens)?, i32c(heads)?, i32c(kv_heads)?,
              i32c(max_tokens)?)
        })
    }

    /// Causal attention of `tokens` queries (consecutive positions, already stored) on the packed cache, tensor
    /// cores, no scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kvq_attn_prefill(&self, q: DView, k_buf: DView, v_buf: DView, positions: DView, out: DView, tokens: usize,
                                heads: usize, kv_heads: usize, max_tokens: usize, host_positions: &[i32], kbits: u32,
                                vbits: u32) -> Result<()> {
        let f = self.api().hyb_kvq_attn_prefill.ok_or_else(|| bad("hyb_kvq_attn_prefill: not in this CUDA backend build"))?;
        q.need((tokens * heads * 256) as u64 * F32, "hyb_kvq_attn_prefill q")?;
        out.need((tokens * heads * 256) as u64 * F32, "hyb_kvq_attn_prefill out")?;
        self.hyb_kvq_need(k_buf, v_buf, kv_heads, max_tokens, kbits, vbits, "hyb_kvq_attn_prefill cache")?;
        positions.need(tokens as u64 * I32, "hyb_kvq_attn_prefill positions")?;
        check_positions(host_positions, tokens, max_tokens)?;
        if host_positions.windows(2).any(|w| w[1] != w[0] + 1) {
            return Err(bad("hyb_kvq_attn_prefill: positions must be consecutive"));
        }
        // SAFETY: sizes checked above; the library validates the shape and alignment.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_buf.ptr, v_buf.ptr, positions.ptr, out.ptr, i32c(tokens)?, i32c(heads)?,
              i32c(kv_heads)?, i32c(max_tokens)?, kbits as i32, vbits as i32)
        })
    }

    /// f16 copies [kv_heads][out_tokens][256] of positions 0 .. n_ctx - 1 of the packed cache (tests).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kvq_dequant(&self, k_buf: DView, v_buf: DView, k_out: DView, v_out: DView, kv_heads: usize,
                           max_tokens: usize, out_tokens: usize, n_ctx: usize, kbits: u32, vbits: u32) -> Result<()> {
        let f = self.api().hyb_kvq_dequant.ok_or_else(|| bad("hyb_kvq_dequant: not in this CUDA backend build"))?;
        self.hyb_kvq_need(k_buf, v_buf, kv_heads, max_tokens, kbits, vbits, "hyb_kvq_dequant cache")?;
        let o = (kv_heads * out_tokens * 256 * 2) as u64;
        k_out.need(o, "hyb_kvq_dequant k_out")?;
        v_out.need(o, "hyb_kvq_dequant v_out")?;
        // SAFETY: sizes checked above; the library validates n_ctx.
        self.check(unsafe {
            f(self.raw(), k_buf.ptr, v_buf.ptr, k_out.ptr, v_out.ptr, i32c(kv_heads)?, i32c(max_tokens)?,
              i32c(out_tokens)?, i32c(n_ctx)?, kbits as i32, vbits as i32)
        })
    }

    /// After a rewind into closed K group `group` of the packed cache: its rows back into the f16 ring.
    pub fn hyb_kvq_reopen(&self, k_buf: DView, kv_heads: usize, max_tokens: usize, group: usize, kbits: u32) -> Result<()> {
        let f = self.api().hyb_kvq_reopen.ok_or_else(|| bad("hyb_kvq_reopen: not in this CUDA backend build"))?;
        // SAFETY: the library validates the group; the buffer is the engine's K buffer of this layout.
        self.check(unsafe { f(self.raw(), k_buf.ptr, i32c(kv_heads)?, i32c(max_tokens)?, i32c(group)?, kbits as i32) })
    }

    /// Scratch bytes of [`Self::q8_i4_gemv`] (None: not in this backend build).
    pub fn q8_i4_scratch_bytes(&self, k: usize) -> Option<u64> {
        // SAFETY: a pure size computation in the library.
        self.api().q8_i4_scratch_bytes.map(|f| unsafe { f(k as i32) })
    }

    /// Single-token int8-activation x int4-weight GEMV (RTN int4, groups multiple of 32). Approximate: int8
    /// activations per 32-block. `scratch` >= [`Self::q8_i4_scratch_bytes`].
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i4_gemv(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize,
                      symmetric: bool) -> Result<()> {
        let f = self.api().q8_i4_gemv.ok_or_else(|| bad("q8_i4_gemv: not in this CUDA backend build"))?;
        let need = self.q8_i4_scratch_bytes(k).ok_or_else(|| bad("q8_i4_gemv: no scratch size"))?;
        x.need(k as u64 * F32, "q8_i4_gemv x")?;
        scratch.need(need, "q8_i4_gemv scratch")?;
        y.need(n as u64 * F32, "q8_i4_gemv y")?;
        let gpr = k / group.max(1);
        payload.need((n * k / 2 + n * gpr * 2 * if symmetric { 1 } else { 2 }) as u64, "q8_i4_gemv payload")?;
        // SAFETY: sizes checked above; the library validates the shape and alignment.
        self.check(unsafe {
            f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?, symmetric as i32)
        })
    }

    /// Scratch bytes of [`Self::hyb_attn_decode`] for a context of `n_ctx` (None: not in this backend build).
    pub fn hyb_attn_decode_scratch_bytes(&self, heads: usize, n_ctx: usize) -> Option<u64> {
        // SAFETY: a pure size computation in the library.
        self.api().hyb_attn_decode_scratch_bytes.map(|f| unsafe { f(heads as i32, n_ctx as i32) })
    }

    /// Single-token decode attention for head_dim 256 (hybrid full-attention layers): split-K blocks + merge, the work
    /// bounded by the current position. `q` [heads][256], half caches, `out` [heads][256].
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_attn_decode(&self, q: DView, k_cache: DView, v_cache: DView, positions: DView, out: DView, scratch: DView,
                           heads: usize, kv_heads: usize, head_dim: usize, max_tokens: usize, n_ctx: usize) -> Result<()> {
        let f = self.api().hyb_attn_decode.ok_or_else(|| bad("hyb_attn_decode: not in this CUDA backend build"))?;
        q.need((heads * head_dim) as u64 * F32, "hyb_attn_decode q")?;
        out.need((heads * head_dim) as u64 * F32, "hyb_attn_decode out")?;
        let cache = Self::kv_cache_bytes(kv_heads, max_tokens, head_dim, true);
        k_cache.need(cache, "hyb_attn_decode k_cache")?;
        v_cache.need(cache, "hyb_attn_decode v_cache")?;
        positions.need(I32, "hyb_attn_decode positions")?;
        let need = self.hyb_attn_decode_scratch_bytes(heads, n_ctx).ok_or_else(|| bad("hyb_attn_decode: no scratch size"))?;
        scratch.need(need, "hyb_attn_decode scratch")?;
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_cache.ptr, v_cache.ptr, positions.ptr, out.ptr, scratch.ptr, i32c(heads)?, i32c(kv_heads)?,
              i32c(head_dim)?, i32c(max_tokens)?, i32c(n_ctx)?)
        })
    }

    /// The quantized-embedding kernel is in this backend build.
    pub fn has_embed_quant(&self) -> bool {
        self.api().embed_quant.is_some()
    }

    /// 12-26: rows of a 6-bit symmetric table (`embed_quant` with bits = 6).
    pub fn has_embed_quant6(&self) -> bool {
        self.api().embed_quant6.is_some()
    }

    /// Embedding rows `ids` (device, [tokens]) of an RTN-quantized `[vocab][hidden]` table given as its stored
    /// payload; `out` [tokens][hidden] f32. Graph-safe (the ids are read on the device). `host_ids` = the ids, checked.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_quant(&self, payload: DView, ids: DView, out: DView, tokens: usize, vocab: usize, hidden: usize, bits: u8,
                       group: usize, symmetric: bool, host_ids: &[i32]) -> Result<()> {
        let f = self.api().embed_quant.ok_or_else(|| bad("embed_quant: not in this CUDA backend build"))?;
        let gpr = hidden / group.max(1);
        let want = (vocab * hidden * bits as usize / 8 + vocab * gpr * 2 * if symmetric { 1 } else { 2 }) as u64;
        payload.need(want, "embed_quant payload")?;
        ids.need(tokens as u64 * I32, "embed_quant ids")?;
        out.need((tokens * hidden) as u64 * F32, "embed_quant out")?;
        if host_ids.len() != tokens || host_ids.iter().any(|&i| i < 0 || i as usize >= vocab) {
            return Err(bad("embed_quant: token id out of range"));
        }
        if bits == 6 {
            let f6 = self.api().embed_quant6.filter(|_| symmetric).ok_or_else(|| bad("embed_quant: no 6-bit rows in this CUDA backend build"))?;
            // SAFETY: sizes and ids checked above; the library validates the shape.
            return self.check(unsafe {
                f6(self.raw(), payload.ptr, ids.ptr, out.ptr, i32c(tokens)?, i32c(vocab)?, i32c(hidden)?, i32c(group)?)
            });
        }
        // SAFETY: sizes and ids checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), payload.ptr, ids.ptr, out.ptr, i32c(tokens)?, i32c(vocab)?, i32c(hidden)?, bits as i32, i32c(group)?,
              symmetric as i32)
        })
    }

    pub fn add(&self, x: DView, y: DView, n: usize) -> Result<()> {
        x.need(n as u64 * F32, "add x")?;
        y.need(n as u64 * F32, "add y")?;
        self.check(unsafe { (self.api().add)(self.raw(), x.ptr, y.ptr, n as u64) })
    }

    /// `host_ids` must equal the device `ids` contents (validated < vocab).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding(&self, table: DView, ids: DView, out: DView, tokens: usize, hidden: usize, vocab: usize,
                     host_ids: &[i32]) -> Result<()> {
        if host_ids.len() != tokens || host_ids.iter().any(|&i| i < 0 || i as usize >= vocab) {
            return Err(bad("embedding: token id out of range"));
        }
        table.need((vocab * hidden) as u64 * BF16, "embedding table")?;
        ids.need(tokens as u64 * I32, "embedding ids")?;
        out.need((tokens * hidden) as u64 * F32, "embedding out")?;
        self.check(unsafe { (self.api().embedding)(self.raw(), table.ptr, ids.ptr, out.ptr, i32c(tokens)?, i32c(hidden)?, i32c(vocab)?) })
    }

    pub fn argmax(&self, x: DView, out: DView, rows: usize, cols: usize) -> Result<()> {
        x.need((rows * cols) as u64 * F32, "argmax x")?;
        out.need(rows as u64 * I32, "argmax out")?;
        self.check(unsafe { (self.api().argmax)(self.raw(), x.ptr, out.ptr, i32c(rows)?, i32c(cols)?) })
    }

    /// Online log-sum-exp update over a logits tile `x` [rows, cols] covering
    /// columns `[col0, col0 + cols)`; `state` [rows, 3] f32 (see `atse_cuda.h`).
    pub fn lse_update(&self, x: DView, rows: usize, cols: usize, col0: usize, targets: DView, state: DView) -> Result<()> {
        x.need((rows * cols) as u64 * F32, "lse_update x")?;
        targets.need(rows as u64 * I32, "lse_update targets")?;
        state.need((rows * 3) as u64 * F32, "lse_update state")?;
        self.check(unsafe {
            (self.api().lse_update)(self.raw(), x.ptr, i32c(rows)?, i32c(cols)?, i32c(col0)?, targets.ptr, state.ptr)
        })
    }

    /// Running top-k of each row over column tiles (see `atse_cuda.h`): `vals` f32 and `ids` i32, [rows, k].
    pub fn topk_update(&self, x: DView, rows: usize, cols: usize, col0: usize, k: usize, vals: DView, ids: DView) -> Result<()> {
        x.need((rows * cols) as u64 * F32, "topk_update x")?;
        vals.need((rows * k) as u64 * F32, "topk_update vals")?;
        ids.need((rows * k) as u64 * I32, "topk_update ids")?;
        self.check(unsafe {
            (self.api().topk_update)(self.raw(), x.ptr, i32c(rows)?, i32c(cols)?, i32c(col0)?, i32c(k)?, vals.ptr, ids.ptr)
        })
    }

    // ---- vector-codebook weights --------------------------------------------

    /// Bytes of a VQ payload (FORMAT_SPEC §4.5.3) with `q.stages` residual stages.
    pub fn vq_payload_bytes(rows: usize, cols: usize, q: VqSpec) -> u64 {
        let w = if q.index_bits <= 8 { 1 } else { 2 };
        let s = q.stages.max(1);
        (s * rows * (cols / q.dim) * w + rows * (cols / q.group) * 2 + s * (1usize << q.index_bits) * q.dim * 2) as u64
    }

    pub fn vq_dequant_bf16(&self, payload: DView, out: DView, rows: usize, cols: usize, q: VqSpec) -> Result<()> {
        self.vq_dequant_bf16_rows(payload, out, rows, cols, q, 0, rows)
    }

    /// Rows `[row0, row0 + nrows)` only, into `out` = [nrows, cols] bf16.
    pub fn vq_dequant_bf16_rows(&self, payload: DView, out: DView, rows: usize, cols: usize, q: VqSpec, row0: usize,
                                nrows: usize) -> Result<()> {
        payload.need(Self::vq_payload_bytes(rows, cols, q), "vq payload")?;
        out.need((nrows * cols) as u64 * BF16, "vq dequant out")?;
        self.check(unsafe {
            (self.api().vq_dequant_bf16)(self.raw(), payload.ptr, out.ptr, i32c(rows)?, i32c(cols)?, i32c(q.dim)?,
                                         q.index_bits as i32, i32c(q.group)?, i32c(q.stages)?, i32c(row0)?, i32c(nrows)?)
        })
    }

    /// True when `vq_gemv` has a fused kernel for these parameters.
    pub fn vq_gemv_supported(k: usize, q: VqSpec) -> bool {
        q.index_bits == 8 && (q.dim == 4 || q.dim == 8) && (1..=4).contains(&q.stages)
            && k.is_multiple_of(4 * q.dim) && q.group.is_multiple_of(4 * q.dim)
    }

    /// y[m,n] = x[m,k] · Wᵀ with W VQ-encoded (fused: dim 4 / 8, 8-bit indices, 1..4 stages).
    pub fn vq_gemv(&self, x: DView, payload: DView, y: DView, m: usize, n: usize, k: usize, q: VqSpec) -> Result<()> {
        x.need((m * k) as u64 * F32, "vq_gemv x")?;
        y.need((m * n) as u64 * F32, "vq_gemv y")?;
        payload.need(Self::vq_payload_bytes(n, k, q), "vq_gemv payload")?;
        self.check(unsafe {
            (self.api().vq_gemv)(self.raw(), x.ptr, payload.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, i32c(q.dim)?,
                                 q.index_bits as i32, i32c(q.group)?, i32c(q.stages)?)
        })
    }

    // ---- ATSE-NRA weights ------------------------------------------------------

    /// True when the GPU executes this NRA kind (SSF, SSFG, SBE; not ECSQ in v0.1).
    pub fn nra_supported(cols: usize, q: NraSpec) -> bool {
        ((1..=3).contains(&q.kind) || (q.kind == KIND_DOT && (q.bits == 4 || q.bits == 5) && q.group == 32)) && (1..=8).contains(&q.bits) && cols.is_multiple_of(32)
            && (q.kind != 2 || (q.group > 0 && q.group.is_multiple_of(32) && cols.is_multiple_of(q.group)))
    }

    /// Rows [row0, row0 + nrows) of an NRA weight as bf16 (prefill tiles; an explicit conversion).
    #[allow(clippy::too_many_arguments)]
    pub fn nra_dequant_bf16_rows(&self, words: DView, aux: DView, out: DView, rows: usize, cols: usize, q: NraSpec,
                                 row0: usize, nrows: usize) -> Result<()> {
        words.need(q.word_bytes(rows, cols), "nra words")?;
        aux.need((q.aux_len(rows, cols) * 4) as u64, "nra aux")?;
        out.need((nrows * cols) as u64 * BF16, "nra dequant out")?;
        self.check(unsafe {
            (self.api().nra_dequant_bf16)(self.raw(), words.ptr, aux.ptr, out.ptr, i32c(rows)?, i32c(cols)?, q.kind as i32,
                                          q.bits as i32, i32c(q.group)?, i32c(row0)?, i32c(nrows)?)
        })
    }

    /// y[m,n] = x[m,k] · Wᵀ with W NRA-encoded, evaluated from the stored states.
    #[allow(clippy::too_many_arguments)]
    pub fn nra_gemv(&self, x: DView, words: DView, aux: DView, y: DView, m: usize, n: usize, k: usize, q: NraSpec) -> Result<()> {
        x.need((m * k) as u64 * F32, "nra_gemv x")?;
        y.need((m * n) as u64 * F32, "nra_gemv y")?;
        words.need(q.word_bytes(n, k), "nra_gemv words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_gemv aux")?;
        self.check(unsafe {
            (self.api().nra_gemv)(self.raw(), x.ptr, words.ptr, aux.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, q.kind as i32,
                                  q.bits as i32, i32c(q.group)?)
        })
    }

    /// Single-token NRA GEMV through a precomputed x * c (ABI v11): `xc` is a scratch of at least
    /// `k` floats, written before the GEMV reads it. Falls back to [`Context::nra_gemv`] when the
    /// v6 kernel does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn nra_gemv_xc(&self, x: DView, xc: DView, words: DView, aux: DView, y: DView, n: usize, k: usize,
                       q: NraSpec) -> Result<()> {
        x.need(k as u64 * F32, "nra_gemv_xc x")?;
        xc.need(k as u64 * F32, "nra_gemv_xc scratch")?;
        y.need(n as u64 * F32, "nra_gemv_xc y")?;
        words.need(q.word_bytes(n, k), "nra_gemv_xc words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_gemv_xc aux")?;
        self.check(unsafe {
            (self.api().nra_gemv_xc)(self.raw(), x.ptr, xc.ptr, words.ptr, aux.ptr, y.ptr, i32c(n)?, i32c(k)?,
                                     q.kind as i32, q.bits as i32, i32c(q.group)?)
        })
    }

    /// True when the loaded backend has the MMQ prefill path (optional symbols) and it applies to an NRA linear
    /// with `k` columns: SSF / SSFG b4, k % 128 == 0 (SSFG group % 32 == 0).
    pub fn nra_mmq_supported(&self, k: usize, q: NraSpec) -> bool {
        let (Some(f), Ok(k), Ok(g)) = (self.api().nra_mmq_supported, i32::try_from(k), i32::try_from(q.group)) else {
            return false;
        };
        self.api().nra_mmq_quant.is_some()
            && self.api().nra_mmq_gemm.is_some()
            // SAFETY: a pure check on integers.
            && unsafe { f(k, q.kind as i32, q.bits as i32, g) } == 0
    }

    /// Bytes of the quantized-activation scratch of [`Context::nra_mmq_quant`]: int8 [m, k] then f32 [m, k/32];
    /// twice that with ATSE_MMQ_ACTRES (Gen 1: residual int8 activations, a second int8 set after the first).
    pub fn nra_mmq_scratch_bytes(m: usize, k: usize) -> u64 {
        let one = (m * k + m * (k / 32) * 4) as u64;
        if Self::mmq_actres() { 2 * one } else { one }
    }

    /// True when the process runs with ATSE_MMQ_ACTRES set to a mode (Gen 1, 2026-11-27: residual int8 activations in
    /// the MMQ prompt path; the backend reads the same variable). 1 = fused kernel, 2 = the reference two-pass form.
    pub fn mmq_actres() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("ATSE_MMQ_ACTRES").is_ok_and(|v| v.starts_with('1') || v.starts_with('2')))
    }

    /// Gen 1: residual int8 activations for the following MMQ launches (-1 = ATSE_MMQ_ACTRES only, 0 = off, 1 = on
    /// with ATSE_MMQ_ACTRES's mode). No-op on a backend without the symbol.
    pub fn mmq_actres_override(&self, on: i32) -> Result<()> {
        match self.api().mmq_actres_override {
            // SAFETY: plain integer argument; host-side state of the backend.
            Some(f) => self.check(unsafe { f(on) }),
            None => Ok(()),
        }
    }

    /// True when the process runs with ATSE_DECODE_Q8_RES=1 or 2 (Gen 1: residual int8 activations in the q8 decode
    /// GEMVs; 2 also splits the int8 level table of the b4 / planar-b5 kernels; the backend reads the same variable).
    pub fn q8_res() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("ATSE_DECODE_Q8_RES").is_ok_and(|v| v == "1" || v == "2"))
    }

    /// ATSE_DECODE_Q8_RES=2 (residual level table in the b4 / planar-b5 q8 kernels as well).
    pub fn q8_res_table() -> bool {
        std::env::var("ATSE_DECODE_Q8_RES").is_ok_and(|v| v == "2")
    }

    /// Gen 1: set the residual level of the following q8 launches (0 / 1 / 2; -1 = ATSE_DECODE_Q8_RES). No-op on a
    /// backend without the symbol. Scratch buffers must already fit [`Context::nra_q8_scratch_bytes`].
    pub fn q8_res_override(&self, level: i32) -> Result<()> {
        match self.api().q8_res_override {
            // SAFETY: plain integer argument; host-side state of the backend.
            Some(f) => self.check(unsafe { f(level) }),
            None => Ok(()),
        }
    }

    /// Gen 1: MMQ residual level table for the following MMQ launches (-1 = ATSE_MMQ_RES only, 0 = off, 1 = on with
    /// ATSE_MMQ_RES's mode). No-op on a backend without the symbol.
    pub fn mmq_res_override(&self, on: i32) -> Result<()> {
        match self.api().mmq_res_override {
            // SAFETY: plain integer argument; host-side state of the backend.
            Some(f) => self.check(unsafe { f(on) }),
            None => Ok(()),
        }
    }

    /// 2026-11-30 (MMQ rewrite tests): the MMQ kernel for the following launches, as the backend's mmq_wm_choice
    /// numbers them (-1 = ATSE_MMQ_WM; 6 = 2c, 9 = the v3 copy of 2c, 10 ..= 15 = producer / consumer variants).
    /// Errors on a backend without the symbol, so a test cannot silently compare a kernel with itself.
    pub fn mmq_kernel_override(&self, k: i32) -> Result<()> {
        let f = self.api().mmq_kernel_override.ok_or_else(|| bad("mmq_kernel_override: not in this CUDA backend build"))?;
        // SAFETY: plain integer argument; host-side state of the backend.
        self.check(unsafe { f(k) })
    }

    /// Bytes of one token's q8 activation scratch: k + k/8 (int8 + block scales), doubled with residual activations.
    pub fn nra_q8_scratch_bytes(k: usize) -> u64 {
        let one = (k + k / 8) as u64;
        if Self::q8_res() { 2 * one } else { one }
    }

    /// MMQ prefill, step 1 (opt-in, approximate): `qbuf` <- int8 quantization of x [m, k] · c per 32-block of each
    /// token, c being the column scales in the linear's `aux` (n rows). Not yet tested.
    #[allow(clippy::too_many_arguments)]
    pub fn nra_mmq_quant(&self, x: DView, aux: DView, qbuf: DView, m: usize, n: usize, k: usize, q: NraSpec) -> Result<()> {
        let f = self.api().nra_mmq_quant.ok_or_else(|| bad("nra_mmq_quant: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "nra_mmq_quant x")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_mmq_quant aux")?;
        let need = if m == 1 { Self::nra_q8_scratch_bytes(k) } else { Self::nra_mmq_scratch_bytes(m, k) };
        qbuf.need(need, "nra_mmq_quant scratch")?;
        // SAFETY: buffer sizes checked above; the library validates the shape.
        self.check(unsafe { f(self.raw(), x.ptr, aux.ptr, qbuf.ptr, i32c(m)?, i32c(n)?, i32c(k)?) })
    }

    /// MMQ prefill, step 2 (opt-in, approximate): y [m, nrows] = rows [row0, row0 + nrows) of the NRA weight applied
    /// to the activations quantized by [`Context::nra_mmq_quant`] (int8 tensor-core MMA on sm_80+). Not yet tested.
    #[allow(clippy::too_many_arguments)]
    pub fn nra_mmq_gemm(&self, qbuf: DView, words: DView, aux: DView, y: DView, m: usize, n: usize, k: usize,
                        q: NraSpec, row0: usize, nrows: usize) -> Result<()> {
        let f = self.api().nra_mmq_gemm.ok_or_else(|| bad("nra_mmq_gemm: not in this CUDA backend build"))?;
        qbuf.need(Self::nra_mmq_scratch_bytes(m, k), "nra_mmq_gemm activations")?;
        words.need(q.word_bytes(n, k), "nra_mmq_gemm words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_mmq_gemm aux")?;
        y.need((m * nrows) as u64 * F32, "nra_mmq_gemm y")?;
        // SAFETY: buffer sizes checked above; the library validates shape and row range.
        self.check(unsafe {
            f(self.raw(), qbuf.ptr, words.ptr, aux.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, q.kind as i32,
              q.bits as i32, i32c(q.group)?, i32c(row0)?, i32c(nrows)?)
        })
    }

    /// True when the loaded backend has the int8 single-token GEMV (Gen 1 D2, optional symbols) and it applies to an
    /// NRA linear with `k` columns: SSF / SSFG b4 or b5 (SSFG group % 32 == 0). The activations come from
    /// [`Context::nra_mmq_quant`], which needs the MMQ symbols and k % 128 == 0.
    pub fn nra_q8_supported(&self, k: usize, q: NraSpec) -> bool {
        let (Some(f), Ok(k32), Ok(g)) = (self.api().nra_q8_supported, i32::try_from(k), i32::try_from(q.group)) else {
            return false;
        };
        self.api().nra_q8_gemv.is_some()
            // the activations come from nra_mmq_quant (k % 128 == 0), for b4 and b5 alike
            && self.api().nra_mmq_quant.is_some()
            && k.is_multiple_of(128)
            // SAFETY: a pure check on integers.
            && unsafe { f(k32, q.kind as i32, q.bits as i32, g) } == 0
    }

    /// Gen 1 D3 (opt-in, approximate as q8): 1..3 NRA linears sharing x in two launches (one activation quantization
    /// launch for all parts, one GEMV launch over all rows). `parts`: (words, aux, y, rows), rows % 4 == 0;
    /// `qbuf` >= parts * (k + k/8) bytes. Each output equals [`Context::nra_q8_gemv`] of that part.
    pub fn nra_q8_gemv_parts(&self, x: DView, qbuf: DView, parts: &[(DView, DView, DView, usize)], k: usize,
                             q: NraSpec) -> Result<()> {
        let f = self.api().nra_q8_gemv_parts.ok_or_else(|| bad("nra_q8_gemv_parts: not in this CUDA backend build"))?;
        x.need(k as u64 * F32, "nra_q8_gemv_parts x")?;
        qbuf.need(parts.len() as u64 * Self::nra_q8_scratch_bytes(k), "nra_q8_gemv_parts qbuf")?;
        let (mut w, mut a, mut y, mut n) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(wp, ap, yp, rows) in parts {
            wp.need(q.word_bytes(rows, k), "nra_q8_gemv_parts words")?;
            ap.need((q.aux_len(rows, k) * 4) as u64, "nra_q8_gemv_parts aux")?;
            yp.need(rows as u64 * F32, "nra_q8_gemv_parts y")?;
            w.push(wp.ptr);
            a.push(ap.ptr);
            y.push(yp.ptr);
            n.push(i32c(rows)?);
        }
        // SAFETY: buffer sizes checked above; the arrays live across the call; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), x.ptr, qbuf.ptr, i32c(parts.len())?, w.as_ptr(), a.as_ptr(), y.as_ptr(), n.as_ptr(), i32c(k)?,
              q.kind as i32, q.bits as i32, i32c(q.group)?)
        })
    }

    /// Gen 1 Track 3.2: scratch bytes of [`Context::nra_fp8_linear`] (None without the FP8 symbols).
    pub fn fp8_scratch_bytes(&self, m: usize, k: usize, tile_rows: usize) -> Option<u64> {
        let f = self.api().fp8_scratch_bytes?;
        self.api().nra_fp8_linear?;
        // SAFETY: pure arithmetic on integers.
        Some(unsafe { f(i32::try_from(m).ok()?, i32::try_from(k).ok()?, i32::try_from(tile_rows).ok()?) })
    }

    /// Gen 1 Track 3.2 (UNTESTED): y [m, nrows] = rows [row0, row0 + nrows) of an NRA weight applied to x [m, k] f32
    /// through the FP8 path (E4M3 activations per token, E4M3 weight row tiles, cuBLASLt FP8 GEMM, rescale).
    #[allow(clippy::too_many_arguments)]
    pub fn nra_fp8_linear(&self, x: DView, words: DView, aux: DView, y: DView, m: usize, n: usize, k: usize, q: NraSpec,
                          row0: usize, nrows: usize, scratch: DView, tile_rows: usize) -> Result<()> {
        let f = self.api().nra_fp8_linear.ok_or_else(|| bad("nra_fp8_linear: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "nra_fp8_linear x")?;
        y.need((m * nrows) as u64 * F32, "nra_fp8_linear y")?;
        words.need(q.word_bytes(n, k), "nra_fp8_linear words")?;
        // SAFETY: sizes checked here and by the library (scratch size, alignment, row range).
        self.check(unsafe {
            f(self.raw(), x.ptr, words.ptr, aux.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, q.kind as i32, q.bits as i32,
              i32c(q.group)?, i32c(row0)?, i32c(nrows)?, scratch.ptr, scratch.bytes, i32c(tile_rows)?)
        })
    }

    /// M1: rows per launch of the multi-token q8 GEMVs (8 in builds before 2026-12-12).
    pub fn q8_mt_rows(&self) -> usize {
        // SAFETY: a constant in the library.
        self.api().q8_mt_max_rows.map_or(8, |f| unsafe { f() }.clamp(1, 32) as usize)
    }

    /// True when the backend has the Track 2.1 multi-token q8 GEMVs (speculative-decoding verify step).
    pub fn has_q8_mt(&self) -> bool {
        self.api().nra_q8_gemv_mt.is_some() && self.api().q8_i8_gemv_mt.is_some()
    }

    /// MoE step X2 (2026-12-13): true when the backend has the device-routed MoE kernels.
    pub fn has_moe_dev(&self) -> bool {
        let a = self.api();
        // X4 (2026-12-13): the expert table has 7 words per expert (+ bits); an older backend reads 6
        a.moe_b4_scratch.is_some() && a.moe_route.is_some() && a.moe_b4_decode.is_some()
            && a.moe_tab_words.map_or(false, |f| unsafe { f() } == 7)
    }

    /// X5 (2026-12-14): true when the device MoE kernels skip table entries with bits 0 (cold experts on the CPU).
    pub fn has_moe_cold_skip(&self) -> bool {
        self.has_moe_dev() && self.api().moe_cold_skip.map_or(false, |f| unsafe { f() } == 1)
    }

    /// 12-19: the MoE kernels read two-level scales as stored (expert table group code 3).
    pub fn has_moe_sub6(&self) -> bool {
        self.has_moe_dev() && self.api().moe_sub6.map_or(false, |f| unsafe { f() } == 1)
    }

    /// 12-21: the MoE kernels read 5-bit codes with uneven levels (expert table format 21).
    pub fn has_moe_uneven5(&self) -> bool {
        self.has_moe_dev() && self.api().moe_uneven5.map_or(false, |f| unsafe { f() } == 1)
    }

    /// 12-27: the MoE kernels read the 4-bit dot trellis (expert table format 36).
    pub fn has_moe_dot4(&self) -> bool {
        self.has_moe_dev() && self.api().moe_dot4.map_or(false, |f| unsafe { f() } == 1)
    }

    /// 12-19: smallest prompt piece (tokens) the tensor-core expert kernels take on this GPU; None: not available.
    pub fn moe_gemm_min_t(&self) -> Option<usize> {
        // SAFETY: live context; the call only reads the device's compute capability.
        let n = self.api().moe_gemm.map_or(0, |f| unsafe { f(self.raw()) });
        usize::try_from(n).ok().filter(|n| *n > 0)
    }

    /// Scratch bytes of [`Self::moe_b4_decode`] for t tokens, k experts each, hidden H, expert width I.
    pub fn moe_b4_scratch(&self, t: usize, k: usize, h: usize, i: usize) -> Result<u64> {
        let f = self.api().moe_b4_scratch.ok_or_else(|| bad("moe_b4_scratch: not in this CUDA backend build"))?;
        // SAFETY: pure function of its arguments.
        let n = unsafe { f(i32c(t)?, i32c(k)?, i32c(h)?, i32c(i)?) };
        u64::try_from(n).map_err(|_| bad("moe_b4_scratch: bad shape"))
    }

    /// MoE step X2 (UNTESTED): softmax top-k routing on the device. logits [t][e] f32; glog [t] (shared-expert gate
    /// logits) and sg [t] optional; idx [t][k] i32 and w [t][k] f32 written.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route(&self, logits: DView, glog: Option<DView>, t: usize, e: usize, k: usize, norm: bool, idx: DView,
                     w: DView, sg: Option<DView>) -> Result<()> {
        let f = self.api().moe_route.ok_or_else(|| bad("moe_route: not in this CUDA backend build"))?;
        logits.need((t * e) as u64 * F32, "moe_route logits")?;
        idx.need((t * k) as u64 * 4, "moe_route idx")?;
        w.need((t * k) as u64 * F32, "moe_route w")?;
        if let Some(g) = glog { g.need(t as u64 * F32, "moe_route glog")?; }
        if let Some(s) = sg { s.need(t as u64 * F32, "moe_route sg")?; }
        // SAFETY: sizes checked above; the library validates the shape.
        self.check(unsafe {
            f(self.raw(), logits.ptr, glog.map_or(0, |g| g.ptr), i32c(t)?, i32c(e)?, i32c(k)?, norm as i32, idx.ptr,
              w.ptr, sg.map_or(0, |s| s.ptr))
        })
    }

    /// MoE step X2 (UNTESTED): the routed experts of t tokens on the device (see atse_cuda.h). `tab` holds
    /// 7 u64 per expert (gate words / aux, up words / aux, down words / aux device addresses, then the expert's bits:
    /// 3 or 4, X4), every expert NRA SSF / SSFG of the kind / group of `q`; out [t][h] = routed sum (+ sg * shared).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_b4_decode(&self, x: DView, tab: DView, idx: DView, w: DView, t: usize, k: usize, h: usize, i: usize,
                         q: NraSpec, scratch: DView, shared: Option<DView>, sg: Option<DView>, out: DView) -> Result<()> {
        let f = self.api().moe_b4_decode.ok_or_else(|| bad("moe_b4_decode: not in this CUDA backend build"))?;
        x.need((t * h) as u64 * F32, "moe_b4_decode x")?;
        idx.need((t * k) as u64 * 4, "moe_b4_decode idx")?;
        w.need((t * k) as u64 * F32, "moe_b4_decode w")?;
        out.need((t * h) as u64 * F32, "moe_b4_decode out")?;
        scratch.need(self.moe_b4_scratch(t, k, h, i)?, "moe_b4_decode scratch")?;
        if let Some(s) = shared { s.need((t * h) as u64 * F32, "moe_b4_decode shared")?; }
        if let Some(s) = sg { s.need(t as u64 * F32, "moe_b4_decode sg")?; }
        if !(q.bits == 3 || q.bits == 4) || !(q.kind == 1 || q.kind == 2) {
            return Err(bad("moe_b4_decode: b3 / b4 SSF / SSFG experts only"));
        }
        // SAFETY: sizes checked above (the expert table's addresses come from live device buffers of the engine).
        self.check(unsafe {
            f(self.raw(), x.ptr, tab.ptr, idx.ptr, w.ptr, i32c(t)?, i32c(k)?, i32c(h)?, i32c(i)?, q.kind as i32,
              i32c(q.group)?, scratch.ptr, shared.map_or(0, |s| s.ptr), sg.map_or(0, |s| s.ptr), out.ptr)
        })
    }

    /// P2 (2026-12-13): true when the backend has the tensor-core small-batch NRA b4 GEMM ([`Self::nra_tc_small`]).
    pub fn has_nra_tc_small(&self) -> bool {
        self.api().nra_tc_small.is_some()
    }

    /// P2 (2026-12-13, UNTESTED): [`Self::nra_q8_gemv_mt`] through the tensor cores for batched decode, m (1..16) tokens,
    /// NRA b4 (SSF / SSFG) only, sm_80+. Not bit-identical to it (another f32 summation order).
    #[allow(clippy::too_many_arguments)]
    pub fn nra_tc_small(&self, qbuf: DView, words: DView, aux: DView, y: DView, n: usize, k: usize, q: NraSpec,
                        row0: usize, nrows: usize, m: usize) -> Result<()> {
        let f = self.api().nra_tc_small.ok_or_else(|| bad("nra_tc_small: not in this CUDA backend build"))?;
        qbuf.need((m * k + m * (k / 32) * 4) as u64, "nra_tc_small activations")?;
        words.need(q.word_bytes(n, k), "nra_tc_small words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_tc_small aux")?;
        y.need((m * nrows) as u64 * F32, "nra_tc_small y")?;
        // SAFETY: sizes checked above; the library validates shape and row range.
        self.check(unsafe {
            f(self.raw(), qbuf.ptr, words.ptr, aux.ptr, y.ptr, i32c(n)?, i32c(k)?, q.kind as i32, q.bits as i32,
              i32c(q.group)?, i32c(row0)?, i32c(nrows)?, i32c(m)?)
        })
    }

    /// Gen 1 Track 2.1 (UNTESTED): y [m, nrows] = rows [row0, row0 + nrows) of an NRA weight (b4 or planar b5) applied to
    /// m (1..8) tokens quantized by [`Context::nra_mmq_quant`] with m rows. Per token bit-identical to
    /// [`Context::nra_q8_gemv`] (default rows per warp, no residual activations).
    #[allow(clippy::too_many_arguments)]
    pub fn nra_q8_gemv_mt(&self, qbuf: DView, words: DView, aux: DView, y: DView, n: usize, k: usize, q: NraSpec,
                          row0: usize, nrows: usize, m: usize) -> Result<()> {
        let f = self.api().nra_q8_gemv_mt.ok_or_else(|| bad("nra_q8_gemv_mt: not in this CUDA backend build"))?;
        qbuf.need((m * k + m * (k / 32) * 4) as u64, "nra_q8_gemv_mt activations")?;
        words.need(q.word_bytes(n, k), "nra_q8_gemv_mt words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_q8_gemv_mt aux")?;
        y.need((m * nrows) as u64 * F32, "nra_q8_gemv_mt y")?;
        // SAFETY: sizes checked above; the library validates shape and row range.
        self.check(unsafe {
            f(self.raw(), qbuf.ptr, words.ptr, aux.ptr, y.ptr, i32c(n)?, i32c(k)?, q.kind as i32, q.bits as i32,
              i32c(q.group)?, i32c(row0)?, i32c(nrows)?, i32c(m)?)
        })
    }

    /// Gen 1 Track 2.1 (UNTESTED): [`Context::q8_i8_gemv`] for m (1..8) rows of x [m, k]; scratch >= m (k + k/8) bytes;
    /// y [m, n]. Per row bit-identical to the m = 1 call.
    #[allow(clippy::too_many_arguments)]
    /// S3.4: [`Self::q8_i4_gemv`] for `m` (1..32) rows of x [m, k]; per row bit-identical to it.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i4_gemv_mt(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize,
                         symmetric: bool, m: usize) -> Result<()> {
        let f = self.api().q8_i4_gemv_mt.ok_or_else(|| bad("q8_i4_gemv_mt: not in this CUDA backend build"))?;
        let need = self.q8_i4_scratch_bytes(k).ok_or_else(|| bad("q8_i4_gemv_mt: no scratch size"))?;
        x.need((m * k) as u64 * F32, "q8_i4_gemv_mt x")?;
        scratch.need(m as u64 * need, "q8_i4_gemv_mt scratch")?;
        y.need((m * n) as u64 * F32, "q8_i4_gemv_mt y")?;
        let gpr = k / group.max(1);
        payload.need((n * k / 2 + n * gpr * 2 * if symmetric { 1 } else { 2 }) as u64, "q8_i4_gemv_mt payload")?;
        // SAFETY: sizes checked above; the library validates the shape and alignment.
        self.check(unsafe {
            f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?, symmetric as i32, i32c(m)?)
        })
    }

    /// S3.4: tensor-core int4 GEMM for batched decode (not bit-identical to [`Self::q8_i4_gemv_mt`]).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i4_gemm_tc(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize,
                         symmetric: bool, m: usize) -> Result<()> {
        let f = self.api().q8_i4_gemm_tc.ok_or_else(|| bad("q8_i4_gemm_tc: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "q8_i4_gemm_tc x")?;
        scratch.need((m * (k + k / 4)) as u64, "q8_i4_gemm_tc scratch")?;
        y.need((m * n) as u64 * F32, "q8_i4_gemm_tc y")?;
        let gpr = k / group.max(1);
        payload.need((n * k / 2 + n * gpr * 2 * if symmetric { 1 } else { 2 }) as u64, "q8_i4_gemm_tc payload")?;
        // SAFETY: sizes checked above; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?, symmetric as i32, i32c(m)?)
        })
    }

    /// S3.4: true when the backend has [`Self::q8_i4_gemm_tc`].
    pub fn has_q4_tc(&self) -> bool { self.api().q8_i4_gemm_tc.is_some() }

    /// S3.4: true when the backend has [`Self::q8_i4_gemv_mt`].
    pub fn has_q8_i4_mt(&self) -> bool { self.api().q8_i4_gemv_mt.is_some() }

    pub fn q8_i8_gemv_mt(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize,
                         m: usize) -> Result<()> {
        let f = self.api().q8_i8_gemv_mt.ok_or_else(|| bad("q8_i8_gemv_mt: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "q8_i8_gemv_mt x")?;
        scratch.need((m * (k + k / 8)) as u64, "q8_i8_gemv_mt scratch")?;
        y.need((m * n) as u64 * F32, "q8_i8_gemv_mt y")?;
        // SAFETY: sizes checked above; the library validates the rest.
        self.check(unsafe { f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?, i32c(m)?) })
    }

    /// 2026-12-24: true when the backend has [`Context::draft_pick`] and [`Context::q8_i8_gemv_first`].
    pub fn has_draft_pick(&self) -> bool { self.api().draft_pick.is_some() && self.api().q8_i8_gemv_first.is_some() }

    /// out [rows][2] = { i32 argmax, f32 its softmax probability } of x [rows, cols].
    pub fn draft_pick(&self, x: DView, out: DView, rows: usize, cols: usize) -> Result<()> {
        let f = self.api().draft_pick.ok_or_else(|| bad("draft_pick: not in this CUDA backend build"))?;
        x.need((rows * cols) as u64 * F32, "draft_pick x")?;
        out.need((rows * 8) as u64, "draft_pick out")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, out.ptr, i32c(rows)?, i32c(cols)?) })
    }

    /// [`Context::q8_i8_gemv_mt`] over the first `rows` of the payload's `n` rows; y [m, rows].
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i8_gemv_first(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, rows: usize, k: usize,
                            group: usize, m: usize) -> Result<()> {
        let f = self.api().q8_i8_gemv_first.ok_or_else(|| bad("q8_i8_gemv_first: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "q8_i8_gemv_first x")?;
        scratch.need((m * (k + k / 8)) as u64, "q8_i8_gemv_first scratch")?;
        payload.need(Self::quant_payload_bytes(n, k, group, 8, true), "q8_i8_gemv_first payload")?;
        y.need((m * rows) as u64 * F32, "q8_i8_gemv_first y")?;
        // SAFETY: sizes checked above; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(rows)?, i32c(k)?, i32c(group)?, i32c(m)?)
        })
    }

    /// M1 (2026-12-12): true when the backend has the tensor-core int8 GEMM ([`Context::q8_i8_gemm_tc`]).
    pub fn has_q8_tc(&self) -> bool { self.api().q8_i8_gemm_tc.is_some() && self.0.cc_major >= 8 }   // 12-27: the kernel refuses older cards

    /// M1: tensor-core int8 GEMM for batched decode, any m; scratch >= m (k + k/8) bytes; y [m, n]. Not bit-identical
    /// to [`Context::q8_i8_gemv_mt`] (summation order).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i8_gemm_tc(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize,
                         m: usize) -> Result<()> {
        let f = self.api().q8_i8_gemm_tc.ok_or_else(|| bad("q8_i8_gemm_tc: not in this CUDA backend build"))?;
        x.need((m * k) as u64 * F32, "q8_i8_gemm_tc x")?;
        scratch.need((m * (k + k / 8)) as u64, "q8_i8_gemm_tc scratch")?;
        y.need((m * n) as u64 * F32, "q8_i8_gemm_tc y")?;
        // SAFETY: sizes checked above; the library validates the rest.
        self.check(unsafe { f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?, i32c(m)?) })
    }

    /// True when the backend has the MoE / GLM-4.5 helpers (kernels/moe.cu).
    pub fn has_moe(&self) -> bool {
        let a = self.api();
        a.add_bias.is_some() && a.rope_partial.is_some() && a.gather_rows.is_some() && a.scatter_add_scaled.is_some()
    }

    /// `x` [rows][cols] += `b` [cols] (f32).
    pub fn add_bias(&self, x: DView, b: DView, rows: usize, cols: usize) -> Result<()> {
        let f = self.api().add_bias.ok_or_else(|| bad("add_bias: not in this CUDA backend build"))?;
        x.need((rows * cols) as u64 * F32, "add_bias x")?;
        b.need(cols as u64 * F32, "add_bias b")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), x.ptr, b.ptr, i32c(rows)?, i32c(cols)?) })
    }

    /// Rotate-half RoPE on the first `rot_dim` dims of each head of `x` [tokens][heads][head_dim] (f32, in place);
    /// the other dims are untouched. Uses the scaled-RoPE table when one is set (its size must be rot_dim / 2).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_partial(&self, x: DView, positions: DView, tokens: usize, heads: usize, head_dim: usize, rot_dim: usize,
                        theta: f32) -> Result<()> {
        let f = self.api().rope_partial.ok_or_else(|| bad("rope_partial: not in this CUDA backend build"))?;
        x.need((tokens * heads * head_dim) as u64 * F32, "rope_partial x")?;
        positions.need(tokens as u64 * I32, "rope_partial positions")?;
        // SAFETY: sizes checked above.
        self.check(unsafe {
            f(self.raw(), x.ptr, positions.ptr, i32c(tokens)?, i32c(heads)?, i32c(head_dim)?, i32c(rot_dim)?, theta)
        })
    }

    /// `dst` [n][cols] = `src` [idx[i]][cols] (f32; `idx` int32 [n] on the device, every entry < src rows).
    pub fn gather_rows(&self, src: DView, idx: DView, dst: DView, n: usize, cols: usize) -> Result<()> {
        let f = self.api().gather_rows.ok_or_else(|| bad("gather_rows: not in this CUDA backend build"))?;
        idx.need(n as u64 * I32, "gather_rows idx")?;
        dst.need((n * cols) as u64 * F32, "gather_rows dst")?;
        // SAFETY: sizes checked above; the caller guarantees idx < src rows.
        self.check(unsafe { f(self.raw(), src.ptr, idx.ptr, dst.ptr, i32c(n)?, i32c(cols)?) })
    }

    /// `dst` [idx[i]][cols] += `w`[i] * `src` [i][cols] (f32; idx int32 [n] distinct, w f32 [n], both on the device).
    pub fn scatter_add_scaled(&self, src: DView, idx: DView, w: DView, dst: DView, n: usize, cols: usize) -> Result<()> {
        let f = self.api().scatter_add_scaled.ok_or_else(|| bad("scatter_add_scaled: not in this CUDA backend build"))?;
        src.need((n * cols) as u64 * F32, "scatter_add_scaled src")?;
        idx.need(n as u64 * I32, "scatter_add_scaled idx")?;
        w.need(n as u64 * F32, "scatter_add_scaled w")?;
        // SAFETY: sizes checked above; the caller guarantees idx < dst rows and distinct.
        self.check(unsafe { f(self.raw(), src.ptr, idx.ptr, w.ptr, dst.ptr, i32c(n)?, i32c(cols)?) })
    }

    /// True when the backend has the multi-user hybrid kernels (2026-12-12).
    pub fn has_hyb_batch(&self) -> bool {
        let a = self.api();
        a.hyb_conv_silu_batch.is_some() && a.hyb_delta_rule_batch.is_some()
    }

    /// True when the backend has the multi-user full-attention kernels (2026-12-12).
    pub fn has_hyb_attn_batch(&self) -> bool {
        let a = self.api();
        a.hyb_qk_rope_kv_batch.is_some() && a.hyb_attn_decode_batch.is_some()
    }

    /// True when the backend has the multi-user 8-bit-cache kernels (2026-12-12).
    pub fn has_hyb_kv8_batch(&self) -> bool {
        let a = self.api();
        a.hyb_kv8_store_batch.is_some() && a.hyb_kv8_attn_decode_batch.is_some()
    }

    /// 8-bit cache store (group close + V row + K ring) of one roped K / V row per user.
    #[allow(clippy::too_many_arguments)]
    /// `caps`: each user's cache capacity in positions (the stride of its cache; None = max_tokens for all).
    pub fn hyb_kv8_store_batch(&self, k: DView, v: DView, k_tab: DView, v_tab: DView, positions: DView,
                               caps: Option<DView>, rows: usize, kv_heads: usize, max_tokens: usize) -> Result<()> {
        let f = self.api().hyb_kv8_store_batch.ok_or_else(|| bad("hyb_kv8_store_batch: not in this CUDA backend build"))?;
        k.need((rows * kv_heads * 256) as u64 * F32, "hyb_kv8_store_batch k")?;
        v.need((rows * kv_heads * 256) as u64 * F32, "hyb_kv8_store_batch v")?;
        k_tab.need(rows as u64 * 8, "hyb_kv8_store_batch k_tab")?;
        v_tab.need(rows as u64 * 8, "hyb_kv8_store_batch v_tab")?;
        positions.need(rows as u64 * I32, "hyb_kv8_store_batch positions")?;
        caps.map_or(Ok(()), |c| c.need(rows as u64 * I32, "hyb_kv8_store_batch caps"))?;
        // SAFETY: sizes checked above; the caller guarantees the table pointers are packed caches of this shape.
        self.check(unsafe {
            f(self.raw(), k.ptr, v.ptr, k_tab.ptr, v_tab.ptr, positions.ptr, caps.map_or(0, |c| c.ptr), i32c(rows)?,
              i32c(kv_heads)?, i32c(max_tokens)?)
        })
    }

    /// Split-K decode attention over the 8-bit caches, one query row per user (scratch as hyb_attn_decode_batch).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_kv8_attn_decode_batch(&self, q: DView, k_tab: DView, v_tab: DView, positions: DView,
                                     caps: Option<DView>, out: DView, scratch: DView, rows: usize, heads: usize, kv_heads: usize, max_tokens: usize,
                                     n_ctx: usize) -> Result<()> {
        let f = self.api().hyb_kv8_attn_decode_batch.ok_or_else(|| bad("hyb_kv8_attn_decode_batch: not in this CUDA backend build"))?;
        let per = self.hyb_attn_decode_scratch_bytes(heads, n_ctx).ok_or_else(|| bad("hyb_kv8_attn_decode_batch: no scratch size"))?;
        scratch.need(per * rows as u64, "hyb_kv8_attn_decode_batch scratch")?;
        q.need((rows * heads * 256) as u64 * F32, "hyb_kv8_attn_decode_batch q")?;
        out.need((rows * heads * 256) as u64 * F32, "hyb_kv8_attn_decode_batch out")?;
        k_tab.need(rows as u64 * 8, "hyb_kv8_attn_decode_batch k_tab")?;
        v_tab.need(rows as u64 * 8, "hyb_kv8_attn_decode_batch v_tab")?;
        positions.need(rows as u64 * I32, "hyb_kv8_attn_decode_batch positions")?;
        caps.map_or(Ok(()), |c| c.need(rows as u64 * I32, "hyb_kv8_attn_decode_batch caps"))?;
        // SAFETY: sizes checked above; the caller guarantees the table pointers are packed caches of this shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_tab.ptr, v_tab.ptr, positions.ptr, caps.map_or(0, |c| c.ptr), out.ptr, scratch.ptr,
              i32c(rows)?, i32c(heads)?, i32c(kv_heads)?, i32c(max_tokens)?, i32c(n_ctx)?)
        })
    }

    /// q / k norm + partial RoPE + KV store of one token for each of `rows` users (caches through `k_tab` / `v_tab`,
    /// `rows` u64 device pointers each).
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_qk_rope_kv_batch(&self, qg: DView, k: DView, v: DView, q_norm: DView, k_norm: DView, q_out: DView,
                                k_tab: DView, v_tab: DView, positions: DView, caps: Option<DView>, rows: usize, heads: usize,
                                kv_heads: usize, head_dim: usize, rot_dim: usize, max_tokens: usize, eps: f32,
                                theta: f32) -> Result<()> {
        let f = self.api().hyb_qk_rope_kv_batch.ok_or_else(|| bad("hyb_qk_rope_kv_batch: not in this CUDA backend build"))?;
        qg.need((rows * heads * 2 * head_dim) as u64 * F32, "hyb_qk_rope_kv_batch qg")?;
        k.need((rows * kv_heads * head_dim) as u64 * F32, "hyb_qk_rope_kv_batch k")?;
        v.need((rows * kv_heads * head_dim) as u64 * F32, "hyb_qk_rope_kv_batch v")?;
        q_out.need((rows * heads * head_dim) as u64 * F32, "hyb_qk_rope_kv_batch q_out")?;
        k_tab.need(rows as u64 * 8, "hyb_qk_rope_kv_batch k_tab")?;
        v_tab.need(rows as u64 * 8, "hyb_qk_rope_kv_batch v_tab")?;
        positions.need(rows as u64 * I32, "hyb_qk_rope_kv_batch positions")?;
        caps.map_or(Ok(()), |c| c.need(rows as u64 * I32, "hyb_qk_rope_kv_batch caps"))?;
        // SAFETY: sizes checked above; the caller guarantees the table pointers are caches of this shape and every
        // position is below max_tokens.
        self.check(unsafe {
            f(self.raw(), qg.ptr, k.ptr, v.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr, k_tab.ptr, v_tab.ptr, positions.ptr,
              caps.map_or(0, |c| c.ptr), i32c(rows)?, i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(rot_dim)?, i32c(max_tokens)?, eps, theta)
        })
    }

    /// Split-K decode attention (head_dim 256) of one query row for each of `rows` users; `scratch` >= rows x
    /// hyb_attn_decode_scratch_bytes(heads, n_ctx), n_ctx = the largest position + 1.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_attn_decode_batch(&self, q: DView, k_tab: DView, v_tab: DView, positions: DView,
                                 caps: Option<DView>, out: DView, scratch: DView, rows: usize, heads: usize, kv_heads: usize, head_dim: usize,
                                 max_tokens: usize, n_ctx: usize) -> Result<()> {
        let f = self.api().hyb_attn_decode_batch.ok_or_else(|| bad("hyb_attn_decode_batch: not in this CUDA backend build"))?;
        let per = self.hyb_attn_decode_scratch_bytes(heads, n_ctx).ok_or_else(|| bad("hyb_attn_decode_batch: no scratch size"))?;
        scratch.need(per * rows as u64, "hyb_attn_decode_batch scratch")?;
        q.need((rows * heads * head_dim) as u64 * F32, "hyb_attn_decode_batch q")?;
        out.need((rows * heads * head_dim) as u64 * F32, "hyb_attn_decode_batch out")?;
        k_tab.need(rows as u64 * 8, "hyb_attn_decode_batch k_tab")?;
        v_tab.need(rows as u64 * 8, "hyb_attn_decode_batch v_tab")?;
        positions.need(rows as u64 * I32, "hyb_attn_decode_batch positions")?;
        caps.map_or(Ok(()), |c| c.need(rows as u64 * I32, "hyb_attn_decode_batch caps"))?;
        // SAFETY: sizes checked above; the caller guarantees the table pointers are caches of this shape.
        self.check(unsafe {
            f(self.raw(), q.ptr, k_tab.ptr, v_tab.ptr, positions.ptr, caps.map_or(0, |c| c.ptr), out.ptr, scratch.ptr,
              i32c(rows)?, i32c(heads)?, i32c(kv_heads)?, i32c(head_dim)?, i32c(max_tokens)?, i32c(n_ctx)?)
        })
    }

    /// Conv + SiLU of one token for each of `rows` users; `states` holds `rows` device pointers (u64) to the users'
    /// conv states [3][channels].
    pub fn hyb_conv_silu_batch(&self, x: DView, w: DView, states: DView, out: DView, rows: usize, channels: usize) -> Result<()> {
        let f = self.api().hyb_conv_silu_batch.ok_or_else(|| bad("hyb_conv_silu_batch: not in this CUDA backend build"))?;
        x.need((rows * channels) as u64 * F32, "hyb_conv_silu_batch x")?;
        out.need((rows * channels) as u64 * F32, "hyb_conv_silu_batch out")?;
        w.need((channels * 4) as u64 * F32, "hyb_conv_silu_batch w")?;
        states.need(rows as u64 * 8, "hyb_conv_silu_batch states")?;
        // SAFETY: sizes checked above; the caller guarantees every pointer in `states` is a conv state of `channels`.
        self.check(unsafe { f(self.raw(), x.ptr, w.ptr, states.ptr, out.ptr, i32c(rows)?, i32c(channels)?) })
    }

    /// Gated delta rule of one token for each of `rows` users; `states` holds `rows` device pointers (u64) to the
    /// users' recurrent states.
    #[allow(clippy::too_many_arguments)]
    pub fn hyb_delta_rule_batch(&self, x: DView, gb: DView, states: DView, out: DView, rows: usize, v_heads: usize,
                                k_heads: usize, channels: usize, v_dim: usize, out_stride: usize) -> Result<()> {
        let f = self.api().hyb_delta_rule_batch.ok_or_else(|| bad("hyb_delta_rule_batch: not in this CUDA backend build"))?;
        x.need((rows * channels) as u64 * F32, "hyb_delta_rule_batch x")?;
        gb.need((rows * 2 * v_heads) as u64 * F32, "hyb_delta_rule_batch gb")?;
        out.need((rows * out_stride) as u64 * F32, "hyb_delta_rule_batch out")?;
        states.need(rows as u64 * 8, "hyb_delta_rule_batch states")?;
        // SAFETY: sizes checked above; the caller guarantees every pointer in `states` is a state of this shape.
        self.check(unsafe {
            f(self.raw(), x.ptr, gb.ptr, states.ptr, out.ptr, i32c(rows)?, i32c(v_heads)?, i32c(k_heads)?,
              i32c(channels)?, i32c(v_dim)?, i32c(out_stride)?)
        })
    }

    /// True when the backend has the Track 1.1 fused decode prologues (add_norm_q8, silu_q8, parts_mixed_nq).
    pub fn has_anq(&self) -> bool {
        let a = self.api();
        a.add_norm_q8.is_some() && a.silu_q8.is_some() && a.nra_q8_gemv_parts_mixed_nq.is_some()
    }

    /// Gen 1 (Track 1.1): the next [`Context::attention`] call also writes the q8 activations of the linear with `aux`
    /// / `n` rows that reads its output, into `qbuf` (k + k/8 bytes); one-shot. `None` cancels. No-op (Ok(false)) on a
    /// backend without the symbol.
    pub fn attention_set_q8out(&self, req: Option<(DView, usize, DView)>) -> Result<bool> {
        let Some(f) = self.api().attention_set_q8out else { return Ok(false) };
        // SAFETY: plain pointers / integers; host-side state of the backend.
        match req {
            Some((aux, n, qbuf)) => self.check(unsafe { f(aux.ptr, i32c(n)?, qbuf.ptr) }).map(|_| true),
            None => self.check(unsafe { f(0, 0, 0) }).map(|_| false),
        }
    }

    /// Gen 1 (Track 1.1): (x += o if given), xn = RMSNorm(x) · w, and the q8 activations of 1..3 linears reading xn
    /// (`parts`: aux, rows) into `qbuf` at stride k + k/8; bit-identical to add + rmsnorm (1-row) + q8 quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn add_norm_q8(&self, x: DView, o: Option<DView>, w: DView, xn: DView, eps: f32, k: usize, qbuf: DView,
                       parts: &[(DView, usize)]) -> Result<()> {
        let f = self.api().add_norm_q8.ok_or_else(|| bad("add_norm_q8: not in this CUDA backend build"))?;
        x.need(k as u64 * F32, "add_norm_q8 x")?;
        if let Some(o) = o {
            o.need(k as u64 * F32, "add_norm_q8 o")?;
        }
        w.need(k as u64 * F32, "add_norm_q8 w")?;
        xn.need(k as u64 * F32, "add_norm_q8 xn")?;
        qbuf.need(parts.len() as u64 * (k + k / 8) as u64, "add_norm_q8 qbuf")?;
        let aux: Vec<u64> = parts.iter().map(|p| p.0.ptr).collect();
        let n: Vec<i32> = parts.iter().map(|p| i32c(p.1)).collect::<Result<_>>()?;
        // SAFETY: sizes checked above; the arrays live across the call; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), x.ptr, o.map_or(0, |o| o.ptr), w.ptr, xn.ptr, eps, i32c(k)?, qbuf.ptr, i32c(parts.len())?,
              aux.as_ptr(), n.as_ptr())
        })
    }

    /// Gen 1 (Track 1.1): `qbuf` (k + k/8 bytes) <- q8 activations of silu(g) · up for the linear with `aux` and `n`
    /// rows; bit-identical to silu_mul + nra_mmq_quant (m = 1).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_q8(&self, g: DView, up: DView, aux: DView, n: usize, k: usize, qbuf: DView) -> Result<()> {
        let f = self.api().silu_q8.ok_or_else(|| bad("silu_q8: not in this CUDA backend build"))?;
        g.need(k as u64 * F32, "silu_q8 g")?;
        up.need(k as u64 * F32, "silu_q8 up")?;
        qbuf.need((k + k / 8) as u64, "silu_q8 qbuf")?;
        // SAFETY: sizes checked above.
        self.check(unsafe { f(self.raw(), g.ptr, up.ptr, aux.ptr, i32c(n)?, i32c(k)?, qbuf.ptr) })
    }

    /// Gen 1 (Track 1.1): [`Context::nra_q8_gemv_parts_mixed`] with `qbuf` already quantized (add_norm_q8).
    pub fn nra_q8_gemv_parts_mixed_nq(&self, qbuf: DView, parts: &[(DView, DView, DView, usize, NraSpec)], k: usize) -> Result<()> {
        let f = self.api().nra_q8_gemv_parts_mixed_nq.ok_or_else(|| bad("nra_q8_gemv_parts_mixed_nq: not in this CUDA backend build"))?;
        qbuf.need(parts.len() as u64 * (k + k / 8) as u64, "nra_q8_gemv_parts_mixed_nq qbuf")?;
        let group = parts.first().map(|p| p.4.group).unwrap_or(0);
        let (mut w, mut a, mut y, mut n, mut kd, mut bt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(wp, ap, yp, rows, q) in parts {
            if q.group != group {
                return Err(bad("nra_q8_gemv_parts_mixed_nq: parts must share the group size"));
            }
            wp.need(q.word_bytes(rows, k), "parts_mixed_nq words")?;
            ap.need((q.aux_len(rows, k) * 4) as u64, "parts_mixed_nq aux")?;
            yp.need(rows as u64 * F32, "parts_mixed_nq y")?;
            w.push(wp.ptr); a.push(ap.ptr); y.push(yp.ptr); n.push(i32c(rows)?); kd.push(q.kind as i32); bt.push(q.bits as i32);
        }
        // SAFETY: sizes checked above; the arrays live across the call.
        self.check(unsafe {
            f(self.raw(), qbuf.ptr, i32c(parts.len())?, w.as_ptr(), a.as_ptr(), y.as_ptr(), n.as_ptr(), kd.as_ptr(), bt.as_ptr(),
              i32c(k)?, i32c(group)?)
        })
    }

    /// True when the backend has [`Context::nra_q8_gemv_parts_mixed`] (Gen 1, 2026-11-27, optional symbol).
    pub fn has_q8_gemv_parts_mixed(&self) -> bool {
        self.api().nra_q8_gemv_parts_mixed.is_some()
    }

    /// As [`Context::nra_q8_gemv_parts`], with one spec per part (b4, or planar b5; same k and group): fused q/k/v
    /// or gate/up of the mixed b4 / b5 models. Outputs bit-identical to the separate launches.
    pub fn nra_q8_gemv_parts_mixed(&self, x: DView, qbuf: DView, parts: &[(DView, DView, DView, usize, NraSpec)],
                                   k: usize) -> Result<()> {
        let f = self.api().nra_q8_gemv_parts_mixed.ok_or_else(|| bad("nra_q8_gemv_parts_mixed: not in this CUDA backend build"))?;
        x.need(k as u64 * F32, "nra_q8_gemv_parts_mixed x")?;
        qbuf.need(parts.len() as u64 * Self::nra_q8_scratch_bytes(k), "nra_q8_gemv_parts_mixed qbuf")?;
        let group = parts.first().map(|p| p.4.group).unwrap_or(0);
        let (mut w, mut a, mut y, mut n, mut kd, mut bt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(wp, ap, yp, rows, q) in parts {
            if q.group != group {
                return Err(bad("nra_q8_gemv_parts_mixed: parts must share the group size"));
            }
            wp.need(q.word_bytes(rows, k), "nra_q8_gemv_parts_mixed words")?;
            ap.need((q.aux_len(rows, k) * 4) as u64, "nra_q8_gemv_parts_mixed aux")?;
            yp.need(rows as u64 * F32, "nra_q8_gemv_parts_mixed y")?;
            w.push(wp.ptr);
            a.push(ap.ptr);
            y.push(yp.ptr);
            n.push(i32c(rows)?);
            kd.push(q.kind as i32);
            bt.push(q.bits as i32);
        }
        // SAFETY: buffer sizes checked above; the arrays live across the call; the library validates the rest.
        self.check(unsafe {
            f(self.raw(), x.ptr, qbuf.ptr, i32c(parts.len())?, w.as_ptr(), a.as_ptr(), y.as_ptr(), n.as_ptr(), kd.as_ptr(),
              bt.as_ptr(), i32c(k)?, i32c(group)?)
        })
    }

    /// True when the backend has the q8 GEMV for symmetric 8-bit quant tensors (optional symbols) and it applies.
    pub fn q8_i8_supported(&self, k: usize, group: usize) -> bool {
        let (Some(f), Ok(k), Ok(g)) = (self.api().q8_i8_supported, i32::try_from(k), i32::try_from(group)) else {
            return false;
        };
        // SAFETY: a pure check on integers.
        self.api().q8_i8_gemv.is_some() && unsafe { f(k, g, 8, 1) } == 0
    }

    /// Gen 1 (opt-in, approximate): y [n] = W x for a symmetric 8-bit quant payload, one token, with x quantized to
    /// int8 per 32-block into `scratch` (>= k + k/8 bytes) and dp4a.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_i8_gemv(&self, x: DView, scratch: DView, payload: DView, y: DView, n: usize, k: usize, group: usize) -> Result<()> {
        let f = self.api().q8_i8_gemv.ok_or_else(|| bad("q8_i8_gemv: not in this CUDA backend build"))?;
        x.need(k as u64 * F32, "q8_i8_gemv x")?;
        scratch.need(Self::nra_q8_scratch_bytes(k), "q8_i8_gemv scratch")?;
        payload.need(Self::quant_payload_bytes(n, k, group, 8, true), "q8_i8_gemv payload")?;
        y.need(n as u64 * F32, "q8_i8_gemv y")?;
        // SAFETY: sizes checked above; the library validates shape and alignment.
        self.check(unsafe { f(self.raw(), x.ptr, scratch.ptr, payload.ptr, y.ptr, i32c(n)?, i32c(k)?, i32c(group)?) })
    }

    /// Gen 1 D2 decode (opt-in, approximate): y [nrows] = rows [row0, row0 + nrows) of the NRA weight applied to one
    /// token quantized by [`Context::nra_mmq_quant`] with m = 1 (`qbuf`: int8 [k] then f32 [k/32]); dp4a GEMV with
    /// 128-bit code loads.
    #[allow(clippy::too_many_arguments)]
    pub fn nra_q8_gemv(&self, qbuf: DView, words: DView, aux: DView, y: DView, n: usize, k: usize, q: NraSpec,
                       row0: usize, nrows: usize) -> Result<()> {
        let f = self.api().nra_q8_gemv.ok_or_else(|| bad("nra_q8_gemv: not in this CUDA backend build"))?;
        qbuf.need(Self::nra_q8_scratch_bytes(k), "nra_q8_gemv activations")?;
        words.need(q.word_bytes(n, k), "nra_q8_gemv words")?;
        aux.need((q.aux_len(n, k) * 4) as u64, "nra_q8_gemv aux")?;
        y.need(nrows as u64 * F32, "nra_q8_gemv y")?;
        // SAFETY: buffer sizes checked above; the library validates shape, row range and alignment.
        self.check(unsafe {
            f(self.raw(), qbuf.ptr, words.ptr, aux.ptr, y.ptr, i32c(n)?, i32c(k)?, q.kind as i32, q.bits as i32,
              i32c(q.group)?, i32c(row0)?, i32c(nrows)?)
        })
    }

    /// Decode ECSQ row blocks [block0, block0 + nblocks) into int8 states (`out`, row-major).
    /// `err` (optional, 4 bytes) is set to 1 if a stream is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_decode_i8(&self, streams: DView, offsets: DView, out: DView, rows: usize, cols: usize, row_block: usize,
                          block0: usize, nblocks: usize, err: Option<DView>) -> Result<()> {
        let r1 = ((block0 + nblocks) * row_block).min(rows);
        out.need(((r1 - block0 * row_block) * cols) as u64, "ecsq decode out")?;
        offsets.need((rows.div_ceil(row_block) as u64 + 1) * 8, "ecsq offsets")?;
        self.check(unsafe {
            (self.api().ecsq_decode_i8)(self.raw(), streams.ptr, offsets.ptr, out.ptr, i32c(rows)?, i32c(cols)?,
                                        i32c(row_block)?, i32c(block0)?, i32c(nblocks)?, err.map_or(0, |e| e.ptr))
        })
    }

    /// ECSQ-IL (interleaved lanes) decode of row blocks [block0, block0 + nblocks); `tbl` =
    /// u32 freq[256], u32 cum[256], u8 slot[4096].
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_il_decode_i8(&self, streams: DView, offsets: DView, tbl: DView, out: DView, rows: usize, cols: usize,
                             row_block: usize, block0: usize, nblocks: usize, err: Option<DView>) -> Result<()> {
        let r1 = ((block0 + nblocks) * row_block).min(rows);
        out.need(((r1 - block0 * row_block) * cols) as u64, "ecsq_il decode out")?;
        offsets.need((rows.div_ceil(row_block) as u64 + 1) * 8, "ecsq_il offsets")?;
        tbl.need(2048 + 4096, "ecsq_il table")?;
        self.check(unsafe {
            (self.api().ecsq_il_decode_i8)(self.raw(), streams.ptr, offsets.ptr, tbl.ptr, out.ptr, i32c(rows)?, i32c(cols)?,
                                           i32c(row_block)?, i32c(block0)?, i32c(nblocks)?, err.map_or(0, |e| e.ptr))
        })
    }

    /// y[t, row0 + i] (y is [m, n]) from the int8 state tile `q` of rows [row0, row0 + nrows).
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_gemv_i8(&self, x: DView, q: DView, aux: DView, y: DView, m: usize, n: usize, k: usize, row0: usize,
                        nrows: usize) -> Result<()> {
        x.need((m * k) as u64 * F32, "ecsq_gemv x")?;
        y.need((m * n) as u64 * F32, "ecsq_gemv y")?;
        q.need((nrows * k) as u64, "ecsq_gemv q")?;
        aux.need(((n + k + 1) * 4) as u64, "ecsq aux")?;
        self.check(unsafe {
            (self.api().ecsq_gemv_i8)(self.raw(), x.ptr, q.ptr, aux.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, i32c(row0)?,
                                      i32c(nrows)?)
        })
    }

    /// bf16 rows [row0, row0 + nrows) from an int8 tile whose first row is `q_row0`.
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_i8_to_bf16(&self, q: DView, aux: DView, out: DView, n: usize, k: usize, q_row0: usize, row0: usize,
                           nrows: usize) -> Result<()> {
        out.need((nrows * k) as u64 * BF16, "ecsq bf16 out")?;
        aux.need(((n + k + 1) * 4) as u64, "ecsq aux")?;
        self.check(unsafe {
            (self.api().ecsq_i8_to_bf16)(self.raw(), q.ptr, aux.ptr, out.ptr, i32c(n)?, i32c(k)?, i32c(q_row0)?,
                                         i32c(row0)?, i32c(nrows)?)
        })
    }

    /// Device table for the v9 ECSQ-IL kernels: the v8 table (u32 freq[256], u32 cum[256],
    /// u8 slot[4096]) followed by u32 packed[4096] = sym | (freq-1) << 8 | (x - cum[sym]) << 20.
    pub fn ecsq_il_packed_table(freq: &[u32], cum: &[u32], slots: &[u8]) -> Vec<u8> {
        let mut t: Vec<u8> = freq[..256].iter().flat_map(|v| v.to_le_bytes()).collect();
        t.extend(cum[..256].iter().flat_map(|v| v.to_le_bytes()));
        t.extend_from_slice(&slots[..4096]);
        for (x, &s) in slots[..4096].iter().enumerate() {
            let s = s as usize;
            let e = s as u32 | ((freq[s].wrapping_sub(1) & 4095) << 8) | ((x as u32).wrapping_sub(cum[s]) << 20);
            t.extend(e.to_le_bytes());
        }
        t
    }

    /// ECSQ-IL decode to int8 states with the packed one-load-per-symbol table (ABI v9).
    /// Same arguments and output as [`Context::ecsq_il_decode_i8`].
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_il_decode_i8_fast(&self, streams: DView, offsets: DView, tbl: DView, out: DView, rows: usize,
                                  cols: usize, row_block: usize, block0: usize, nblocks: usize,
                                  err: Option<DView>) -> Result<()> {
        let r1 = ((block0 + nblocks) * row_block).min(rows);
        out.need(((r1 - block0 * row_block) * cols) as u64, "ecsq_il decode out")?;
        offsets.need((rows.div_ceil(row_block) as u64 + 1) * 8, "ecsq_il offsets")?;
        tbl.need(ECSQ_IL_TABLE_BYTES as u64, "ecsq_il packed table")?;
        self.check(unsafe {
            (self.api().ecsq_il_decode_i8_fast)(self.raw(), streams.ptr, offsets.ptr, tbl.ptr, out.ptr, i32c(rows)?,
                                                i32c(cols)?, i32c(row_block)?, i32c(block0)?, i32c(nblocks)?,
                                                err.map_or(0, |e| e.ptr))
        })
    }

    /// Fused ECSQ-IL decode + GEMV (ABI v9): y[m, rows] = x[m, cols] · Ŵᵀ without an int8
    /// tile. Needs 1 <= m <= 4 and cols % 32 == 0 ([`Context::ecsq_il_gemv_supported`]).
    #[allow(clippy::too_many_arguments)]
    ///
    /// `variant`: [`EcsqFused::Registers`] consumes each symbol inside the decode loop;
    /// [`EcsqFused::RowTile`] decodes each row into shared memory first. Same result bits.
    pub fn ecsq_il_gemv(&self, streams: DView, offsets: DView, tbl: DView, aux: DView, x: DView, y: DView, m: usize,
                        rows: usize, cols: usize, row_block: usize, variant: EcsqFused,
                        err: Option<DView>) -> Result<()> {
        if !Self::ecsq_il_gemv_supported(m, cols) || row_block == 0 {
            return Err(bad(format!("ecsq_il_gemv: unsupported m {m} / cols {cols} / row_block {row_block}")));
        }
        x.need((m * cols) as u64 * F32, "ecsq_il_gemv x")?;
        y.need((m * rows) as u64 * F32, "ecsq_il_gemv y")?;
        offsets.need((rows.div_ceil(row_block) as u64 + 1) * 8, "ecsq_il offsets")?;
        tbl.need(ECSQ_IL_TABLE_BYTES as u64, "ecsq_il packed table")?;
        aux.need(((rows + cols + 1) * 4) as u64, "ecsq aux")?;
        self.check(unsafe {
            (self.api().ecsq_il_gemv)(self.raw(), streams.ptr, offsets.ptr, tbl.ptr, aux.ptr, x.ptr, y.ptr, i32c(m)?,
                                      i32c(rows)?, i32c(cols)?, i32c(row_block)?, variant as i32, err.map_or(0, |e| e.ptr))
        })
    }

    /// Grouped fused ECSQ-IL GEMV (ABI v10): 1..4 matrices sharing x [m, cols], one launch.
    /// Each part is (streams, offsets, packed table, aux, y [m, rows], rows, row_block); per part
    /// the result is bit-identical to [`Context::ecsq_il_gemv`] with [`EcsqFused::Registers`].
    pub fn ecsq_il_gemv_group(&self, parts: &[EcsqPart], x: DView, m: usize, cols: usize,
                              err: Option<DView>) -> Result<()> {
        if parts.is_empty() || parts.len() > 4 || !Self::ecsq_il_gemv_supported(m, cols) {
            return Err(bad(format!("ecsq_il_gemv_group: {} parts, m {m}, cols {cols}", parts.len())));
        }
        x.need((m * cols) as u64 * F32, "ecsq_il_gemv_group x")?;
        let mut raw = Vec::with_capacity(parts.len());
        for p in parts {
            if p.row_block == 0 {
                return Err(bad("ecsq_il_gemv_group: row_block 0"));
            }
            p.y.need((m * p.rows) as u64 * F32, "ecsq_il_gemv_group y")?;
            p.offsets.need((p.rows.div_ceil(p.row_block) as u64 + 1) * 8, "ecsq_il offsets")?;
            p.tbl.need(ECSQ_IL_TABLE_BYTES as u64, "ecsq_il packed table")?;
            p.aux.need(((p.rows + cols + 1) * 4) as u64, "ecsq aux")?;
            raw.push(ffi::RawEcsqPart { streams: p.streams.ptr, offsets: p.offsets.ptr, tbl: p.tbl.ptr, aux: p.aux.ptr,
                                        y: p.y.ptr, rows: i32c(p.rows)?, row_block: i32c(p.row_block)? });
        }
        self.check(unsafe {
            (self.api().ecsq_il_gemv_group)(self.raw(), raw.as_ptr(), raw.len() as i32, x.ptr, i32c(m)?, i32c(cols)?,
                                            err.map_or(0, |e| e.ptr))
        })
    }

    /// Shapes the fused ECSQ-IL GEMV accepts.
    pub fn ecsq_il_gemv_supported(m: usize, cols: usize) -> bool {
        (1..=4).contains(&m) && cols > 0 && cols.is_multiple_of(32)
    }

    /// Fused ECSQ-IL decode to canonical bf16 rows [row0, row0 + nrows) (ABI v9), no int8 tile.
    #[allow(clippy::too_many_arguments)]
    pub fn ecsq_il_decode_bf16(&self, streams: DView, offsets: DView, tbl: DView, aux: DView, out: DView, rows: usize,
                               cols: usize, row_block: usize, row0: usize, nrows: usize,
                               err: Option<DView>) -> Result<()> {
        out.need((nrows * cols) as u64 * BF16, "ecsq_il bf16 out")?;
        offsets.need((rows.div_ceil(row_block.max(1)) as u64 + 1) * 8, "ecsq_il offsets")?;
        tbl.need(ECSQ_IL_TABLE_BYTES as u64, "ecsq_il packed table")?;
        aux.need(((rows + cols + 1) * 4) as u64, "ecsq aux")?;
        self.check(unsafe {
            (self.api().ecsq_il_decode_bf16)(self.raw(), streams.ptr, offsets.ptr, tbl.ptr, aux.ptr, out.ptr,
                                             i32c(rows)?, i32c(cols)?, i32c(row_block)?, i32c(row0)?, i32c(nrows)?,
                                             err.map_or(0, |e| e.ptr))
        })
    }

    // ---- CUDA graphs ----------------------------------------------------------

    /// Capture all work enqueued by `f` on this context's stream into a graph
    /// (nothing executes during capture). `f` must not synchronize, allocate,
    /// or copy from pageable host memory.
    /// Start capturing the stream's launches (nothing runs until the graph is launched). For callers that end and
    /// restart captures around host work (1c, 2026-12-14: MoE experts split GPU / CPU); else use [`Context::capture`].
    pub fn capture_begin(&self) -> Result<()> {
        self.check(unsafe { (self.api().graph_begin)(self.raw()) })
    }

    /// End the capture started by [`Context::capture_begin`].
    pub fn capture_end(&self) -> Result<Graph> {
        let mut g = 0u64;
        self.check(unsafe { (self.api().graph_end)(self.raw(), &mut g) })?;
        Ok(Graph { ctx: self.clone(), raw: g })
    }

    /// Drop a capture in progress (after an error).
    pub fn capture_abort(&self) {
        unsafe { (self.api().graph_abort)(self.raw()) };
    }

    pub fn capture(&self, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
        self.check(unsafe { (self.api().graph_begin)(self.raw()) })?;
        if let Err(e) = f() {
            unsafe { (self.api().graph_abort)(self.raw()) };
            return Err(e);
        }
        let mut g = 0u64;
        self.check(unsafe { (self.api().graph_end)(self.raw(), &mut g) })?;
        Ok(Graph { ctx: self.clone(), raw: g })
    }

    // ---- quantized ops ------------------------------------------------------

    /// Bytes of a quantized payload (FORMAT_SPEC §4.5).
    pub fn quant_payload_bytes(rows: usize, cols: usize, group: usize, bits: u8, symmetric: bool) -> u64 {
        let g = if group == 0 { cols } else { group };
        let n_groups = (rows * (cols / g)) as u64;
        let q = match bits { 8 => (rows * cols) as u64, 6 => (rows * cols) as u64 / 4 * 3, _ => (rows * cols) as u64 / 2 };
        q + n_groups * 2 * if symmetric { 1 } else { 2 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_bf16(&self, payload: DView, out: DView, rows: usize, cols: usize, group: usize, bits: u8, symmetric: bool) -> Result<()> {
        self.dequant_bf16_rows(payload, out, rows, cols, group, bits, symmetric, 0, rows)
    }

    /// Rows `[row0, row0 + nrows)` only, into `out` = [nrows, cols] bf16.
    pub fn dequant_bf16_rows(&self, payload: DView, out: DView, rows: usize, cols: usize, group: usize, bits: u8,
                             symmetric: bool, row0: usize, nrows: usize) -> Result<()> {
        payload.need(Self::quant_payload_bytes(rows, cols, group, bits, symmetric), "dequant payload")?;
        out.need((nrows * cols) as u64 * BF16, "dequant out")?;
        self.check(unsafe {
            (self.api().dequant_bf16)(self.raw(), payload.ptr, out.ptr, i32c(rows)?, i32c(cols)?, i32c(group)?, bits as i32,
                                      symmetric as i32, i32c(row0)?, i32c(nrows)?)
        })
    }

    /// y[m,n] = x[m,k] · dequant(W[n,k])ᵀ without materializing W.
    #[allow(clippy::too_many_arguments)]
    pub fn qgemv(&self, x: DView, payload: DView, y: DView, m: usize, n: usize, k: usize, group: usize, bits: u8, symmetric: bool) -> Result<()> {
        x.need((m * k) as u64 * F32, "qgemv x")?;
        y.need((m * n) as u64 * F32, "qgemv y")?;
        payload.need(Self::quant_payload_bytes(n, k, group, bits, symmetric), "qgemv payload")?;
        self.check(unsafe {
            (self.api().qgemv)(self.raw(), x.ptr, payload.ptr, y.ptr, i32c(m)?, i32c(n)?, i32c(k)?, i32c(group)?, bits as i32, symmetric as i32)
        })
    }
}

/// An instantiated CUDA graph bound to the context that captured it. The
/// device buffers referenced during capture must outlive the graph.
pub struct Graph {
    ctx: Context,
    raw: u64,
}

impl Graph {
    /// Enqueue one replay on the context stream.
    pub fn launch(&self) -> Result<()> {
        self.ctx.check(unsafe { (self.ctx.api().graph_launch)(self.ctx.raw(), self.raw) })
    }
}

/// See [`Context::mark`].
#[must_use]
pub struct Mark(u64, u64);

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { (self.ctx.api().graph_destroy)(self.raw) };
    }
}

fn check_positions(p: &[i32], tokens: usize, max_tokens: usize) -> Result<()> {
    if p.len() != tokens || tokens == 0 || p.iter().any(|&x| x < 0 || x as usize >= max_tokens) {
        return Err(bad("positions must have one entry per token, each in [0, max_tokens)"));
    }
    Ok(())
}

fn i32c(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| bad(format!("dimension {v} exceeds i32")))
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding/invalid bit patterns as bytes; alignment of
    // u8 is 1; the length covers exactly the same memory.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

pub use ffi::PoolStats as CudaPoolStats;
