//! PyO3 bindings: the native `atse._atse` module.
//!
//! These bindings are deliberately thin: they convert arguments, release the
//! GIL around I/O and hashing, and expose tensor bytes through the Python
//! buffer protocol so NumPy / PyTorch can view memory-mapped data without a
//! copy. All user-facing conveniences live in the pure-Python `atse` package.

use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};

use atse_core::DType;
use atse_format::Encoding;
use atse_storage::{AtseFile, AtseWriter, StorageError, WriterOptions};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyIOError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};


pyo3::create_exception!(_atse, AtseError, pyo3::exceptions::PyException);
pyo3::create_exception!(_atse, CorruptFileError, AtseError);

fn to_py(e: StorageError) -> PyErr {
    match e {
        StorageError::Io { .. } => PyIOError::new_err(e.to_string()),
        StorageError::TensorNotFound(name) => PyKeyError::new_err(name),
        StorageError::Format { .. } | StorageError::IndexHashMismatch { .. } => CorruptFileError::new_err(e.to_string()),
        StorageError::OutOfRange { .. } | StorageError::InvalidArgument(_) => PyValueError::new_err(e.to_string()),
        _ => AtseError::new_err(e.to_string()),
    }
}

fn encoding_name(e: Encoding) -> &'static str {
    e.name()
}

/// Parse a codec policy name: raw | zstd | lz4 | shuffle-zstd | auto
/// (`auto` = shuffle-zstd per block, kept only if it saves >= 5%).
fn parse_codec(name: &str) -> PyResult<atse_compression::codec::CodecPolicy> {
    use atse_compression::codec::CodecPolicy as P;
    use atse_format::Codec as C;
    Ok(match name {
        "raw" => P::Raw,
        "zstd" => P::Fixed(C::Zstd),
        "lz4" => P::Fixed(C::Lz4),
        "shuffle-zstd" => P::Fixed(C::ShuffleZstd),
        "exp-rans" => P::Fixed(C::ExpRans),
        "auto-exact" => P::Adaptive { codec: C::ExpRans, min_saving: 0.02 },
        "auto" => P::Adaptive { codec: C::ShuffleZstd, min_saving: 0.05 },
        _ => return Err(PyValueError::new_err(format!(
            "unknown codec '{name}' (raw, zstd, lz4, shuffle-zstd, auto, exp-rans, auto-exact)"
        ))),
    })
}

fn writer_options(alignment: u32, block_size: u64, block_hashes: bool, codec: &str, zstd_level: i32) -> PyResult<WriterOptions> {
    Ok(WriterOptions {
        alignment,
        block_size,
        block_hashes,
        codec: parse_codec(codec)?,
        zstd_level,
        ..WriterOptions::default()
    })
}

/// An opened, validated `.atse` file.
#[pyclass(module = "atse._atse", frozen)]
struct File {
    inner: Arc<AtseFile>,
}

#[pymethods]
impl File {
    #[new]
    fn new(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let f = py.detach(|| AtseFile::open(&path)).map_err(to_py)?;
        Ok(File { inner: Arc::new(f) })
    }

    #[getter]
    fn path(&self) -> String {
        self.inner.path().display().to_string()
    }

    #[getter]
    fn version(&self) -> (u16, u16) {
        let h = self.inner.header();
        (h.version_major, h.version_minor)
    }

    #[getter]
    fn file_size(&self) -> u64 {
        self.inner.file_size()
    }

    #[getter]
    fn alignment(&self) -> u32 {
        self.inner.header().alignment
    }

    #[getter]
    fn block_hashes(&self) -> bool {
        self.inner.header().flags.block_hashes()
    }

    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.inner.metadata() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.inner.tensors().iter().map(|t| t.name.clone()).collect()
    }

    fn __len__(&self) -> usize {
        self.inner.tensors().len()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.tensor(name).is_some()
    }

    /// ATSE-NRA native CPU product y[m, n] = x[m, k] · Ŵᵀ for an NRA tensor, computed
    /// from the stored states (atse_nra::arith; no reconstructed matrix). Returns f32 bytes.
    #[pyo3(signature = (name, x, m, threads = 0))]
    fn nra_matmul<'py>(&self, py: Python<'py>, name: &str, x: &Bound<'py, PyAny>, m: usize, threads: usize)
        -> PyResult<Bound<'py, PyBytes>> {
        let t = self.inner.tensor(name).ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
        if t.encoding != Encoding::Nra {
            return Err(PyValueError::new_err(format!("tensor '{name}' is not NRA-encoded")));
        }
        let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| CorruptFileError::new_err(e.to_string()))?;
        let shape = t.shape.clone();
        let xs = f32_buffer(x)?;
        let payload = self.inner.tensor_data(name).map_err(to_py)?;
        let out = py
            .detach(|| -> Result<Vec<f32>, String> {
                let nt = atse_nra::NraTensor::parse(p, &shape, &payload).map_err(|e| e.to_string())?;
                let mut y = vec![0f32; m * nt.rows];
                atse_nra::arith::matmul(&nt, &xs, m, &mut y, threads).map_err(|e| e.to_string())?;
                Ok(y)
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))
    }

    /// Metadata of one tensor as a dict.
    fn tensor_info<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.tensor(name).ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
        let d = PyDict::new(py);
        d.set_item("name", &t.name)?;
        d.set_item("dtype", t.dtype.name())?;
        d.set_item("shape", t.shape.clone())?;
        d.set_item("encoding", encoding_name(t.encoding))?;
        d.set_item("raw_size", t.raw_size)?;
        d.set_item("stored_size", t.blocks.iter().map(|b| b.stored_size).sum::<u64>())?;
        d.set_item("block_size", t.block_size)?;
        d.set_item("num_blocks", t.blocks.len())?;
        let mut codecs: Vec<&str> = t.blocks.iter().map(|b| b.codec.name()).collect();
        codecs.sort_unstable();
        codecs.dedup();
        d.set_item("codecs", codecs)?;
        // Where the raw bytes lie in the file, when they are stored as they are in one piece (readers that bypass the mapping)
        let plain = t.blocks.iter().all(|b| b.codec.name() == "raw")
            && t.blocks.windows(2).all(|w| w[0].offset + w[0].stored_size == w[1].offset);
        if let (true, Some(b)) = (plain, t.blocks.first()) {
            d.set_item("file_offset", b.offset)?;
        }
        if t.encoding == Encoding::Quant {
            let p = atse_format::QuantParams::decode(&t.encoding_params).map_err(|e| CorruptFileError::new_err(e.to_string()))?;
            let q = PyDict::new(py);
            q.set_item("bits", p.bits)?;
            q.set_item("symmetric", p.symmetric)?;
            q.set_item("group_size", p.group_size)?;
            if p.sub6 {
                q.set_item("sub6", true)?;
            }
            if p.uneven {
                q.set_item("uneven", true)?;
            }
            if let Ok(l) = p.layout(&t.shape) {
                q.set_item("bits_per_element", l.bits_per_element())?;
            }
            d.set_item("quant", q)?;
        }
        if t.encoding == Encoding::Nra {
            let p = atse_format::NraParams::decode(&t.encoding_params).map_err(|e| CorruptFileError::new_err(e.to_string()))?;
            let q = PyDict::new(py);
            q.set_item("kind", p.kind.name())?;
            q.set_item("bits", p.bits)?;
            q.set_item("table", p.table)?;
            q.set_item("group", p.group)?;
            q.set_item("row_block", p.row_block)?;
            q.set_item("lanes", p.lanes)?;
            let numel = atse_core::checked_numel(&t.shape).unwrap_or(1).max(1);
            q.set_item("bits_per_element", t.raw_size as f64 * 8.0 / numel as f64)?;
            d.set_item("nra", q)?;
        }
        if t.encoding == Encoding::Vq {
            let p = atse_format::VqParams::decode(&t.encoding_params).map_err(|e| CorruptFileError::new_err(e.to_string()))?;
            let q = PyDict::new(py);
            q.set_item("dim", p.dim)?;
            q.set_item("index_bits", p.index_bits)?;
            q.set_item("codebook_size", p.codebook_size())?;
            q.set_item("group", p.group)?;
            q.set_item("stages", p.stages)?;
            if let Ok(l) = p.layout(&t.shape) {
                q.set_item("bits_per_element", l.bits_per_element())?;
            }
            d.set_item("vq", q)?;
        }
        Ok(d)
    }

    /// Tensor in its logical dense dtype: zero-copy for raw dense tensors,
    /// decoded for compressed ones, dequantized (lossy) for quantized ones.
    fn dense_buffer(&self, py: Python<'_>, name: &str) -> PyResult<TensorBuffer> {
        let inner = self.inner.clone();
        let name_owned = name.to_owned();
        py.detach(move || {
            Ok(match inner.dense_data(&name_owned)? {
                std::borrow::Cow::Borrowed(s) => {
                    let (ptr, len) = (s.as_ptr(), s.len());
                    TensorBuffer { data: BufData::Mapped { _file: inner.clone(), ptr: ptr as usize, len } }
                }
                std::borrow::Cow::Owned(v) => TensorBuffer { data: BufData::Owned(v) },
            })
        })
        .map_err(to_py)
    }

    /// Whole raw tensor as a read-only buffer object (zero-copy when the
    /// tensor is stored uncompressed and contiguous).
    fn tensor_buffer(&self, py: Python<'_>, name: &str) -> PyResult<TensorBuffer> {
        let t = self.inner.tensor(name).ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
        self.range_buffer(py, name, 0, t.raw_size)
    }

    /// Bytes `[offset, offset+length)` of a tensor's raw representation as a buffer.
    fn range_buffer(&self, py: Python<'_>, name: &str, offset: u64, length: u64) -> PyResult<TensorBuffer> {
        let inner = self.inner.clone();
        let name_owned = name.to_owned();
        py.detach(move || {
            let cow = inner.read_range(&name_owned, offset, length)?;
            Ok(match cow {
                std::borrow::Cow::Borrowed(s) => {
                    let (ptr, len) = (s.as_ptr(), s.len());
                    TensorBuffer { data: BufData::Mapped { _file: inner.clone(), ptr: ptr as usize, len } }
                }
                std::borrow::Cow::Owned(v) => TensorBuffer { data: BufData::Owned(v) },
            })
        })
        .map_err(to_py)
    }

    /// Copy of a byte range as `bytes`.
    fn read_range<'py>(&self, py: Python<'py>, name: &str, offset: u64, length: u64) -> PyResult<Bound<'py, PyBytes>> {
        let cow = self.inner.read_range(name, offset, length).map_err(to_py)?;
        Ok(PyBytes::new(py, &cow))
    }

    /// Full BLAKE3 check of every block (GIL released).
    fn verify<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let inner = self.inner.clone();
        let rep = py.detach(move || inner.verify());
        report(py, rep)
    }

    fn verify_tensor<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let inner = self.inner.clone();
        let name = name.to_owned();
        let rep = py.detach(move || inner.verify_tensor(&name)).map_err(to_py)?;
        report(py, rep)
    }
}

fn report(py: Python<'_>, rep: atse_storage::VerifyReport) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ok", rep.is_ok())?;
    d.set_item("hashes_present", rep.hashes_present)?;
    d.set_item("tensors_checked", rep.tensors_checked)?;
    d.set_item("blocks_checked", rep.blocks_checked)?;
    d.set_item("bytes_checked", rep.bytes_checked)?;
    let fails = PyList::empty(py);
    for (name, block) in rep.failures {
        fails.append((name, block))?;
    }
    d.set_item("failures", fails)?;
    Ok(d)
}

enum BufData {
    /// Points into the memory map owned by `_file`; valid while `_file` lives.
    Mapped { _file: Arc<AtseFile>, ptr: usize, len: usize },
    Owned(Vec<u8>),
}

/// Read-only bytes exposed via the buffer protocol (format "B", 1-D).
#[pyclass(module = "atse._atse", frozen)]
struct TensorBuffer {
    data: BufData,
}

impl TensorBuffer {
    fn as_ptr_len(&self) -> (*const u8, usize) {
        match &self.data {
            BufData::Mapped { ptr, len, .. } => (*ptr as *const u8, *len),
            BufData::Owned(v) => (v.as_ptr(), v.len()),
        }
    }
}

#[pymethods]
impl TensorBuffer {
    fn __len__(&self) -> usize {
        self.as_ptr_len().1
    }

    /// True when the bytes alias the memory-mapped file (no copy was made).
    #[getter]
    fn zero_copy(&self) -> bool {
        matches!(self.data, BufData::Mapped { .. })
    }

    /// # Safety
    /// Called by CPython with a valid `view`. The exported memory is owned by
    /// `self` (directly, or via the `Arc<AtseFile>` keeping the mapping
    /// alive); `view.obj` holds a strong reference to `self`, so the memory
    /// outlives every consumer. The buffer is exported read-only and
    /// writable requests are refused, so no consumer may legally mutate the
    /// read-only mapping.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view is null"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("ATSE tensor buffers are read-only"));
        }
        let (ptr, len) = slf.get().as_ptr_len();
        unsafe {
            (*view).obj = slf.clone().into_any().into_ptr();
            (*view).buf = ptr as *mut c_void;
            (*view).len = len as ffi::Py_ssize_t;
            (*view).readonly = 1;
            (*view).itemsize = 1;
            (*view).format = if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT {
                FORMAT_B.as_ptr() as *mut _
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = 1;
            (*view).shape = if (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND { &mut (*view).len } else { std::ptr::null_mut() };
            (*view).strides = if (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES { &mut (*view).itemsize } else { std::ptr::null_mut() };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

static FORMAT_B: &std::ffi::CStr = c"B";

/// Streaming writer. Call `finish()` to publish; otherwise nothing is written.
#[pyclass(module = "atse._atse")]
struct Writer {
    inner: Mutex<Option<AtseWriter>>,
}

#[pymethods]
impl Writer {
    #[new]
    #[pyo3(signature = (path, alignment = 4096, block_size = 16 << 20, block_hashes = true, codec = "raw", zstd_level = 3))]
    fn new(path: std::path::PathBuf, alignment: u32, block_size: u64, block_hashes: bool, codec: &str, zstd_level: i32) -> PyResult<Self> {
        let opts = writer_options(alignment, block_size, block_hashes, codec, zstd_level)?;
        let w = AtseWriter::create(&path, opts).map_err(to_py)?;
        Ok(Writer { inner: Mutex::new(Some(w)) })
    }

    fn add_metadata(&self, key: String, value: String) -> PyResult<()> {
        self.with(|w| w.add_metadata(key, value))
    }

    /// Add a tensor from any C-contiguous buffer (bytes, memoryview, NumPy array, ...).
    fn add_tensor(&self, py: Python<'_>, name: &str, dtype: &str, shape: Vec<u64>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let dt = DType::from_name(dtype).ok_or_else(|| PyValueError::new_err(format!("unknown dtype '{dtype}'")))?;
        let buf = PyBuffer::<u8>::get(data)?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("data must be C-contiguous"));
        }
        // SAFETY: the buffer is C-contiguous with item size 1 (checked by
        // PyBuffer<u8>), `buf` keeps the exporter alive, and we only read.
        let bytes = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
        let mut guard = self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?;
        let w = guard.as_mut().ok_or_else(|| AtseError::new_err("writer already finished"))?;
        py.detach(|| w.add_tensor(name, dt, &shape, bytes)).map_err(to_py)
    }

    /// Add a vector-codebook tensor (lossy; FORMAT_SPEC §4.5.3). `payload` =
    /// indices (u8 or u16) of every stage, f16 scales, f16 codebooks, concatenated.
    #[pyo3(signature = (name, dtype, shape, dim, index_bits, group, payload, stages = 1))]
    #[allow(clippy::too_many_arguments)]
    fn add_vq_tensor(&self, py: Python<'_>, name: &str, dtype: &str, shape: Vec<u64>, dim: u8, index_bits: u8, group: u32,
                     payload: &Bound<'_, PyAny>, stages: u8) -> PyResult<()> {
        let dt = DType::from_name(dtype).ok_or_else(|| PyValueError::new_err(format!("unknown dtype '{dtype}'")))?;
        let buf = PyBuffer::<u8>::get(payload)?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("payload must be C-contiguous"));
        }
        // SAFETY: as in add_tensor: contiguous u8 buffer kept alive by `buf`, read only.
        let bytes = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
        let params = atse_format::VqParams { dim, index_bits, group, stages };
        let mut guard = self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?;
        let w = guard.as_mut().ok_or_else(|| AtseError::new_err("writer already finished"))?;
        py.detach(|| w.add_vq_tensor(name, dt, &shape, params, bytes)).map_err(to_py)
    }

    /// Add an ATSE-NRA tensor (docs/formats/NRA_BINARY_FORMAT.md v0.1; lossy). kind: 1 ssf, 2 ssfg, 3 sbe, 4 ecsq.
    #[pyo3(signature = (name, dtype, shape, kind, bits, table, group, row_block, payload, lanes = 0))]
    #[allow(clippy::too_many_arguments)]
    fn add_nra_tensor(&self, py: Python<'_>, name: &str, dtype: &str, shape: Vec<u64>, kind: u8, bits: u8, table: u8,
                      group: u32, row_block: u32, payload: &Bound<'_, PyAny>, lanes: u8) -> PyResult<()> {
        let dt = DType::from_name(dtype).ok_or_else(|| PyValueError::new_err(format!("unknown dtype '{dtype}'")))?;
        let params = nra_params(kind, bits, table, group, row_block, lanes)?;
        let bytes = u8_buffer(payload)?;
        let mut guard = self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?;
        let w = guard.as_mut().ok_or_else(|| AtseError::new_err("writer already finished"))?;
        py.detach(|| w.add_nra_tensor(name, dt, &shape, params, &bytes)).map_err(to_py)
    }

    /// Add a group-quantized tensor (lossy; FORMAT_SPEC §4.5.2). `payload` =
    /// codes, f16 scales, f16 mins (asymmetric only). `sub6`: two-level scales (6-bit codes, one f16 per 256 elements).
    #[pyo3(signature = (name, dtype, shape, bits, symmetric, group, payload, sub6=false, uneven=false))]
    #[allow(clippy::too_many_arguments)]
    fn add_quant_tensor(&self, py: Python<'_>, name: &str, dtype: &str, shape: Vec<u64>, bits: u8, symmetric: bool,
                        group: u32, payload: &Bound<'_, PyAny>, sub6: bool, uneven: bool) -> PyResult<()> {
        let dt = DType::from_name(dtype).ok_or_else(|| PyValueError::new_err(format!("unknown dtype '{dtype}'")))?;
        let buf = PyBuffer::<u8>::get(payload)?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("payload must be C-contiguous"));
        }
        // SAFETY: as in add_tensor: contiguous u8 buffer kept alive by `buf`, read only.
        let bytes = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
        let params = atse_format::QuantParams { bits, symmetric, group_size: group, sub6, uneven };
        let mut guard = self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?;
        let w = guard.as_mut().ok_or_else(|| AtseError::new_err("writer already finished"))?;
        py.detach(|| w.add_quantized_tensor(name, dt, &shape, params, bytes)).map_err(to_py)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<String> {
        let w = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?
            .take()
            .ok_or_else(|| AtseError::new_err("writer already finished"))?;
        let p = py.detach(|| w.finish()).map_err(to_py)?;
        Ok(p.display().to_string())
    }

    /// Discard the output (deletes the temp file).
    fn abort(&self) -> PyResult<()> {
        self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?.take();
        Ok(())
    }
}

impl Writer {
    fn with<T>(&self, f: impl FnOnce(&mut AtseWriter) -> Result<T, StorageError>) -> PyResult<T> {
        let mut guard = self.inner.lock().map_err(|_| PyRuntimeError::new_err("writer lock poisoned"))?;
        let w = guard.as_mut().ok_or_else(|| AtseError::new_err("writer already finished"))?;
        f(w).map_err(to_py)
    }
}

/// A7 (2026-12-12): per-round timing of MTP speculative decoding (ATSE_MTP_TIME=1), then reset.
#[pyfunction]
fn mtp_time_report() -> String {
    atse_runtime::mtp_time_report()
}

/// Resolve a model path (file, shard manifest, or directory) to its .atse files.
#[pyfunction]
fn resolve_shards(path: std::path::PathBuf) -> PyResult<Vec<String>> {
    let v = atse_shards::resolve(&path).map_err(|e| match e {
        atse_shards::ShardError::Storage(s) => to_py(s),
        other => CorruptFileError::new_err(other.to_string()),
    })?;
    Ok(v.iter().map(|p| p.display().to_string()).collect())
}

/// `atse compare` (12-17): check an ATSE model (file, manifest or directory) against an original SafeTensors folder,
/// tensor by tensor and byte for byte. Only reads.
#[pyfunction]
fn compare_model<'py>(py: Python<'py>, model: std::path::PathBuf, original: std::path::PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let r = py.detach(|| atse_shards::compare_safetensors(&model, &original)).map_err(|e| match e {
        atse_shards::ShardError::Storage(s) => to_py(s),
        other => CorruptFileError::new_err(other.to_string()),
    })?;
    let d = PyDict::new(py);
    d.set_item("identical", r.identical())?;
    d.set_item("st_files", r.st_files)?;
    d.set_item("tensors", r.tensors)?;
    d.set_item("bytes", r.bytes)?;
    d.set_item("aux_files", r.aux_files)?;
    d.set_item("differences", r.differences)?;
    d.set_item("n_differences", r.n_differences)?;
    Ok(d)
}

/// Physical RAM (total, available) in bytes, or None if unavailable.
#[pyfunction]
fn system_memory() -> Option<(u64, u64)> {
    atse_memory::sys::system_memory().map(|m| (m.total_bytes, m.available_bytes))
}

/// VRAM placement plan (see atse_memory::plan). Returns a dict.
#[pyfunction]
#[pyo3(signature = (layers, hidden, intermediate, heads, kv_heads, head_dim, vocab, max_tokens, batch,
                    kv_bytes_per_elem, prefill_chunk, device_total_bytes, reserved_bytes, safety_fraction,
                    layer_bytes, global_bytes))]
#[allow(clippy::too_many_arguments)]
fn plan_placement<'py>(
    py: Python<'py>, layers: u64, hidden: u64, intermediate: u64, heads: u64, kv_heads: u64, head_dim: u64,
    vocab: u64, max_tokens: u64, batch: u64, kv_bytes_per_elem: u64, prefill_chunk: u64, device_total_bytes: u64,
    reserved_bytes: u64, safety_fraction: f64, layer_bytes: Vec<u64>, global_bytes: u64,
) -> PyResult<Bound<'py, PyDict>> {
    use atse_memory::plan::*;
    let d = ModelDims { layers, hidden, intermediate, heads, kv_heads, head_dim, vocab };
    let r = RuntimeSpec { max_tokens, batch, kv_bytes_per_elem, prefill_chunk };
    let dev = DeviceBudget { total_bytes: device_total_bytes, reserved_bytes, safety_fraction };
    let p = plan(&d, &r, &dev, &layer_bytes, global_bytes);
    let out = PyDict::new(py);
    out.set_item("usable_bytes", p.usable_bytes)?;
    out.set_item("kv_cache_bytes", p.kv_cache_bytes)?;
    out.set_item("activation_bytes", p.activation_bytes)?;
    out.set_item("resident_global_bytes", p.resident_global_bytes)?;
    out.set_item("gpu_layers", p.gpu_layers)?;
    out.set_item("cpu_layers", p.cpu_layers)?;
    out.set_item("gpu_weight_bytes", p.gpu_weight_bytes)?;
    out.set_item("host_weight_bytes", p.host_weight_bytes)?;
    out.set_item("free_bytes_after", p.free_bytes_after)?;
    out.set_item("fits_entirely", p.fits_entirely)?;
    out.set_item("per_token_transfer_bytes", p.per_token_transfer_bytes)?;
    out.set_item("notes", p.notes)?;
    Ok(out)
}

/// Multiple-choice knapsack: pick one (bytes, error) candidate per tensor
/// minimizing total error with total bytes <= budget. Returns indices.
#[pyfunction]
fn allocate(tensors: Vec<Vec<(u64, f64)>>, budget: u64) -> PyResult<Vec<usize>> {
    let t: Vec<Vec<atse_optimizer::Candidate>> = tensors
        .into_iter()
        .map(|c| c.into_iter().map(|(bytes, error)| atse_optimizer::Candidate { bytes, error }).collect())
        .collect();
    atse_optimizer::allocate(&t, budget).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn is_reserved_tensor(name: &str) -> bool {
    name.starts_with("atse.")
}

fn runtime_err(e: atse_runtime::RuntimeError) -> PyErr {
    use atse_runtime::RuntimeError as R;
    match e {
        R::Storage(s) => to_py(s),
        R::Input(m) => PyValueError::new_err(m),
        other => AtseError::new_err(other.to_string()),
    }
}

/// Multi-user step 2 (2026-12-11): one user's sequence state, outside the engine
/// (Engine.new_seq / Engine.swap_seq). Only usable with the engine that made it.
#[pyclass(module = "atse._atse", frozen)]
struct Seq {
    inner: Mutex<atse_runtime::SeqState>,
}

#[pymethods]
impl Seq {
    /// Tokens in the sequence this object holds now (after a swap: the one that was active in the engine).
    fn seq_len(&self) -> PyResult<usize> {
        let s = self.inner.lock().map_err(|_| AtseError::new_err("sequence lock poisoned"))?;
        Ok(s.seq_len())
    }

    /// Device bytes held by this sequence object.
    fn nbytes(&self) -> PyResult<u64> {
        let s = self.inner.lock().map_err(|_| AtseError::new_err("sequence lock poisoned"))?;
        Ok(s.bytes())
    }
}

/// Native inference engine on one CUDA device (Llama / Mistral / Qwen3).
#[pyclass(module = "atse._atse", frozen)]
struct Engine {
    inner: Mutex<atse_runtime::Engine>,
    /// Continuous-batching scheduler (batch_submit / batch_step); locked before `inner`, never the other way round.
    sched: Mutex<atse_runtime::Scheduler>,
    /// 12-20: the model's vocabulary for answers that must follow a JSON schema (set_tokenizer)
    grammars: Mutex<Option<atse_grammar::Grammars>>,
}

impl Engine {
    fn schema(&self, schema: &str) -> PyResult<Box<dyn atse_runtime::TokenConstraint>> {
        let g = self.grammars.lock().map_err(|_| AtseError::new_err("grammar lock poisoned"))?;
        let g = g.as_ref().ok_or_else(|| PyValueError::new_err("a schema needs the tokenizer: call set_tokenizer first"))?;
        Ok(Box::new(g.schema(schema).map_err(|e| PyValueError::new_err(format!("JSON schema: {e}")))?))
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (path, device = 0, max_tokens = 4096, prefill_chunk = 512, fused_max_m = 4, cuda_graphs = true,
                        kv_half = true, embedding_on_host = false, dequant_scratch_bytes = 64 << 20, attention_block = 64,
                        ecsq_exec = None, verify = false, rope_yarn = None, peer_device = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python<'_>, path: std::path::PathBuf, device: i32, max_tokens: usize, prefill_chunk: usize,
           fused_max_m: usize, cuda_graphs: bool, kv_half: bool, embedding_on_host: bool,
           dequant_scratch_bytes: usize, attention_block: usize, ecsq_exec: Option<String>, verify: bool,
           rope_yarn: Option<Bound<'_, PyDict>>, peer_device: Option<i32>) -> PyResult<Self> {
        // YaRN override: {"factor": f, "original_max_position_embeddings": n, optional beta_fast / beta_slow /
        // attention_factor / mscale / mscale_all_dim / truncate}
        let rope_yarn = match rope_yarn {
            None => None,
            Some(d) => {
                let f = |k: &str| -> PyResult<Option<f64>> { d.get_item(k)?.map(|v| v.extract::<f64>()).transpose() };
                let factor = f("factor")?.ok_or_else(|| PyValueError::new_err("rope_yarn needs 'factor'"))?;
                let original = d
                    .get_item("original_max_position_embeddings")?
                    .ok_or_else(|| PyValueError::new_err("rope_yarn needs 'original_max_position_embeddings'"))?
                    .extract::<usize>()?;
                let mut y = atse_runtime::Yarn::new(factor, original);
                if let Some(x) = f("beta_fast")? {
                    y.beta_fast = x;
                }
                if let Some(x) = f("beta_slow")? {
                    y.beta_slow = x;
                }
                y.attention_factor = f("attention_factor")?;
                y.mscale = f("mscale")?;
                y.mscale_all_dim = f("mscale_all_dim")?;
                if let Some(t) = d.get_item("truncate")? {
                    y.truncate = t.extract::<bool>()?;
                }
                y.check().map_err(|e| PyValueError::new_err(e.to_string()))?;
                Some(y)
            }
        };
        // ECSQ strategy: argument, else $ATSE_ECSQ_EXEC (benchmark scripts), else the default (auto)
        let ecsq_exec = match ecsq_exec.or_else(|| std::env::var("ATSE_ECSQ_EXEC").ok()) {
            Some(s) => atse_runtime::EcsqExec::parse(&s)
                .ok_or_else(|| PyValueError::new_err(format!("ecsq_exec must be tile|tile_fast|fused|fused_rows|cached|auto, got {s:?}")))?,
            None => atse_runtime::EngineOptions::default().ecsq_exec,
        };
        let opts = atse_runtime::EngineOptions {
            device, max_tokens, prefill_chunk, attention_block, fused_max_m, cuda_graphs, kv_half, embedding_on_host,
            dequant_scratch_bytes, ecsq_exec, verify,
            // grouped ECSQ-IL launches (default on); ATSE_ECSQ_GROUP=0 disables them for A/B runs
            ecsq_group: std::env::var("ATSE_ECSQ_GROUP").map_or(true, |v| v != "0"),
            rope_yarn,
            // M1 (2026-12-16): overflow GPU for a split MoE file's cold experts (argument, else $ATSE_MOE_PEER)
            moe_peer_device: peer_device,
        };
        let e = py.detach(|| atse_runtime::Engine::load(&path, opts)).map_err(runtime_err)?;
        let chunk = e.prefill_chunk();
        Ok(Engine { inner: Mutex::new(e), grammars: Mutex::new(None), sched: Mutex::new(atse_runtime::Scheduler::new(chunk, atse_runtime::MAX_BATCH)) })
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = self.inner.lock().map_err(|_| PyRuntimeError::new_err("engine lock poisoned"))?;
        let d = PyDict::new(py);
        let c = &e.config;
        d.set_item("arch", format!("{:?}", c.arch))?;
        d.set_item("layers", c.layers)?;
        d.set_item("hidden", c.hidden)?;
        d.set_item("vocab", c.vocab)?;
        d.set_item("eos_token_ids", c.eos_token_ids.clone())?;
        d.set_item("load_seconds", e.load_seconds)?;
        d.set_item("ecsq_exec", e.opts_ecsq_exec().name())?;
        d.set_item("weight_bytes", e.weight_bytes)?;
        d.set_item("kv_bytes", e.kv_bytes)?;
        d.set_item("seq_bytes", e.seq_bytes())?;
        // A4 paged KV: a multi-user sequence's caches grow in pages from its prompt's length
        d.set_item("kv_growable", e.kv_growable())?;
        d.set_item("mtp", e.has_mtp())?;
        d.set_item("pictures", e.has_pictures())?;
        d.set_item("kv_page", atse_runtime::KV_PAGE)?;
        d.set_item("seq_bytes_page", e.seq_bytes_cap(atse_runtime::KV_PAGE))?;
        d.set_item("seq_bytes_1k", e.seq_bytes_cap(1024))?;
        d.set_item("kvc8", e.kvc8_enabled())?;
        d.set_item("snapshot_capacity", e.snapshot_capacity())?;
        d.set_item("snapshot_bytes", e.snapshot_bytes())?;
        d.set_item("prefill_tc", e.prefill_tc_enabled())?;
        d.set_item("device", e.context().device())?;
        // M1 (2026-12-16): the overflow GPU (multi-GPU "overflow" mode) and the experts it holds
        match e.moe_peer_info() {
            Some((dev, n)) => {
                d.set_item("moe_peer_device", dev)?;
                d.set_item("moe_peer_experts", n)?;
            }
            None => {
                d.set_item("moe_peer_device", py.None())?;
                d.set_item("moe_peer_experts", 0)?;
            }
        }
        d.set_item("cuda_graph_error", e.graph_error.clone())?;
        d.set_item("max_tokens", e.max_tokens())?;
        d.set_item("seq_len", e.seq_len())?;
        d.set_item("max_position_embeddings", c.max_position)?;
        match e.rope_yarn() {
            Some((y, ms)) => {
                let r = PyDict::new(py);
                r.set_item("type", "yarn")?;
                r.set_item("factor", y.factor)?;
                r.set_item("original_max_position_embeddings", y.original_max)?;
                r.set_item("attention_factor", ms)?;
                d.set_item("rope_scaling", r)?;
            }
            None => d.set_item("rope_scaling", py.None())?,
        }
        let (free, total) = e.context().mem_info().map_err(|x| AtseError::new_err(x.to_string()))?;
        d.set_item("device_free_bytes", free)?;
        d.set_item("device_total_bytes", total)?;
        let ps = e.context().pool_stats().map_err(|x| AtseError::new_err(x.to_string()))?;
        d.set_item("pool_in_use_bytes", ps.in_use_bytes)?;
        d.set_item("pool_peak_bytes", ps.peak_in_use_bytes)?;
        d.set_item("pool_cached_bytes", ps.cached_bytes)?;
        // Track 1.4: every work buffer's size (bytes)
        let wb = PyDict::new(py);
        for (name, bytes) in e.work_buffer_bytes() {
            wb.set_item(name, bytes)?;
        }
        d.set_item("work_buffers", wb)?;
        Ok(d)
    }

    /// 12-24: read a picture file (PNG, JPEG, WebP, GIF, BMP): the token ids that stand for it in a prompt, rows down, rows across.
    fn add_picture(&self, py: Python<'_>, file: &[u8]) -> PyResult<(Vec<u32>, usize, usize)> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| PyRuntimeError::new_err("engine lock poisoned"))?;
            e.add_picture(file).map_err(runtime_err)
        })
    }

    /// Greedy (temperature <= 0) or temperature/top-k sampling.
    #[pyo3(signature = (prompt, max_new_tokens, temperature = 0.0, top_k = 0, seed = 0, stop = None))]
    #[allow(clippy::too_many_arguments)]
    fn generate<'py>(&self, py: Python<'py>, prompt: Vec<u32>, max_new_tokens: usize, temperature: f32, top_k: usize,
                     seed: u64, stop: Option<Vec<u32>>) -> PyResult<(Vec<u32>, Bound<'py, PyDict>)> {
        let sampling = if temperature <= 0.0 {
            atse_runtime::Sampling::Greedy
        } else {
            atse_runtime::Sampling::TopK { temperature, k: top_k, seed }
        };
        let stop = stop.unwrap_or_default();
        let (toks, s) = py
            .detach(|| {
                let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
                e.generate(&prompt, max_new_tokens, sampling, &stop)
            })
            .map_err(runtime_err)?;
        let d = PyDict::new(py);
        d.set_item("prompt_tokens", s.prompt_tokens)?;
        d.set_item("generated_tokens", s.generated_tokens)?;
        d.set_item("time_to_first_token_s", s.time_to_first_token_s)?;
        d.set_item("decode_s", s.decode_s)?;
        d.set_item("decode_tokens_per_s", s.decode_tokens_per_s)?;
        d.set_item("stopped_on_eos", s.stopped_on_eos)?;
        Ok((toks, d))
    }

    /// Tokens currently in the KV cache.
    fn seq_len(&self) -> PyResult<usize> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        Ok(e.seq_len())
    }

    /// Multi-user step 2: device bytes one more sequence (user) needs.
    fn seq_bytes(&self) -> PyResult<u64> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        Ok(e.seq_bytes())
    }

    /// Multi-user step 2: a new, empty sequence (one user's KV cache + recurrent state) for `swap_seq`. Raises when
    /// it would not fit in free VRAM.
    fn new_seq(&self) -> PyResult<Seq> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        Ok(Seq { inner: Mutex::new(e.new_seq().map_err(runtime_err)?) })
    }

    /// Multi-user step 3 (first version): one greedy decode step for up to 8 sequences at once; `tokens[i]` is the
    /// next input token of `seqs[i]`. Returns each sequence's next token. Hybrid models; every sequence must hold a
    /// prompt (prefill it while it is the active sequence, then swap it out).
    fn decode_batch(&self, py: Python<'_>, seqs: Vec<Bound<'_, Seq>>, tokens: Vec<u32>) -> PyResult<Vec<u32>> {
        let refs: Vec<&Seq> = seqs.iter().map(|s| s.get()).collect();
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let mut guards = Vec::with_capacity(refs.len());
            for s in &refs {
                // try_lock: the same Seq twice in the list (or one in use elsewhere) is an error, not a deadlock
                guards.push(s.inner.try_lock().map_err(|_| PyValueError::new_err("decode_batch: a sequence is listed twice or busy"))?);
            }
            let mut states: Vec<&mut atse_runtime::SeqState> = guards.iter_mut().map(|g| &mut **g).collect();
            e.decode_batch(&mut states, &tokens).map_err(runtime_err)
        })
    }

    /// A3 speed work: GPU ms per op name per batched decode step of `seqs` (see Engine::profile_batch).
    fn profile_batch(&self, py: Python<'_>, seqs: Vec<Bound<'_, Seq>>, tokens: Vec<u32>, steps: usize)
        -> PyResult<std::collections::BTreeMap<String, f64>> {
        let refs: Vec<&Seq> = seqs.iter().map(|s| s.get()).collect();
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let mut guards = Vec::with_capacity(refs.len());
            for s in &refs {
                guards.push(s.inner.try_lock().map_err(|_| PyValueError::new_err("profile_batch: a sequence is listed twice or busy"))?);
            }
            let mut states: Vec<&mut atse_runtime::SeqState> = guards.iter_mut().map(|g| &mut **g).collect();
            e.profile_batch(&mut states, &tokens, steps.max(1)).map_err(runtime_err)
        })
    }

    /// P3 (2026-12-13): where the time of one prompt read and `steps` decode steps goes (Engine::profile): a dict with
    /// prefill_wall_ms, decode_wall_ms, decode_gpu_ms and the GPU ms per op name ("prefill.<op>", "decode.<op>", the
    /// decode ones per step). Resets the engine's own sequence.
    #[pyo3(signature = (prompt, steps = 8))]
    fn profile_prompt(&self, py: Python<'_>, prompt: Vec<u32>, steps: usize)
        -> PyResult<std::collections::BTreeMap<String, f64>> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let r = e.profile(&prompt, steps).map_err(runtime_err)?;
            let mut out = std::collections::BTreeMap::new();
            out.insert("prompt_tokens".to_string(), r.prompt_tokens as f64);
            out.insert("prefill_wall_ms".to_string(), r.prefill_wall_ms);
            out.insert("decode_wall_ms".to_string(), r.decode_wall_ms);
            out.insert("decode_gpu_ms".to_string(), r.decode_gpu_ms);
            for (k, v) in r.prefill_ops_ms {
                out.insert(format!("prefill.{k}"), v);
            }
            for (k, v) in r.decode_ops_ms {
                out.insert(format!("decode.{k}"), v);
            }
            Ok(out)
        })
    }

    /// 12-20: the model's tokenizer.json and the tokens that end an answer, needed for `schema`.
    fn set_tokenizer(&self, py: Python<'_>, tokenizer_json: String, stop: Vec<u32>) -> PyResult<()> {
        let vocab = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?.vocab();
        let g = py.detach(|| atse_grammar::Grammars::new(&tokenizer_json, vocab, &stop)).map_err(PyValueError::new_err)?;
        *self.grammars.lock().map_err(|_| AtseError::new_err("grammar lock poisoned"))? = Some(g);
        Ok(())
    }

    /// 12-20: raises ValueError when `schema` (JSON text) cannot be used.
    fn check_schema(&self, py: Python<'_>, schema: String) -> PyResult<()> {
        py.detach(|| self.schema(&schema).map(|_| ()))
    }

    /// Multi-user step 4 (2026-12-12): queue a request for continuous batching; returns its id. Generation runs in
    /// `batch_step`. `stop`: token ids that end the reply (default: the model's EOS ids). temperature <= 0 is greedy.
    /// `schema` (12-20): the answer is JSON that follows it; from token `schema_after` on (the end of the thinking), if given.
    #[pyo3(signature = (prompt, max_new = 256, temperature = 0.0, top_k = 0, top_p = 1.0, min_p = 0.0,
                        presence_penalty = 0.0, seed = 0, stop = None, schema = None, schema_after = None))]
    #[allow(clippy::too_many_arguments)]
    fn batch_submit(&self, py: Python<'_>, prompt: Vec<u32>, max_new: usize, temperature: f32, top_k: usize, top_p: f32,
                    min_p: f32, presence_penalty: f32, seed: u64, stop: Option<Vec<u32>>, schema: Option<String>,
                    schema_after: Option<u32>) -> PyResult<u64> {
        py.detach(|| {
            let con = schema.map(|s| self.schema(&s)).transpose()?;
            let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
            let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let params = atse_runtime::GenParams {
                sampling: atse_runtime::Sampling::Nucleus { temperature, top_k, top_p, min_p, presence_penalty, seed },
                max_new: max_new.max(1),
                stop: stop.unwrap_or_else(|| e.config.eos_token_ids.clone()),
                anti_loop: e.anti_loop().clone(),
            };
            let id = sc.submit(&e, prompt, params).map_err(runtime_err)?;
            if let Some(c) = con {
                sc.constrain(id, c, schema_after);
            }
            Ok(id)
        })
    }

    /// One continuous-batching step: waiting prompts are read (up to the prefill budget), then every generating
    /// request gets one token. Returns [(id, token or None, finish or None)], finish in "stop" / "length".
    fn batch_step(&self, py: Python<'_>) -> PyResult<Vec<(u64, Option<u32>, Option<&'static str>)>> {
        py.detach(|| {
            let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let ev = sc.step(&mut e).map_err(runtime_err)?;
            Ok(ev.into_iter().map(|x| (x.id, x.token, x.finish.map(|f| match f {
                atse_runtime::Finish::Stop => "stop",
                atse_runtime::Finish::Length => "length",
                atse_runtime::Finish::Cancelled => "cancelled",
            }))).collect())
        })
    }

    /// End a queued / running request now; False when the id is unknown or finished.
    fn batch_cancel(&self, id: u64) -> PyResult<bool> {
        let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
        Ok(sc.cancel(id))
    }

    /// Make request `id` emit `tokens` next, one per step, in place of sampled tokens (a thinking budget's closing
    /// text). False when the id is unknown or already finished.
    fn batch_force(&self, id: u64, tokens: Vec<u32>) -> PyResult<bool> {
        let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
        Ok(sc.force(id, &tokens))
    }

    /// Requests reading their prompt or generating.
    fn batch_active(&self) -> PyResult<usize> {
        Ok(self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?.active())
    }

    /// Scheduler limits: prompt tokens read per step (all waiting users together) and rows per batched launch.
    #[pyo3(signature = (prefill_budget = None, max_batch = None))]
    fn batch_config(&self, prefill_budget: Option<usize>, max_batch: Option<usize>) -> PyResult<(usize, usize)> {
        let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
        if let Some(b) = prefill_budget {
            sc.prefill_budget = b.max(1);
        }
        if let Some(m) = max_batch {
            sc.max_batch = m.clamp(1, atse_runtime::MAX_USERS);
        }
        Ok((sc.prefill_budget, sc.max_batch))
    }

    /// A7 (2026-12-12): speculative decoding with the model's MTP head in the scheduler: k drafts per user and step
    /// (0 = off; 1 supported), drafting only while at most `max_users` users generate. Set before requests arrive.
    /// Returns (k in effect, max_users, drafts made, drafts accepted).
    #[pyo3(signature = (k = None, max_users = None))]
    fn batch_spec(&self, k: Option<usize>, max_users: Option<usize>) -> PyResult<(usize, usize, u64, u64)> {
        let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
        if k.is_some() || max_users.is_some() {
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let (kk, mu) = (k.unwrap_or(sc.spec_k), max_users.unwrap_or(sc.spec_max_users));
            sc.set_spec(&mut e, kk, mu);
        }
        Ok((sc.spec_k, sc.spec_max_users, sc.spec_drafted, sc.spec_accepted))
    }

    /// S2 (2026-12-12): the MTP drafter scores only these token ids (frequency-ranked draft vocabulary; empty = the
    /// full head). The output is unchanged; returns the draft vocabulary size.
    fn set_draft_vocab(&self, ids: Vec<u32>) -> PyResult<usize> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.set_draft_vocab(&ids).map_err(|x| AtseError::new_err(x.to_string()))
    }

    /// Prompt-prefix cache of the scheduler: states kept at most (0 = off) and the shortest shared prefix kept.
    /// `turn_token` (12-20): the token that opens a chat turn; a chat's state is then kept where its next turn continues.
    /// Returns (cap, min_len, states kept now, prompt tokens served from the cache so far).
    #[pyo3(signature = (cap = None, min_len = None, turn_token = None))]
    fn batch_prefix_cache(&self, cap: Option<usize>, min_len: Option<usize>, turn_token: Option<u32>)
                          -> PyResult<(usize, usize, usize, u64)> {
        let mut sc = self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?;
        if turn_token.is_some() {
            sc.turn_token = turn_token;
        }
        if let Some(c) = cap {
            sc.prefix_cap = c;
            if c == 0 {
                sc.clear_prefix_cache();
            }
        }
        if let Some(m) = min_len {
            sc.prefix_min = m.max(1);
        }
        Ok((sc.prefix_cap, sc.prefix_min, sc.kept(), sc.cached_total))
    }

    /// Hand the engine's cached free device memory (freed buffers kept for reuse) back to the driver, so free-VRAM
    /// figures from outside the engine are right (e.g. after a warm-up).
    fn trim_memory(&self) -> PyResult<()> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.context().pool_trim().map_err(|x| AtseError::new_err(x.to_string()))
    }

    /// 12-20: lend VRAM that no user's cache needs to more experts of a split MoE model (on), or take it back (off).
    /// `single`: one request at a time (all but ~192 MiB of the free VRAM may be lent; handed back when it runs low).
    /// Returns (experts lent a place, bytes).
    /// `on` = None: only report.
    #[pyo3(signature = (on = None, single = false))]
    fn moe_loans(&self, on: Option<bool>, single: bool) -> PyResult<(usize, u64)> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        let Some(on) = on else { return Ok(e.moe_loans_now()) };
        e.moe_loans_set(on, single).map_err(|x| AtseError::new_err(x.to_string()))
    }

    /// 12-20: tokens routed so far per (MoE layer, expert), layer by layer ([] when usage is not recorded).
    fn moe_use_counts(&self) -> PyResult<Vec<u64>> {
        Ok(self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?.moe_use_counts())
    }

    /// 12-29: where every expert is (Engine::moe_where), as bytes.
    fn moe_where<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, pyo3::types::PyBytes>> {
        let v = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?.moe_where();
        Ok(pyo3::types::PyBytes::new(py, &v))
    }

    /// Drop every state of the prompt-prefix cache.
    fn batch_prefix_clear(&self) -> PyResult<()> {
        self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?.clear_prefix_cache();
        Ok(())
    }

    /// Prompt tokens of request `id` copied from the prefix cache (None when unknown or finished).
    fn batch_cached(&self, id: u64) -> PyResult<Option<usize>> {
        Ok(self.sched.lock().map_err(|_| AtseError::new_err("scheduler lock poisoned"))?.cached(id))
    }

    /// Multi-user step 2: make `seq` the active sequence; `seq` then holds the previously active one (no copies).
    /// Typical use: keep one Seq per user, swap it in, generate / continue, swap it out.
    fn swap_seq(&self, py: Python<'_>, seq: &Seq) -> PyResult<()> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
            let mut s = seq.inner.lock().map_err(|_| AtseError::new_err("sequence lock poisoned"))?;
            e.swap_seq(&mut s).map_err(runtime_err)
        })
    }

    /// 2026-12-09: anti-loop settings of later generate calls (all off by default). DRY: `dry_multiplier` (0 = off),
    /// `dry_base`, `dry_allowed_length`, `dry_range` (last N generated tokens; 0 = all), `dry_breakers` (token ids a
    /// match never crosses). Loop detector (continue_generate): `detect_len` (0 = off; a tail repeated 3+ times back to
    /// back over >= detect_len tokens), `detect_long` (0 = off; the last detect_long tokens seen before verbatim). At a
    /// loop: an open thinking block with a force text is closed; otherwise DRY x `boost`, and generation stops at loop
    /// number `max_strikes` (0 = never).
    #[pyo3(signature = (dry_multiplier = 0.0, dry_base = 1.75, dry_allowed_length = 2, dry_range = 0, dry_breakers = None,
                        detect_len = 0, detect_long = 0, boost = 2.0, max_strikes = 0))]
    #[allow(clippy::too_many_arguments)]
    fn set_anti_loop(&self, dry_multiplier: f32, dry_base: f32, dry_allowed_length: usize, dry_range: usize,
                     dry_breakers: Option<Vec<u32>>, detect_len: usize, detect_long: usize, boost: f32,
                     max_strikes: usize) -> PyResult<()> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.set_anti_loop(atse_runtime::AntiLoop {
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_range,
            dry_breakers: dry_breakers.unwrap_or_default(),
            detect_len,
            detect_long,
            boost,
            max_strikes,
        });
        Ok(())
    }

    /// Continue the current sequence (chat sessions with KV reuse): keep its first `keep` tokens, feed `tokens`, then
    /// generate up to `max_new_tokens` with temperature / top-k / top-p / min-p / presence-penalty sampling
    /// (temperature <= 0: greedy). Thinking budget: `think_end` (closing token id) with `think_budget` tokens
    /// (None = unlimited), `think_force` (ids appended when it runs out), `think_start` (opening id), `think_open`
    /// (the fed tokens already opened the block). `on_token(token, forced) -> bool | None`: called per returned token
    /// with the GIL held; a false return stops generation.
    #[pyo3(signature = (keep, tokens, max_new_tokens, temperature = 0.0, top_k = 0, top_p = 1.0, min_p = 0.0,
                        presence_penalty = 0.0, seed = 0, stop = None, think_end = None, think_budget = None,
                        think_force = None, think_start = None, think_open = false, on_token = None,
                        speculative = None, history = None, ngram_max = 3, ngram_min = 1, drafter = "ngram",
                        async_callback = false, schema = None, schema_after = None))]
    #[allow(clippy::too_many_arguments)]
    fn continue_generate<'py>(&self, py: Python<'py>, keep: usize, tokens: Vec<u32>, max_new_tokens: usize,
                              temperature: f32, top_k: usize, top_p: f32, min_p: f32, presence_penalty: f32, seed: u64,
                              stop: Option<Vec<u32>>, think_end: Option<u32>, think_budget: Option<usize>,
                              think_force: Option<Vec<u32>>, think_start: Option<u32>, think_open: bool,
                              on_token: Option<Py<PyAny>>, speculative: Option<usize>, history: Option<Vec<u32>>,
                              ngram_max: usize, ngram_min: usize, drafter: &str, async_callback: bool,
                              schema: Option<String>, schema_after: Option<u32>)
                              -> PyResult<(Vec<u32>, Bound<'py, PyDict>)> {
        let use_mtp = match drafter {
            "ngram" => false,
            "mtp" => true,
            other => return Err(PyValueError::new_err(format!("drafter {other:?}: ngram or mtp"))),
        };
        let mut con = schema.map(|s| self.schema(&s)).transpose()?;
        let sampling = atse_runtime::Sampling::Nucleus { temperature, top_k, top_p, min_p, presence_penalty, seed };
        let stop = stop.unwrap_or_default();
        let think = think_end.map(|end| atse_runtime::ThinkBudget {
            start: think_start,
            end,
            budget: think_budget.unwrap_or(usize::MAX),
            force: think_force.unwrap_or_default(),
            open: think_open,
        });
        let mut cb_err: Option<PyErr> = None;
        // 2026-11-29: speculative = k (opt-in): n-gram drafts, exact speculative sampling (continue_generate_spec);
        // history = the kept prefix + tokens (required with speculative)
        let run = |e: &mut atse_runtime::Engine, cb: &mut dyn FnMut(u32, bool) -> bool| match (speculative, &history) {
            // A7: drafter = "mtp": the model's MTP head drafts
            (Some(k), Some(h)) if use_mtp => {
                e.continue_generate_spec(keep, &tokens, max_new_tokens, sampling, &stop, think.as_ref(), cb, h, k,
                                         &mut atse_runtime::MtpDrafter)
            }
            (Some(k), Some(h)) => {
                let mut dr = atse_runtime::NgramDrafter { max_n: ngram_max, min_n: ngram_min };
                e.continue_generate_spec(keep, &tokens, max_new_tokens, sampling, &stop, think.as_ref(), cb, h, k, &mut dr)
            }
            (Some(_), None) => Err(atse_runtime::RuntimeError::Input("speculative needs history".into())),
            _ => e.continue_generate(keep, &tokens, max_new_tokens, sampling, &stop, think.as_ref(), cb),
        };
        let res = py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
            if let Some(c) = con.take() {
                e.constrain_next(c, schema_after);
            }
            match (&on_token, async_callback) {
                // T2 (2026-12-16): the engine never waits for the GIL. Tokens go through a channel to a dispatcher
                // thread that calls Python; a false return (or an exception) stops generation at the engine's next
                // token check, so up to a token or two more may be generated (and fed) after it; the call's tokens /
                // seq_len stay consistent with each other. The server uses it: with its HTTP threads, the per-token
                // GIL hand-over (5 ms switch interval) was the suspect of 12-15's 70 vs 93-102 tok/s.
                (Some(f), true) => {
                    let stop_flag = std::sync::atomic::AtomicBool::new(false);
                    let err_slot: std::sync::Mutex<Option<PyErr>> = std::sync::Mutex::new(None);
                    let (tx, rx) = std::sync::mpsc::channel::<(u32, bool)>();
                    let r = std::thread::scope(|sc| {
                        sc.spawn(|| {
                            for (tok, forced) in rx {
                                if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                                    continue;   // drain: the engine stops at its next check
                                }
                                let go = Python::attach(|py| match f.call1(py, (tok, forced)) {
                                    Ok(r) => r.is_none(py) || r.is_truthy(py).unwrap_or(true),
                                    Err(err) => {
                                        if let Ok(mut s) = err_slot.lock() {
                                            *s = Some(err);
                                        }
                                        false
                                    }
                                });
                                if !go {
                                    stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        });
                        let mut cb = |tok: u32, forced: bool| -> bool {
                            !stop_flag.load(std::sync::atomic::Ordering::Relaxed) && tx.send((tok, forced)).is_ok()
                        };
                        let r = run(&mut *e, &mut cb);
                        drop(tx);   // the dispatcher drains the channel and ends; the scope joins it
                        r
                    });
                    cb_err = err_slot.into_inner().ok().flatten();
                    r
                }
                _ => {
                    let mut cb = |tok: u32, forced: bool| -> bool {
                        let Some(f) = &on_token else { return true };
                        if cb_err.is_some() {
                            return false;
                        }
                        Python::attach(|py| match f.call1(py, (tok, forced)) {
                            Ok(r) => r.is_none(py) || r.is_truthy(py).unwrap_or(true),
                            Err(err) => {
                                cb_err = Some(err);
                                false
                            }
                        })
                    };
                    run(&mut *e, &mut cb)
                }
            }
        });
        if let Some(err) = cb_err {
            return Err(err);
        }
        let (toks, s) = res.map_err(runtime_err)?;
        let d = PyDict::new(py);
        d.set_item("reused_tokens", s.reused_tokens)?;
        d.set_item("prompt_tokens", s.prompt_tokens)?;
        d.set_item("generated_tokens", s.generated_tokens)?;
        d.set_item("think_tokens", s.think_tokens)?;
        d.set_item("think_forced", s.think_forced)?;
        d.set_item("loops", s.loops)?;
        d.set_item("loop_closed_think", s.loop_closed_think)?;
        d.set_item("loop_stopped", s.loop_stopped)?;
        d.set_item("time_to_first_token_s", s.time_to_first_token_s)?;
        d.set_item("decode_s", s.decode_s)?;
        d.set_item("decode_tokens_per_s", s.decode_tokens_per_s)?;
        d.set_item("stopped_on_eos", s.stopped_on_eos)?;
        d.set_item("cancelled", s.cancelled)?;
        d.set_item("seq_len", s.seq_len)?;
        d.set_item("verify_calls", s.verify_calls)?;
        d.set_item("drafted", s.drafted)?;
        d.set_item("accepted", s.accepted)?;
        d.set_item("plain_steps", s.plain_steps)?;
        d.set_item("lookup_rounds", s.lookup_rounds)?;
        d.set_item("format_rounds", s.format_rounds)?;
        Ok((toks, d))
    }

    /// Track 2 (UNTESTED): greedy generation with speculative decoding. Drafts come from `draft` (another Engine, e.g.
    /// Qwen3-0.6B with the same tokenizer) when given, otherwise from an n-gram / prompt-lookup drafter
    /// (ngram_max .. ngram_min). Up to `k` (<= 7) drafts per verify step. Output equals greedy `generate` token for token
    /// by design (to be tested).
    #[pyo3(signature = (prompt, max_new_tokens, k = 4, ngram_max = 3, ngram_min = 1, stop = None, draft = None))]
    #[allow(clippy::too_many_arguments)]
    fn generate_spec<'py>(&self, py: Python<'py>, prompt: Vec<u32>, max_new_tokens: usize, k: usize, ngram_max: usize,
                          ngram_min: usize, stop: Option<Vec<u32>>, draft: Option<PyRef<'py, Engine>>)
                          -> PyResult<(Vec<u32>, Bound<'py, PyDict>)> {
        let stop = stop.unwrap_or_default();
        if let Some(d) = &draft {
            if std::ptr::eq(&**d, self) {
                return Err(AtseError::new_err("the draft engine must be another Engine"));
            }
        }
        let draft_ref = draft.as_ref().map(|d| &d.inner);
        let (toks, s) = py
            .detach(|| {
                let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
                match draft_ref {
                    Some(m) => {
                        let mut de = m.lock().map_err(|_| atse_runtime::RuntimeError::Input("draft engine lock poisoned".into()))?;
                        let mut dr = atse_runtime::EngineDrafter::new(&mut de);
                        e.generate_spec(&prompt, max_new_tokens, k, &stop, &mut dr)
                    }
                    None => {
                        let mut dr = atse_runtime::NgramDrafter { max_n: ngram_max, min_n: ngram_min };
                        e.generate_spec(&prompt, max_new_tokens, k, &stop, &mut dr)
                    }
                }
            })
            .map_err(runtime_err)?;
        let d = PyDict::new(py);
        d.set_item("prompt_tokens", s.base.prompt_tokens)?;
        d.set_item("generated_tokens", s.base.generated_tokens)?;
        d.set_item("time_to_first_token_s", s.base.time_to_first_token_s)?;
        d.set_item("decode_s", s.base.decode_s)?;
        d.set_item("decode_tokens_per_s", s.base.decode_tokens_per_s)?;
        d.set_item("stopped_on_eos", s.base.stopped_on_eos)?;
        d.set_item("verify_calls", s.verify_calls)?;
        d.set_item("drafted", s.drafted)?;
        d.set_item("accepted", s.accepted)?;
        d.set_item("plain_steps", s.plain_steps)?;
        Ok((toks, d))
    }

    /// Track 2 (UNTESTED): verify step on the current sequence (see atse_runtime::Engine::verify); returns the greedy
    /// next token after each of `tokens` (2..8). The sequence is not advanced; use accept(n).
    fn verify(&self, py: Python<'_>, tokens: Vec<u32>) -> PyResult<Vec<u32>> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
            e.verify(&tokens)
        })
        .map_err(runtime_err)
    }

    /// Track 2: keep n more tokens of the last verify step.
    fn accept(&self, n: usize) -> PyResult<()> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.accept(n).map_err(runtime_err)
    }

    /// Track 2: append tokens to the current sequence (no reset); returns the greedy next token.
    fn feed(&self, py: Python<'_>, tokens: Vec<u32>) -> PyResult<u32> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
            e.feed(&tokens)?;
            e.argmax_last()
        })
        .map_err(runtime_err)
    }

    /// KLD check (2026-12-14): append tokens to the current sequence (no reset); returns the last token's logits
    /// (f32 bytes, vocab values).
    fn feed_logits<'py>(&self, py: Python<'py>, tokens: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let logits = py
            .detach(|| {
                let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
                e.prefill(&tokens)
            })
            .map_err(runtime_err)?;
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Track 2: drop the sequence back to `len` tokens (hybrid: 0, the whole sequence, or a snapshot position).
    fn truncate(&self, len: usize) -> PyResult<()> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.truncate(len).map_err(runtime_err)
    }

    /// 2026-12-05 (hybrid state snapshots, opt-in ATSE_HYB_SNAPSHOTS=<n>): the longest prefix of the current sequence
    /// a new request sharing `common` tokens with it can keep (pass it as continue_generate's `keep`). `common` itself
    /// for models without recurrent state; for hybrid models the largest of 0, the snapshot positions and the whole sequence
    /// that is <= `common`.
    fn rewind_target(&self, common: usize) -> PyResult<usize> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        Ok(e.rewind_target(common))
    }

    /// Save the hybrid recurrent state at the current position (continue_generate does this by itself at the start
    /// of each turn and before its last fed token). Returns whether a snapshot exists there afterwards.
    fn snapshot(&self) -> PyResult<bool> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        e.snapshot().map_err(runtime_err)
    }

    /// Snapshot state: {"capacity", "bytes_each", "positions"}.
    fn snapshot_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        let d = PyDict::new(py);
        d.set_item("capacity", e.snapshot_capacity())?;
        d.set_item("bytes_each", e.snapshot_bytes())?;
        d.set_item("positions", e.snapshot_positions())?;
        Ok(d)
    }

    /// Drop every snapshot; `free=True` also releases their VRAM.
    #[pyo3(signature = (free = false))]
    fn clear_snapshots(&self, free: bool) -> PyResult<()> {
        let mut e = self.inner.lock().map_err(|_| AtseError::new_err("engine lock poisoned"))?;
        if free {
            e.free_snapshots();
        } else {
            e.clear_snapshots();
        }
        Ok(())
    }

    /// Start a fresh sequence with `tokens`; returns last-token logits (f32 bytes).
    fn prefill<'py>(&self, py: Python<'py>, tokens: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let logits = py
            .detach(|| {
                let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
                e.reset();
                e.prefill(&tokens)
            })
            .map_err(runtime_err)?;
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// 12-29: the streams after the last layer for every token of a fresh text, bf16 bytes [tokens][streams * hidden].
    fn stream_rows<'p>(&self, py: Python<'p>, tokens: Vec<u32>) -> PyResult<Bound<'p, PyBytes>> {
        let b = py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
            e.stream_rows(&tokens)
        }).map_err(runtime_err)?;
        Ok(PyBytes::new(py, &b))
    }

    /// log p(tokens[j+1] | tokens[..=j]) for each position (fresh sequence).
    fn score(&self, py: Python<'_>, tokens: Vec<u32>) -> PyResult<Vec<f64>> {
        py.detach(|| {
            let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
            e.score(&tokens)
        })
        .map_err(runtime_err)
    }

    /// For every token of a fresh text the k most likely next tokens: (ids u32 bytes, log-probabilities f32
    /// bytes), both [tokens, k], most likely first.
    fn teacher_scores<'py>(&self, py: Python<'py>, tokens: Vec<u32>, k: usize) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let (ids, logp) = py
            .detach(|| {
                let mut e = self.inner.lock().map_err(|_| atse_runtime::RuntimeError::Input("engine lock poisoned".into()))?;
                e.teacher_scores(&tokens, k)
            })
            .map_err(runtime_err)?;
        let ids: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        let logp: Vec<u8> = logp.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok((PyBytes::new(py, &ids), PyBytes::new(py, &logp)))
    }
}

/// X5: CPU facts of the MoE expert kernels (dict: logical_cpus, avx2, fma, avx512f, avx512vnni, expert_kernel,
/// expert_threads; values as strings).
#[pyfunction]
fn cpu_features<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in atse_runtime::moe_cpu_info() {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// CUDA backend availability: list of device dicts, or raises AtseError with the reason.
#[pyfunction]
fn cuda_devices<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let cuda = atse_cuda::Cuda::load().map_err(|e| AtseError::new_err(e.to_string()))?;
    let out = PyList::empty(py);
    for i in 0..cuda.device_count().map_err(|e| AtseError::new_err(e.to_string()))? {
        let info = cuda.device_info(i).map_err(|e| AtseError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("index", info.index)?;
        d.set_item("name", info.name)?;
        d.set_item("compute_capability", info.compute_capability)?;
        d.set_item("total_mem_bytes", info.total_mem_bytes)?;
        d.set_item("free_mem_bytes", info.free_mem_bytes)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pyfunction]
fn dtype_size(name: &str) -> PyResult<usize> {
    DType::from_name(name).map(|d| d.size_bytes()).ok_or_else(|| PyValueError::new_err(format!("unknown dtype '{name}'")))
}

// ------------------------------------------------------------------ ATSE-NRA helpers
fn f32_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let buf = PyBuffer::<f32>::get(obj)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("array must be C-contiguous float32"));
    }
    buf.to_vec(obj.py())
}

fn u8_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let buf = PyBuffer::<u8>::get(obj)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("payload must be C-contiguous"));
    }
    buf.to_vec(obj.py())
}

fn nra_params(kind: u8, bits: u8, table: u8, group: u32, row_block: u32, lanes: u8) -> PyResult<atse_format::NraParams> {
    let k = atse_format::NraKind::from_code(kind).ok_or_else(|| PyValueError::new_err(format!("unknown NRA kind {kind}")))?;
    let p = atse_format::NraParams { kind: k, bits, table, group, row_block, lanes };
    atse_format::NraParams::decode(&p.encode()).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Reconstruct an NRA payload to f32 bytes (verification / reference; an explicit conversion).
#[pyfunction]
#[pyo3(signature = (kind, bits, table, group, row_block, shape, payload, lanes = 0))]
#[allow(clippy::too_many_arguments)]
fn nra_decode<'py>(py: Python<'py>, kind: u8, bits: u8, table: u8, group: u32, row_block: u32, shape: Vec<u64>,
                   payload: &Bound<'py, PyAny>, lanes: u8) -> PyResult<Bound<'py, PyBytes>> {
    let p = nra_params(kind, bits, table, group, row_block, lanes)?;
    let bytes = u8_buffer(payload)?;
    let v = py
        .detach(|| atse_nra::NraTensor::parse(p, &shape, &bytes).and_then(|t| t.decode_f32()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))
}

#[pymodule]
fn _atse(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<File>()?;
    m.add_class::<Writer>()?;
    m.add_class::<TensorBuffer>()?;
    m.add_class::<Engine>()?;
    m.add_class::<Seq>()?;
    m.add_function(wrap_pyfunction!(cuda_devices, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_features, m)?)?;
    m.add_function(wrap_pyfunction!(dtype_size, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_shards, m)?)?;
    m.add_function(wrap_pyfunction!(compare_model, m)?)?;
    m.add_function(wrap_pyfunction!(is_reserved_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(allocate, m)?)?;
    m.add_function(wrap_pyfunction!(system_memory, m)?)?;
    m.add_function(wrap_pyfunction!(plan_placement, m)?)?;
    m.add_function(wrap_pyfunction!(nra_decode, m)?)?;
    m.add_function(wrap_pyfunction!(mtp_time_report, m)?)?;
    m.add("FILE_TENSOR_PREFIX", "atse.file/")?;
    m.add("AtseError", m.py().get_type::<AtseError>())?;
    m.add("CorruptFileError", m.py().get_type::<CorruptFileError>())?;
    m.add("FORMAT_VERSION", (atse_format::VERSION_MAJOR, atse_format::VERSION_MINOR))?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
