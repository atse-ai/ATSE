//! Streaming `.atse` writer.
//!
//! Tensors are written block by block as they arrive, so peak memory is one
//! block (plus the in-memory index), independent of tensor or model size.
//! Output goes to `<path>.tmp` and is atomically renamed on [`AtseWriter::finish`];
//! a writer dropped without `finish` deletes its temp file. A crash therefore
//! never leaves a half-written file under the final name.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use atse_compression::codec::{CodecPolicy, Elem, DEFAULT_ZSTD_LEVEL};
use atse_core::{checked_byte_size, DType};
use atse_format::{
    align_up, quantizable_dtype, BlockEntry, Codec, Encoding, Flags, Header, Index, QuantParams, TensorEntry,
    NraParams, VqParams, HEADER_SIZE, MAX_ALIGNMENT, VERSION_MAJOR, VERSION_MINOR,
};

use crate::error::{Result, StorageError};

/// Writer configuration.
#[derive(Debug, Clone)]
pub struct WriterOptions {
    /// Alignment of every block start, a power of two (default 4096 = page /
    /// NVMe sector friendly; minimum 16).
    pub alignment: u32,
    /// Raw bytes per block; must be a multiple of `alignment` so that the
    /// blocks of one tensor are physically contiguous (default 16 MiB).
    pub block_size: u64,
    /// Store a BLAKE3 hash per block (default true).
    pub block_hashes: bool,
    /// Lossless block codec policy (default: raw, i.e. zero-copy reads).
    pub codec: CodecPolicy,
    pub zstd_level: i32,
    /// Blocks compressed / hashed in parallel (0 = min(available cores, 8)).
    pub threads: usize,
}

impl Default for WriterOptions {
    fn default() -> Self {
        WriterOptions {
            alignment: 4096,
            block_size: 16 << 20,
            block_hashes: true,
            codec: CodecPolicy::Raw,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            threads: 0,
        }
    }
}

impl WriterOptions {
    fn check(&self) -> Result<()> {
        let a = self.alignment;
        if !(16..=MAX_ALIGNMENT).contains(&a) || !a.is_power_of_two() {
            return Err(StorageError::InvalidArgument(format!(
                "alignment {a} must be a power of two in [16, {MAX_ALIGNMENT}]"
            )));
        }
        if self.block_size == 0 || !self.block_size.is_multiple_of(a as u64) {
            return Err(StorageError::InvalidArgument(format!(
                "block_size {} must be a non-zero multiple of alignment {a}",
                self.block_size
            )));
        }
        if usize::try_from(self.block_size).is_err() {
            return Err(StorageError::InvalidArgument("block_size exceeds address space".into()));
        }
        Ok(())
    }
}

pub struct AtseWriter {
    out: Option<BufWriter<File>>,
    final_path: PathBuf,
    tmp_path: PathBuf,
    opts: WriterOptions,
    data_offset: u64,
    pos: u64,
    index: Index,
    names: HashSet<String>,
    meta_keys: HashSet<String>,
    poisoned: bool,
    /// Lowest format minor version able to read what was written so far.
    required_minor: u16,
}

/// One block after compression / hashing, ready to be written.
struct Encoded {
    codec: Codec,
    raw_size: u64,
    stored: Option<Vec<u8>>, // None = store the raw buffer
    hash: Option<[u8; 32]>,
}

impl AtseWriter {
    pub fn create(path: impl AsRef<Path>, opts: WriterOptions) -> Result<Self> {
        opts.check()?;
        let final_path = path.as_ref().to_path_buf();
        let mut tmp = final_path.clone().into_os_string();
        tmp.push(".tmp");
        let tmp_path = PathBuf::from(tmp);
        let file = File::create(&tmp_path).map_err(StorageError::io(&tmp_path))?;
        let mut out = BufWriter::with_capacity(1 << 20, file);

        let data_offset = align_up(HEADER_SIZE as u64, opts.alignment as u64).expect("small");
        // Placeholder header + padding; the real header is written by finish().
        out.write_all(&vec![0u8; data_offset as usize]).map_err(StorageError::io(&tmp_path))?;

        Ok(AtseWriter {
            out: Some(out),
            final_path,
            tmp_path,
            opts,
            data_offset,
            pos: data_offset,
            index: Index::default(),
            names: HashSet::new(),
            meta_keys: HashSet::new(),
            poisoned: false,
            required_minor: 0,
        })
    }

    /// Add a metadata entry. Keys must be unique.
    pub fn add_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) -> Result<()> {
        let key = key.into();
        if !self.meta_keys.insert(key.clone()) {
            return Err(StorageError::InvalidArgument(format!("duplicate metadata key '{key}'")));
        }
        self.index.metadata.push((key, value.into()));
        Ok(())
    }

    /// Add a tensor from an in-memory little-endian byte buffer.
    pub fn add_tensor(&mut self, name: &str, dtype: DType, shape: &[u64], data: &[u8]) -> Result<()> {
        let expected = self.check_tensor(name, dtype, shape)?;
        if data.len() as u64 != expected {
            return Err(StorageError::InvalidArgument(format!(
                "tensor '{name}': {} bytes given, {expected} expected for {dtype} {shape:?}",
                data.len()
            )));
        }
        let mut r = data;
        self.add_tensor_from_reader(name, dtype, shape, &mut r)
    }

    /// Add a tensor by streaming exactly `numel * dtype.size()` bytes from
    /// `reader`. At most `threads` blocks are buffered at a time.
    pub fn add_tensor_from_reader(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        reader: &mut dyn Read,
    ) -> Result<()> {
        let raw_size = self.check_tensor(name, dtype, shape)?;
        self.write_tensor(name, dtype, shape, Encoding::Dense, Vec::new(), raw_size, Elem::for_dtype(dtype), reader)
    }

    /// Add a tensor stored with a quantized encoding. `dtype` is the logical
    /// (reconstruction) dtype; `payload` must match `params.layout(shape)`.
    pub fn add_quantized_tensor(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        params: QuantParams,
        payload: &[u8],
    ) -> Result<()> {
        self.check_tensor(name, dtype, shape)?;
        if !quantizable_dtype(dtype) {
            return Err(StorageError::InvalidArgument(format!("tensor '{name}': {dtype} cannot be a quantized logical dtype")));
        }
        let layout = params.layout(shape).map_err(|e| StorageError::InvalidArgument(format!("tensor '{name}': {e}")))?;
        if payload.len() as u64 != layout.total {
            return Err(StorageError::InvalidArgument(format!(
                "tensor '{name}': payload {} bytes, layout needs {}",
                payload.len(),
                layout.total
            )));
        }
        self.required_minor = self.required_minor.max(1);
        let mut r = payload;
        self.write_tensor(name, dtype, shape, Encoding::Quant, params.encode(), layout.total, Elem::BYTES, &mut r)
    }

    /// Add a tensor stored as a vector codebook (FORMAT_SPEC §4.5.3, lossy).
    /// `dtype` is the logical dtype; `payload` = indices, scales, codebook.
    pub fn add_vq_tensor(&mut self, name: &str, dtype: DType, shape: &[u64], params: VqParams, payload: &[u8]) -> Result<()> {
        self.check_tensor(name, dtype, shape)?;
        if !quantizable_dtype(dtype) {
            return Err(StorageError::InvalidArgument(format!("tensor '{name}': {dtype} cannot be a VQ logical dtype")));
        }
        let layout = params.layout(shape).map_err(|e| StorageError::InvalidArgument(format!("tensor '{name}': {e}")))?;
        if payload.len() as u64 != layout.total {
            return Err(StorageError::InvalidArgument(format!(
                "tensor '{name}': payload {} bytes, layout needs {}",
                payload.len(),
                layout.total
            )));
        }
        // Validate indices against the codebook size before publishing anything.
        let k = params.codebook_size();
        let idx = &payload[..layout.index_bytes as usize];
        let bad = if params.index_width() == 1 {
            idx.iter().any(|&i| i as usize >= k)
        } else {
            idx.as_chunks::<2>().0.iter().any(|c| u16::from_le_bytes(*c) as usize >= k)
        };
        if bad {
            return Err(StorageError::InvalidArgument(format!("tensor '{name}': VQ index exceeds codebook size {k}")));
        }
        self.required_minor = self.required_minor.max(2);
        let mut r = payload;
        self.write_tensor(name, dtype, shape, Encoding::Vq, params.encode(), layout.total, Elem::BYTES, &mut r)
    }

    /// Add an ATSE-NRA tensor (docs/formats/NRA_BINARY_FORMAT.md, research draft v0.1, lossy).
    /// The payload is fully parsed and validated (ECSQ streams decoded) before
    /// anything is written; files using it require format minor version 3.
    pub fn add_nra_tensor(&mut self, name: &str, dtype: DType, shape: &[u64], params: NraParams, payload: &[u8]) -> Result<()> {
        self.check_tensor(name, dtype, shape)?;
        if !quantizable_dtype(dtype) {
            return Err(StorageError::InvalidArgument(format!("tensor '{name}': {dtype} cannot be an NRA logical dtype")));
        }
        let t = atse_nra::NraTensor::parse(params, shape, payload)
            .and_then(|t| t.validate_streams().map(|_| t))
            .map_err(|e| StorageError::InvalidArgument(format!("tensor '{name}': {e}")))?;
        drop(t);
        self.required_minor = self.required_minor.max(3);
        let mut r = payload;
        self.write_tensor(name, dtype, shape, Encoding::Nra, params.encode(), payload.len() as u64, Elem::BYTES, &mut r)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_tensor(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        encoding: Encoding,
        encoding_params: Vec<u8>,
        raw_size: u64,
        elem: Elem,
        reader: &mut dyn Read,
    ) -> Result<()> {
        // Any failure from here on may leave partial bytes in the file.
        self.poisoned = true;
        let block_size = self.opts.block_size;
        let align = self.opts.alignment as u64;
        let threads = match self.opts.threads {
            0 => atse_compression::default_threads().min(8),
            n => n,
        };
        let mut blocks = Vec::with_capacity(raw_size.div_ceil(block_size) as usize);
        let mut remaining = raw_size;
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        while remaining > 0 {
            // Read a batch of blocks.
            bufs.clear();
            while bufs.len() < threads && remaining > 0 {
                let n = remaining.min(block_size) as usize;
                let mut b = vec![0u8; n];
                reader.read_exact(&mut b).map_err(|e| {
                    StorageError::InvalidArgument(format!("tensor '{name}': failed reading source data: {e}"))
                })?;
                remaining -= n as u64;
                bufs.push(b);
            }
            // Compress + hash in parallel.
            let policy = self.opts.codec;
            let level = self.opts.zstd_level;
            let hashes = self.opts.block_hashes;
            let encoded: Vec<std::result::Result<Encoded, String>> = std::thread::scope(|s| {
                let handles: Vec<_> = bufs
                    .iter()
                    .map(|raw| {
                        s.spawn(move || {
                            let (codec, stored) = policy.apply(raw, elem, level).map_err(|e| e.to_string())?;
                            let bytes = stored.as_deref().unwrap_or(raw);
                            let hash = hashes.then(|| *blake3::hash(bytes).as_bytes());
                            Ok(Encoded { codec, raw_size: raw.len() as u64, stored, hash })
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("compression worker panicked")).collect()
            });
            // Write in order.
            for (raw, enc) in bufs.iter().zip(encoded) {
                let enc = enc.map_err(|e| StorageError::InvalidArgument(format!("tensor '{name}': {e}")))?;
                self.required_minor = self.required_minor.max(match enc.codec {
                    Codec::Raw => 0,
                    Codec::ExpRans => 2,
                    _ => 1,
                });
                self.pad_to(align)?;
                let offset = self.pos;
                let bytes = enc.stored.as_deref().unwrap_or(raw);
                let out = self.out.as_mut().expect("open");
                out.write_all(bytes).map_err(StorageError::io(&self.tmp_path))?;
                self.pos += bytes.len() as u64;
                blocks.push(BlockEntry {
                    offset,
                    stored_size: bytes.len() as u64,
                    raw_size: enc.raw_size,
                    codec: enc.codec,
                    hash: enc.hash,
                });
            }
        }
        self.names.insert(name.to_owned());
        self.index.tensors.push(TensorEntry {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
            encoding,
            encoding_params,
            raw_size,
            block_size,
            blocks,
        });
        self.poisoned = false;
        Ok(())
    }

    /// Write the index and header, fsync, and atomically move the file into place.
    pub fn finish(mut self) -> Result<PathBuf> {
        if self.poisoned {
            return Err(StorageError::WriterPoisoned);
        }
        let flags = Flags(if self.opts.block_hashes { Flags::BLOCK_HASHES } else { 0 });
        let index_bytes = self
            .index
            .encode(flags.block_hashes())
            .map_err(|source| StorageError::Format { path: self.final_path.clone(), source })?;
        self.pad_to(8)?;
        let index_offset = self.pos;
        let header = Header {
            version_major: VERSION_MAJOR,
            // Files using only v1.0 features stay readable by v1.0 readers.
            version_minor: self.required_minor.min(VERSION_MINOR),
            flags,
            alignment: self.opts.alignment,
            data_offset: self.data_offset,
            data_size: index_offset - self.data_offset,
            index_offset,
            index_size: index_bytes.len() as u64,
            index_hash: *blake3::hash(&index_bytes).as_bytes(),
        };
        let tmp = self.tmp_path.clone();
        let mut out = self.out.take().expect("open");
        let res = (|| -> std::io::Result<()> {
            out.write_all(&index_bytes)?;
            out.seek(SeekFrom::Start(0))?;
            out.write_all(&header.encode())?;
            let file = out.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, &self.final_path)
        })();
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp);
            return Err(StorageError::Io { path: self.final_path.clone(), source: e });
        }
        Ok(self.final_path.clone())
    }

    fn check_tensor(&self, name: &str, dtype: DType, shape: &[u64]) -> Result<u64> {
        if self.poisoned {
            return Err(StorageError::WriterPoisoned);
        }
        if name.is_empty() || name.len() > atse_format::MAX_NAME_LEN {
            return Err(StorageError::InvalidArgument(format!("invalid tensor name length {}", name.len())));
        }
        if shape.len() > u8::MAX as usize {
            return Err(StorageError::InvalidArgument(format!("tensor '{name}': rank > 255")));
        }
        if self.names.contains(name) {
            return Err(StorageError::InvalidArgument(format!("duplicate tensor name '{name}'")));
        }
        checked_byte_size(dtype, shape)
            .ok_or_else(|| StorageError::InvalidArgument(format!("tensor '{name}': size overflows")))
    }

    fn pad_to(&mut self, align: u64) -> Result<()> {
        let target = align_up(self.pos, align)
            .ok_or_else(|| StorageError::InvalidArgument("file offset overflow".into()))?;
        let pad = (target - self.pos) as usize;
        if pad > 0 {
            const ZEROS: [u8; 4096] = [0; 4096];
            let out = self.out.as_mut().expect("open");
            let mut left = pad;
            while left > 0 {
                let k = left.min(ZEROS.len());
                out.write_all(&ZEROS[..k]).map_err(StorageError::io(&self.tmp_path))?;
                left -= k;
            }
            self.pos = target;
        }
        Ok(())
    }
}

impl Drop for AtseWriter {
    fn drop(&mut self) {
        // Not finished: discard the temp file.
        if let Some(out) = self.out.take() {
            drop(out);
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}
