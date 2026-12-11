//! Memory-mapped `.atse` reader with random access and partial reads.
//!
//! Opening a file reads and validates only the header and index; tensor data
//! is paged in by the OS on first touch. Reads of raw (uncompressed),
//! physically contiguous tensors return borrowed slices of the mapping:
//! no copy is made.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use atse_compression::codec::Elem;
use atse_format::{validate, Codec, Encoding, Header, Index, QuantParams, TensorEntry, VqParams, HEADER_SIZE};
use memmap2::Mmap;

use crate::error::{Result, StorageError};

pub struct AtseFile {
    path: PathBuf,
    mmap: Mmap,
    header: Header,
    index: Index,
    by_name: HashMap<String, usize>,
}

/// Outcome of a full integrity check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// False if the file was written without block hashes; then only
    /// structure and the index hash were verified.
    pub hashes_present: bool,
    pub tensors_checked: usize,
    pub blocks_checked: usize,
    pub bytes_checked: u64,
    /// `(tensor name, block index)` of every block whose hash did not match.
    pub failures: Vec<(String, usize)>,
}

impl VerifyReport {
    pub fn is_ok(&self) -> bool {
        self.failures.is_empty()
    }
}

impl AtseFile {
    /// Open, map, and structurally validate a file. Verifies the header CRC and
    /// the index BLAKE3 hash; does **not** hash tensor data (see [`Self::verify`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(StorageError::io(&path))?;
        let len = file.metadata().map_err(StorageError::io(&path))?.len();
        let fmt_err = |p: &Path| {
            let p = p.to_path_buf();
            move |source| StorageError::Format { path: p, source }
        };

        if len < HEADER_SIZE as u64 {
            // Too short to map meaningfully; decode what exists for a precise error.
            let mut buf = Vec::new();
            file.read_to_end(&mut buf).map_err(StorageError::io(&path))?;
            Header::decode(&buf).map_err(fmt_err(&path))?;
            unreachable!("Header::decode accepts only >= HEADER_SIZE bytes");
        }
        if usize::try_from(len).is_err() {
            return Err(StorageError::Unsupported("file larger than address space".into()));
        }

        let mmap = map_file(&file, &path)?;
        let header = Header::decode(&mmap).map_err(fmt_err(&path))?;

        let index_range = header
            .index_offset
            .checked_add(header.index_size)
            .filter(|&end| end <= len)
            .map(|end| header.index_offset as usize..end as usize)
            .ok_or_else(|| StorageError::Format {
                path: path.clone(),
                source: atse_format::FormatError::Truncated { what: "index region" },
            })?;
        let index_bytes = &mmap[index_range];
        if blake3::hash(index_bytes).as_bytes() != &header.index_hash {
            return Err(StorageError::IndexHashMismatch { path });
        }
        let index = Index::decode(index_bytes, header.flags.block_hashes()).map_err(fmt_err(&path))?;
        validate(&header, &index, len).map_err(fmt_err(&path))?;

        let by_name = index.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(AtseFile { path, mmap, header, index, by_name })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn metadata(&self) -> &[(String, String)] {
        &self.index.metadata
    }

    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        self.index.metadata_value(key)
    }

    /// Tensors in file order.
    pub fn tensors(&self) -> &[TensorEntry] {
        &self.index.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.by_name.get(name).map(|&i| &self.index.tensors[i])
    }

    fn get(&self, name: &str) -> Result<&TensorEntry> {
        self.tensor(name).ok_or_else(|| StorageError::TensorNotFound(name.to_owned()))
    }

    /// Stored (on-disk) bytes of one block, borrowed from the mapping.
    pub fn block_stored_bytes(&self, name: &str, block: usize) -> Result<&[u8]> {
        let t = self.get(name)?;
        let b = t.blocks.get(block).ok_or_else(|| {
            StorageError::InvalidArgument(format!("tensor '{name}' has {} blocks, asked for {block}", t.blocks.len()))
        })?;
        Ok(self.slice(b.offset, b.stored_size))
    }

    /// If the whole tensor is raw and physically contiguous, its bytes as one
    /// borrowed slice.
    fn contiguous_raw(&self, t: &TensorEntry) -> Option<&[u8]> {
        let first = t.blocks.first();
        let mut expect = first.map(|b| b.offset)?;
        for b in &t.blocks {
            if b.codec != Codec::Raw || b.offset != expect {
                return None;
            }
            expect += b.stored_size;
        }
        Some(self.slice(first.unwrap().offset, t.raw_size))
    }

    /// Entire tensor contents. Zero-copy (`Cow::Borrowed`) when possible.
    pub fn tensor_data(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let t = self.get(name)?;
        self.read_range(name, 0, t.raw_size)
    }

    /// Bytes `[offset, offset + len)` of a tensor's raw representation,
    /// touching only the blocks that overlap the range. Zero-copy when the
    /// range lies in raw contiguous storage.
    pub fn read_range(&self, name: &str, offset: u64, len: u64) -> Result<Cow<'_, [u8]>> {
        let t = self.get(name)?;
        check_range(t, offset, len)?;
        if len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        if let Some(all) = self.contiguous_raw(t) {
            return Ok(Cow::Borrowed(&all[offset as usize..(offset + len) as usize]));
        }
        let n = usize::try_from(len).map_err(|_| StorageError::Unsupported("range exceeds address space".into()))?;
        let mut out = vec![0u8; n];
        self.read_into(name, offset, &mut out)?;
        Ok(Cow::Owned(out))
    }

    /// Copy bytes `[offset, offset + dst.len())` of a tensor's raw stream into
    /// `dst`, decoding only the blocks that overlap the range (in parallel
    /// when several compressed blocks are involved).
    pub fn read_into(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        let t = self.get(name)?;
        check_range(t, offset, dst.len() as u64)?;
        // Split the destination into per-block pieces.
        let mut pieces: Vec<(usize, u64, &mut [u8])> = Vec::new();
        let mut rest = dst;
        let mut pos = offset;
        while !rest.is_empty() {
            let bi = (pos / t.block_size) as usize;
            let in_block = pos % t.block_size;
            let take = ((t.blocks[bi].raw_size - in_block) as usize).min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            pieces.push((bi, in_block, head));
            rest = tail;
            pos += take as u64;
        }
        let compressed = pieces.iter().filter(|(bi, ..)| t.blocks[*bi].codec != Codec::Raw).count();
        if compressed <= 1 {
            for (bi, off, d) in pieces {
                self.decode_piece(t, bi, off, d)?;
            }
            return Ok(());
        }
        let threads = atse_compression::default_threads().min(pieces.len());
        let per = pieces.len().div_ceil(threads);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut it = pieces.into_iter();
            loop {
                let chunk: Vec<_> = it.by_ref().take(per).collect();
                if chunk.is_empty() {
                    break;
                }
                handles.push(s.spawn(move || chunk.into_iter().try_for_each(|(bi, off, d)| self.decode_piece(t, bi, off, d))));
            }
            handles.into_iter().try_for_each(|h| h.join().expect("decode worker panicked"))
        })
    }

    fn decode_piece(&self, t: &TensorEntry, bi: usize, in_block: u64, dst: &mut [u8]) -> Result<()> {
        let b = &t.blocks[bi];
        let stored = self.slice(b.offset, b.stored_size);
        if b.codec == Codec::Raw {
            dst.copy_from_slice(&stored[in_block as usize..in_block as usize + dst.len()]);
            return Ok(());
        }
        let elem = if t.encoding == Encoding::Dense { Elem::for_dtype(t.dtype) } else { Elem::BYTES };
        let corrupt = |e: atse_compression::CompressionError| StorageError::CorruptBlock {
            tensor: t.name.clone(),
            block: bi,
            detail: e.to_string(),
        };
        if in_block == 0 && dst.len() as u64 == b.raw_size {
            return atse_compression::codec::decompress_into(b.codec, stored, elem, dst).map_err(corrupt);
        }
        let mut tmp = vec![0u8; b.raw_size as usize];
        atse_compression::codec::decompress_into(b.codec, stored, elem, &mut tmp).map_err(corrupt)?;
        dst.copy_from_slice(&tmp[in_block as usize..in_block as usize + dst.len()]);
        Ok(())
    }

    /// Tensor contents in its *logical* dense representation: identical to
    /// [`Self::tensor_data`] for dense tensors, dequantized (lossy
    /// reconstruction) for quantized ones.
    pub fn dense_data(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let t = self.get(name)?;
        match t.encoding {
            Encoding::Dense => self.tensor_data(name),
            Encoding::Quant => {
                let params = QuantParams::decode(&t.encoding_params)
                    .map_err(|source| StorageError::Format { path: self.path.clone(), source })?;
                let payload = self.tensor_data(name)?;
                atse_compression::quant::dequantize(t.dtype, &t.shape, params, &payload)
                    .map(Cow::Owned)
                    .map_err(|e| StorageError::CorruptBlock { tensor: name.to_owned(), block: 0, detail: e.to_string() })
            }
            Encoding::Vq => {
                let params = VqParams::decode(&t.encoding_params)
                    .map_err(|source| StorageError::Format { path: self.path.clone(), source })?;
                let payload = self.tensor_data(name)?;
                atse_compression::vq::dequantize(t.dtype, &t.shape, params, &payload)
                    .map(Cow::Owned)
                    .map_err(|e| StorageError::CorruptBlock { tensor: name.to_owned(), block: 0, detail: e.to_string() })
            }
            Encoding::Nra => {
                let params = atse_format::NraParams::decode(&t.encoding_params)
                    .map_err(|source| StorageError::Format { path: self.path.clone(), source })?;
                let payload = self.tensor_data(name)?;
                atse_nra::decode_dense(t.dtype, &t.shape, params, &payload)
                    .map(Cow::Owned)
                    .map_err(|e| StorageError::CorruptBlock { tensor: name.to_owned(), block: 0, detail: e.to_string() })
            }
        }
    }

    /// Hash every block and compare with the stored hashes.
    pub fn verify(&self) -> VerifyReport {
        let mut rep = VerifyReport { hashes_present: self.header.flags.block_hashes(), ..Default::default() };
        for t in &self.index.tensors {
            self.verify_entry(t, &mut rep);
        }
        rep
    }

    /// Verify a single tensor's blocks.
    pub fn verify_tensor(&self, name: &str) -> Result<VerifyReport> {
        let t = self.get(name)?;
        let mut rep = VerifyReport { hashes_present: self.header.flags.block_hashes(), ..Default::default() };
        self.verify_entry(t, &mut rep);
        Ok(rep)
    }

    fn verify_entry(&self, t: &TensorEntry, rep: &mut VerifyReport) {
        rep.tensors_checked += 1;
        if !rep.hashes_present {
            return;
        }
        for (i, b) in t.blocks.iter().enumerate() {
            let data = self.slice(b.offset, b.stored_size);
            if b.hash.as_ref() != Some(blake3::hash(data).as_bytes()) {
                rep.failures.push((t.name.clone(), i));
            }
            rep.blocks_checked += 1;
            rep.bytes_checked += b.stored_size;
        }
    }

    /// Slice of the mapping. Offsets were bounds-checked by `validate`; the
    /// indexing below panics rather than reading out of bounds if that
    /// invariant were ever broken.
    fn slice(&self, offset: u64, len: u64) -> &[u8] {
        &self.mmap[offset as usize..(offset + len) as usize]
    }
}

fn check_range(t: &TensorEntry, offset: u64, len: u64) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= t.raw_size => Ok(()),
        _ => Err(StorageError::OutOfRange { name: t.name.clone(), offset, len, size: t.raw_size }),
    }
}

/// The single `unsafe` boundary of the storage engine.
///
/// SAFETY: `Mmap::map` is unsafe because the mapping aliases a file that
/// another process could modify or truncate while mapped, which would make the
/// returned `&[u8]` change underneath safe code (UB) or fault. ATSE treats
/// `.atse` files as immutable once written (the writer only ever creates new
/// files via atomic rename and never modifies a published file), and opens the
/// mapping read-only. On Windows the OS additionally refuses to truncate a
/// file with an active mapping. External modification of an open `.atse`
/// file is unsupported and documented as such in FORMAT_SPEC.md §7.
fn map_file(file: &File, path: &Path) -> Result<Mmap> {
    unsafe { Mmap::map(file) }.map_err(StorageError::io(path))
}
