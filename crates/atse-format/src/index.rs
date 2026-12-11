//! Global index: metadata + tensor table + block table (FORMAT_SPEC.md §3–4).

use atse_core::DType;

use crate::error::{FormatError, Result};
use crate::wire::{Reader, WriteLe};

pub const INDEX_MAGIC: [u8; 4] = *b"ATIX";
pub const MAX_NAME_LEN: usize = 64 * 1024;
pub const MAX_METADATA_KEY_LEN: usize = 64 * 1024;
pub const MAX_METADATA_VALUE_LEN: usize = 256 * 1024 * 1024;
pub const BLOCK_RECORD_SIZE: usize = 32;
pub const BLOCK_HASH_SIZE: usize = 32;

/// Byte-level codec applied to an individual stored block.
/// Codes are part of the on-disk format and must never be reassigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Codec {
    /// Stored bytes are exactly the raw bytes.
    Raw = 0,
    /// Zstandard frame of the raw bytes.
    Zstd = 1,
    /// LZ4 block (size-prepended, `lz4_flex` compatible) of the raw bytes.
    Lz4 = 2,
    /// Byte-plane shuffle by the tensor's element size, then Zstandard.
    /// Groups byte *k* of every element together, so the (highly redundant)
    /// sign/exponent bytes of floats compress well. Dense tensors only.
    ShuffleZstd = 3,
    /// ATSE-NF Exact (v1.2): the float exponent field is rANS-coded, sign and
    /// mantissa stored raw (docs/formats/NF_FORMAT_SPEC.md). Dense f16 /
    /// bf16 / f32 tensors only.
    ExpRans = 4,
}

impl Codec {
    pub fn from_code(code: u8) -> Result<Codec> {
        match code {
            0 => Ok(Codec::Raw),
            1 => Ok(Codec::Zstd),
            2 => Ok(Codec::Lz4),
            3 => Ok(Codec::ShuffleZstd),
            4 => Ok(Codec::ExpRans),
            _ => Err(FormatError::UnknownCode { what: "block codec", code }),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Codec::Raw => "raw",
            Codec::Zstd => "zstd",
            Codec::Lz4 => "lz4",
            Codec::ShuffleZstd => "shuffle-zstd",
            Codec::ExpRans => "exp-rans",
        }
    }
}

/// How a tensor's logical elements are represented in its raw byte stream.
/// Codes are part of the on-disk format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Encoding {
    /// Dense row-major elements of the tensor's dtype, little-endian.
    Dense = 0,
    /// Group-wise affine quantization (INT8 / INT4). `dtype` is the logical
    /// (reconstruction) dtype; `encoding_params` holds a
    /// [`crate::QuantParams`]; the payload layout is [`crate::QuantLayout`].
    /// Lossy.
    Quant = 1,
    /// Vector codebook with per-group scales (v1.2, lossy). `dtype` is the
    /// logical dtype; `encoding_params` holds a [`crate::VqParams`].
    Vq = 2,
    /// ATSE-NRA representation (docs/formats/NRA_BINARY_FORMAT.md, research draft v0.1, lossy).
    /// `encoding_params` holds a [`crate::NraParams`].
    Nra = 3,
}

impl Encoding {
    pub fn from_code(code: u8) -> Result<Encoding> {
        match code {
            0 => Ok(Encoding::Dense),
            1 => Ok(Encoding::Quant),
            2 => Ok(Encoding::Vq),
            3 => Ok(Encoding::Nra),
            _ => Err(FormatError::UnknownCode { what: "tensor encoding", code }),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Encoding::Dense => "dense",
            Encoding::Quant => "quant",
            Encoding::Vq => "vq",
            Encoding::Nra => "nra",
        }
    }
}

/// One physical storage block of a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockEntry {
    /// Absolute file offset of the stored bytes.
    pub offset: u64,
    /// Number of bytes stored on disk.
    pub stored_size: u64,
    /// Number of raw (decoded) bytes this block contributes to the tensor.
    pub raw_size: u64,
    pub codec: Codec,
    /// BLAKE3 of the stored bytes; present iff the header has `BLOCK_HASHES`.
    pub hash: Option<[u8; 32]>,
}

/// A logical tensor and its physical block layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub encoding: Encoding,
    /// Opaque, encoding-specific parameters (empty for `Dense`).
    pub encoding_params: Vec<u8>,
    /// Total raw byte length of the tensor (sum of block `raw_size`).
    pub raw_size: u64,
    /// Nominal raw bytes per block. Every block but the last has exactly this
    /// many raw bytes; the last has the remainder.
    pub block_size: u64,
    pub blocks: Vec<BlockEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Index {
    /// Ordered key/value metadata. Keys are unique. Values are UTF-8 (JSON
    /// by convention for structured values, see FORMAT_SPEC.md §3.1).
    pub metadata: Vec<(String, String)>,
    pub tensors: Vec<TensorEntry>,
}

impl Index {
    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// Serialize. `block_hashes` must match the header flag; every block must
    /// then carry (or lack) a hash accordingly.
    pub fn encode(&self, block_hashes: bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&INDEX_MAGIC);
        out.put_u32(self.metadata.len() as u32);
        for (k, v) in &self.metadata {
            if k.len() > MAX_METADATA_KEY_LEN || v.len() > MAX_METADATA_VALUE_LEN {
                return Err(FormatError::invalid("metadata", format!("entry '{k}' too large")));
            }
            out.put_str(k);
            out.put_str(v);
        }
        out.put_u32(self.tensors.len() as u32);
        for t in &self.tensors {
            let entry = encode_tensor(t, block_hashes)?;
            out.put_u32(entry.len() as u32);
            out.extend_from_slice(&entry);
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8], block_hashes: bool) -> Result<Index> {
        let mut r = Reader::new(buf);
        if r.array::<4>("index magic")? != INDEX_MAGIC {
            return Err(FormatError::invalid("index", "bad index magic"));
        }
        let n_meta = r.u32("metadata count")?;
        let n_meta = r.check_count(n_meta as u64, 8, "metadata count")?;
        let mut metadata = Vec::with_capacity(n_meta);
        for _ in 0..n_meta {
            let k = r.string(MAX_METADATA_KEY_LEN, "metadata key")?;
            let v = r.string(MAX_METADATA_VALUE_LEN, "metadata value")?;
            metadata.push((k, v));
        }
        let n_tensors = r.u32("tensor count")?;
        let n_tensors = r.check_count(n_tensors as u64, 4, "tensor count")?;
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let len = r.u32("tensor entry length")? as usize;
            let entry = r.bytes(len, "tensor entry")?;
            tensors.push(decode_tensor(entry, block_hashes)?);
        }
        if r.remaining() != 0 {
            return Err(FormatError::invalid("index", format!("{} trailing bytes", r.remaining())));
        }
        Ok(Index { metadata, tensors })
    }
}

fn encode_tensor(t: &TensorEntry, block_hashes: bool) -> Result<Vec<u8>> {
    if t.name.len() > MAX_NAME_LEN {
        return Err(FormatError::tensor(&t.name, "name too long"));
    }
    if t.shape.len() > u8::MAX as usize {
        return Err(FormatError::tensor(&t.name, "rank > 255"));
    }
    if t.blocks.len() > u32::MAX as usize || t.encoding_params.len() > u32::MAX as usize {
        return Err(FormatError::tensor(&t.name, "too many blocks or params"));
    }
    let mut e = Vec::with_capacity(64 + t.shape.len() * 8 + t.blocks.len() * 64);
    e.put_str(&t.name);
    e.put_u8(t.dtype.code());
    e.put_u8(t.encoding as u8);
    e.put_u8(t.shape.len() as u8);
    e.put_u8(0); // reserved
    for &d in &t.shape {
        e.put_u64(d);
    }
    e.put_u64(t.raw_size);
    e.put_u64(t.block_size);
    e.put_u32(t.encoding_params.len() as u32);
    e.extend_from_slice(&t.encoding_params);
    e.put_u32(t.blocks.len() as u32);
    for b in &t.blocks {
        e.put_u64(b.offset);
        e.put_u64(b.stored_size);
        e.put_u64(b.raw_size);
        e.put_u8(b.codec as u8);
        e.extend_from_slice(&[0u8; 7]);
        match (block_hashes, &b.hash) {
            (true, Some(h)) => e.extend_from_slice(h),
            (false, None) => {}
            _ => return Err(FormatError::tensor(&t.name, "block hash presence does not match BLOCK_HASHES flag")),
        }
    }
    Ok(e)
}

fn decode_tensor(buf: &[u8], block_hashes: bool) -> Result<TensorEntry> {
    let mut r = Reader::new(buf);
    let name = r.string(MAX_NAME_LEN, "tensor name")?;
    let dtype_code = r.u8("dtype")?;
    let dtype = DType::from_code(dtype_code).ok_or(FormatError::UnknownCode { what: "dtype", code: dtype_code })?;
    let encoding = Encoding::from_code(r.u8("encoding")?)?;
    let rank = r.u8("rank")? as usize;
    let _reserved = r.u8("reserved")?;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        shape.push(r.u64("shape")?);
    }
    let raw_size = r.u64("raw size")?;
    let block_size = r.u64("block size")?;
    let n_params = r.u32("encoding params length")? as usize;
    let encoding_params = r.bytes(n_params, "encoding params")?.to_vec();
    let n_blocks = r.u32("block count")?;
    let rec = BLOCK_RECORD_SIZE + if block_hashes { BLOCK_HASH_SIZE } else { 0 };
    let n_blocks = r.check_count(n_blocks as u64, rec, "block count")?;
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let offset = r.u64("block offset")?;
        let stored_size = r.u64("block stored size")?;
        let block_raw = r.u64("block raw size")?;
        let codec = Codec::from_code(r.u8("block codec")?)?;
        r.bytes(7, "block reserved")?;
        let hash = if block_hashes { Some(r.array::<32>("block hash")?) } else { None };
        blocks.push(BlockEntry { offset, stored_size, raw_size: block_raw, codec, hash });
    }
    // Any remaining bytes in the entry are a forward-compatible extension
    // area written by newer minor versions; they are ignored.
    Ok(TensorEntry { name, dtype, shape, encoding, encoding_params, raw_size, block_size, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn sample(hashes: bool) -> Index {
        let h = |x: u8| if hashes { Some([x; 32]) } else { None };
        Index {
            metadata: vec![("atse.source".into(), "test".into()), ("config".into(), "{\"a\":1}".into())],
            tensors: vec![
                TensorEntry {
                    name: "w".into(),
                    dtype: DType::BF16,
                    shape: vec![4, 8],
                    encoding: Encoding::Dense,
                    encoding_params: vec![],
                    raw_size: 64,
                    block_size: 32,
                    blocks: vec![
                        BlockEntry { offset: 128, stored_size: 32, raw_size: 32, codec: Codec::Raw, hash: h(1) },
                        BlockEntry { offset: 160, stored_size: 32, raw_size: 32, codec: Codec::Raw, hash: h(2) },
                    ],
                },
                TensorEntry {
                    name: "scalar".into(),
                    dtype: DType::F32,
                    shape: vec![],
                    encoding: Encoding::Dense,
                    encoding_params: vec![],
                    raw_size: 4,
                    block_size: 32,
                    blocks: vec![BlockEntry { offset: 192, stored_size: 4, raw_size: 4, codec: Codec::Raw, hash: h(3) }],
                },
            ],
        }
    }

    #[test]
    fn roundtrip_with_and_without_hashes() {
        for hashes in [false, true] {
            let idx = sample(hashes);
            let bytes = idx.encode(hashes).unwrap();
            assert_eq!(Index::decode(&bytes, hashes).unwrap(), idx);
        }
    }

    #[test]
    fn hash_flag_mismatch_is_rejected() {
        assert!(sample(true).encode(false).is_err());
        assert!(sample(false).encode(true).is_err());
    }

    #[test]
    fn every_truncation_is_rejected() {
        let bytes = sample(true).encode(true).unwrap();
        for len in 0..bytes.len() {
            assert!(Index::decode(&bytes[..len], true).is_err(), "truncation at {len} accepted");
        }
    }

    #[test]
    fn forged_counts_do_not_allocate() {
        let mut bytes = INDEX_MAGIC.to_vec();
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(Index::decode(&bytes, false), Err(FormatError::Invalid { .. })));
    }

    #[test]
    fn unknown_codes_rejected() {
        let mut bytes = sample(false).encode(false).unwrap();
        // Locate dtype byte of the first tensor: magic(4) + meta + count + entry_len + name.
        let pos = bytes.windows(1 + 4).position(|w| w == [b'w', DType::BF16.code(), 0, 2, 0]).unwrap();
        bytes[pos + 1] = 250;
        assert_eq!(Index::decode(&bytes, false), Err(FormatError::UnknownCode { what: "dtype", code: 250 }));
    }
}
