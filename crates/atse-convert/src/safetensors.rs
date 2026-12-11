//! Minimal, validating SafeTensors reader (header parsing + data slicing).
//!
//! Spec: 8-byte little-endian header length N, N bytes of JSON, then the data
//! buffer. Each JSON entry: `{"dtype", "shape", "data_offsets": [start, end]}`
//! relative to the data buffer; optional `"__metadata__"`: string map.

use std::fs::File;
use std::path::{Path, PathBuf};

use atse_core::{checked_byte_size, DType};
use memmap2::Mmap;
use serde_json::Value;

use crate::error::{ConvertError, Result};

/// SafeTensors caps headers at 100 MB; so do we.
pub const MAX_HEADER: u64 = 100_000_000;

#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Offsets relative to the data buffer.
    pub start: u64,
    pub end: u64,
}

pub struct StFile {
    pub path: PathBuf,
    mmap: Mmap,
    /// The exact header JSON bytes as stored (including any padding).
    pub header_text: String,
    pub metadata: Vec<(String, String)>,
    /// Tensors sorted by data offset (sequential file order).
    pub tensors: Vec<StTensor>,
    data_start: u64,
}

pub fn dtype_from_st(s: &str) -> Option<DType> {
    Some(match s {
        "BOOL" => DType::Bool,
        "U8" => DType::U8,
        "I8" => DType::I8,
        "U16" => DType::U16,
        "I16" => DType::I16,
        "U32" => DType::U32,
        "I32" => DType::I32,
        "U64" => DType::U64,
        "I64" => DType::I64,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "F8_E4M3" => DType::F8E4M3,
        "F8_E5M2" => DType::F8E5M2,
        _ => return None,
    })
}

pub fn dtype_to_st(d: DType) -> &'static str {
    match d {
        DType::Bool => "BOOL",
        DType::U8 => "U8",
        DType::I8 => "I8",
        DType::U16 => "U16",
        DType::I16 => "I16",
        DType::U32 => "U32",
        DType::I32 => "I32",
        DType::U64 => "U64",
        DType::I64 => "I64",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::F64 => "F64",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
    }
}

impl StFile {
    pub fn open(path: &Path) -> Result<StFile> {
        let bad = |m: String| ConvertError::Source { path: path.to_path_buf(), detail: m };
        let file = File::open(path).map_err(ConvertError::io(path))?;
        let len = file.metadata().map_err(ConvertError::io(path))?.len();
        if len < 8 {
            return Err(bad("file shorter than 8 bytes".into()));
        }
        // SAFETY: read-only mapping of a source file we do not modify; the
        // user must not modify the source during conversion (same contract
        // as the `safetensors` library's mmap loader).
        let mmap = unsafe { Mmap::map(&file) }.map_err(ConvertError::io(path))?;
        let n = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        if n > MAX_HEADER || 8 + n > len {
            return Err(bad(format!("header length {n} invalid for file of {len} bytes")));
        }
        let header_text = std::str::from_utf8(&mmap[8..8 + n as usize])
            .map_err(|_| bad("header is not UTF-8".into()))?
            .to_owned();
        let v: Value = serde_json::from_str(header_text.trim_end()).map_err(|e| bad(format!("header JSON: {e}")))?;
        let obj = v.as_object().ok_or_else(|| bad("header is not a JSON object".into()))?;
        let data_start = 8 + n;
        let data_len = len - data_start;

        let mut metadata = Vec::new();
        let mut tensors = Vec::with_capacity(obj.len());
        for (name, e) in obj {
            if name == "__metadata__" {
                let m = e.as_object().ok_or_else(|| bad("__metadata__ is not an object".into()))?;
                for (k, v) in m {
                    let v = v.as_str().ok_or_else(|| bad(format!("__metadata__['{k}'] is not a string")))?;
                    metadata.push((k.clone(), v.to_owned()));
                }
                continue;
            }
            let terr = |m: &str| bad(format!("tensor '{name}': {m}"));
            let ds = e.get("dtype").and_then(Value::as_str).ok_or_else(|| terr("missing dtype"))?;
            let dtype = dtype_from_st(ds).ok_or_else(|| terr(&format!("unsupported dtype {ds} (not converted rather than guessed)")))?;
            let shape: Vec<u64> = e
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| terr("missing shape"))?
                .iter()
                .map(|d| d.as_u64().ok_or_else(|| terr("bad shape entry")))
                .collect::<Result<_>>()?;
            let offs = e.get("data_offsets").and_then(Value::as_array).ok_or_else(|| terr("missing data_offsets"))?;
            let (start, end) = match offs.as_slice() {
                [a, b] => (a.as_u64().ok_or_else(|| terr("bad offset"))?, b.as_u64().ok_or_else(|| terr("bad offset"))?),
                _ => return Err(terr("data_offsets must have 2 entries")),
            };
            let size = checked_byte_size(dtype, &shape).ok_or_else(|| terr("size overflow"))?;
            if end < start || end > data_len || end - start != size {
                return Err(terr(&format!("data_offsets [{start}, {end}) inconsistent with {ds} {shape:?} / data size {data_len}")));
            }
            tensors.push(StTensor { name: name.clone(), dtype, shape, start, end });
        }
        tensors.sort_by_key(|t| (t.start, t.end));
        for w in tensors.windows(2) {
            if w[1].start < w[0].end {
                return Err(bad(format!("tensors '{}' and '{}' overlap", w[0].name, w[1].name)));
            }
        }
        Ok(StFile { path: path.to_path_buf(), mmap, header_text, metadata, tensors, data_start })
    }

    pub fn data(&self, t: &StTensor) -> &[u8] {
        &self.mmap[(self.data_start + t.start) as usize..(self.data_start + t.end) as usize]
    }
}
