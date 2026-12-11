//! Structural validation of a decoded header + index against a file length
//! (FORMAT_SPEC.md §6). This does **not** hash data; that is done by the
//! storage layer's `verify`.

use std::collections::HashSet;

use atse_core::checked_byte_size;

use crate::error::{FormatError, Result};
use crate::header::{Header, HEADER_SIZE};
use crate::index::{Codec, Encoding, Index, TensorEntry};
use crate::quant::{quantizable_dtype, QuantParams};
use crate::nra::NraParams;
use crate::vq::VqParams;

/// Validate everything that can be checked without reading tensor data.
///
/// After this returns `Ok`, every block lies inside the data region, is
/// aligned, does not overlap any other block, and the block layout of every
/// tensor is consistent with its dtype and shape. Readers can therefore
/// index into the file using these offsets without further bounds checks
/// (they still use checked slicing as defence in depth).
pub fn validate(header: &Header, index: &Index, file_len: u64) -> Result<()> {
    validate_regions(header, file_len)?;

    let mut keys = HashSet::with_capacity(index.metadata.len());
    for (k, _) in &index.metadata {
        if !keys.insert(k.as_str()) {
            return Err(FormatError::invalid("metadata", format!("duplicate key '{k}'")));
        }
    }

    let mut names = HashSet::with_capacity(index.tensors.len());
    let mut extents: Vec<(u64, u64)> = Vec::new();
    for t in &index.tensors {
        if t.name.is_empty() {
            return Err(FormatError::invalid("tensor name", "empty"));
        }
        if !names.insert(t.name.as_str()) {
            return Err(FormatError::tensor(&t.name, "duplicate tensor name"));
        }
        validate_tensor(header, t, &mut extents)?;
    }

    extents.sort_unstable();
    for w in extents.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b.0 < a.1 {
            return Err(FormatError::OverlappingBlocks { a_start: a.0, a_end: a.1, b_start: b.0, b_end: b.1 });
        }
    }
    Ok(())
}

fn validate_regions(h: &Header, file_len: u64) -> Result<()> {
    let bad = |d: String| Err(FormatError::invalid("file layout", d));
    if h.data_offset < HEADER_SIZE as u64 {
        return bad(format!("data_offset {} overlaps header", h.data_offset));
    }
    let Some(data_end) = h.data_offset.checked_add(h.data_size) else {
        return bad("data region overflows".into());
    };
    if h.index_offset < data_end {
        return bad(format!("index_offset {} precedes end of data region {data_end}", h.index_offset));
    }
    let Some(index_end) = h.index_offset.checked_add(h.index_size) else {
        return bad("index region overflows".into());
    };
    if index_end > file_len {
        return bad(format!("index ends at {index_end} but file is {file_len} bytes"));
    }
    Ok(())
}

fn validate_tensor(h: &Header, t: &TensorEntry, extents: &mut Vec<(u64, u64)>) -> Result<()> {
    let err = |d: String| Err(FormatError::tensor(&t.name, d));

    match t.encoding {
        Encoding::Dense => {
            let Some(expected) = checked_byte_size(t.dtype, &t.shape) else {
                return err("shape element count overflows".into());
            };
            if t.raw_size != expected {
                return err(format!("raw_size {} != {} implied by {} {:?}", t.raw_size, expected, t.dtype, t.shape));
            }
            if !t.encoding_params.is_empty() {
                return err("dense encoding must have no params".into());
            }
        }
        Encoding::Quant => {
            if !quantizable_dtype(t.dtype) {
                return err(format!("quantized tensors must have a float logical dtype, got {}", t.dtype));
            }
            let p = QuantParams::decode(&t.encoding_params).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            let l = p.layout(&t.shape).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            if t.raw_size != l.total {
                return err(format!("raw_size {} != quantized payload size {}", t.raw_size, l.total));
            }
        }
        Encoding::Vq => {
            if !quantizable_dtype(t.dtype) {
                return err(format!("VQ tensors must have a float logical dtype, got {}", t.dtype));
            }
            let p = VqParams::decode(&t.encoding_params).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            let l = p.layout(&t.shape).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            if t.raw_size != l.total {
                return err(format!("raw_size {} != VQ payload size {}", t.raw_size, l.total));
            }
        }
        Encoding::Nra => {
            if !quantizable_dtype(t.dtype) {
                return err(format!("NRA tensors must have a float logical dtype, got {}", t.dtype));
            }
            let p = NraParams::decode(&t.encoding_params).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            let l = p.layout(&t.shape).map_err(|e| FormatError::tensor(&t.name, e.to_string()))?;
            // Fixed-rate kinds have an exact size; ECSQ adds its entropy-coded streams
            // (checked when the payload is parsed, atse-nra).
            let ok = if p.kind.fixed_rate() { t.raw_size == l.total } else { t.raw_size >= l.total };
            if !ok {
                return err(format!("raw_size {} does not match NRA payload layout ({} bytes)", t.raw_size, l.total));
            }
        }
    }

    let expected_blocks = if t.raw_size == 0 {
        0
    } else {
        if t.block_size == 0 {
            return err("block_size is 0 for a non-empty tensor".into());
        }
        t.raw_size.div_ceil(t.block_size)
    };
    if t.blocks.len() as u64 != expected_blocks {
        return err(format!("has {} blocks, expected {expected_blocks}", t.blocks.len()));
    }

    let data_end = h.data_offset + h.data_size; // overflow already excluded
    let align = h.alignment as u64;
    for (i, b) in t.blocks.iter().enumerate() {
        let expected_raw = if i as u64 + 1 == expected_blocks {
            t.raw_size - t.block_size * (expected_blocks - 1)
        } else {
            t.block_size
        };
        if b.raw_size != expected_raw {
            return err(format!("block {i}: raw_size {} != expected {expected_raw}", b.raw_size));
        }
        match b.codec {
            Codec::Raw if b.stored_size != b.raw_size => {
                return err(format!("block {i}: raw codec but stored_size {} != raw_size {}", b.stored_size, b.raw_size));
            }
            Codec::ShuffleZstd if t.encoding != Encoding::Dense || t.dtype.size_bytes() < 2 => {
                return err(format!("block {i}: shuffle codec requires a dense tensor with element size >= 2"));
            }
            Codec::ShuffleZstd if b.raw_size % t.dtype.size_bytes() as u64 != 0 => {
                return err(format!("block {i}: raw_size not a multiple of the element size"));
            }
            Codec::ExpRans
                if t.encoding != Encoding::Dense
                    || !matches!(t.dtype, atse_core::DType::F16 | atse_core::DType::BF16 | atse_core::DType::F32)
                    || b.raw_size % t.dtype.size_bytes() as u64 != 0 =>
            {
                return err(format!("block {i}: exp-rans codec requires a dense f16/bf16/f32 tensor"));
            }
            _ => {}
        }
        if b.offset % align != 0 {
            return err(format!("block {i}: offset {} not aligned to {align}", b.offset));
        }
        let end = b.offset.checked_add(b.stored_size);
        match end {
            Some(end) if b.offset >= h.data_offset && end <= data_end => {
                if b.stored_size > 0 {
                    extents.push((b.offset, end));
                }
            }
            _ => {
                return err(format!(
                    "block {i}: [{}, +{}) outside data region [{}, {data_end})",
                    b.offset, b.stored_size, h.data_offset
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{Flags, VERSION_MAJOR, VERSION_MINOR};
    use crate::index::{BlockEntry, TensorEntry};
    use atse_core::DType;

    fn header() -> Header {
        Header {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            flags: Flags::default(),
            alignment: 64,
            data_offset: 128,
            data_size: 256,
            index_offset: 384,
            index_size: 100,
            index_hash: [0; 32],
        }
    }

    fn tensor(name: &str, offset: u64) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            dtype: DType::F32,
            shape: vec![16],
            encoding: Encoding::Dense,
            encoding_params: vec![],
            raw_size: 64,
            block_size: 64,
            blocks: vec![BlockEntry { offset, stored_size: 64, raw_size: 64, codec: Codec::Raw, hash: None }],
        }
    }

    fn idx(ts: Vec<TensorEntry>) -> Index {
        Index { metadata: vec![], tensors: ts }
    }

    #[test]
    fn accepts_valid() {
        validate(&header(), &idx(vec![tensor("a", 128), tensor("b", 192)]), 484).unwrap();
    }

    #[test]
    fn rejects_overlap() {
        let mut b = tensor("b", 128);
        b.blocks[0].offset = 128;
        let e = validate(&header(), &idx(vec![tensor("a", 128), b]), 484).unwrap_err();
        assert!(matches!(e, FormatError::OverlappingBlocks { .. }));
    }

    #[test]
    fn rejects_out_of_bounds_misaligned_and_inconsistent() {
        let h = header();
        assert!(validate(&h, &idx(vec![tensor("a", 384)]), 484).is_err(), "outside data region");
        assert!(validate(&h, &idx(vec![tensor("a", 130)]), 484).is_err(), "misaligned");
        assert!(validate(&h, &idx(vec![tensor("a", u64::MAX - 63)]), 484).is_err(), "overflow");
        assert!(validate(&h, &idx(vec![tensor("a", 128)]), 400).is_err(), "file too short");
        assert!(validate(&h, &idx(vec![tensor("a", 128), tensor("a", 192)]), 484).is_err(), "dup name");

        let mut t = tensor("a", 128);
        t.shape = vec![17];
        assert!(validate(&h, &idx(vec![t]), 484).is_err(), "shape/raw_size mismatch");

        let mut t = tensor("a", 128);
        t.blocks[0].stored_size = 32;
        assert!(validate(&h, &idx(vec![t]), 484).is_err(), "raw codec size mismatch");

        let mut t = tensor("a", 128);
        t.block_size = 32;
        assert!(validate(&h, &idx(vec![t]), 484).is_err(), "wrong block count");

        let mut bad = header();
        bad.index_offset = 200;
        assert!(validate(&bad, &idx(vec![]), 484).is_err(), "index overlaps data");
    }

    #[test]
    fn empty_tensor_has_no_blocks() {
        let mut t = tensor("e", 0);
        t.shape = vec![0, 5];
        t.raw_size = 0;
        t.blocks.clear();
        validate(&header(), &idx(vec![t]), 484).unwrap();
    }
}
