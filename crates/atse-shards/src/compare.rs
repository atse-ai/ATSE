//! `atse compare` (12-17): check that an ATSE model holds exactly the tensors of an original SafeTensors folder.
//!
//! For every tensor of every `*.safetensors` file in the folder: present in the ATSE model, same dtype, same shape,
//! stored losslessly (dense), same bytes. Also lists ATSE tensors the folder lacks (internal `atse.` names aside),
//! and compares the folder's other files with the copies embedded in the model (`atse.file/<name>`), when present.
//! Only reads; no converter.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use atse_core::DType;
use atse_format::Encoding;
use serde_json::Value;

use crate::{Result, ShardError, ShardedModel};

const MAX_HEADER: u64 = 100_000_000;
const FILE_PREFIX: &str = "atse.file/";
const MAX_LISTED: usize = 20;

/// Outcome of one comparison. `differences` is empty when the model is a byte-exact copy.
#[derive(Debug, Default, Clone)]
pub struct CompareReport {
    pub st_files: usize,
    pub tensors: usize,
    pub bytes: u64,
    /// (file name, equal) for the folder's other files that the model embeds.
    pub aux_files: Vec<(String, bool)>,
    /// Up to `MAX_LISTED` human-readable differences, then a count of the rest.
    pub differences: Vec<String>,
    pub n_differences: usize,
}

impl CompareReport {
    pub fn identical(&self) -> bool {
        self.n_differences == 0
    }
    fn diff(&mut self, s: String) {
        self.n_differences += 1;
        if self.differences.len() < MAX_LISTED {
            self.differences.push(s);
        }
    }
}

fn st_dtype(d: DType) -> &'static str {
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

fn io(p: &Path) -> impl Fn(std::io::Error) -> ShardError + '_ {
    move |e| ShardError::Io(p.to_path_buf(), e)
}

struct StEntry {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

fn read_header(f: &mut File, p: &Path) -> Result<(u64, Vec<StEntry>)> {
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(io(p))?;
    let n = u64::from_le_bytes(n);
    let bad = |m: String| ShardError::Manifest(p.to_path_buf(), m);
    if n > MAX_HEADER {
        return Err(bad(format!("SafeTensors header of {n} bytes")));
    }
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h).map_err(io(p))?;
    let v: Value = serde_json::from_slice(&h).map_err(|e| bad(format!("header is not JSON: {e}")))?;
    let obj = v.as_object().ok_or_else(|| bad("header is not an object".into()))?;
    let mut out = Vec::new();
    for (name, e) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = e["dtype"].as_str().ok_or_else(|| bad(format!("{name}: no dtype")))?.to_owned();
        let shape: Vec<u64> = e["shape"].as_array().ok_or_else(|| bad(format!("{name}: no shape")))?
            .iter().map(|x| x.as_u64().ok_or_else(|| bad(format!("{name}: bad shape")))).collect::<Result<_>>()?;
        let o = e["data_offsets"].as_array().ok_or_else(|| bad(format!("{name}: no data_offsets")))?;
        let (start, end) = match (o.first().and_then(Value::as_u64), o.get(1).and_then(Value::as_u64)) {
            (Some(a), Some(b)) if a <= b => (a, b),
            _ => return Err(bad(format!("{name}: bad data_offsets"))),
        };
        out.push(StEntry { name: name.clone(), dtype, shape, start, end });
    }
    out.sort_by_key(|t| t.start);
    Ok((8 + n, out))
}

/// Compare the ATSE model at `model` (file, shard manifest or directory) with the SafeTensors folder `original`.
pub fn compare_safetensors(model: &Path, original: &Path) -> Result<CompareReport> {
    let m = ShardedModel::open(model)?;
    let mut st: Vec<PathBuf> = std::fs::read_dir(original).map_err(io(original))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    st.sort();
    if st.is_empty() {
        return Err(ShardError::Manifest(original.to_path_buf(), "no .safetensors files in the folder".into()));
    }
    let mut rep = CompareReport { st_files: st.len(), ..Default::default() };
    let mut seen = HashSet::new();
    let mut buf = Vec::new();
    for p in &st {
        let mut f = File::open(p).map_err(io(p))?;
        let (base, entries) = read_header(&mut f, p)?;
        let file = p.file_name().unwrap().to_string_lossy().into_owned();
        for e in entries {
            rep.tensors += 1;
            seen.insert(e.name.clone());
            let Some(shard) = m.shard_of(&e.name) else {
                rep.diff(format!("{file}: '{}' is not in the ATSE model", e.name));
                continue;
            };
            let t = shard.tensor(&e.name).unwrap();
            if st_dtype(t.dtype) != e.dtype {
                rep.diff(format!("'{}': dtype {} vs {}", e.name, st_dtype(t.dtype), e.dtype));
                continue;
            }
            if t.shape != e.shape {
                rep.diff(format!("'{}': shape {:?} vs {:?}", e.name, t.shape, e.shape));
                continue;
            }
            if t.encoding != Encoding::Dense {
                rep.diff(format!("'{}': stored compressed ({:?}), not a lossless copy", e.name, t.encoding));
                continue;
            }
            let len = e.end - e.start;
            if t.raw_size != len {
                rep.diff(format!("'{}': {} bytes vs {}", e.name, t.raw_size, len));
                continue;
            }
            buf.resize(len as usize, 0);
            f.seek(SeekFrom::Start(base + e.start)).map_err(io(p))?;
            f.read_exact(&mut buf).map_err(io(p))?;
            let ours = shard.tensor_data(&e.name)?;
            if *ours != buf[..] {
                let at = ours.iter().zip(&buf).position(|(a, b)| a != b).unwrap_or(0);
                rep.diff(format!("'{}': bytes differ (first at byte {at})", e.name));
                continue;
            }
            rep.bytes += len;
        }
    }
    let extra: Vec<&str> = m.tensor_names().filter(|n| !n.starts_with("atse.") && !seen.contains(*n)).collect();
    for n in extra {
        rep.diff(format!("'{n}' is in the ATSE model but not in the original"));
    }

    // The folder's other files vs the copies embedded in the model (only those the model embeds).
    let embedded: BTreeMap<&str, &str> =
        m.tensor_names().filter_map(|n| n.strip_prefix(FILE_PREFIX).map(|s| (s, n))).collect();
    let mut others: Vec<PathBuf> = std::fs::read_dir(original).map_err(io(original))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && !p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    others.sort();
    for p in others {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let Some(t) = embedded.get(name.as_str()) else { continue };
        let disk = std::fs::read(&p).map_err(io(&p))?;
        let ours = m.shard_of(t).unwrap().tensor_data(t)?;
        let eq = *ours == disk[..];
        if !eq {
            rep.diff(format!("file '{name}' differs from the copy embedded in the model"));
        }
        rep.aux_files.push((name, eq));
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use atse_storage::{AtseWriter, WriterOptions};

    fn write_st(p: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (n, d, s, b) in tensors {
            hdr.insert((*n).into(), serde_json::json!({"dtype": d, "shape": s,
                "data_offsets": [data.len(), data.len() + b.len()]}));
            data.extend_from_slice(b);
        }
        let h = Value::Object(hdr).to_string();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(p, out).unwrap();
    }

    #[test]
    fn compare_finds_exact_copy_and_each_kind_of_difference() {
        let dir = tempfile::tempdir().unwrap();
        let orig = dir.path().join("orig");
        std::fs::create_dir(&orig).unwrap();
        let a: Vec<u8> = (0..64u8).collect();
        let b: Vec<u8> = (0..24u8).map(|x| x.wrapping_mul(7)).collect();
        write_st(&orig.join("model-00001-of-00002.safetensors"), &[("a", "BF16", vec![4, 8], a.clone())]);
        write_st(&orig.join("model-00002-of-00002.safetensors"), &[("b", "F32", vec![6], b.clone())]);
        std::fs::write(orig.join("config.json"), b"{\"x\": 1}").unwrap();

        let build = |name: &str, f: &dyn Fn(&mut AtseWriter)| {
            let p = dir.path().join(name);
            let mut w = AtseWriter::create(&p, WriterOptions::default()).unwrap();
            f(&mut w);
            w.finish().unwrap();
            p
        };
        let good = build("good.atse", &|w| {
            w.add_tensor("a", DType::BF16, &[4, 8], &a).unwrap();
            w.add_tensor("b", DType::F32, &[6], &b).unwrap();
            w.add_tensor("atse.file/config.json", DType::U8, &[8], b"{\"x\": 1}").unwrap();
        });
        let r = compare_safetensors(&good, &orig).unwrap();
        assert!(r.identical(), "{:?}", r.differences);
        assert_eq!((r.st_files, r.tensors, r.bytes), (2, 2, 88));
        assert_eq!(r.aux_files, vec![("config.json".to_string(), true)]);

        let mut a2 = a.clone();
        a2[17] ^= 1;
        let bad = build("bad.atse", &|w| {
            w.add_tensor("a", DType::BF16, &[4, 8], &a2).unwrap();
            w.add_tensor("b", DType::F32, &[3, 2], &b).unwrap();
            w.add_tensor("c", DType::U8, &[1], &[0]).unwrap();
            w.add_tensor("atse.file/config.json", DType::U8, &[8], b"{\"x\": 2}").unwrap();
        });
        let r = compare_safetensors(&bad, &orig).unwrap();
        assert_eq!(r.n_differences, 4, "{:?}", r.differences);
        let all = r.differences.join("\n");
        assert!(all.contains("'a': bytes differ (first at byte 17)"), "{all}");
        assert!(all.contains("'b': shape"), "{all}");
        assert!(all.contains("'c' is in the ATSE model but not in the original"), "{all}");
        assert!(all.contains("file 'config.json' differs"), "{all}");

        let missing = build("missing.atse", &|w| {
            w.add_tensor("a", DType::F16, &[4, 8], &a).unwrap();
        });
        let r = compare_safetensors(&missing, &orig).unwrap();
        let all = r.differences.join("\n");
        assert!(all.contains("'a': dtype F16 vs BF16") && all.contains("'b' is not in the ATSE model"), "{all}");
    }
}
