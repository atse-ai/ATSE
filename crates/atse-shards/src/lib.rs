//! ATSE Shard Manager: one tensor namespace over several `.atse` files.
//!
//! A sharded model is described by a JSON manifest (`*.atse.index.json`):
//!
//! ```json
//! { "format": "atse-shards", "version": 1,
//!   "shards": ["model-00001.atse", "model-00002.atse"],
//!   "weight_map": { "lm_head.weight": 1, "embed.weight": 0 } }
//! ```
//!
//! Shard paths are relative to the manifest's directory. Model-level metadata
//! (config, tokenizer, ...) lives in shard 0.

pub mod compare;
pub use compare::{compare_safetensors, CompareReport};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use atse_storage::{AtseFile, StorageError};
use serde_json::{json, Value};

pub const MANIFEST_FORMAT: &str = "atse-shards";
pub const MANIFEST_VERSION: u64 = 1;
pub const MANIFEST_SUFFIX: &str = ".atse.index.json";

#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error("I/O error on {0:?}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("invalid shard manifest {0:?}: {1}")]
    Manifest(PathBuf, String),
    #[error("integrity check failed for {0:?}: {1}")]
    Integrity(PathBuf, String),
}

pub type Result<T> = std::result::Result<T, ShardError>;

/// Parsed manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// Shard paths relative to the manifest directory.
    pub shards: Vec<String>,
    pub weight_map: Vec<(String, usize)>,
}

impl Manifest {
    pub fn to_json(&self) -> String {
        let map: serde_json::Map<String, Value> =
            self.weight_map.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        serde_json::to_string_pretty(&json!({
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "shards": self.shards,
            "weight_map": map,
        }))
        .expect("serializable")
    }

    pub fn parse(text: &str, path: &Path) -> Result<Manifest> {
        let bad = |m: &str| ShardError::Manifest(path.to_path_buf(), m.to_owned());
        let v: Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
        if v.get("format").and_then(Value::as_str) != Some(MANIFEST_FORMAT) {
            return Err(bad("missing or wrong \"format\""));
        }
        match v.get("version").and_then(Value::as_u64) {
            Some(MANIFEST_VERSION) => {}
            other => return Err(bad(&format!("unsupported version {other:?}"))),
        }
        let shards: Vec<String> = v
            .get("shards")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("\"shards\" must be an array"))?
            .iter()
            .map(|s| s.as_str().map(str::to_owned).ok_or_else(|| bad("shard entries must be strings")))
            .collect::<Result<_>>()?;
        if shards.is_empty() {
            return Err(bad("no shards"));
        }
        for s in &shards {
            let p = Path::new(s);
            if p.is_absolute() || p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Err(bad(&format!("shard path '{s}' must be relative and inside the model directory")));
            }
        }
        let wm = v.get("weight_map").and_then(Value::as_object).ok_or_else(|| bad("\"weight_map\" must be an object"))?;
        let mut weight_map = Vec::with_capacity(wm.len());
        for (k, i) in wm {
            let i = i.as_u64().filter(|&i| (i as usize) < shards.len()).ok_or_else(|| bad(&format!("bad shard index for '{k}'")))?;
            weight_map.push((k.clone(), i as usize));
        }
        Ok(Manifest { shards, weight_map })
    }

    pub fn read(path: &Path) -> Result<Manifest> {
        let text = std::fs::read_to_string(path).map_err(|e| ShardError::Io(path.to_path_buf(), e))?;
        Manifest::parse(&text, path)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_json()).map_err(|e| ShardError::Io(path.to_path_buf(), e))
    }
}

/// Resolve a user-supplied path to the list of `.atse` files making up the model:
/// a single `.atse` file, a manifest, or a directory containing exactly one manifest
/// or exactly one `.atse` file.
pub fn resolve(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_dir() {
        let entries: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| ShardError::Io(path.to_path_buf(), e))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        let manifests: Vec<_> = entries.iter().filter(|p| is_manifest(p)).collect();
        if manifests.len() == 1 {
            return resolve(manifests[0]);
        }
        let files: Vec<_> = entries.iter().filter(|p| p.extension().is_some_and(|e| e == "atse")).collect();
        return match (manifests.len(), files.len()) {
            (0, 1) => Ok(vec![files[0].clone()]),
            _ => Err(ShardError::Manifest(
                path.to_path_buf(),
                format!("directory has {} manifests and {} .atse files; pass one explicitly", manifests.len(), files.len()),
            )),
        };
    }
    if is_manifest(path) {
        let m = Manifest::read(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        return Ok(m.shards.iter().map(|s| dir.join(s)).collect());
    }
    Ok(vec![path.to_path_buf()])
}

fn is_manifest(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(MANIFEST_SUFFIX))
}

/// All shards of a model opened, with a unified tensor lookup.
pub struct ShardedModel {
    pub shards: Vec<Arc<AtseFile>>,
    by_name: HashMap<String, usize>,
}

impl ShardedModel {
    pub fn open(path: &Path) -> Result<Self> {
        let paths = resolve(path)?;
        let mut shards = Vec::with_capacity(paths.len());
        let mut by_name = HashMap::new();
        for (i, p) in paths.iter().enumerate() {
            let f = AtseFile::open(p)?;
            for t in f.tensors() {
                if by_name.insert(t.name.clone(), i).is_some() {
                    return Err(ShardError::Manifest(path.to_path_buf(), format!("tensor '{}' appears in more than one shard", t.name)));
                }
            }
            shards.push(Arc::new(f));
        }
        Ok(ShardedModel { shards, by_name })
    }

    pub fn shard_of(&self, name: &str) -> Option<&Arc<AtseFile>> {
        self.by_name.get(name).map(|&i| &self.shards[i])
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.shards.iter().flat_map(|s| s.tensors().iter().map(|t| t.name.as_str()))
    }

    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// Hash every data block of every shard against its stored BLAKE3 hash (a full read of the model).
    /// Fails if any block differs, or if a shard was written without block hashes (it cannot be verified).
    pub fn verify(&self) -> Result<()> {
        for f in &self.shards {
            let rep = f.verify();
            if !rep.hashes_present {
                return Err(ShardError::Integrity(f.path().to_path_buf(), "file has no block hashes; it cannot be verified".into()));
            }
            if !rep.is_ok() {
                let list: Vec<String> = rep.failures.iter().take(5).map(|(t, b)| format!("{t} block {b}")).collect();
                return Err(ShardError::Integrity(f.path().to_path_buf(),
                    format!("{} corrupt block(s): {}", rep.failures.len(), list.join(", "))));
            }
        }
        Ok(())
    }

    /// Model-level metadata (stored in shard 0).
    pub fn metadata(&self) -> &[(String, String)] {
        self.shards[0].metadata()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atse_core::DType;
    use atse_storage::{AtseWriter, WriterOptions};

    #[test]
    fn manifest_roundtrip_and_validation() {
        let m = Manifest { shards: vec!["a.atse".into(), "b.atse".into()], weight_map: vec![("x".into(), 1), ("y".into(), 0)] };
        let p = Path::new("m.atse.index.json");
        let back = Manifest::parse(&m.to_json(), p).unwrap();
        assert_eq!(back.shards, m.shards);
        let mut wm = back.weight_map.clone();
        wm.sort();
        assert_eq!(wm, vec![("x".into(), 1), ("y".into(), 0)]);

        for bad in [
            r#"{"format":"other","version":1,"shards":["a"],"weight_map":{}}"#,
            r#"{"format":"atse-shards","version":2,"shards":["a"],"weight_map":{}}"#,
            r#"{"format":"atse-shards","version":1,"shards":[],"weight_map":{}}"#,
            r#"{"format":"atse-shards","version":1,"shards":["../evil.atse"],"weight_map":{}}"#,
            r#"{"format":"atse-shards","version":1,"shards":["a"],"weight_map":{"x":3}}"#,
        ] {
            assert!(Manifest::parse(bad, p).is_err(), "{bad}");
        }
    }

    #[test]
    fn open_sharded_and_detect_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        for (i, names) in [["a", "b"], ["c", "d"]].iter().enumerate() {
            let mut w = AtseWriter::create(dir.path().join(format!("m-{i}.atse")), WriterOptions::default()).unwrap();
            for n in names {
                w.add_tensor(n, DType::U8, &[1], &[i as u8]).unwrap();
            }
            w.finish().unwrap();
        }
        let m = Manifest {
            shards: vec!["m-0.atse".into(), "m-1.atse".into()],
            weight_map: vec![("a".into(), 0), ("b".into(), 0), ("c".into(), 1), ("d".into(), 1)],
        };
        m.write(&dir.path().join("m.atse.index.json")).unwrap();
        let sm = ShardedModel::open(dir.path()).unwrap();
        assert_eq!(sm.len(), 4);
        assert_eq!(&*sm.shard_of("d").unwrap().tensor_data("d").unwrap(), &[1]);
        assert_eq!(sm.tensor_names().collect::<Vec<_>>(), ["a", "b", "c", "d"]);

        // Same file listed twice -> duplicate tensor names.
        let dup = Manifest { shards: vec!["m-0.atse".into(), "m-0.atse".into()], weight_map: vec![] };
        dup.write(&dir.path().join("m.atse.index.json")).unwrap();
        assert!(ShardedModel::open(&dir.path().join("m.atse.index.json")).is_err());
    }

    #[test]
    fn verify_detects_corruption_and_unhashed_files() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("v.atse");
        let mut w = AtseWriter::create(&p, WriterOptions::default()).unwrap();
        w.add_tensor("w", DType::U8, &[8192], &vec![7u8; 8192]).unwrap();
        w.finish().unwrap();
        ShardedModel::open(&p).unwrap().verify().unwrap();
        let off = AtseFile::open(&p).unwrap().tensor("w").unwrap().blocks[0].offset as usize;
        let mut b = std::fs::read(&p).unwrap();
        b[off + 100] ^= 0x5A;
        std::fs::write(&p, b).unwrap();
        let sm = ShardedModel::open(&p).unwrap(); // structure is intact: open still succeeds
        let e = sm.verify().unwrap_err().to_string();
        assert!(e.contains("1 corrupt block") && e.contains("w block 0"), "{e}");

        let q = dir.path().join("nohash.atse");
        let mut w = AtseWriter::create(&q, WriterOptions { block_hashes: false, ..WriterOptions::default() }).unwrap();
        w.add_tensor("w", DType::U8, &[16], &[1u8; 16]).unwrap();
        w.finish().unwrap();
        assert!(ShardedModel::open(&q).unwrap().verify().unwrap_err().to_string().contains("no block hashes"));
    }
}
