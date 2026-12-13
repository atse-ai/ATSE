//! Conversion between SafeTensors / Hugging Face model directories and ATSE.
//!
//! Conversion is streaming: each source file is memory-mapped and every
//! tensor is copied block by block into the ATSE writer, so peak RAM is
//! independent of model size (beyond the OS page cache).
//!
//! Nothing is silently discarded. Recorded in metadata (FORMAT_SPEC §4.1):
//! - `atse.source.format`      = `"safetensors"`
//! - `atse.source.safetensors` = JSON `{file: {"header": <exact header text>, "tensors": [names in offset order]}}`
//!   (lets [`export_safetensors`] reproduce the original files byte for byte)
//! - `atse.source.skipped_files` = JSON list of files intentionally not embedded
//!
//! Auxiliary files (config, tokenizer, license, ...) are stored as hidden
//! `u8` tensors named `atse.file/<name>` (see [`FILE_TENSOR_PREFIX`]), so they
//! are hashed per block like weights and do not bloat the index that is read
//! on every open.

mod error;
pub mod safetensors;

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use atse_core::checked_byte_size;
use atse_format::{Encoding, QuantParams};
use atse_shards::{Manifest, ShardedModel, MANIFEST_SUFFIX};
use atse_storage::{AtseWriter, WriterOptions};
use serde_json::{json, Value};

pub use error::{ConvertError, Result};
use safetensors::{dtype_to_st, StFile};

pub const META_SOURCE_FORMAT: &str = "atse.source.format";
pub const META_SOURCE_ST: &str = "atse.source.safetensors";
pub const META_SKIPPED: &str = "atse.source.skipped_files";
/// JSON summary of lossy quantization applied during conversion.
pub const META_QUANT: &str = "atse.quantization";
/// Tensor-name prefix of embedded auxiliary files (reserved namespace).
pub const FILE_TENSOR_PREFIX: &str = "atse.file/";

/// True for tensor names in the reserved `atse.` namespace (not model weights).
pub fn is_reserved_tensor(name: &str) -> bool {
    name.starts_with("atse.")
}

/// Auxiliary files larger than this are skipped (and listed as skipped).
pub const MAX_AUX_FILE: u64 = 64 << 20;
/// Other weight formats are never embedded as auxiliary files.
const WEIGHT_EXTS: &[&str] = &["safetensors", "bin", "pt", "pth", "ckpt", "gguf", "onnx", "h5", "msgpack", "atse"];

#[derive(Debug, Clone)]
pub struct ImportOptions {
    pub writer: WriterOptions,
    /// Embed config / tokenizer / other small files from a model directory.
    pub include_aux_files: bool,
    /// Split output into shards of at most roughly this many bytes.
    pub max_shard_bytes: Option<u64>,
    /// Lossy quantization of eligible weights (None = lossless conversion).
    pub quant: Option<QuantPolicy>,
    /// Per-tensor schemes (e.g. from the optimizer). When set, exactly the
    /// listed tensors are quantized with their scheme and `quant` is ignored.
    pub quant_plan: Option<std::collections::HashMap<String, QuantParams>>,
}

impl Default for ImportOptions {
    fn default() -> Self {
        ImportOptions { writer: WriterOptions::default(), include_aux_files: true, max_shard_bytes: None, quant: None, quant_plan: None }
    }
}

/// Which tensors to quantize, and how.
#[derive(Debug, Clone)]
pub struct QuantPolicy {
    pub params: QuantParams,
    /// Tensors whose name contains any of these substrings stay dense.
    pub skip: Vec<String>,
    /// Tensors with fewer elements stay dense.
    pub min_numel: u64,
}

impl QuantPolicy {
    /// Defaults follow common practice for LLM weight-only quantization:
    /// quantize 2-D linear weights; keep embeddings, the output head
    /// (often tied to the embedding), norms and biases in full precision.
    /// MoE routers (`mlp.gate.weight`, `block_sparse_moe.gate.weight`) stay dense too: the expert choice depends on
    /// small score differences (the dense MLP's `gate_proj` does not match `.gate.weight`).
    pub fn new(params: QuantParams) -> Self {
        QuantPolicy {
            params,
            skip: ["embed", "lm_head", "norm", "bias", ".gate.weight"].map(String::from).to_vec(),
            min_numel: 1 << 16,
        }
    }

    /// Parse `int8`, `int4`, `int4-g64`, `int8-channel`, `int4-sym-g32`, ...
    /// Defaults: int8 = symmetric g128; int4 = asymmetric g128.
    pub fn parse_scheme(s: &str) -> Result<QuantParams> {
        let bad = || ConvertError::Unsupported(format!("bad quantization scheme '{s}' (e.g. int8, int4, int4-g64, int8-channel)"));
        let mut parts = s.split('-');
        let bits = match parts.next() {
            Some("int8") => 8,
            Some("int4") => 4,
            _ => return Err(bad()),
        };
        let mut p = QuantParams { bits, symmetric: bits == 8, group_size: 128 };
        for part in parts {
            match part {
                "sym" => p.symmetric = true,
                "asym" => p.symmetric = false,
                "channel" => p.group_size = 0,
                g if g.starts_with('g') => p.group_size = g[1..].parse().map_err(|_| bad())?,
                _ => return Err(bad()),
            }
        }
        Ok(p)
    }

    fn wants(&self, name: &str, dtype: atse_core::DType, shape: &[u64]) -> bool {
        atse_format::quantizable_dtype(dtype)
            && shape.len() == 2
            && atse_core::checked_numel(shape).unwrap_or(0) >= self.min_numel
            && !self.skip.iter().any(|s| name.contains(s.as_str()))
    }
}

/// Per-tensor outcome of quantization.
#[derive(Debug, Clone)]
pub struct TensorQuantReport {
    pub name: String,
    pub bits_per_element: f64,
    pub error: atse_compression::quant::ErrorStats,
}

#[derive(Debug, Clone, Default)]
pub struct ImportReport {
    pub tensors: usize,
    pub tensor_bytes: u64,
    pub source_files: Vec<PathBuf>,
    pub aux_files: Vec<String>,
    pub skipped_files: Vec<String>,
    /// The `.atse` file, or the manifest when sharded.
    pub output: PathBuf,
    pub shard_files: Vec<PathBuf>,
    pub seconds: f64,
    /// Quantized tensors and their measured error.
    pub quantized: Vec<TensorQuantReport>,
    /// Tensors that matched the quantization policy but were kept dense, with the reason.
    pub quant_skipped: Vec<(String, String)>,
    /// Bytes stored for model weights (after quantization and compression;
    /// excludes embedded auxiliary files).
    pub stored_bytes: u64,
}

/// Locate SafeTensors files for a file or Hugging Face model directory.
pub fn find_safetensors(src: &Path) -> Result<Vec<PathBuf>> {
    if src.is_file() {
        return Ok(vec![src.to_path_buf()]);
    }
    let index = src.join("model.safetensors.index.json");
    let mut files: Vec<PathBuf> = if index.is_file() {
        let text = fs::read_to_string(&index).map_err(ConvertError::io(&index))?;
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| ConvertError::Source { path: index.clone(), detail: e.to_string() })?;
        let wm = v.get("weight_map").and_then(Value::as_object).ok_or_else(|| ConvertError::Source {
            path: index.clone(),
            detail: "missing weight_map".into(),
        })?;
        let mut names: Vec<String> = wm.values().filter_map(|f| f.as_str().map(str::to_owned)).collect();
        names.sort();
        names.dedup();
        names.into_iter().map(|n| src.join(n)).collect()
    } else {
        fs::read_dir(src)
            .map_err(ConvertError::io(src))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect()
    };
    files.sort();
    if files.is_empty() {
        return Err(ConvertError::Source { path: src.to_path_buf(), detail: "no .safetensors files found".into() });
    }
    Ok(files)
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Collect auxiliary files of a model directory as `(name, bytes)`.
fn aux_files(dir: &Path, report: &mut ImportReport) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(ConvertError::io(dir))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        let name = file_name(&p);
        if name.starts_with('.') || !p.is_file() {
            if !name.starts_with('.') {
                report.skipped_files.push(format!("{name}/ (directory)"));
            }
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if WEIGHT_EXTS.contains(&ext.as_str()) {
            continue; // weights are converted (safetensors) or out of scope
        }
        let len = fs::metadata(&p).map_err(ConvertError::io(&p))?.len();
        if len > MAX_AUX_FILE {
            report.skipped_files.push(format!("{name} ({len} bytes > {MAX_AUX_FILE})"));
            continue;
        }
        let bytes = fs::read(&p).map_err(ConvertError::io(&p))?;
        report.aux_files.push(name.clone());
        out.push((name, bytes));
    }
    Ok(out)
}

/// Convert a `.safetensors` file or a Hugging Face model directory to ATSE.
pub fn import_safetensors(src: &Path, dst: &Path, opts: &ImportOptions) -> Result<ImportReport> {
    let t0 = Instant::now();
    let mut report = ImportReport::default();
    let files = find_safetensors(src)?;
    let sources: Vec<StFile> = files.iter().map(|p| StFile::open(p)).collect::<Result<_>>()?;

    // Model-level metadata goes into the first (or only) output file.
    let mut metadata: Vec<(String, String)> = vec![(META_SOURCE_FORMAT.into(), "safetensors".into())];
    let mut st_info = serde_json::Map::new();
    for s in &sources {
        st_info.insert(
            file_name(&s.path),
            json!({ "header": s.header_text, "tensors": s.tensors.iter().map(|t| &t.name).collect::<Vec<_>>() }),
        );
    }
    metadata.push((META_SOURCE_ST.into(), Value::Object(st_info).to_string()));
    let files_to_embed = if src.is_dir() && opts.include_aux_files { aux_files(src, &mut report)? } else { vec![] };
    if !report.skipped_files.is_empty() {
        metadata.push((META_SKIPPED.into(), json!(report.skipped_files).to_string()));
    }

    let sharded = opts.max_shard_bytes.is_some();
    let stem = dst.file_name().map(|n| n.to_string_lossy().trim_end_matches(".atse").to_owned()).unwrap_or_default();
    let out_dir = dst.parent().map(Path::to_path_buf).unwrap_or_default();
    let shard_path = |i: usize| out_dir.join(format!("{stem}-{:05}.atse", i + 1));

    // The first shard holds model-level metadata. Metadata is only written by
    // `finish()`, so shard 0 stays open until the end and receives the
    // quantization summary, which is known only after all tensors are written.
    let mut first: Option<AtseWriter> = None;
    let mut weight_map: Vec<(String, usize)> = Vec::new();
    let mut shard_idx = 0usize;
    let mut shard_bytes = 0u64;
    let mut writer = AtseWriter::create(if sharded { shard_path(0) } else { dst.to_path_buf() }, opts.writer.clone())?;
    for (k, v) in &metadata {
        writer.add_metadata(k.clone(), v.clone())?;
    }
    for (name, bytes) in &files_to_embed {
        writer.add_tensor(&format!("{FILE_TENSOR_PREFIX}{name}"), atse_core::DType::U8, &[bytes.len() as u64], bytes)?;
    }
    let mut summary = serde_json::Map::new();
    let mut seen = std::collections::HashSet::new();
    let mut later_shards = Vec::new();
    for s in &sources {
        for t in &s.tensors {
            if is_reserved_tensor(&t.name) {
                return Err(ConvertError::Source {
                    path: s.path.clone(),
                    detail: format!("tensor name '{}' uses the reserved 'atse.' prefix", t.name),
                });
            }
            if !seen.insert(t.name.clone()) {
                return Err(ConvertError::Source {
                    path: s.path.clone(),
                    detail: format!("tensor '{}' appears in more than one source file", t.name),
                });
            }
            let src_size = t.end - t.start;
            // Quantize one tensor at a time (peak extra RAM: one payload).
            let mut payload = None;
            let scheme = match &opts.quant_plan {
                Some(plan) => plan.get(&t.name).copied(),
                None => opts.quant.as_ref().filter(|p| p.wants(&t.name, t.dtype, &t.shape)).map(|p| p.params),
            };
            if let Some(params) = scheme {
                match atse_compression::quant::quantize(t.dtype, &t.shape, s.data(t), params) {
                    Ok(q) => {
                        summary.insert(t.name.clone(), json!({
                            "rel_l2": q.error.rel_l2, "cosine": q.error.cosine,
                            "max_abs": q.error.max_abs, "mse": q.error.mse,
                            "bits": params.bits, "symmetric": params.symmetric, "group_size": params.group_size,
                        }));
                        report.quantized.push(TensorQuantReport {
                            name: t.name.clone(),
                            bits_per_element: q.layout.bits_per_element(),
                            error: q.error,
                        });
                        payload = Some((q.payload, params));
                    }
                    Err(e) => report.quant_skipped.push((t.name.clone(), e.to_string())),
                }
            }
            let out_size = payload.as_ref().map_or(src_size, |p| p.0.len() as u64);
            if let Some(max) = opts.max_shard_bytes {
                if shard_bytes > 0 && shard_bytes + out_size > max {
                    let done = std::mem::replace(&mut writer, AtseWriter::create(shard_path(shard_idx + 1), opts.writer.clone())?);
                    if shard_idx == 0 {
                        first = Some(done);
                    } else {
                        later_shards.push(done.finish()?);
                    }
                    shard_idx += 1;
                    shard_bytes = 0;
                }
            }
            match payload {
                Some((p, params)) => writer.add_quantized_tensor(&t.name, t.dtype, &t.shape, params, &p)?,
                None => writer.add_tensor(&t.name, t.dtype, &t.shape, s.data(t))?,
            }
            weight_map.push((t.name.clone(), shard_idx));
            shard_bytes += out_size;
            report.tensors += 1;
            report.tensor_bytes += src_size;
        }
    }
    if let Some(plan) = &opts.quant_plan {
        let missing: Vec<&String> = plan.keys().filter(|k| !seen.contains(*k)).collect();
        if !missing.is_empty() {
            return Err(ConvertError::Unsupported(format!("quant_plan names unknown tensors: {missing:?}")));
        }
        let meta = json!({
            "method": "rtn-mixed",
            "kept_dense": report.quant_skipped.iter().map(|(n, r)| json!({"tensor": n, "reason": r})).collect::<Vec<_>>(),
            "tensors": summary,
        })
        .to_string();
        first.as_mut().unwrap_or(&mut writer).add_metadata(META_QUANT, meta)?;
    } else if let Some(policy) = &opts.quant {
        let p = policy.params;
        let meta = json!({
            "method": "rtn",
            "bits": p.bits, "symmetric": p.symmetric, "group_size": p.group_size,
            "skip": policy.skip, "min_numel": policy.min_numel,
            "kept_dense": report.quant_skipped.iter().map(|(n, r)| json!({"tensor": n, "reason": r})).collect::<Vec<_>>(),
            "tensors": summary,
        })
        .to_string();
        first.as_mut().unwrap_or(&mut writer).add_metadata(META_QUANT, meta)?;
    }
    let last = writer.finish()?;
    if let Some(w) = first {
        report.shard_files.push(w.finish()?);
    }
    report.shard_files.extend(later_shards);
    if sharded {
        report.shard_files.push(last);
        let manifest = Manifest {
            shards: report.shard_files.iter().map(|p| file_name(p)).collect(),
            weight_map,
        };
        let mpath = out_dir.join(format!("{stem}{MANIFEST_SUFFIX}"));
        manifest.write(&mpath)?;
        report.output = mpath;
    } else {
        report.output = last.clone();
        report.shard_files.push(last);
    }
    report.source_files = files;
    for p in &report.shard_files {
        let f = atse_storage::AtseFile::open(p)?;
        report.stored_bytes += f
            .tensors()
            .iter()
            .filter(|t| !is_reserved_tensor(&t.name))
            .flat_map(|t| &t.blocks)
            .map(|b| b.stored_size)
            .sum::<u64>();
    }
    report.seconds = t0.elapsed().as_secs_f64();
    Ok(report)
}

/// Measured outcome of one candidate scheme on one tensor.
#[derive(Debug, Clone)]
pub struct CandidateResult {
    pub bytes: u64,
    pub error: atse_compression::quant::ErrorStats,
}

/// (tensor name, source bytes, one result per scheme)
pub type TensorCandidates = (String, u64, Vec<Option<CandidateResult>>);

/// For every tensor the policy would quantize, try each scheme and report
/// stored bytes and numerical error (`None` = scheme not applicable).
/// Nothing is written. Used by the mixed-precision optimizer.
pub fn quant_candidates(
    src: &Path,
    policy: &QuantPolicy,
    schemes: &[QuantParams],
) -> Result<Vec<TensorCandidates>> {
    let files = find_safetensors(src)?;
    let mut out = Vec::new();
    for f in &files {
        let s = StFile::open(f)?;
        for t in &s.tensors {
            if !policy.wants(&t.name, t.dtype, &t.shape) {
                continue;
            }
            let res = schemes
                .iter()
                .map(|&p| {
                    atse_compression::quant::quantize(t.dtype, &t.shape, s.data(t), p)
                        .ok()
                        .map(|q| CandidateResult { bytes: q.payload.len() as u64, error: q.error })
                })
                .collect();
            out.push((t.name.clone(), t.end - t.start, res));
        }
    }
    Ok(out)
}

/// Write an ATSE model (file, manifest or directory) back to SafeTensors in
/// `out_dir`, plus its embedded auxiliary files. If the model was imported
/// from SafeTensors, the original files are reproduced byte for byte.
pub fn export_safetensors(src: &Path, out_dir: &Path) -> Result<Vec<PathBuf>> {
    let model = ShardedModel::open(src)?;
    fs::create_dir_all(out_dir).map_err(ConvertError::io(out_dir))?;
    for name in model.tensor_names() {
        let t = model.shard_of(name).unwrap().tensor(name).unwrap();
        if t.encoding != Encoding::Dense {
            return Err(ConvertError::Unsupported(format!(
                "tensor '{name}' is stored with a lossy/quantized encoding; SafeTensors export requires dense tensors"
            )));
        }
    }
    let meta: BTreeMap<&str, &str> = model.metadata().iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut written = Vec::new();

    let plan: Vec<(String, Option<String>, Vec<String>)> = match meta.get(META_SOURCE_ST) {
        Some(info) => {
            let v: Value = serde_json::from_str(info)
                .map_err(|e| ConvertError::Unsupported(format!("corrupt {META_SOURCE_ST}: {e}")))?;
            let obj = v.as_object().ok_or_else(|| ConvertError::Unsupported(format!("corrupt {META_SOURCE_ST}")))?;
            obj.iter()
                .map(|(file, e)| {
                    let header = e.get("header").and_then(Value::as_str).map(str::to_owned);
                    let names = e
                        .get("tensors")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect())
                        .unwrap_or_default();
                    (file.clone(), header, names)
                })
                .collect()
        }
        None => vec![(
            "model.safetensors".into(),
            None,
            model.tensor_names().filter(|n| !is_reserved_tensor(n)).map(str::to_owned).collect(),
        )],
    };

    for (file, header, names) in plan {
        if Path::new(&file).components().count() != 1 {
            return Err(ConvertError::Unsupported(format!("refusing to write outside output dir: {file}")));
        }
        let header_text = match header {
            Some(h) => {
                check_header_matches(&h, &names, &model)?;
                h
            }
            None => fresh_header(&names, &model)?,
        };
        let path = out_dir.join(&file);
        let f = fs::File::create(&path).map_err(ConvertError::io(&path))?;
        let mut w = BufWriter::with_capacity(8 << 20, f);
        let io = |e| ConvertError::Io { path: path.clone(), source: e };
        w.write_all(&(header_text.len() as u64).to_le_bytes()).map_err(io)?;
        w.write_all(header_text.as_bytes()).map_err(|e| ConvertError::Io { path: path.clone(), source: e })?;
        for n in &names {
            let shard = model.shard_of(n).ok_or_else(|| ConvertError::Unsupported(format!("tensor '{n}' missing")))?;
            w.write_all(&shard.tensor_data(n)?).map_err(|e| ConvertError::Io { path: path.clone(), source: e })?;
        }
        w.flush().map_err(|e| ConvertError::Io { path: path.clone(), source: e })?;
        written.push(path);
    }

    for t in model.tensor_names() {
        let Some(name) = t.strip_prefix(FILE_TENSOR_PREFIX) else { continue };
        if Path::new(name).components().count() != 1 {
            return Err(ConvertError::Unsupported(format!("refusing to write outside output dir: {name}")));
        }
        let path = out_dir.join(name);
        fs::write(&path, &*model.shard_of(t).unwrap().tensor_data(t)?).map_err(ConvertError::io(&path))?;
        written.push(path);
    }
    Ok(written)
}

/// Ensure a stored SafeTensors header still describes the ATSE tensors
/// exactly (dtype, shape, contiguous offsets in the recorded order).
fn check_header_matches(header: &str, names: &[String], model: &ShardedModel) -> Result<()> {
    let v: Value = serde_json::from_str(header.trim_end())
        .map_err(|e| ConvertError::Unsupported(format!("stored header is not JSON: {e}")))?;
    let mut pos = 0u64;
    for n in names {
        let e = v.get(n).ok_or_else(|| ConvertError::Unsupported(format!("stored header lacks '{n}'")))?;
        let t = model.shard_of(n).and_then(|s| s.tensor(n)).ok_or_else(|| ConvertError::Unsupported(format!("'{n}' missing")))?;
        let shape: Vec<u64> = e["shape"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        let offs: Vec<u64> = e["data_offsets"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        if e["dtype"].as_str() != Some(dtype_to_st(t.dtype)) || shape != t.shape || offs != [pos, pos + t.raw_size] {
            return Err(ConvertError::Unsupported(format!("stored header entry for '{n}' no longer matches the tensor")));
        }
        pos += t.raw_size;
    }
    Ok(())
}

fn fresh_header(names: &[String], model: &ShardedModel) -> Result<String> {
    let mut obj = serde_json::Map::new();
    let mut pos = 0u64;
    for n in names {
        let t = model.shard_of(n).and_then(|s| s.tensor(n)).unwrap();
        let size = checked_byte_size(t.dtype, &t.shape).unwrap();
        obj.insert(n.clone(), json!({ "dtype": dtype_to_st(t.dtype), "shape": t.shape, "data_offsets": [pos, pos + size] }));
        pos += size;
    }
    obj.insert("__metadata__".into(), json!({ "format": "pt" }));
    let mut s = Value::Object(obj).to_string();
    while !s.len().is_multiple_of(8) {
        s.push(' ');
    }
    Ok(s)
}
