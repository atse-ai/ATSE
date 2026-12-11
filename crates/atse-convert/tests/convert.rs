use std::fs;
use std::path::Path;

use atse_convert::{export_safetensors, import_safetensors, ImportOptions, META_SKIPPED};
use atse_shards::ShardedModel;
use atse_storage::{AtseFile, WriterOptions};

/// Build a SafeTensors file the way the reference library does
/// (header padded with spaces to a multiple of 8).
fn write_st(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)], meta: Option<&str>) {
    let mut header = String::from("{");
    if let Some(m) = meta {
        header.push_str(&format!("\"__metadata__\":{m},"));
    }
    let mut pos = 0usize;
    let mut parts = vec![];
    for (name, dt, shape, data) in tensors {
        parts.push(format!(
            "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":{shape:?},\"data_offsets\":[{pos},{}]}}",
            pos + data.len()
        ));
        pos += data.len();
    }
    header.push_str(&parts.join(","));
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for (_, _, _, d) in tensors {
        out.extend_from_slice(d);
    }
    fs::write(path, out).unwrap();
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

fn small() -> ImportOptions {
    ImportOptions { writer: WriterOptions { alignment: 64, block_size: 512, block_hashes: true, ..WriterOptions::default() }, ..Default::default() }
}

#[test]
fn single_file_roundtrip_is_byte_identical() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("model.safetensors");
    // Deliberately not in name order to check that file order is preserved.
    write_st(&src, &[
        ("z.weight", "BF16", vec![40, 30], pattern(2400, 1)),
        ("a.bias", "F32", vec![30], pattern(120, 2)),
        ("scalar", "I64", vec![], pattern(8, 3)),
        ("empty", "F16", vec![0, 4], vec![]),
    ], Some(r#"{"format":"pt"}"#));
    let dst = dir.path().join("model.atse");
    let rep = import_safetensors(&src, &dst, &small()).unwrap();
    assert_eq!(rep.tensors, 4);
    assert_eq!(rep.tensor_bytes, 2528);
    assert!(rep.aux_files.is_empty(), "single-file sources embed nothing");

    let f = AtseFile::open(&dst).unwrap();
    assert_eq!(&*f.tensor_data("z.weight").unwrap(), &pattern(2400, 1)[..]);
    assert_eq!(f.tensor("z.weight").unwrap().blocks.len(), 5);
    assert!(f.verify().is_ok());
    drop(f);

    let out = dir.path().join("out");
    let written = export_safetensors(&dst, &out).unwrap();
    assert_eq!(written, vec![out.join("model.safetensors")]);
    assert_eq!(fs::read(out.join("model.safetensors")).unwrap(), fs::read(&src).unwrap());
}

#[test]
fn hf_directory_multi_shard_with_aux_files() {
    let dir = tempfile::tempdir().unwrap();
    let hf = dir.path().join("hf");
    fs::create_dir(&hf).unwrap();
    write_st(&hf.join("model-00001-of-00002.safetensors"), &[
        ("embed", "F16", vec![64, 8], pattern(1024, 4)),
        ("l0.w", "F16", vec![8, 8], pattern(128, 5)),
    ], None);
    write_st(&hf.join("model-00002-of-00002.safetensors"), &[
        ("l1.w", "F16", vec![8, 8], pattern(128, 6)),
        ("head", "F32", vec![8, 64], pattern(2048, 7)),
    ], Some(r#"{"format":"pt","note":"x"}"#));
    fs::write(hf.join("model.safetensors.index.json"),
        r#"{"metadata":{},"weight_map":{"embed":"model-00001-of-00002.safetensors","l0.w":"model-00001-of-00002.safetensors","l1.w":"model-00002-of-00002.safetensors","head":"model-00002-of-00002.safetensors"}}"#).unwrap();
    fs::write(hf.join("config.json"), r#"{"model_type":"test"}"#).unwrap();
    fs::write(hf.join("tokenizer.model"), [0u8, 159, 146, 150, 255, 1, 2]).unwrap(); // binary
    fs::write(hf.join("pytorch_model.bin"), b"ignored weights").unwrap();
    fs::create_dir(hf.join("subdir")).unwrap();

    for max_shard in [None, Some(1500u64)] {
        let out = dir.path().join(format!("atse-{max_shard:?}"));
        fs::create_dir_all(&out).unwrap();
        let opts = ImportOptions { max_shard_bytes: max_shard, ..small() };
        let rep = import_safetensors(&hf, &out.join("model.atse"), &opts).unwrap();
        assert_eq!(rep.tensors, 4);
        assert_eq!(rep.aux_files, ["config.json", "model.safetensors.index.json", "tokenizer.model"]);
        assert_eq!(rep.skipped_files, ["subdir/ (directory)"]);
        if max_shard.is_some() {
            assert!(rep.shard_files.len() >= 2, "expected sharded output: {:?}", rep.shard_files);
            assert!(rep.output.to_string_lossy().ends_with("model.atse.index.json"));
        }

        let m = ShardedModel::open(&rep.output).unwrap();
        assert_eq!(m.len(), 4 + 3, "4 weights + 3 embedded files");
        assert!(m.metadata().iter().any(|(k, v)| k == META_SKIPPED && v.contains("subdir")));
        drop(m);

        let back = dir.path().join(format!("back-{max_shard:?}"));
        export_safetensors(&rep.output, &back).unwrap();
        for name in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                     "model.safetensors.index.json", "config.json", "tokenizer.model"] {
            assert_eq!(fs::read(back.join(name)).unwrap(), fs::read(hf.join(name)).unwrap(), "{name} differs");
        }
        assert!(!back.join("pytorch_model.bin").exists());
    }
}

#[test]
fn rejects_malformed_sources() {
    let dir = tempfile::tempdir().unwrap();
    let dst = dir.path().join("x.atse");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("short", vec![1, 2, 3]),
        ("huge header", u64::MAX.to_le_bytes().to_vec()),
        ("bad json", { let mut v = 4u64.to_le_bytes().to_vec(); v.extend_from_slice(b"{{{{"); v }),
    ];
    for (what, bytes) in cases {
        let p = dir.path().join("bad.safetensors");
        fs::write(&p, bytes).unwrap();
        assert!(import_safetensors(&p, &dst, &small()).is_err(), "{what} accepted");
    }
    let p = dir.path().join("bad.safetensors");
    write_st(&p, &[("a", "F32", vec![3], pattern(8, 0))], None); // size mismatch: 3*4 != 8
    assert!(import_safetensors(&p, &dst, &small()).is_err());
    write_st(&p, &[("a", "F4", vec![2], pattern(1, 0))], None); // unsupported dtype
    let e = import_safetensors(&p, &dst, &small()).unwrap_err().to_string();
    assert!(e.contains("unsupported dtype"), "{e}");
    assert!(!dst.exists());
}
