use std::borrow::Cow;
use std::fs;
use std::path::Path;

use atse_core::DType;
use atse_format::FormatError;
use atse_storage::{AtseFile, AtseWriter, StorageError, WriterOptions};

/// Deterministic pseudo-random bytes (no external RNG dependency).
fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn small_opts(hashes: bool) -> WriterOptions {
    WriterOptions { alignment: 64, block_size: 256, block_hashes: hashes, ..WriterOptions::default() }
}

struct Spec {
    name: &'static str,
    dtype: DType,
    shape: Vec<u64>,
}

fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "embed.weight", dtype: DType::BF16, shape: vec![37, 19] }, // 1406 B, 6 blocks, ragged tail
        Spec { name: "norm.weight", dtype: DType::F32, shape: vec![64] },       // exactly one block
        Spec { name: "scalar", dtype: DType::F64, shape: vec![] },
        Spec { name: "empty", dtype: DType::F16, shape: vec![0, 128] },
        Spec { name: "ids", dtype: DType::I64, shape: vec![3, 32] },            // 768 B = 3 full blocks
        Spec { name: "mask", dtype: DType::Bool, shape: vec![5] },
    ]
}

fn write_sample(path: &Path, opts: WriterOptions) -> Vec<(String, Vec<u8>)> {
    let mut w = AtseWriter::create(path, opts).unwrap();
    w.add_metadata("atse.source", "unit-test").unwrap();
    w.add_metadata("config.json", r#"{"hidden_size": 19}"#).unwrap();
    let mut out = Vec::new();
    for (i, s) in specs().iter().enumerate() {
        let n = atse_core::checked_byte_size(s.dtype, &s.shape).unwrap() as usize;
        let data = bytes(i as u64 + 1, n);
        w.add_tensor(s.name, s.dtype, &s.shape, &data).unwrap();
        out.push((s.name.to_string(), data));
    }
    w.finish().unwrap();
    out
}

#[test]
fn roundtrip_all_option_combinations() {
    let dir = tempfile::tempdir().unwrap();
    for (k, opts) in [
        small_opts(true),
        small_opts(false),
        WriterOptions { alignment: 4096, block_size: 4096, block_hashes: true, ..WriterOptions::default() },
        WriterOptions::default(),
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("m{k}.atse"));
        let expected = write_sample(&path, opts.clone());
        let f = AtseFile::open(&path).unwrap();

        assert_eq!(f.metadata_value("atse.source"), Some("unit-test"));
        assert_eq!(f.metadata().len(), 2);
        assert_eq!(f.tensors().len(), expected.len());
        // File order is preserved.
        let names: Vec<_> = f.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, specs().iter().map(|s| s.name).collect::<Vec<_>>());

        for (spec, (name, data)) in specs().iter().zip(&expected) {
            let t = f.tensor(name).unwrap();
            assert_eq!(t.dtype, spec.dtype);
            assert_eq!(t.shape, spec.shape);
            assert_eq!(t.raw_size, data.len() as u64);
            for b in &t.blocks {
                assert_eq!(b.offset % opts.alignment as u64, 0, "block misaligned");
            }
            let got = f.tensor_data(name).unwrap();
            assert_eq!(&*got, &data[..], "{name} mismatch");
            assert!(matches!(got, Cow::Borrowed(_)), "{name} should be zero-copy");
        }

        let rep = f.verify();
        assert!(rep.is_ok());
        assert_eq!(rep.hashes_present, opts.block_hashes);
        if opts.block_hashes {
            assert_eq!(rep.bytes_checked, expected.iter().map(|(_, d)| d.len() as u64).sum::<u64>());
        }
        assert!(!dir.path().join(format!("m{k}.atse.tmp")).exists());
    }
}

#[test]
fn partial_reads_across_block_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.atse");
    let expected = write_sample(&path, small_opts(true));
    let f = AtseFile::open(&path).unwrap();
    let (name, data) = &expected[0]; // 1406 bytes, block 256
    let n = data.len() as u64;
    let cases = [(0, 1), (0, n), (255, 2), (256, 256), (100, 900), (n - 1, 1), (n, 0), (1000, 406)];
    for (off, len) in cases {
        let got = f.read_range(name, off, len).unwrap();
        assert_eq!(&*got, &data[off as usize..(off + len) as usize], "range {off}+{len}");
        let mut buf = vec![0u8; len as usize];
        f.read_into(name, off, &mut buf).unwrap();
        assert_eq!(buf, &data[off as usize..(off + len) as usize]);
    }
    for (off, len) in [(n, 1), (0, n + 1), (u64::MAX, 2)] {
        assert!(matches!(f.read_range(name, off, len), Err(StorageError::OutOfRange { .. })));
    }
    assert!(matches!(f.tensor_data("nope"), Err(StorageError::TensorNotFound(_))));
}

#[test]
fn streaming_writer_and_short_source() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.atse");
    let data = bytes(42, 10_000 * 4);
    let mut w = AtseWriter::create(&path, small_opts(true)).unwrap();
    w.add_tensor_from_reader("big", DType::F32, &[10_000], &mut &data[..]).unwrap();
    w.finish().unwrap();
    let f = AtseFile::open(&path).unwrap();
    assert_eq!(f.tensor("big").unwrap().blocks.len(), data.len().div_ceil(256));
    assert_eq!(&*f.tensor_data("big").unwrap(), &data[..]);

    // A short source poisons the writer and leaves nothing behind.
    let path2 = dir.path().join("short.atse");
    let mut w = AtseWriter::create(&path2, small_opts(true)).unwrap();
    let short = [0u8; 100];
    assert!(w.add_tensor_from_reader("t", DType::F32, &[100], &mut &short[..]).is_err());
    assert!(matches!(w.add_tensor("u", DType::U8, &[1], &[0]), Err(StorageError::WriterPoisoned)));
    assert!(matches!(w.finish(), Err(StorageError::WriterPoisoned)));
    assert!(!path2.exists());
    assert!(!dir.path().join("short.atse.tmp").exists());
}

#[test]
fn writer_rejects_bad_input() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.atse");
    assert!(AtseWriter::create(&path, WriterOptions { alignment: 48, ..small_opts(true) }).is_err());
    assert!(AtseWriter::create(&path, WriterOptions { block_size: 100, ..small_opts(true) }).is_err());

    let mut w = AtseWriter::create(&path, small_opts(true)).unwrap();
    assert!(w.add_tensor("a", DType::F32, &[4], &[0u8; 15]).is_err(), "wrong length");
    w.add_tensor("a", DType::F32, &[4], &[0u8; 16]).unwrap();
    assert!(w.add_tensor("a", DType::F32, &[4], &[0u8; 16]).is_err(), "duplicate");
    assert!(w.add_tensor("", DType::F32, &[4], &[0u8; 16]).is_err(), "empty name");
    assert!(w.add_tensor("o", DType::F32, &[u64::MAX, 4], &[]).is_err(), "overflow");
    w.add_metadata("k", "v").unwrap();
    assert!(w.add_metadata("k", "w").is_err());
    drop(w); // not finished
    assert!(!path.exists());
    assert!(!dir.path().join("bad.atse.tmp").exists());
}

fn corrupt(path: &Path, at: usize) {
    let mut b = fs::read(path).unwrap();
    b[at] ^= 0x5A;
    fs::write(path, b).unwrap();
}

#[test]
fn detects_data_corruption_in_the_right_block() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.atse");
    write_sample(&path, small_opts(true));
    let off = AtseFile::open(&path).unwrap().tensor("embed.weight").unwrap().blocks[3].offset;
    corrupt(&path, off as usize + 7);
    let f = AtseFile::open(&path).unwrap(); // structure still valid
    let rep = f.verify();
    assert_eq!(rep.failures, vec![("embed.weight".to_string(), 3)]);
    assert!(f.verify_tensor("norm.weight").unwrap().is_ok());
}

#[test]
fn detects_header_index_and_truncation_damage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.atse");
    write_sample(&path, small_opts(true));
    let pristine = fs::read(&path).unwrap();
    let f = AtseFile::open(&path).unwrap();
    let index_off = f.header().index_offset as usize;
    drop(f);

    let reopen = |bytes: &[u8]| {
        fs::write(&path, bytes).unwrap();
        AtseFile::open(&path).err().expect("damaged file must not open")
    };

    let mut b = pristine.clone();
    b[0] = 0;
    assert!(matches!(reopen(&b), StorageError::Format { source: FormatError::BadMagic, .. }));

    let mut b = pristine.clone();
    b[33] ^= 1; // data_offset
    assert!(matches!(reopen(&b), StorageError::Format { source: FormatError::HeaderChecksum { .. }, .. }));

    let mut b = pristine.clone();
    b[index_off + 10] ^= 1;
    assert!(matches!(reopen(&b), StorageError::IndexHashMismatch { .. }));

    for cut in [0, 7, 64, 127, index_off, pristine.len() - 1] {
        assert!(matches!(reopen(&pristine[..cut]), StorageError::Format { .. }), "cut at {cut} accepted");
    }

    fs::write(&path, b"not an atse file at all, just some text that is long enough to fill a header region of 128 bytes......................").unwrap();
    assert!(matches!(AtseFile::open(&path), Err(StorageError::Format { source: FormatError::BadMagic, .. })));
}

#[test]
fn overwrites_existing_file_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.atse");
    write_sample(&path, small_opts(true));
    let mut w = AtseWriter::create(&path, small_opts(true)).unwrap();
    w.add_tensor("only", DType::U8, &[3], &[1, 2, 3]).unwrap();
    w.finish().unwrap();
    let f = AtseFile::open(&path).unwrap();
    assert_eq!(f.tensors().len(), 1);
    assert_eq!(&*f.tensor_data("only").unwrap(), &[1, 2, 3]);
}
