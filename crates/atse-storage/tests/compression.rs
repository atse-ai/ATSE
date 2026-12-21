use std::borrow::Cow;
use std::fs;

use atse_compression::codec::CodecPolicy;
use atse_core::DType;
use atse_format::{Codec, QuantParams};
use atse_storage::{AtseFile, AtseWriter, StorageError, WriterOptions};

fn floatish(n: usize) -> Vec<u8> {
    // bf16-like: compressible high bytes, noisy low bytes.
    let mut x = 99u32;
    (0..n / 2)
        .flat_map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            [(x >> 24) as u8, 0x3C | ((x >> 9) & 3) as u8]
        })
        .collect()
}

fn opts(codec: CodecPolicy) -> WriterOptions {
    WriterOptions { alignment: 64, block_size: 1024, codec, threads: 3, ..WriterOptions::default() }
}

#[test]
fn every_codec_roundtrips_with_partial_reads() {
    let dir = tempfile::tempdir().unwrap();
    let data = floatish(10_000);
    for policy in [
        CodecPolicy::Fixed(Codec::Zstd),
        CodecPolicy::Fixed(Codec::Lz4),
        CodecPolicy::Fixed(Codec::ShuffleZstd),
        CodecPolicy::Adaptive { codec: Codec::ShuffleZstd, min_saving: 0.05 },
    ] {
        let p = dir.path().join("c.atse");
        let mut w = AtseWriter::create(&p, opts(policy)).unwrap();
        w.add_tensor("w", DType::BF16, &[5000], &data).unwrap();
        w.add_tensor("bytes", DType::U8, &[300], &data[..300]).unwrap(); // shuffle falls back to zstd
        w.finish().unwrap();
        let f = AtseFile::open(&p).unwrap();
        assert_eq!(f.header().version_minor, 1, "compressed files are v1.1");
        let t = f.tensor("w").unwrap();
        assert!(t.blocks.iter().all(|b| b.codec != Codec::Raw), "{policy:?}");
        if policy != CodecPolicy::Fixed(Codec::Lz4) {
            // LZ4 has no entropy coder and may expand float-like data (noisy low bytes).
            assert!(t.blocks.iter().map(|b| b.stored_size).sum::<u64>() < data.len() as u64, "{policy:?}");
        }
        let all = f.tensor_data("w").unwrap();
        assert!(matches!(all, Cow::Owned(_)));
        assert_eq!(&*all, &data[..]);
        for (off, len) in [(0u64, 1u64), (1000, 50), (1023, 2), (500, 9000), (9999, 1), (3072, 1024)] {
            assert_eq!(&*f.read_range("w", off, len).unwrap(), &data[off as usize..(off + len) as usize]);
        }
        assert_eq!(&*f.tensor_data("bytes").unwrap(), &data[..300]);
        assert!(f.verify().is_ok());
    }
}

#[test]
fn adaptive_keeps_incompressible_blocks_raw_and_zero_copy() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("a.atse");
    let mut x = 7u64;
    let noise: Vec<u8> = (0..4096).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
    let mut w = AtseWriter::create(&p, opts(CodecPolicy::Adaptive { codec: Codec::ShuffleZstd, min_saving: 0.05 })).unwrap();
    w.add_tensor("noise", DType::F16, &[2048], &noise).unwrap();
    w.finish().unwrap();
    let f = AtseFile::open(&p).unwrap();
    assert!(f.tensor("noise").unwrap().blocks.iter().all(|b| b.codec == Codec::Raw));
    assert!(matches!(f.tensor_data("noise").unwrap(), Cow::Borrowed(_)));
    assert_eq!(f.header().version_minor, 0, "files using only v1.0 features stay v1.0");
}

#[test]
fn corrupted_compressed_block_is_detected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("x.atse");
    let data = floatish(8192);
    for hashes in [true, false] {
        let mut w = AtseWriter::create(&p, WriterOptions { block_hashes: hashes, ..opts(CodecPolicy::Fixed(Codec::Zstd)) }).unwrap();
        w.add_tensor("w", DType::BF16, &[4096], &data).unwrap();
        w.finish().unwrap();
        let b = AtseFile::open(&p).unwrap().tensor("w").unwrap().blocks[2].clone();
        let mut bytes = fs::read(&p).unwrap();
        bytes[(b.offset + b.stored_size / 2) as usize] ^= 0xFF;
        bytes[(b.offset + b.stored_size - 1) as usize] ^= 0xFF;
        fs::write(&p, bytes).unwrap();
        let f = AtseFile::open(&p).unwrap();
        if hashes {
            assert_eq!(f.verify().failures, vec![("w".to_string(), 2)]);
        }
        // Without hashes, the codec must still refuse to return wrong data silently.
        match f.read_range("w", 2048, 1024) {
            Err(StorageError::CorruptBlock { block: 2, .. }) => {}
            Ok(got) => assert_ne!(&*got, &data[2048..3072], "corruption went unnoticed"),
            Err(e) => panic!("unexpected error {e}"),
        }
    }
}

#[test]
fn quantized_tensor_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("q.atse");
    let vals: Vec<f32> = (0..64 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0).collect();
    let raw = atse_compression::quant::from_f32(DType::BF16, &vals).unwrap();
    let params = QuantParams { bits: 4, symmetric: false, group_size: 32, sub6: false, uneven: false };
    let q = atse_compression::quant::quantize(DType::BF16, &[64, 128], &raw, params).unwrap();

    let mut w = AtseWriter::create(&p, opts(CodecPolicy::Fixed(Codec::Zstd))).unwrap();
    assert!(w.add_quantized_tensor("bad", DType::BF16, &[64, 128], params, &q.payload[1..]).is_err());
    assert!(w.add_quantized_tensor("bad", DType::I32, &[64, 128], params, &q.payload).is_err());
    w.add_quantized_tensor("w", DType::BF16, &[64, 128], params, &q.payload).unwrap();
    w.add_tensor("dense", DType::BF16, &[64, 128], &raw).unwrap();
    w.finish().unwrap();

    let f = AtseFile::open(&p).unwrap();
    let t = f.tensor("w").unwrap();
    assert_eq!(t.raw_size, q.layout.total);
    assert_eq!(&*f.tensor_data("w").unwrap(), &q.payload[..], "payload preserved exactly");
    let deq = f.dense_data("w").unwrap();
    assert_eq!(deq.len(), raw.len());
    let back = atse_compression::quant::to_f32(DType::BF16, &deq).unwrap();
    let orig = atse_compression::quant::to_f32(DType::BF16, &raw).unwrap();
    let e = atse_compression::quant::error_stats(&orig, &back);
    assert!(e.rel_l2 < 0.1 && e.rel_l2 > 0.0, "{e:?}");
    assert_eq!(&*f.dense_data("dense").unwrap(), &raw[..]);
    assert!(f.verify().is_ok());
}

#[test]
fn exp_rans_codec_is_exact_and_marks_v1_2() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("e.atse");
    let vals: Vec<f32> = (0..20_000).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 20_000.0).collect();
    let bf: Vec<u8> = atse_compression::quant::from_f32(DType::BF16, &vals).unwrap();
    let f32b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut w = AtseWriter::create(&p, opts(CodecPolicy::Fixed(Codec::ExpRans))).unwrap();
    w.add_tensor("bf", DType::BF16, &[20_000], &bf).unwrap();
    w.add_tensor("f32", DType::F32, &[20_000], &f32b).unwrap();
    w.add_tensor("ints", DType::I32, &[100], &[7u8; 400]).unwrap(); // non-float: falls back to zstd
    w.finish().unwrap();
    let f = AtseFile::open(&p).unwrap();
    assert_eq!(f.header().version_minor, 2);
    assert!(f.tensor("bf").unwrap().blocks.iter().all(|b| b.codec == Codec::ExpRans));
    assert!(f.tensor("ints").unwrap().blocks.iter().all(|b| b.codec == Codec::Zstd));
    assert_eq!(&*f.tensor_data("bf").unwrap(), &bf[..]);
    assert_eq!(&*f.tensor_data("f32").unwrap(), &f32b[..]);
    assert_eq!(&*f.read_range("bf", 1001, 3000).unwrap(), &bf[1001..4001]);
    let stored: u64 = f.tensor("bf").unwrap().blocks.iter().map(|b| b.stored_size).sum();
    assert!(stored < bf.len() as u64, "exp-rans should shrink bf16");
    assert!(f.verify().is_ok());
}

#[test]
fn vq_tensor_roundtrip_and_validation() {
    use atse_format::VqParams;
    use half::f16;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("v.atse");
    let params = VqParams::new(4, 2, 8);
    // 2 rows x 8 cols -> 4 vectors; 2 scales; codebook 4 x 4.
    let mut payload = vec![0u8, 1, 2, 3];
    for s in [1.0f32, 0.5] {
        payload.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    for c in 0..16 {
        payload.extend_from_slice(&f16::from_f32(c as f32).to_le_bytes());
    }
    let mut w = AtseWriter::create(&p, opts(CodecPolicy::Raw)).unwrap();
    let mut bad = payload.clone();
    bad[0] = 9;
    assert!(w.add_vq_tensor("bad", DType::BF16, &[2, 8], params, &bad).is_err(), "index >= codebook");
    assert!(w.add_vq_tensor("bad", DType::BF16, &[2, 8], params, &payload[1..]).is_err(), "short payload");
    w.add_vq_tensor("w", DType::F32, &[2, 8], params, &payload).unwrap();
    w.finish().unwrap();
    let f = AtseFile::open(&p).unwrap();
    assert_eq!(f.header().version_minor, 2);
    let d = f.dense_data("w").unwrap();
    let got: Vec<f32> = d.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let want: Vec<f32> = [0, 1, 2, 3, 4, 5, 6, 7].iter().map(|&x| x as f32)
        .chain([8, 9, 10, 11, 12, 13, 14, 15].iter().map(|&x| x as f32 * 0.5)).collect();
    assert_eq!(got, want);
    assert_eq!(&*f.tensor_data("w").unwrap(), &payload[..], "payload preserved exactly");
}
