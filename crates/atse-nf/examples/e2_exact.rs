//! E2: ATSE-NF Exact on a real model. Verifies bit-exact reconstruction of
//! every BF16 tensor and measures size and throughput for several block sizes.
//! `cargo run --release -p atse-nf --example e2_exact -- <model.atse>`
use std::time::Instant;

use atse_nf::exact::{decode_block, encode_tensor, FloatKind};
use atse_storage::AtseFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: e2_exact <model.atse>")?;
    let f = AtseFile::open(&path)?;
    let tensors: Vec<(String, Vec<u8>)> = f
        .tensors()
        .iter()
        .filter(|t| t.dtype == atse_core::DType::BF16)
        .map(|t| (t.name.clone(), f.tensor_data(&t.name).unwrap().to_vec()))
        .collect();
    let raw: usize = tensors.iter().map(|t| t.1.len()).sum();
    let params = raw / 2;
    println!("{} bf16 tensors, {params} params", tensors.len());
    for block_elems in [4096usize, 65536, 1 << 20] {
        // Encode (blocks of all tensors in parallel).
        let t0 = Instant::now();
        let enc: Vec<Vec<Vec<u8>>> = std::thread::scope(|s| {
            let hs: Vec<_> = tensors.iter().map(|(_, d)| s.spawn(move || encode_tensor(FloatKind::Bf16, d, block_elems).unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let te = t0.elapsed().as_secs_f64();
        let stored: usize = enc.iter().flatten().map(Vec::len).sum();
        let raw_blocks = enc.iter().flatten().filter(|b| b[0] == 0).count();
        // Decode + verify (parallel).
        let t0 = Instant::now();
        let ok = std::thread::scope(|s| {
            let hs: Vec<_> = tensors
                .iter()
                .zip(&enc)
                .map(|((_, d), blocks)| {
                    s.spawn(move || {
                        let mut out = vec![0u8; d.len()];
                        for (i, b) in blocks.iter().enumerate() {
                            let st = i * block_elems * 2;
                            let en = (st + block_elems * 2).min(d.len());
                            decode_block(FloatKind::Bf16, b, &mut out[st..en]).unwrap();
                        }
                        out == *d
                    })
                })
                .collect();
            hs.into_iter().all(|h| h.join().unwrap())
        });
        let td = t0.elapsed().as_secs_f64();
        // Single-thread decode throughput on the largest tensor.
        let (bi, big) = tensors.iter().enumerate().max_by_key(|(_, t)| t.1.len()).unwrap();
        let mut out = vec![0u8; big.1.len()];
        let t0 = Instant::now();
        for (i, b) in enc[bi].iter().enumerate() {
            let st = i * block_elems * 2;
            let en = (st + block_elems * 2).min(out.len());
            decode_block(FloatKind::Bf16, b, &mut out[st..en])?;
        }
        let t1 = t0.elapsed().as_secs_f64();
        println!(
            "block {block_elems:>8} elems: {:.4} bits/weight (x{:.4}), raw-fallback blocks {raw_blocks}, exact={ok}, \
             encode {:.2} GB/s, decode+verify {:.2} GB/s (24 threads), decode 1 thread {:.2} GB/s",
            stored as f64 * 8.0 / params as f64,
            raw as f64 / stored as f64,
            raw as f64 / te / 1e9,
            raw as f64 / td / 1e9,
            big.1.len() as f64 / t1 / 1e9
        );
        assert!(ok, "reconstruction not exact");
    }
    Ok(())
}
