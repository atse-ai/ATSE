//! I/O smoke benchmark: write, open, verify and read a synthetic file.
//!
//! `cargo run --release -p atse-storage --example io_smoke -- <out.atse> [size_mib]`
//!
//! Notes on interpretation: the read/verify numbers right after writing are
//! usually served from the OS page cache, not the disk. This is a sanity
//! check of engine overhead, not a cold-storage benchmark.

use std::time::Instant;

use atse_core::DType;
use atse_storage::{AtseFile, AtseWriter, WriterOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: io_smoke <out.atse> [size_mib]")?;
    let size_mib: u64 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1024);
    const TENSOR_MIB: u64 = 64;
    let n_tensors = size_mib.div_ceil(TENSOR_MIB);
    let elems = TENSOR_MIB * 1024 * 1024 / 2; // bf16
    let chunk: Vec<u8> = (0..elems * 2).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let gib = (n_tensors * TENSOR_MIB) as f64 / 1024.0;

    let t0 = Instant::now();
    let mut w = AtseWriter::create(&path, WriterOptions::default())?;
    for i in 0..n_tensors {
        w.add_tensor(&format!("layers.{i}.weight"), DType::BF16, &[elems / 4096, 4096], &chunk)?;
    }
    w.finish()?;
    let tw = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let f = AtseFile::open(&path)?;
    let to = t0.elapsed();

    let t0 = Instant::now();
    let rep = f.verify();
    let tv = t0.elapsed().as_secs_f64();
    assert!(rep.is_ok());

    let t0 = Instant::now();
    let mut acc = 0u64;
    for t in f.tensors() {
        let d = f.tensor_data(&t.name)?;
        acc = acc.wrapping_add(d.iter().step_by(4096).map(|&b| b as u64).sum::<u64>());
    }
    let tr = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut buf = vec![0u8; 4096];
    let tname = &f.tensors()[f.tensors().len() / 2].name;
    for k in 0..10_000u64 {
        f.read_into(tname, (k * 7919 * 4096) % (elems * 2 - 4096), &mut buf)?;
    }
    let tp = t0.elapsed().as_secs_f64();

    println!("size: {gib:.2} GiB in {n_tensors} tensors, file {} bytes", f.file_size());
    println!("write (blake3 + fsync + rename): {tw:.2} s = {:.2} GiB/s", gib / tw);
    println!("open (header + index validate):  {to:?}");
    println!("verify (blake3, 1 thread):       {tv:.2} s = {:.2} GiB/s", gib / tv);
    println!("zero-copy touch every page:      {tr:.2} s = {:.2} GiB/s (checksum {acc})", gib / tr);
    println!("10k random 4 KiB partial reads:  {:.1} us/read", tp * 1e6 / 10_000.0);
    Ok(())
}
