//! Print the header, metadata keys and tensor table of an `.atse` file, then
//! run a full integrity check.
//!
//! `cargo run -p atse-storage --example inspect -- path/to/model.atse`

use std::time::Instant;

use atse_storage::AtseFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect <file.atse>")?;
    let t0 = Instant::now();
    let f = AtseFile::open(&path)?;
    let open_time = t0.elapsed();
    let h = f.header();
    println!("{path}: ATSE v{}.{}, {} bytes, alignment {}, block hashes: {}",
        h.version_major, h.version_minor, f.file_size(), h.alignment, h.flags.block_hashes());
    println!("opened (header + index validated) in {open_time:?}");
    println!("metadata ({}):", f.metadata().len());
    for (k, v) in f.metadata() {
        println!("  {k} = {} bytes", v.len());
    }
    println!("tensors ({}):", f.tensors().len());
    for t in f.tensors() {
        println!("  {:<48} {:<8} {:<20} {:>12} B  {} block(s)",
            t.name, t.dtype.to_string(), format!("{:?}", t.shape), t.raw_size, t.blocks.len());
    }
    let t0 = Instant::now();
    let rep = f.verify();
    let dt = t0.elapsed();
    println!("verify: {} blocks, {} bytes in {dt:?}: {}",
        rep.blocks_checked, rep.bytes_checked,
        if !rep.hashes_present { "no block hashes stored" } else if rep.is_ok() { "OK" } else { "FAILED" });
    for (name, b) in &rep.failures {
        println!("  corrupted: {name} block {b}");
    }
    if !rep.is_ok() {
        std::process::exit(1);
    }
    Ok(())
}
