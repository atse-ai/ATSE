//! Replace or add embedded files (`atse.file/<name>`) of an .atse file in place, without rewriting the weights.
//!
//! Usage: `patch_files <file.atse> <backup_dir> <name>=<path> [<name>=<path> ...]`
//!
//! 1. Saves to `<backup_dir>` the header, the index and the stored bytes of every block that will be replaced
//!    (`undo.txt` lists their offsets), so the change can be undone byte for byte.
//! 2. Appends the new file blocks and a new index after the current end of the file, then rewrites the header
//!    (one 128-byte write: until then the file is still the old, valid file).
//! 3. Zeroes the replaced blocks and the old index, so no old text is left in the file.
//! 4. Reopens the file (header CRC, index hash, layout validation) and checks every new block hash and content.
//!
//! Weight tensors are never read or written.

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use atse_core::DType;
use atse_format::{align_up, validate, BlockEntry, Codec, Encoding, Header, Index, TensorEntry, HEADER_SIZE};

const PREFIX: &str = "atse.file/";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: patch_files <file.atse> <backup_dir> <name>=<path> ...".into());
    }
    let path = PathBuf::from(&args[1]);
    let backup = PathBuf::from(&args[2]);
    let mut repl: Vec<(String, Vec<u8>)> = Vec::new();
    for a in &args[3..] {
        let (n, p) = a.split_once('=').ok_or(format!("bad argument {a}"))?;
        repl.push((n.to_string(), fs::read(p).map_err(|e| format!("{p}: {e}"))?));
    }

    let mut f = OpenOptions::new().read(true).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut hb = [0u8; HEADER_SIZE];
    f.read_exact(&mut hb).map_err(|e| e.to_string())?;
    let h = Header::decode(&hb).map_err(|e| e.to_string())?;
    let mut ib = vec![0u8; h.index_size as usize];
    f.seek(SeekFrom::Start(h.index_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut ib).map_err(|e| e.to_string())?;
    if *blake3::hash(&ib).as_bytes() != h.index_hash {
        return Err("index hash mismatch: file is damaged, not touching it".into());
    }
    let hashes = h.flags.block_hashes();
    let mut idx = Index::decode(&ib, hashes).map_err(|e| e.to_string())?;
    validate(&h, &idx, file_len).map_err(|e| e.to_string())?;

    // 1. Backup.
    fs::create_dir_all(&backup).map_err(|e| e.to_string())?;
    fs::write(backup.join("header.bin"), hb).map_err(|e| e.to_string())?;
    fs::write(backup.join("index.bin"), &ib).map_err(|e| e.to_string())?;
    let mut undo = format!("file {}\nfile_len {file_len}\nindex_offset {}\nindex_size {}\n", path.display(), h.index_offset, h.index_size);
    let mut old_blocks: Vec<(u64, u64)> = Vec::new();
    for (name, _) in &repl {
        let key = format!("{PREFIX}{name}");
        if let Some(t) = idx.tensors.iter().find(|t| t.name == key) {
            for (i, b) in t.blocks.iter().enumerate() {
                let mut buf = vec![0u8; b.stored_size as usize];
                f.seek(SeekFrom::Start(b.offset)).map_err(|e| e.to_string())?;
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                let fname = format!("{}.{i}.stored", name.replace(['/', '\\'], "_"));
                fs::write(backup.join(&fname), &buf).map_err(|e| e.to_string())?;
                undo += &format!("block {} {} {} {fname}\n", b.offset, b.stored_size, b.codec.name());
                old_blocks.push((b.offset, b.stored_size));
            }
        } else {
            undo += &format!("added {key}\n");
        }
    }
    fs::write(backup.join("undo.txt"), undo).map_err(|e| e.to_string())?;

    // 2. Append new blocks + new index after the end of the file.
    let align = h.alignment as u64;
    let template = idx.tensors.iter().find(|t| t.name.starts_with(PREFIX)).cloned();
    let block_size = template.as_ref().map(|t| t.block_size).unwrap_or(16 << 20);
    let mut pos = align_up(file_len, align).ok_or("offset overflow")?;
    let mut writes: Vec<(u64, Vec<u8>)> = Vec::new();
    for (name, data) in &repl {
        let key = format!("{PREFIX}{name}");
        let mut blocks = Vec::new();
        for chunk in data.chunks(block_size as usize) {
            pos = align_up(pos, align).ok_or("offset overflow")?;
            blocks.push(BlockEntry {
                offset: pos,
                stored_size: chunk.len() as u64,
                raw_size: chunk.len() as u64,
                codec: Codec::Raw,
                hash: hashes.then(|| *blake3::hash(chunk).as_bytes()),
            });
            writes.push((pos, chunk.to_vec()));
            pos += chunk.len() as u64;
        }
        let entry = TensorEntry {
            name: key.clone(),
            dtype: DType::U8,
            shape: vec![data.len() as u64],
            encoding: Encoding::Dense,
            encoding_params: Vec::new(),
            raw_size: data.len() as u64,
            block_size,
            blocks,
        };
        match idx.tensors.iter_mut().find(|t| t.name == key) {
            Some(t) => *t = entry,
            None => idx.tensors.push(entry),
        }
    }
    let new_ib = idx.encode(hashes).map_err(|e| e.to_string())?;
    let index_offset = align_up(pos, 8).ok_or("offset overflow")?;
    let nh = Header {
        data_size: index_offset - h.data_offset,
        index_offset,
        index_size: new_ib.len() as u64,
        index_hash: *blake3::hash(&new_ib).as_bytes(),
        ..h.clone()
    };
    validate(&nh, &idx, index_offset + new_ib.len() as u64).map_err(|e| format!("new layout invalid: {e}"))?;
    for (off, d) in &writes {
        f.seek(SeekFrom::Start(*off)).map_err(|e| e.to_string())?;
        f.write_all(d).map_err(|e| e.to_string())?;
    }
    f.seek(SeekFrom::Start(index_offset)).map_err(|e| e.to_string())?;
    f.write_all(&new_ib).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    // Switch: the header now points at the new index.
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    f.write_all(&nh.encode()).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;

    // 3. Zero the replaced blocks and the old index.
    old_blocks.push((h.index_offset, h.index_size));
    for (off, len) in &old_blocks {
        f.seek(SeekFrom::Start(*off)).map_err(|e| e.to_string())?;
        f.write_all(&vec![0u8; *len as usize]).map_err(|e| e.to_string())?;
    }
    f.sync_all().map_err(|e| e.to_string())?;
    drop(f);

    // 4. Reopen and check.
    verify(&path, &repl)?;
    println!("patched {} ({} files, file {} -> {} bytes)", path.display(), repl.len(), file_len, index_offset + new_ib.len() as u64);
    Ok(())
}

fn verify(path: &Path, repl: &[(String, Vec<u8>)]) -> Result<(), String> {
    let r = atse_storage::AtseFile::open(path).map_err(|e| format!("reopen failed: {e}"))?;
    for (name, data) in repl {
        let key = format!("{PREFIX}{name}");
        let t = r.tensor(&key).ok_or(format!("{key} missing after patch"))?;
        let mut got = Vec::new();
        for i in 0..t.blocks.len() {
            got.extend_from_slice(r.block_stored_bytes(&key, i).map_err(|e| e.to_string())?);
        }
        if &got != data {
            return Err(format!("{key}: content differs after patch"));
        }
    }
    Ok(())
}
