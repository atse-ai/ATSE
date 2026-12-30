//! Many small rows of a table that stays on disk (2026-12-24, the n-gram memory: 16 rows of 68 bytes per token). A pool of
//! threads, each with its own handle past the file cache, keeps the drive's queue full: ~360,000 rows a second where page
//! faults or cached reads give a third of it. Jobs run in the background, so the next prompt piece's rows are read while
//! the GPU computes. Rows read lately stay in a small cache.
//!
//! The file must not be memory-mapped in this process while it is read: Windows then routes direct reads through the
//! mapping's cache and they crawl.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

const PAGE: u64 = 4096;
const THREADS: usize = 128;
/// Rows a thread takes at once.
const TAKE: usize = 8;
/// Rows in the cache (a power of two; one place per row number).
const SLOTS: usize = 1 << 18;

/// The rows of one part of the table: file and position of its first byte.
#[derive(Clone)]
pub struct Part {
    pub path: PathBuf,
    pub offset: u64,
}

struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
    row: usize,
}

struct Queue {
    jobs: VecDeque<Arc<Job>>,
    stop: bool,
}

/// Rows being read.
pub struct Job {
    /// (file, offset, where in `data`) per row to read
    reads: Vec<(u32, u64, u32)>,
    /// the distinct rows' bytes, cached ones already in place
    data: UnsafeCell<Vec<u8>>,
    /// distinct rows in ascending order
    ids: Vec<u64>,
    next: AtomicUsize,
    left: AtomicUsize,
    dropped: AtomicBool,
    done: Mutex<Option<io::Error>>,
    ready: Condvar,
}

// SAFETY: `data` is written by the pool, every read at its own place, and only read after `left` reached 0.
unsafe impl Sync for Job {}

impl Job {
    /// The rest of this job is not needed.
    pub fn cancel(&self) {
        self.dropped.store(true, Ordering::Relaxed);
    }

    fn wait(&self) -> io::Result<()> {
        let mut g = self.done.lock().expect("row reader");
        while self.left.load(Ordering::Acquire) > 0 {
            g = self.ready.wait(g).expect("row reader");
        }
        g.take().map_or(Ok(()), Err)
    }

    fn run(&self, files: &[File], row: usize, buf: &mut [u8]) {
        loop {
            let i = self.next.fetch_add(TAKE, Ordering::Relaxed);
            if i >= self.reads.len() {
                return;
            }
            let part = &self.reads[i..(i + TAKE).min(self.reads.len())];
            let mut err = None;
            for &(f, off, at) in part {
                if self.dropped.load(Ordering::Relaxed) {
                    err = Some(io::Error::other("dropped"));
                    break;
                }
                // SAFETY: `at` < distinct rows, and no two reads share it.
                let out = unsafe { std::slice::from_raw_parts_mut((*self.data.get()).as_mut_ptr().add(at as usize * row), row) };
                if let Err(e) = read_row(&files[f as usize], off, out, buf) {
                    err = Some(e);
                    break;
                }
            }
            if let Some(e) = err {
                self.done.lock().expect("row reader").get_or_insert(e);
            }
            if self.left.fetch_sub(part.len(), Ordering::AcqRel) == part.len() {
                let _g = self.done.lock().expect("row reader");
                self.ready.notify_all();
            }
        }
    }
}

#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, off)
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, off)
}

/// `buf`: page-aligned, room for the row's pages.
fn read_row(f: &File, off: u64, out: &mut [u8], buf: &mut [u8]) -> io::Result<()> {
    let start = off / PAGE * PAGE;
    let at = (off - start) as usize;
    let len = (at + out.len()).next_multiple_of(PAGE as usize);
    let mut got = 0;
    // a short read ends at a page (then go on) or at the end of the file (then the row is there, or the file is cut)
    while got < at + out.len() {
        match read_at(f, &mut buf[got..len], start + got as u64) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the table's file ends before this row")),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    out.copy_from_slice(&buf[at..at + out.len()]);
    Ok(())
}

/// Past the file cache where the system can (Windows, 4 KiB sectors); else an ordinary handle for random reads.
fn open(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let with = |flags: u32| std::fs::OpenOptions::new().read(true).custom_flags(flags).open(path);
        let f = with(0x2000_0000)?;   // FILE_FLAG_NO_BUFFERING
        let mut b = vec![0u8; 2 * PAGE as usize];
        let at = b.as_ptr().align_offset(PAGE as usize);
        if read_at(&f, &mut b[at..at + PAGE as usize], 0).is_ok() {
            return Ok(f);
        }
        with(0x1000_0000)   // FILE_FLAG_RANDOM_ACCESS
    }
    #[cfg(not(windows))]
    File::open(path)
}

fn worker(sh: &Shared, files: &[File]) {
    let len = (PAGE as usize + sh.row).next_multiple_of(PAGE as usize) + PAGE as usize;
    let mut raw = vec![0u8; len + PAGE as usize];
    let at = raw.as_ptr().align_offset(PAGE as usize);
    let buf = &mut raw[at..at + len];
    loop {
        let job = {
            let mut q = sh.queue.lock().expect("row reader");
            loop {
                if q.stop {
                    return;
                }
                while q.jobs.front().is_some_and(|j| j.next.load(Ordering::Relaxed) >= j.reads.len()) {
                    q.jobs.pop_front();
                }
                match q.jobs.front() {
                    Some(j) => break j.clone(),
                    None => q = sh.work.wait(q).expect("row reader"),
                }
            }
        };
        job.run(files, sh.row, buf);
    }
}

struct Cache {
    /// row number + 1 per place, 0 = empty
    ids: Vec<u64>,
    data: Vec<u8>,
}

pub struct RowFile {
    parts: Vec<(u32, u64)>,
    /// rows per part
    rows: u64,
    row: usize,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    cache: Mutex<Cache>,
}

impl RowFile {
    /// `parts` of `rows` rows of `row` bytes each.
    pub fn open(parts: &[Part], rows: u64, row: usize) -> io::Result<RowFile> {
        let mut paths: Vec<&Path> = Vec::new();
        let mut places = Vec::new();
        for p in parts {
            let i = paths.iter().position(|q| *q == p.path).unwrap_or_else(|| {
                paths.push(&p.path);
                paths.len() - 1
            });
            places.push((i as u32, p.offset));
        }
        let shared = Arc::new(Shared { queue: Mutex::new(Queue { jobs: VecDeque::new(), stop: false }), work: Condvar::new(), row });
        let mut me = RowFile { parts: places, rows, row, shared, threads: Vec::new(),
                               cache: Mutex::new(Cache { ids: vec![0; SLOTS], data: vec![0; SLOTS * row] }) };
        for _ in 0..THREADS {
            // a handle per thread: reads through one handle wait for each other
            let files = paths.iter().map(|p| open(p)).collect::<io::Result<Vec<File>>>()?;
            let sh = me.shared.clone();
            me.threads.push(std::thread::Builder::new().name("rows".into()).stack_size(128 << 10).spawn(move || worker(&sh, &files))?);
        }
        Ok(me)
    }

    pub fn row_bytes(&self) -> usize {
        self.row
    }

    /// Start reading rows `ids` (any order, repeats are read once), before the jobs that wait already if `first`.
    pub fn read(&self, ids: &[u64], first: bool) -> Arc<Job> {
        let mut uniq = ids.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let mut data = vec![0u8; uniq.len() * self.row];
        let mut reads = Vec::new();
        {
            let c = self.cache.lock().expect("row cache");
            for (i, &id) in uniq.iter().enumerate() {
                let s = id as usize % SLOTS;
                if c.ids[s] == id + 1 {
                    data[i * self.row..(i + 1) * self.row].copy_from_slice(&c.data[s * self.row..(s + 1) * self.row]);
                } else {
                    let (f, off) = self.parts[(id / self.rows) as usize];
                    reads.push((f, off + id % self.rows * self.row as u64, i as u32));
                }
            }
        }
        let n = reads.len();
        let job = Arc::new(Job { reads, data: UnsafeCell::new(data), ids: uniq, next: AtomicUsize::new(0), left: AtomicUsize::new(n),
                                 dropped: AtomicBool::new(false), done: Mutex::new(None), ready: Condvar::new() });
        if n > 0 {
            let mut q = self.shared.queue.lock().expect("row reader");
            if first { q.jobs.push_front(job.clone()) } else { q.jobs.push_back(job.clone()) }
            drop(q);
            if n >= THREADS * TAKE {
                self.shared.work.notify_all();
            } else {
                (0..n.div_ceil(TAKE)).for_each(|_| self.shared.work.notify_one());
            }
        }
        job
    }

    /// Wait for `job` and copy its rows `ids`, in this order, to `out`.
    pub fn take(&self, job: &Job, ids: &[u64], out: &mut Vec<u8>) -> io::Result<()> {
        job.wait()?;
        // SAFETY: no reads are left, nobody writes any more.
        let data = unsafe { &*job.data.get() };
        let row = |i: usize| &data[i * self.row..(i + 1) * self.row];
        out.clear();
        out.reserve(ids.len() * self.row);
        for id in ids {
            let i = job.ids.binary_search(id).map_err(|_| io::Error::other("a row this job did not read"))?;
            out.extend_from_slice(row(i));
        }
        let mut c = self.cache.lock().expect("row cache");
        for &(_, _, i) in &job.reads {
            let id = job.ids[i as usize];
            let s = id as usize % SLOTS;
            if c.ids[s] != id + 1 {
                c.ids[s] = id + 1;
                c.data[s * self.row..(s + 1) * self.row].copy_from_slice(row(i as usize));
            }
        }
        Ok(())
    }
}

impl Drop for RowFile {
    fn drop(&mut self) {
        self.shared.queue.lock().expect("row reader").stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_in_any_order() {
        const ROW: usize = 68;
        let path = std::env::temp_dir().join(format!("atse_rows_{}.bin", std::process::id()));
        // two parts of 5,000 rows, the first at an odd place; the last row ends the file inside a page
        let byte = |id: u64, j: usize| (id.wrapping_mul(31) as usize + j * 7 + (id >> 8) as usize) as u8;
        let mut b = vec![0u8; 1234];
        (0..10_000u64).for_each(|id| b.extend((0..ROW).map(|j| byte(id, j))));
        std::fs::write(&path, &b).unwrap();
        let part = |i: u64| Part { path: path.clone(), offset: 1234 + i * 5000 * ROW as u64 };
        let f = RowFile::open(&[part(0), part(1)], 5000, ROW).unwrap();
        let mut out = Vec::new();
        for round in 0..3u64 {
            let ids: Vec<u64> = (0..20_000u64).map(|i| (i * 7919 + round) % 10_000).chain([9999, 9999, 0]).collect();
            let ahead = f.read(&(0..64).collect::<Vec<_>>(), false);
            let job = f.read(&ids, true);
            f.take(&job, &ids, &mut out).unwrap();
            assert_eq!(out.len(), ids.len() * ROW);
            for (r, &id) in out.chunks_exact(ROW).zip(&ids) {
                assert!(r.iter().enumerate().all(|(j, &x)| x == byte(id, j)), "row {id}");
            }
            f.take(&ahead, &[63, 1], &mut out).unwrap();
            assert_eq!(out[ROW], byte(1, 0));
        }
        // rows past the end are an error, not garbage
        let g = RowFile::open(&[part(1)], 6000, ROW).unwrap();
        let job = g.read(&[5999], true);
        assert!(g.take(&job, &[5999], &mut out).is_err());
        drop((f, g));
        std::fs::remove_file(&path).unwrap();
    }
}
