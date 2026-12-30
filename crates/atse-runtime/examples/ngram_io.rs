//! 12-24: how fast are random small reads of the n-gram table?   ngram_io FILE [reads 60000]
//! mmap page faults, buffered reads with the random-access hint, unbuffered 4 KiB reads; several thread counts, fresh
//! random offsets each time (nothing is in the file cache).
#[cfg(windows)]
fn main() {
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(2).map_or(60_000, |v| v.parse().unwrap());
    let len = std::fs::metadata(&a[1]).unwrap().len() / 4096 - 2;
    let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;
    let mut offs = |n: usize| -> Vec<u64> {
        (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % len * 4096 }).collect()
    };
    for (name, flags) in [("buffered, random hint", 0x1000_0000u32), ("unbuffered", 0x2000_0000)] {
        for threads in [16usize, 32, 64, 128, 256] {
            let f = std::fs::OpenOptions::new().read(true).custom_flags(flags).open(&a[1]).unwrap();
            // one handle per thread: synchronous reads on one handle wait for each other
            let hs: Vec<_> = (0..threads).map(|_| std::fs::OpenOptions::new().read(true).custom_flags(flags).open(&a[1]).unwrap()).collect();
            drop(f);
            let o = offs(n);
            let t0 = std::time::Instant::now();
            std::thread::scope(|s| {
                for (c, f) in o.chunks(n.div_ceil(threads)).zip(&hs) {
                    s.spawn(move || {
                        let mut raw = vec![0u8; 8192];
                        let at = raw.as_ptr().align_offset(4096);
                        for &x in c {
                            assert_eq!(f.seek_read(&mut raw[at..at + 4096], x).unwrap(), 4096);
                        }
                    });
                }
            });
            let dt = t0.elapsed().as_secs_f64();
            println!("{name:24} {threads:4} threads: {:7.0} reads/s", n as f64 / dt);
        }
    }
}

#[cfg(not(windows))]
fn main() {}
