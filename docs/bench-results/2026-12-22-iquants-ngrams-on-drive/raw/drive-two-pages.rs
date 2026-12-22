// Is one read of two pages slower than two reads of one page? Rows of 256 bytes at offset 3552: every 16th lies across two pages.
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = OpenOptions::new().read(true).custom_flags(0x4000).open(&a[1]).unwrap();
    let rows = (f.metadata().unwrap().len() - 3552) / 256;
    let pages = f.metadata().unwrap().len() / 4096 - 4;
    let mut x = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let l = std::alloc::Layout::from_size_align(16384, 4096).unwrap(); let p = unsafe { std::alloc::alloc(l) };
    for len in [4096usize, 8192, 12288] {
        let b = unsafe { std::slice::from_raw_parts_mut(p, len) };
        let t0 = Instant::now();
        for _ in 0..3000 { f.read_exact_at(b, (rnd() % pages) * 4096).unwrap(); }
        println!("one thread, reads of {len:5} bytes: {:6.1} us each", t0.elapsed().as_secs_f64() * 1e6 / 3000.0);
    }
    let n = 262144usize;
    let list: Vec<u64> = (0..n).map(|_| rnd() % rows).collect();
    for (name, split) in [("one read of two pages", false), ("two reads of a page", true), ("one read of two pages", false), ("two reads of a page", true)] {
        for threads in [64usize, 128] {
            let next = AtomicUsize::new(0);
            let t0 = Instant::now();
            std::thread::scope(|s| { for _ in 0..threads { let (f, next, list) = (&f, &next, &list); s.spawn(move || {
                let l = std::alloc::Layout::from_size_align(8192, 4096).unwrap(); let p = unsafe { std::alloc::alloc(l) };
                loop { let k = next.fetch_add(1, Relaxed); if k >= n { break; } let at = 3552 + list[k] * 256; let (from, skip) = (at & !4095, (at & 4095) as usize);
                    let len = (skip + 256 + 4095) & !4095;
                    let b = unsafe { std::slice::from_raw_parts_mut(p, len) };
                    if split && len > 4096 { f.read_exact_at(&mut b[..4096], from).unwrap(); f.read_exact_at(&mut b[4096..], from + 4096).unwrap(); } else { f.read_exact_at(b, from).unwrap(); } }
            }); } });
            println!("rows across pages by {name:22} {threads:3} threads: {:7.0} rows/s", n as f64 / t0.elapsed().as_secs_f64());
        }
    }
}
