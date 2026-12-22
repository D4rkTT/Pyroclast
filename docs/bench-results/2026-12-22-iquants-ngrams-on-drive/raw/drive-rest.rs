// After a rest, how fast are the first rows? Rests of 0.5 to 10 s with nothing, then 10 s with one read of a page every N ms, each followed by two rounds of 65536
// random rows of 256 bytes (offset 3552) with 128 threads, each with its own handle; a row across two pages is two reads.
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rest: f64 = a.get(2).map_or(10.0, |s| s.parse().unwrap());
    let open = || OpenOptions::new().read(true).custom_flags(0x4000).open(&a[1]).unwrap();
    let f = open();
    let rows = (f.metadata().unwrap().len() - 3552) / 256;
    let pages = f.metadata().unwrap().len() / 4096 - 2;
    let mut x = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let n = 65536usize;
    let mut round = |name: &str| {
        let list: Vec<u64> = (0..n).map(|_| rnd() % rows).collect();
        let next = AtomicUsize::new(0);
        let t0 = Instant::now();
        std::thread::scope(|s| { for _ in 0..128 { let (open, next, list) = (&open, &next, &list); s.spawn(move || {
            let f = open();
            let l = std::alloc::Layout::from_size_align(8192, 4096).unwrap(); let p = unsafe { std::alloc::alloc(l) };
            loop { let k = next.fetch_add(1, Relaxed); if k >= n { break; } let at = 3552 + list[k] * 256; let (from, skip) = (at & !4095, (at & 4095) as usize);
                let b = unsafe { std::slice::from_raw_parts_mut(p, 8192) };
                f.read_exact_at(&mut b[..4096], from).unwrap();
                if skip + 256 > 4096 { f.read_exact_at(&mut b[4096..], from + 4096).unwrap(); } }
        }); } });
        println!("    {name}: {:7.0} rows/s", n as f64 / t0.elapsed().as_secs_f64());
    };
    for _ in 0..4 { round("to begin with"); }
    let l = std::alloc::Layout::from_size_align(4096, 4096).unwrap(); let p = unsafe { std::slice::from_raw_parts_mut(std::alloc::alloc(l), 4096) };
    let mut y = 88172645463325252u64;
    for rest in [0.5f64, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0] {
        std::thread::sleep(Duration::from_secs_f64(rest));
        println!("after {rest} s of rest:");
        round("first 65536 rows "); round("next 65536 rows  ");
    }
    for every in [1000u64, 50, 2000, 50, 1000, 2000] {
        let t0 = Instant::now();
        let mut reads = 0;
        while t0.elapsed().as_secs_f64() < rest {
            std::thread::sleep(Duration::from_millis(every));
            y ^= y << 13; y ^= y >> 7; y ^= y << 17;
            f.read_exact_at(p, (y % pages) * 4096).unwrap(); reads += 1;
        }
        println!("after {rest} s with a read every {every} ms ({reads} reads):");
        round("first 65536 rows "); round("next 65536 rows  ");
    }
}
