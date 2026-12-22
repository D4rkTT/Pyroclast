// 262144 rows of 256 bytes at offset 3552 of a file, 64 or 128 threads (each with its own handle) taking them from one list:
// in random order, in sorted order, sorted but taken in strides. A row across two pages is read as two reads of one page.
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let open = || OpenOptions::new().read(true).custom_flags(0x4000).open(&a[1]).unwrap();
    let rows = (open().metadata().unwrap().len() - 3552) / 256;
    let mut x = 0x9E3779B97F4A7C15u64;
    let n = 262144usize;
    let random: Vec<u64> = (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x % rows }).collect();
    let mut sorted = random.clone(); sorted.sort_unstable();
    let run = |name: &str, list: &[u64], stride: usize, threads: usize| {
        let next = AtomicUsize::new(0);
        let t0 = Instant::now();
        std::thread::scope(|s| { for _ in 0..threads { let (open, next) = (&open, &next); s.spawn(move || {
            let f = open();
            let l = std::alloc::Layout::from_size_align(8192, 4096).unwrap(); let p = unsafe { std::alloc::alloc(l) };
            loop { let k = next.fetch_add(1, Relaxed); if k >= n { break; } let at = 3552 + list[k * stride % n] * 256; let (from, skip) = (at & !4095, (at & 4095) as usize);
                let b = unsafe { std::slice::from_raw_parts_mut(p, 8192) };
                f.read_exact_at(&mut b[..4096], from).unwrap();
                if skip + 256 > 4096 { f.read_exact_at(&mut b[4096..], from + 4096).unwrap(); } }
        }); } });
        println!("{name:34} {threads:3} threads: {:7.0} rows/s", n as f64 / t0.elapsed().as_secs_f64());
    };
    run("warm-up, random order", &random, 1, 128);
    for round in 0..3 {
        println!("round {}", round + 1);
        for threads in [64, 128] {
            run("random order", &random, 1, threads);
            run("sorted order", &sorted, 1, threads);
            run("sorted, taken in strides of 4099", &sorted, 4099, threads);
            run("sorted, taken in strides of 65537", &sorted, 65537, threads);
        }
    }
}
