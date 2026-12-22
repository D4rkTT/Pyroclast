//! The n-gram table on the drive. Every token needs 16 of its 160 million rows. With `--ngrams ssd` the table stays in its file: the
//! rows are read when it is their turn, past the file cache, and the kernels get their values instead of the table. `--table disk`
//! (src/rows.rs) is the other way to leave it there: the processor looks the rows up and waits for them, and no kernel does.
//!
//! Decode: the GPU knows the tokens of a pass first, so it says which rows it wants (`d_ple_ask`, at the start of the pass), `serve`
//! reads them while block 0 runs, and `d_ple_got` waits for their values. A drive that has had nothing to do for 10 ms takes four
//! times as long for them (0.8 ms instead of 0.2), so between the tokens of an answer it is kept busy with a row every 0.5 ms, and
//! with one a second at all other times, because after three seconds of rest it needs a quarter of a second to be fast again.
//! Prompts: the processor knows the tokens, so the rows of a chunk are read while the GPU works on the chunk before it.

use super::kq;
use crate::gguf::{self, Gguf};
use crate::hip::{self, Ptr};
use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The end-of-text token: what came before it does not count.
pub const EOT: u32 = 248044;
const SIZE: [u32; 16] = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339];
const FROM: [u32; 16] = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747];
const H: usize = 2048; // values per token: 16 rows of 128
/// Most tokens of a prompt chunk, and of a decode pass (VT in graph.rs).
const CHUNK: usize = 16384;
const PASS: usize = 4;
/// Threads that read. Each waits some 100 to 200 us for its row, so their number is what the drive is asked for at once:
/// 480,000 rows a second with 64 and 630,000 with 128 (Crucial T500 on a Ryzen 9 7950X3D, Linux, NTFS).
const THREADS: usize = 128;

/// The 16 rows of token `t0` after `t1` and, before that, `t2` (EOT where the text begins), as `ple_pick` in qwen4.cpp picks them:
/// eight by the last two tokens, eight by the last three.
pub fn rows(t0: u32, t1: u32, t2: u32) -> [u32; 16] {
    let t2 = if t1 == EOT { EOT } else { t2 };
    let two = (t0 as u64).wrapping_mul(23703573157769) ^ (t1 as u64).wrapping_mul(20109073645365);
    let three = two ^ (t2 as u64).wrapping_mul(8052911324071);
    std::array::from_fn(|g| ((if g >= 8 { three } else { two }) % SIZE[g] as u64) as u32 + FROM[g])
}

fn fp8(b: u8) -> f32 { let a = (b & 127) as u32; let v = if a < 8 { a as f32 * (1.0 / 512.0) } else { f32::from_bits((a << 20) + 0x3C00_0000) }; if b & 128 != 0 { -v } else { v } }
/// The 128 values of a row, by the same steps as `ple_row` in qwen4.cpp takes from the same bytes.
pub fn values(ty: u32, row: &[u8], scale: f32, v: &mut [f32; 128]) {
    let half = |b: &[u8]| gguf::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    match ty {
        gguf::BF16 => for (v, b) in v.iter_mut().zip(row.chunks_exact(2)) { *v = gguf::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])); },
        gguf::IQ4_NL => for (v, b) in v.chunks_exact_mut(32).zip(row.chunks_exact(18)) { let s = half(b); for i in 0..16 { v[i] = kq::NL[(b[2 + i] & 15) as usize] as f32 * s; v[i + 16] = kq::NL[(b[2 + i] >> 4) as usize] as f32 * s; } },
        gguf::Q8_0 => for (v, b) in v.chunks_exact_mut(32).zip(row.chunks_exact(34)) { let s = half(b); for i in 0..32 { v[i] = b[2 + i] as i8 as f32 * s; } },
        _ => for (v, &b) in v.iter_mut().zip(row) { *v = fp8(b) * scale; },
    }
}

/// Where the rows are: a file, the table's place in it and its type.
pub struct Table { path: PathBuf, off: u64, ty: u32, scale: f32, per: usize, rows: usize }
/// Two pages at a whole page's address, as unbuffered reads want them.
struct Pages(*mut u8);
impl Pages {
    fn layout() -> std::alloc::Layout { std::alloc::Layout::from_size_align(8192, 4096).unwrap() }
    fn new() -> Pages { let p = unsafe { std::alloc::alloc_zeroed(Self::layout()) }; if p.is_null() { std::alloc::handle_alloc_error(Self::layout()); } Pages(p) }
}
impl Drop for Pages { fn drop(&mut self) { unsafe { std::alloc::dealloc(self.0, Self::layout()) } } }
impl Table {
    /// `scale`: what the values of an FP8 table are multiplied by.
    pub fn new(path: &Path, off: u64, ty: u32, scale: f32, rows: usize) -> Result<Table, String> {
        let per = match ty { gguf::BF16 => 256, gguf::IQ4_NL => 72, gguf::Q8_0 => 136, gguf::F8 => 128, t => return Err(format!("an n-gram table of type {t} cannot be read row by row")) };
        Ok(Table { path: path.into(), off, ty, scale, per, rows })
    }
    pub fn of(g: &Gguf, scale: f32) -> Result<Table, String> {
        let t = g.tensor("per_layer_token_embd.weight")?;
        Table::new(g.path(t), t.off, t.ty, scale, t.dims[1])
    }
    /// The file, opened once more: every thread reads through one of its own, because Windows lets a file that was opened like
    /// this do one read at a time.
    fn open(&self) -> Result<File, String> { gguf::open_raw(&self.path).map_err(|e| format!("{}: {e}", self.path.display())) }
    pub fn bytes(&self) -> usize { self.rows * self.per }
    /// Row `r`: a read of the page it lies in. One row in 16 of a bf16 table lies across two pages: then two reads, because with
    /// one read of both pages for these the drive answered a third fewer rows when many threads asked at once (300,000 a second
    /// instead of 480,000 with 64 threads).
    fn read(&self, file: &File, r: u32, p: &mut Pages, v: &mut [f32; 128]) -> Result<(), String> {
        if r as usize >= self.rows { return Err(format!("row {r} of {}", self.rows)); }
        let at = self.off + r as u64 * self.per as u64;
        let (from, skip) = (at & !4095, (at & 4095) as usize);
        let buf = unsafe { std::slice::from_raw_parts_mut(p.0, 8192) };
        for page in (0..skip + self.per).step_by(4096) {
            let (mut got, need) = (0, (skip + self.per - page).min(4096));
            while got < need {
                let n = gguf::pread(file, &mut buf[page + got..page + 4096], from + (page + got) as u64).map_err(|e| e.to_string())?;
                if n == 0 { return Err("unexpected end of file".into()); }
                got += n;
            }
        }
        values(self.ty, &buf[skip..skip + self.per], self.scale, v);
        Ok(())
    }
}

/// Rows to read and where the values of each go: place `p` is 128 numbers from the `p`th on, f32 or f16.
pub struct Batch { items: Vec<(u32, u32)>, out: usize, half: bool, stride: usize, next: AtomicUsize, left: AtomicUsize, busy: AtomicUsize }
impl Batch {
    pub fn done(&self) -> bool { self.left.load(Acquire) == 0 }
    pub fn wait(&self) { let mut n = 0u32; while !self.done() { n += 1; if n > 100_000 { std::thread::yield_now(); } else { std::hint::spin_loop(); } } }
    /// Nothing more of it is read. Returns when nobody writes its values any more.
    fn drop_rest(&self) { self.next.store(self.items.len(), SeqCst); while self.busy.load(SeqCst) != 0 { std::hint::spin_loop(); } }
}
struct Queue { list: Mutex<VecDeque<Arc<Batch>>>, wake: Condvar, turn: AtomicUsize }
/// The threads that read, and what they have to do. A batch that goes first is begun by every thread as soon as it has its row.
pub struct Reader { table: Arc<Table>, q: Arc<Queue>, threads: usize }
impl Reader {
    pub fn new(table: Table, threads: usize) -> Result<Reader, String> {
        let (table, q) = (Arc::new(table), Arc::new(Queue { list: Mutex::new(VecDeque::new()), wake: Condvar::new(), turn: AtomicUsize::new(0) }));
        for _ in 0..threads {
            let (table, q, file) = (table.clone(), q.clone(), table.open()?);
            std::thread::Builder::new().name("n-gram rows".into()).stack_size(1 << 16).spawn(move || work(&table, &file, &q)).map_err(|e| format!("a thread for the n-gram table: {e}"))?;
        }
        Ok(Reader { table, q, threads })
    }
    /// Starts reading `items` (row, place). `out` must stay where it is until the batch is done, or dropped.
    pub fn start(&self, mut items: Vec<(u32, u32)>, out: *mut u8, half: bool, first: bool) -> Arc<Batch> {
        items.sort_unstable(); // equal rows side by side: each is read once
        // The threads take them in long strides through the list: the drive answers far more rows when those it is asked for at
        // once lie far apart (630,000 a second instead of 350,000 with 128 threads, 480,000 instead of 310,000 with 64, Crucial T500).
        let stride = if items.len() % 4099 == 0 { 65537 } else { 4099 };
        let b = Arc::new(Batch { left: AtomicUsize::new(items.len()), items, out: out as usize, half, stride, next: AtomicUsize::new(0), busy: AtomicUsize::new(0) });
        let mut g = self.q.list.lock().unwrap();
        if first { g.push_front(b.clone()); self.q.turn.fetch_add(1, Release); } else { g.push_back(b.clone()); }
        drop(g);
        // no more threads than rows: the 16 of a token, or the one that keeps the drive busy, should not wake all of them
        if b.items.len() < self.threads { for _ in 0..b.items.len() { self.q.wake.notify_one(); } } else { self.q.wake.notify_all(); }
        b
    }
}
fn work(table: &Table, file: &File, q: &Queue) {
    let (mut pages, mut v) = (Pages::new(), [0f32; 128]);
    loop {
        let (b, turn) = {
            let mut g = q.list.lock().unwrap();
            loop {
                while g.front().is_some_and(|b| b.next.load(Acquire) >= b.items.len()) { g.pop_front(); }
                if let Some(b) = g.front() { break (b.clone(), q.turn.load(Acquire)); }
                g = q.wake.wait(g).unwrap();
            }
        };
        b.busy.fetch_add(1, SeqCst);
        while q.turn.load(Acquire) == turn {
            let k = b.next.fetch_add(1, SeqCst);
            if k >= b.items.len() { break; }
            let i = k * b.stride % b.items.len();
            let row = b.items[i].0;
            if i > 0 && b.items[i - 1].0 == row { continue; } // whoever reads the first of them writes them all
            // nothing can go on without the row, and the GPU would wait for it for ever
            if let Err(e) = table.read(file, row, &mut pages, &mut v) { eprintln!("reading the n-gram table, row {row}: {e}"); std::process::exit(1); }
            let mut n = 0;
            for &(_, place) in b.items[i..].iter().take_while(|x| x.0 == row) {
                unsafe {
                    if b.half { let y = (b.out as *mut u16).add(place as usize * 128); for (j, x) in v.iter().enumerate() { *y.add(j) = gguf::f32_to_f16(*x); } }
                    else { std::ptr::copy_nonoverlapping(v.as_ptr(), (b.out as *mut f32).add(place as usize * 128), 128); }
                }
                n += 1;
            }
            b.left.fetch_sub(n, Release);
        }
        b.busy.fetch_sub(1, SeqCst);
    }
}

// What the GPU and `serve` tell each other, in u32s of one piece of memory both see (the kernels know these places too): the
// number of the request, its tokens, their rows; the number of the answer; the values.
const ASK: usize = 0;
const TOKENS: usize = 1;
const WANTED: usize = 16;
const ANSWER: usize = 256;
const VALUES: usize = 1024;
/// Prompts: the chunk being read and the one after it, each with the two tokens before it, in turns in two places.
struct Chunks { at: [*mut u8; 2], now: usize, cur: Option<Arc<Batch>>, ahead: Option<(Vec<u32>, Arc<Batch>)>, coming: Vec<u32> }
pub struct Drive {
    read: Arc<Reader>,
    host: *mut u32,
    asked: AtomicU32,
    chunks: Mutex<Chunks>,
    /// page-locked bytes
    pub locked: usize,
    /// rows per second when it was tried at the start
    pub speed: f64,
}
unsafe impl Send for Drive {}
unsafe impl Sync for Drive {}
impl Drive {
    pub fn new(table: Table) -> Result<Drive, String> {
        let read = Arc::new(Reader::new(table, THREADS)?);
        let (pass, chunk) = (VALUES * 4 + PASS * H * 4, CHUNK * H * 2);
        let host = hip::host_alloc(pass, true) as *mut u32;
        let d = Drive { read, host, asked: AtomicU32::new(0), chunks: Mutex::new(Chunks { at: [hip::host_alloc(chunk, false), hip::host_alloc(chunk, false)], now: 0, cur: None, ahead: None, coming: vec![] }), locked: pass + 2 * chunk, speed: 0.0 };
        let speed = d.try_out();
        let (read, host) = (d.read.clone(), host as usize);
        std::thread::Builder::new().name("n-grams".into()).spawn(move || serve(&read, host as *mut u32)).unwrap();
        Ok(Drive { speed, ..d })
    }
    pub fn table(&self) -> &Table { &self.read.table }
    /// Rows per second: 65536 of them from all over the table, after some that wake the drive and the threads.
    fn try_out(&self) -> f64 {
        let (rows, to) = (self.read.table.rows as u64, self.chunks.lock().unwrap().at[0]);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut any = |n: usize| (0..n).map(|i| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ((x % rows) as u32, i as u32) }).collect();
        self.read.start(any(65536), to, true, false).wait(); // a drive that has rested is slow for as many rows as these
        let t = Instant::now();
        self.read.start(any(65536), to, true, false).wait();
        65536.0 / t.elapsed().as_secs_f64()
    }

    // ------------------------------------------------------------ decode
    /// The memory of requests and answers, as the GPU addresses it.
    pub fn host(&self) -> Ptr { self.host as Ptr }
    /// The number of the next request.
    pub fn ask(&self) -> u32 { self.asked.fetch_add(1, Relaxed).wrapping_add(1) }
    /// The number of the last one.
    pub fn asked(&self) -> u32 { self.asked.load(Relaxed) }

    // ------------------------------------------------------------ prompts
    /// What follows the chunk that is read next.
    pub fn coming(&self, ids: Vec<u32>) { self.chunks.lock().unwrap().coming = ids; }
    /// Has the rows of the chunk `ids` read, which comes after the tokens `last`, unless they are being read already, and those of what
    /// follows it. Returns where the chunk's values will be after `ready`: f16, 2048 per token. They stay there until the chunk after
    /// the next one is begun: by then all of them must have left for the GPU.
    pub fn chunk(&self, last: [u32; 2], ids: &[u32]) -> *const u8 {
        assert!(ids.len() <= CHUNK);
        let mut c = self.chunks.lock().unwrap();
        let key: Vec<u32> = last.iter().chain(ids).copied().collect();
        let cur = match c.ahead.take() {
            Some((k, b)) if k.len() >= key.len() && k[..key.len()] == key[..] => b,
            other => { if let Some((_, b)) = other { b.drop_rest(); } self.start(&key, c.at[c.now ^ 1]) }
        };
        c.now ^= 1;
        c.cur = Some(cur);
        let coming = std::mem::take(&mut c.coming);
        if !coming.is_empty() {
            let k: Vec<u32> = key[key.len() - 2..].iter().copied().chain(coming.into_iter().take(CHUNK)).collect();
            let b = self.start(&k, c.at[c.now ^ 1]);
            c.ahead = Some((k, b));
        }
        c.at[c.now]
    }
    /// Waits for the rows of the chunk.
    pub fn ready(&self) { let b = self.chunks.lock().unwrap().cur.clone(); if let Some(b) = b { b.wait(); } }
    /// `key`: the two tokens before, then the tokens whose rows are wanted.
    fn start(&self, key: &[u32], to: *mut u8) -> Arc<Batch> {
        let mut items = Vec::with_capacity((key.len() - 2) * 16);
        for i in 0..key.len() - 2 { for (g, r) in rows(key[i + 2], key[i + 1], key[i]).into_iter().enumerate() { items.push((r, (i * 16 + g) as u32)); } }
        self.read.start(items, to, true, false)
    }
}

/// Answers the GPU's requests. Never ends.
fn serve(read: &Reader, host: *mut u32) {
    let at = |i: usize| unsafe { &*(host.add(i) as *const AtomicU32) };
    let (mut served, mut spare) = (0u32, [0f32; 128]);
    let (mut last, mut touched) = (None::<Instant>, Instant::now());
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    loop {
        let seq = at(ASK).load(Acquire);
        if seq != served {
            let n = (at(TOKENS).load(Relaxed) as usize).min(PASS);
            let items = (0..n * 16).map(|i| (at(WANTED + i).load(Relaxed), i as u32)).collect();
            read.start(items, unsafe { host.add(VALUES) } as *mut u8, false, true).wait();
            at(ANSWER).store(seq, Release);
            served = seq;
            touched = Instant::now();
            last = Some(touched);
        } else {
            // An answer is being written: the next request is some milliseconds away, so a row every 0.5 ms. Otherwise one a second:
            // after three seconds of rest this drive read its first 65,536 rows at 250,000 a second instead of 620,000, and the
            // prompt that ends a pause would wait for them.
            let writing = last.is_some_and(|l| l.elapsed() < Duration::from_millis(50));
            if touched.elapsed() > if writing { Duration::from_micros(500) } else { Duration::from_secs(1) } {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                read.start(vec![((x % read.table.rows as u64) as u32, 0)], spare.as_mut_ptr() as *mut u8, false, false);
                touched = Instant::now();
            }
            if writing { std::hint::spin_loop(); } else { std::thread::sleep(Duration::from_micros(200)); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn the_rows_of_a_token() {
        // by hand: both hashes of the tokens 5, 7 and 9
        let (two, three) = (5u64 * 23703573157769 ^ 7 * 20109073645365, 5u64 * 23703573157769 ^ 7 * 20109073645365 ^ 9 * 8052911324071);
        let r = rows(5, 7, 9);
        assert_eq!(r[0] as u64, two % 10000019);
        assert_eq!(r[7] as u64, two % 10000189 + 70000771);
        assert_eq!(r[8] as u64, three % 10000223 + 80000960);
        assert_eq!(r[15] as u64, three % 10000339 + 150002747);
        // every row lies in its own part of the table, and the parts fill it
        for g in 0..16 { assert_eq!(FROM[g] as usize, SIZE[..g].iter().map(|&s| s as usize).sum::<usize>()); }
        assert!(FROM[15] as usize + SIZE[15] as usize <= 160003584);
        // what came before an end of text does not count
        assert_eq!(rows(5, EOT, 9), rows(5, EOT, 1234));
        assert_ne!(rows(5, 7, 9)[8..], rows(5, 7, 10)[8..]);
        assert_eq!(rows(5, 7, 9)[..8], rows(5, 7, 10)[..8]);
    }

    #[test]
    fn values_of_every_type() {
        let mut v = [0f32; 128];
        let bf: Vec<u8> = (0..128u32).flat_map(|i| (((i as f32 - 60.5) * 0.37).to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect();
        values(gguf::BF16, &bf, 0.0, &mut v);
        for i in 0..128 { assert_eq!(v[i].to_bits(), ((i as f32 - 60.5) * 0.37).to_bits() & 0xFFFF_0000); }
        let mut nl = vec![];
        for b in 0..4u8 { nl.extend(gguf::f32_to_f16(0.01 * (b + 1) as f32).to_le_bytes()); nl.extend((0..16u8).map(|i| i | (15 - i) << 4)); }
        values(gguf::IQ4_NL, &nl, 0.0, &mut v);
        for b in 0..4 { let s = gguf::f16_to_f32(gguf::f32_to_f16(0.01 * (b + 1) as f32)); for i in 0..16 { assert_eq!(v[b * 32 + i], kq::NL[i] as f32 * s); assert_eq!(v[b * 32 + 16 + i], kq::NL[15 - i] as f32 * s); } }
        let mut q8 = vec![];
        for b in 0..4u8 { q8.extend(gguf::f32_to_f16(0.5).to_le_bytes()); q8.extend((0..32u8).map(|i| (i as i8 - 16 + b as i8) as u8)); }
        values(gguf::Q8_0, &q8, 0.0, &mut v);
        for b in 0..4 { for i in 0..32 { assert_eq!(v[b * 32 + i], (i as f32 - 16.0 + b as f32) * 0.5); } }
        // FP8: 3 bits of mantissa, 4 of exponent; the smallest eight are steps of 1/512
        for (b, x) in [(0u8, 0.0f32), (1, 1.0 / 512.0), (7, 7.0 / 512.0), (8, 1.0 / 64.0), (0x38, 1.0), (0x3C, 1.5), (0x7E, 448.0), (0xB8, -1.0)] { assert_eq!(fp8(b), x, "{b:#x}"); }
        values(gguf::F8, &[0x38; 128], 0.25, &mut v);
        assert!(v.iter().all(|&x| x == 0.25));
    }

    /// A made-up table in a file, at a place where rows lie across pages.
    fn made_up(name: &str, rows: usize) -> (std::path::PathBuf, Vec<u16>) {
        let p = std::env::temp_dir().join(format!("pyroclast-{name}-{}", std::process::id()));
        let mut x = 88172645463325252u64;
        let v: Vec<u16> = (0..rows * 128).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 20) as u16 & 0xBFFF }).collect(); // no infinities
        let mut f = File::create(&p).unwrap();
        f.write_all(&[7u8; 3552]).unwrap();
        f.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }).unwrap();
        (p, v)
    }

    #[test]
    fn rows_from_a_file() {
        let (p, v) = made_up("rows", 3000);
        let read = Reader::new(Table::new(&p, 3552, gguf::BF16, 0.0, 3000).unwrap(), 8).unwrap();
        // every row twice and in no order, the last one of the file too
        let items: Vec<(u32, u32)> = (0..6000u32).map(|i| ((i * 7919 + 2999) % 3000, i)).collect();
        for half in [false, true] {
            let mut out = vec![0u8; 6000 * 128 * 4];
            read.start(items.clone(), out.as_mut_ptr(), half, false).wait();
            for &(r, place) in &items {
                for j in 0..128 {
                    let (want, o) = (gguf::bf16_to_f32(v[r as usize * 128 + j]), place as usize * 128 + j);
                    if half { assert_eq!(u16::from_le_bytes([out[o * 2], out[o * 2 + 1]]), gguf::f32_to_f16(want)); } else { assert_eq!(f32::from_le_bytes(out[o * 4..o * 4 + 4].try_into().unwrap()).to_bits(), want.to_bits()); }
                }
            }
        }
        // a batch that goes first overtakes, and one that is dropped leaves its memory alone afterwards
        let mut slow = vec![0u8; 6000 * 128 * 4];
        let b = read.start(items.clone(), slow.as_mut_ptr(), false, false);
        let mut quick = vec![0u8; 16 * 128 * 4];
        read.start((0..16).map(|i| (i * 100, i)).collect(), quick.as_mut_ptr(), false, true).wait();
        for i in 0..16usize { assert_eq!(f32::from_le_bytes(quick[i * 512..i * 512 + 4].try_into().unwrap()).to_bits(), gguf::bf16_to_f32(v[i * 100 * 128]).to_bits()); }
        b.drop_rest();
        let seen = slow.clone();
        std::thread::sleep(Duration::from_millis(20));
        assert!(seen == slow);
        let t = Table::new(&p, 3552, gguf::BF16, 0.0, 3000).unwrap();
        assert!(t.read(&t.open().unwrap(), 3000, &mut Pages::new(), &mut [0.0; 128]).is_err());
        std::fs::remove_file(p).unwrap();
    }

    /// The rows of a real table against gguf-py: `python tools/gguf_weights.py OUT_DIR FILE -- per_layer_token_embd.weight:BLOCK ...`,
    /// then PYROCLAST_GRAMS_FILE=FILE PYROCLAST_GRAMS_REF=OUT_DIR. BLOCK: a multiple of 128 (bf16), of 4 (IQ4_NL, Q8_0) or of 128 (FP8, no scale).
    /// Also says how fast the drive is: rows per second, and the time for the 16 rows of a token every 10 ms, with and without a row in between.
    #[test]
    #[ignore]
    fn real_table() {
        let g = Gguf::open(std::path::Path::new(&std::env::var("PYROCLAST_GRAMS_FILE").expect("PYROCLAST_GRAMS_FILE"))).unwrap();
        let t = g.tensor("per_layer_token_embd.weight").unwrap();
        let scale = if t.ty == gguf::F8 { 1.0 } else { 0.0 };
        let read = Reader::new(Table::of(&g, scale).unwrap(), THREADS).unwrap();
        let per = match t.ty { gguf::BF16 | gguf::F8 => 1, _ => 32 };
        let mut seen = 0;
        if let Ok(dir) = std::env::var("PYROCLAST_GRAMS_REF") {
            for e in std::fs::read_dir(&dir).unwrap() {
                let name = e.unwrap().file_name().to_string_lossy().into_owned();
                let Some(first) = name.strip_prefix("per_layer_token_embd.weight.").and_then(|n| n.strip_suffix(".f32")).and_then(|n| n.parse::<usize>().ok()) else { continue };
                let want = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap();
                let (row0, n) = (first * per / 128, want.len() / 512);
                assert_eq!(first * per % 128, 0, "{name} does not begin with a row");
                let mut got = vec![0u8; n * 512];
                read.start((0..n as u32).map(|i| (row0 as u32 + i, i)).collect(), got.as_mut_ptr(), false, false).wait();
                let differ = got.chunks_exact(4).zip(want.chunks_exact(4)).filter(|(a, b)| a != b).count();
                println!("rows {row0}..{}: {} values, {differ} differ from gguf-py", row0 + n, n * 128);
                assert_eq!(differ, 0);
                seen += 1;
            }
            assert!(seen > 0, "no per_layer_token_embd.weight.*.f32 in {dir}");
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut any = |n: usize| -> Vec<(u32, u32)> { (0..n).map(|i| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ((x % t.dims[1] as u64) as u32, i as u32) }).collect() };
        let mut out = vec![1u8; 262144 * 256];
        read.start(any(65536), out.as_mut_ptr(), true, false).wait();
        let t0 = Instant::now();
        read.start(any(262144), out.as_mut_ptr(), true, false).wait();
        println!("262144 rows (a chunk of 16384 tokens) in {:.0} ms: {:.0} rows per second with {THREADS} threads", t0.elapsed().as_secs_f64() * 1e3, 262144.0 / t0.elapsed().as_secs_f64());
        for awake in [false, true] {
            for _ in 0..4 { std::thread::sleep(Duration::from_secs(1)); if awake { read.start(any(1), out.as_mut_ptr(), true, false).wait(); } }
            let t0 = Instant::now();
            read.start(any(65536), out.as_mut_ptr(), true, false).wait();
            println!("65536 rows after 4 s of rest{}: {:.0} rows per second", if awake { ", a row every second in between" } else { "" }, 65536.0 / t0.elapsed().as_secs_f64());
        }
        for busy in [false, true] {
            let (mut sum, mut worst) = (0f64, 0f64);
            for _ in 0..200 {
                let until = Instant::now() + Duration::from_millis(10);
                while Instant::now() < until { if busy { read.start(any(1), out.as_mut_ptr(), false, false); } std::thread::sleep(Duration::from_micros(500)); }
                let t0 = Instant::now();
                read.start(any(16), out.as_mut_ptr(), false, true).wait();
                let d = t0.elapsed().as_secs_f64() * 1e6;
                sum += d;
                worst = worst.max(d);
            }
            println!("the 16 rows of a token every 10 ms{}: {:.0} us on average, {:.0} at worst", if busy { ", a row every 0.5 ms in between" } else { "" }, sum / 200.0, worst);
        }
    }
}
