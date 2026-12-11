//! What one small read costs: a plain `pread` loop against the scheduler's `read` and `read_into`, on a warm local
//! file (the page cache), random `len`-byte reads at `len`-aligned offsets, `inflight` at a time.
//!
//!     cargo run --release -p forebay-io --example small_reads -- FILE [LEN=8196] [INFLIGHT=16] [SECONDS=5]
use std::sync::Arc;
use std::time::{Duration, Instant};

use forebay_core::Arena;
use forebay_io::{Read, Scheduler, transport::FileTransport};
use futures::StreamExt;

fn offsets(size: u64, len: u64, n: usize) -> Vec<u64> {
    let slots = size / len - 1;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % slots) * len
        })
        .collect()
}

/// One positional read (`pread`), on every platform.
fn read_at(f: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(f, buf, at);
    #[cfg(windows)]
    {
        let n = std::os::windows::fs::FileExt::seek_read(f, buf, at)?;
        if n < buf.len() {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::Path::new(&a[0]);
    let len: u64 = a.get(1).map_or(8196, |v| v.parse().unwrap());
    let inflight: usize = a.get(2).map_or(16, |v| v.parse().unwrap());
    let secs: u64 = a.get(3).map_or(5, |v| v.parse().unwrap());
    let size = std::fs::metadata(path)?.len();
    let offs = offsets(size, len, 1 << 20);

    // 1. pread, one thread (what a memmap loop pays, without the page faults' serialisation).
    let f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; len as usize];
    let (t, mut k) = (Instant::now(), 0usize);
    while t.elapsed() < Duration::from_secs(secs) {
        read_at(&f, &mut buf, offs[k % offs.len()])?;
        k += 1;
    }
    let report = |what: &str, k: usize, t: Instant| {
        let s = t.elapsed().as_secs_f64();
        println!(
            "{what:<28} {:>9.0} reads/s  {:>6.2} us/read",
            k as f64 / s,
            s * 1e6 / k as f64
        );
    };
    report("pread, one thread", k, t);

    let dir = path.parent().unwrap().to_str().unwrap().to_string();
    let name: Arc<str> = path.file_name().unwrap().to_str().unwrap().into();
    let sched = Scheduler::new(
        Arc::new(FileTransport::new(&dir)),
        Arena::heap(256 << 20),
        Default::default(),
    );

    // 2. Scheduler::read (the scheduler's arena buffer per read).
    let (t, mut k) = (Instant::now(), 0usize);
    while t.elapsed() < Duration::from_secs(secs) {
        let reads = (0..4096).map(|i| {
            let o = offs[(k + i) % offs.len()];
            sched.read(Read::new(name.clone(), o..o + len))
        });
        let n = futures::stream::iter(reads)
            .buffer_unordered(inflight)
            .filter(|r| futures::future::ready(r.is_ok()))
            .count()
            .await;
        k += n;
    }
    report("Scheduler::read", k, t);

    // 3. Scheduler::read_into (the caller's buffer: the tensor lane's path).
    let dst = Arena::heap(64 << 20);
    let (t, mut k) = (Instant::now(), 0usize);
    while t.elapsed() < Duration::from_secs(secs) {
        let reads = (0..4096).map(|i| {
            let (o, sched, name, dst) = (offs[(k + i) % offs.len()], &sched, name.clone(), &dst);
            async move {
                let b = dst.alloc(len as usize).await.unwrap();
                sched.read_into(Read::new(name, o..o + len), b).await
            }
        });
        let n = futures::stream::iter(reads)
            .buffer_unordered(inflight)
            .filter(|r| futures::future::ready(r.is_ok()))
            .count()
            .await;
        k += n;
    }
    report("Scheduler::read_into", k, t);
    Ok(())
}
