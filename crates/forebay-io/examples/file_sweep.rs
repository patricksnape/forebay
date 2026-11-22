//! Local POSIX files through the scheduler (`FileTransport`) vs a plain `pread` baseline: N threads,
//! each `pread`ing into its own preallocated buffer, pulling from a shared queue of random ranges.
//! `--cold` evicts the files from the page cache (`posix_fadvise(DONTNEED)`) before every cell, so
//! cold cells measure the device; warm cells measure page cache -> arena copies. `--direct` uses
//! `O_DIRECT` for both (raw threads get 4 KiB-aligned buffers; the scheduler `FileTransport::direct`).
//! Extra baselines: `tokio` (spawn per read + plain pread, pooled buffers), `xport` (spawn per read +
//! arena alloc + `FileTransport::get`, no scheduler) and `xport-m` (the same, but allocating on the
//! caller before spawning, as the scheduler does: every queued read holds a buffer).
//!
//!   file_sweep <dir> [--create-mb 4096] [--read-kb 64,256,1024,4096,16384,65536] [--conc 1,4,16,64]
//!              [--total-mb 2048] [--cold] [--direct] [--inline] [--fixed-limit N] [--arena-mb 1024] [--modes raw,tokio,xport,xport-m,sched]
use forebay_core::Arena;
use forebay_core::stats::process_cpu_seconds;
use forebay_io::{FileTransport, Read, Scheduler, Transport};
use futures::StreamExt;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const COUNT: usize = 16;

struct Cell {
    gbps: f64,
    p50: f64,
    p99: f64,
    cpu_per_gb: f64,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 - 1.0) * p) as usize]
}

fn cell(t: Instant, cpu0: f64, mut lat: Vec<f64>, rb: u64) -> Cell {
    let dt = t.elapsed().as_secs_f64();
    let gb = lat.len() as f64 * rb as f64 / 1e9;
    Cell {
        gbps: gb / dt,
        p50: pct(&mut lat, 0.5),
        p99: pct(&mut lat, 0.99),
        cpu_per_gb: (process_cpu_seconds() - cpu0) / gb,
    }
}

fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kb| kb << 10)
}

fn name(o: usize) -> String {
    format!("f{o:02}")
}

fn evict(dir: &str) {
    for o in 0..COUNT {
        let f = std::fs::File::open(format!("{dir}/{}", name(o))).unwrap();
        // SAFETY: valid fd; advisory only.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
}

/// 4 KiB-aligned heap buffer (O_DIRECT needs aligned memory).
struct Aligned(*mut u8, std::alloc::Layout);
impl Aligned {
    fn new(len: usize) -> Self {
        let l = std::alloc::Layout::from_size_align(len, 4096).unwrap();
        // SAFETY: non-zero size layout.
        Aligned(unsafe { std::alloc::alloc_zeroed(l) }, l)
    }
    fn slice(&mut self) -> &mut [u8] {
        // SAFETY: allocated with this length, uniquely owned.
        unsafe { std::slice::from_raw_parts_mut(self.0, self.1.size()) }
    }
}
// SAFETY: uniquely owned heap allocation.
unsafe impl Send for Aligned {}
impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.0, self.1) }
    }
}

fn raw(dir: &str, reqs: &[(usize, u64)], rb: u64, c: usize, direct: bool) -> Cell {
    use std::os::unix::fs::OpenOptionsExt;
    let files: Vec<std::fs::File> = (0..COUNT)
        .map(|o| {
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(if direct { libc::O_DIRECT } else { 0 })
                .open(format!("{dir}/{}", name(o)))
                .unwrap()
        })
        .collect();
    let next = AtomicUsize::new(0);
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let lat = std::thread::scope(|s| {
        let hs: Vec<_> = (0..c)
            .map(|_| {
                s.spawn(|| {
                    let mut buf = Aligned::new(rb as usize);
                    let mut lat = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(o, off)) = reqs.get(i) else { break };
                        let t = Instant::now();
                        files[o].read_exact_at(buf.slice(), off).unwrap();
                        lat.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    lat
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    cell(t, cpu0, lat, rb)
}

async fn sched(s: &Scheduler, reqs: &[(usize, u64)], rb: u64, c: usize) -> Cell {
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let lat: Vec<f64> = futures::stream::iter(reqs.iter().copied())
        .map(|(o, off)| async move {
            let t = Instant::now();
            let b = s.read(Read::new(name(o), off..off + rb)).await.unwrap();
            assert_eq!(b.len() as u64, rb);
            t.elapsed().as_secs_f64() * 1e3
        })
        .buffer_unordered(c)
        .collect()
        .await;
    cell(t, cpu0, lat, rb)
}

/// One `tokio::spawn` per read doing a plain `pread` on the worker thread into a pooled buffer: the
/// runtime's per-read cost with no scheduler, arena or transport.
async fn tokio_raw(
    files: &Arc<Vec<std::fs::File>>,
    reqs: &[(usize, u64)],
    rb: u64,
    c: usize,
) -> Cell {
    let pool = Arc::new(std::sync::Mutex::new(
        (0..c)
            .map(|_| Aligned::new(rb as usize))
            .collect::<Vec<_>>(),
    ));
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let lat: Vec<f64> = futures::stream::iter(reqs.iter().copied())
        .map(|(o, off)| {
            let (files, pool) = (files.clone(), pool.clone());
            async move {
                tokio::spawn(async move {
                    let t = Instant::now();
                    let mut buf = pool.lock().unwrap().pop().unwrap();
                    files[o].read_exact_at(buf.slice(), off).unwrap();
                    pool.lock().unwrap().push(buf);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .await
                .unwrap()
            }
        })
        .buffer_unordered(c)
        .collect()
        .await;
    cell(t, cpu0, lat, rb)
}

/// One `tokio::spawn` per read doing arena alloc + `FileTransport::get`: the scheduler minus its
/// limiter, stats and part planning.
async fn xport(
    ft: &Arc<FileTransport>,
    arena: &Arena,
    reqs: &[(usize, u64)],
    rb: u64,
    c: usize,
    alloc_outside: bool,
) -> Cell {
    let names: Vec<Arc<str>> = (0..COUNT).map(|o| name(o).into()).collect();
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let lat: Vec<f64> = futures::stream::iter(reqs.iter().copied())
        .map(|(o, off)| {
            let (ft, arena, obj) = (ft.clone(), arena.clone(), names[o].clone());
            async move {
                let t = Instant::now();
                let pre = if alloc_outside {
                    Some(arena.alloc(rb as usize).await.unwrap())
                } else {
                    None
                };
                tokio::spawn(async move {
                    let buf = match pre {
                        Some(b) => b,
                        None => arena.alloc(rb as usize).await.unwrap(),
                    };
                    let f = ft.get(obj, off, buf).await.ok().expect("read failed");
                    drop(f);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .await
                .unwrap()
            }
        })
        .buffer_unordered(c)
        .collect()
        .await;
    cell(t, cpu0, lat, rb)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let list = |k: &str, d: &str| -> Vec<u64> {
        opt(k)
            .unwrap_or(d.into())
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let dir = a.get(1).ok_or("usage: file_sweep <dir> ...")?.clone();
    let cold = a.iter().any(|x| x == "--cold");
    let direct = a.iter().any(|x| x == "--direct");
    let read_kb = list("--read-kb", "64,256,1024,4096,16384,65536");
    let conc = list("--conc", "1,4,16,64");
    let total_mb: u64 = opt("--total-mb").map_or(2048, |v| v.parse().unwrap());
    let modes = opt("--modes").unwrap_or("raw,sched".into());
    let arena_mb: u64 = opt("--arena-mb").map_or(1024, |v| v.parse().unwrap());
    let budget = mem_available() / 4;
    if arena_mb << 20 > budget {
        return Err(format!("arena {arena_mb} MiB exceeds 25% of MemAvailable").into());
    }
    // Files: COUNT x (create_mb / COUNT), written once.
    let create_mb: u64 = opt("--create-mb").map_or(4096, |v| v.parse().unwrap());
    let obj = (create_mb << 20) / COUNT as u64;
    std::fs::create_dir_all(&dir)?;
    for o in 0..COUNT {
        let p = format!("{dir}/{}", name(o));
        if std::fs::metadata(&p).map(|m| m.len()).ok() != Some(obj) {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&p)?);
            let mut chunk = vec![0u8; 1 << 20];
            for i in 0..obj >> 20 {
                forebay_io::sim::fill_expected(&name(o), i << 20, &mut chunk);
                f.write_all(&chunk)?;
            }
        }
    }
    if !cold {
        // Warm the page cache.
        for o in 0..COUNT {
            std::io::copy(
                &mut std::fs::File::open(format!("{dir}/{}", name(o)))?,
                &mut std::io::sink(),
            )?;
        }
    }
    let ft = if direct {
        FileTransport::direct(&dir)
    } else {
        FileTransport::new(&dir)
    };
    let fstats = ft.stats();
    let ft = Arc::new(ft);
    let xarena = Arena::heap((arena_mb as usize) << 20);
    let files = Arc::new(
        (0..COUNT)
            .map(|o| std::fs::File::open(format!("{dir}/{}", name(o))))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let inline_first = a.iter().any(|x| x == "--inline");
    let s = Scheduler::new(
        ft.clone(),
        Arena::heap((arena_mb as usize) << 20),
        match opt("--fixed-limit").map(|v| v.parse::<usize>().unwrap()) {
            // Pin the concurrency limit (no adaptation).
            Some(n) => forebay_io::Config {
                inline_first,
                initial_limit: n,
                min_limit: n,
                max_limit: n,
                ..Default::default()
            },
            None => forebay_io::Config {
                inline_first,
                ..Default::default()
            },
        },
    );
    // Spot check: scheduler reads equal the written contents.
    let big = (9usize << 20).min((arena_mb as usize) << 19);
    for (o, off, len) in [(0usize, 12_345u64, 100_000usize), (7, 33 << 20, big)] {
        let b = s.read(Read::new(name(o), off..off + len as u64)).await?;
        assert!(
            *b == *forebay_io::sim::expected(&name(o), off, len),
            "content mismatch"
        );
    }
    println!(
        "file_sweep {dir}: {COUNT} x {} MiB, {}",
        obj >> 20,
        if cold {
            "cold (evicted per cell)"
        } else {
            "warm page cache"
        }
    );
    println!("O_DIRECT: {direct}, inline_first: {inline_first}");
    println!(
        "{:>8} {:>5} {:>6} {:>7} {:>8} {:>8} {:>8}  sched state",
        "read_KiB", "conc", "mode", "GB/s", "p50_ms", "p99_ms", "cpu_s/GB"
    );
    let mut seed = 0x1234_5678u64;
    for &rk in &read_kb {
        for &c in &conc {
            let rb = rk << 10;
            if c * rb > budget {
                println!(
                    "{rk:>8} {c:>5}   skip: {} MiB of buffers > budget",
                    (c * rb) >> 20
                );
                continue;
            }
            let n = ((total_mb << 20) / rb)
                .max(c * 4)
                .min(if cold { 4000 } else { 20_000 });
            let reqs: Vec<(usize, u64)> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let off = ((seed >> 16) % ((obj - rb) / 4096 + 1)) * 4096;
                    ((seed % COUNT as u64) as usize, off)
                })
                .collect();
            for mode in modes.split(',') {
                if cold {
                    evict(&dir);
                }
                let before = s.stats();
                let r = match mode {
                    "raw" => {
                        let (d, q) = (dir.clone(), reqs.clone());
                        tokio::task::spawn_blocking(move || raw(&d, &q, rb, c as usize, direct))
                            .await?
                    }
                    "tokio" => tokio_raw(&files, &reqs, rb, c as usize).await,
                    "xport" => xport(&ft, &xarena, &reqs, rb, c as usize, false).await,
                    // Allocate on the caller's task, read on a worker (as the scheduler does).
                    "xport-m" => xport(&ft, &xarena, &reqs, rb, c as usize, true).await,
                    _ => sched(&s, &reqs, rb, c as usize).await,
                };
                let st = s.stats();
                let state = if mode != "sched" {
                    String::new()
                } else {
                    format!("limit {:.0} parts {}", st.limit, st.parts - before.parts)
                };
                println!(
                    "{rk:>8} {c:>5} {mode:>6} {:>7.3} {:>8.2} {:>8.2} {:>8.2}  {state}",
                    r.gbps, r.p50, r.p99, r.cpu_per_gb
                );
            }
        }
    }
    println!("scheduler totals: {}", s.stats());
    let mb = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
    println!(
        "file transport: {:.0} MB inline from page cache, {:.0} MB blocking buffered, {:.0} MB O_DIRECT",
        mb(&fstats.inline_bytes),
        mb(&fstats.blocking_bytes),
        mb(&fstats.direct_bytes)
    );
    Ok(())
}
