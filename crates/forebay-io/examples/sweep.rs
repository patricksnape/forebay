//! Ranged-GET sweep against an S3-compatible endpoint: the raw client (object_store `get_range` with
//! N in flight, as in bench/spikes/s3bench) vs the scheduler offered the same N reads in flight.
//! Cells are interleaved (raw, sched, raw, sched...) because the machine is shared.
//!
//!   sweep [--endpoint http://localhost:9000] [--bucket bench] [--read-kb 64,1024,16384,65536]
//!         [--conc 1,16,64,256] [--total-mb 1024] [--reps 2] [--modes raw,sched]
//!   sweep --crt [--crt-copy] [--crt-part-mb 8]   # AWS CRT transport (zero-copy unless --crt-copy)
//!   sweep --storm   # 64 MiB x 256 in flight: the setting that drew 503s from rustfs in the spike
use forebay_core::Arena;
use forebay_core::stats::process_cpu_seconds;
use forebay_io::{Config, ObjectStoreTransport, Read, Scheduler, Transport, s3_store};
use futures::StreamExt;
use object_store::{ObjectStore, ObjectStoreExt, aws::AmazonS3Builder, path::Path};
use std::sync::Arc;
use std::time::Instant;

struct Cell {
    gbps: f64,
    reqps: f64,
    p50: f64,
    p99: f64,
    cpu_per_gb: f64,
    errors: usize,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 - 1.0) * p) as usize]
}

fn reads(n: u64, rb: u64, count: usize, obj: u64, seed: &mut u64) -> Vec<(usize, u64)> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let o = (*seed % count as u64) as usize;
            let off = ((*seed >> 16) % ((obj - rb) / 4096)) * 4096;
            (o, off)
        })
        .collect()
}

async fn raw(s: &Arc<dyn ObjectStore>, reqs: &[(usize, u64)], rb: u64, c: usize) -> Cell {
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let res: Vec<Result<f64, String>> = futures::stream::iter(reqs.iter().copied())
        .map(|(o, off)| {
            let s = s.clone();
            async move {
                let t = Instant::now();
                let b = s
                    .get_range(&Path::from(format!("blob/{o:04}")), off..off + rb)
                    .await
                    .map_err(|e| e.to_string())?;
                assert_eq!(b.len() as u64, rb);
                Ok(t.elapsed().as_secs_f64() * 1e3)
            }
        })
        .buffer_unordered(c)
        .collect()
        .await;
    finish(t, cpu0, res, rb)
}

async fn sched(s: &Scheduler, reqs: &[(usize, u64)], rb: u64, c: usize) -> Cell {
    let cpu0 = process_cpu_seconds();
    let t = Instant::now();
    let res: Vec<Result<f64, String>> = futures::stream::iter(reqs.iter().copied())
        .map(|(o, off)| {
            let s = s.clone();
            async move {
                let t = Instant::now();
                let b = s
                    .read(Read::new(format!("blob/{o:04}"), off..off + rb))
                    .await
                    .map_err(|e| e.to_string())?;
                assert_eq!(b.len() as u64, rb);
                Ok(t.elapsed().as_secs_f64() * 1e3)
            }
        })
        .buffer_unordered(c)
        .collect()
        .await;
    finish(t, cpu0, res, rb)
}

fn finish(t: Instant, cpu0: f64, res: Vec<Result<f64, String>>, rb: u64) -> Cell {
    let dt = t.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu0;
    let errors = res.iter().filter(|r| r.is_err()).count();
    if let Some(Err(e)) = res.iter().find(|r| r.is_err()) {
        eprintln!("  first error: {e}");
    }
    let mut lat: Vec<f64> = res.into_iter().filter_map(Result::ok).collect();
    let ok = lat.len() as f64;
    if lat.is_empty() {
        lat.push(f64::NAN);
    }
    let gb = ok * rb as f64 / 1e9;
    Cell {
        gbps: gb / dt,
        reqps: ok / dt,
        p50: pct(&mut lat, 0.5),
        p99: pct(&mut lat, 0.99),
        cpu_per_gb: cpu / gb.max(1e-9),
        errors,
    }
}

/// MemAvailable from /proc/meminfo, bytes.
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

/// Peak buffer memory budget: 25% of what is available now (the machine is shared).
fn budget() -> u64 {
    mem_available() / 4
}

/// AWS CRT transport (`--crt`, feature `crt`), checked byte-for-byte against object_store first.
#[cfg(feature = "crt")]
async fn crt_transport(
    endpoint: &str,
    bucket: &str,
    part_size: usize,
    zero_copy: bool,
    reference: &Arc<dyn Transport>,
) -> Result<(Arc<dyn Transport>, CrtReport), Box<dyn std::error::Error>> {
    use mountpoint_s3_client::S3CrtClient;
    use mountpoint_s3_client::config::{
        AddressingStyle, Allocator, EndpointConfig, S3ClientConfig, Uri,
    };
    let ep = EndpointConfig::new("us-east-1")
        .endpoint(Uri::new_from_str(&Allocator::default(), endpoint)?)
        .addressing_style(AddressingStyle::Path);
    // CRT part size >= ours: each scheduler part is one CRT request; retries stay with the scheduler.
    let config = S3ClientConfig::new()
        .endpoint_config(ep)
        .part_size(part_size)
        .max_attempts(std::num::NonZeroUsize::new(1).unwrap());
    let t = if zero_copy {
        forebay_io::CrtTransport::zero_copy(config, bucket)?
    } else {
        forebay_io::CrtTransport::new(S3CrtClient::new(config)?, bucket)
    };
    let stats = t.stats();
    let report: CrtReport = Box::new(move || {
        use std::sync::atomic::Ordering::Relaxed;
        format!(
            "crt zero_copy {}: {:.1} MB received in place, {:.1} MB copied, {} heap reservations, {} unreturned",
            zero_copy,
            stats.zero_copy_bytes.load(Relaxed) as f64 / 1e6,
            stats.copied_bytes.load(Relaxed) as f64 / 1e6,
            stats.heap_reservations.load(Relaxed),
            stats.unreturned.load(Relaxed)
        )
    });
    let crt: Arc<dyn Transport> = Arc::new(t);
    let arena = Arena::heap(64 << 20);
    // The last read spans two CRT parts when the CRT part size is 8 MiB: exercises the copy fallback.
    for (i, (off, len)) in [
        (0u64, 4096usize),
        (12_345, 1 << 20),
        (77 << 20, 5 << 20),
        (3 << 20, part_size),
        (5 << 20, part_size + (1 << 20)),
    ]
    .into_iter()
    .enumerate()
    {
        let obj: Arc<str> = format!("blob/{:04}", i % 16).into();
        let a = crt
            .get(obj.clone(), off, arena.alloc(len).await?)
            .await
            .map_err(|f| f.err)?;
        let b = reference
            .get(obj, off, arena.alloc(len).await?)
            .await
            .map_err(|f| f.err)?;
        if a.buf[..] != b.buf[..] {
            return Err(format!("CRT bytes differ from object_store at read {i}").into());
        }
    }
    // A failed read (missing object) must hand its buffer back for reuse.
    match crt
        .get("blob/missing".into(), 0, arena.alloc(1 << 20).await?)
        .await
    {
        Err(f) if f.buf.is_some() => {}
        Err(f) => return Err(format!("CRT error lost its buffer: {}", f.err).into()),
        Ok(_) => return Err("CRT read of a missing object succeeded".into()),
    }
    // Reads dropped mid-download (hedge losers, timeouts): the CRT may still hold the loans, but the
    // arena space must come back once it lets go.
    for _ in 0..8 {
        let f = crt.get("blob/0003".into(), 0, arena.alloc(part_size).await?);
        let _ = tokio::time::timeout(std::time::Duration::from_millis(30), f).await;
    }
    let t = std::time::Instant::now();
    while arena.stats().used > 0 {
        if t.elapsed().as_secs() > 10 {
            return Err(
                format!("arena leak after cancelled CRT reads: {:?}", arena.stats()).into(),
            );
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let cancel_ms = t.elapsed().as_millis();
    println!("crt: cancelled reads released their arena space after {cancel_ms} ms");
    // Streamed reads (one CRT request per segment, parts handed over as chunks without a copy):
    // unaligned start, several segments, compared byte for byte; then a stream dropped early must
    // release its arena space.
    {
        use forebay_io::{Read, Scheduler, StreamOpts};
        use futures::StreamExt;
        let sched = Scheduler::new(crt.clone(), arena.clone(), forebay_io::Config::default());
        let (off, len) = (12_345u64, 3 * part_size as u64 + (1 << 20) + 77);
        for ordered in [true, false] {
            let o = StreamOpts {
                chunk: 1 << 20,
                window: 4,
                ordered,
            };
            let mut st = sched.read_stream(Read::new("blob/0005", off..off + len), o);
            let mut n = 0u64;
            while let Some(c) = st.next().await {
                let c = c?;
                let want = reference
                    .get(
                        "blob/0005".into(),
                        c.offset,
                        arena.alloc(c.buf.len()).await?,
                    )
                    .await
                    .map_err(|f| f.err)?;
                if c.buf[..] != want.buf[..] {
                    return Err(format!("CRT streamed chunk at {} differs", c.offset).into());
                }
                n += c.buf.len() as u64;
            }
            if n != len {
                return Err(format!("CRT stream delivered {n} of {len} B").into());
            }
        }
        let mut st = sched.read_stream(Read::new("blob/0006", 0..64 << 20), StreamOpts::default());
        st.next().await.ok_or("empty CRT stream")??;
        drop(st);
        let t = std::time::Instant::now();
        while arena.stats().used > 0 {
            if t.elapsed().as_secs() > 10 {
                return Err(
                    format!("arena leak after dropped CRT stream: {:?}", arena.stats()).into(),
                );
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        println!(
            "crt: streamed reads (ordered/unordered, unaligned, {} segments) byte-identical; dropped stream released its arena space after {} ms",
            len.div_ceil(forebay_io::Config::default().part_size as u64),
            t.elapsed().as_millis()
        );
    }
    println!(
        "crt: 5 ranged reads byte-identical to object_store, missing object returns its buffer; {}",
        report()
    );
    Ok((crt, report))
}

type CrtReport = Box<dyn Fn() -> String>;

#[cfg(not(feature = "crt"))]
async fn crt_transport(
    _: &str,
    _: &str,
    _: usize,
    _: bool,
    _: &Arc<dyn Transport>,
) -> Result<(Arc<dyn Transport>, CrtReport), Box<dyn std::error::Error>> {
    Err("built without the `crt` feature".into())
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
    let storm = a.iter().any(|x| x == "--storm");
    let endpoint = opt("--endpoint").unwrap_or("http://localhost:9000".into());
    let bucket = opt("--bucket").unwrap_or("bench".into());
    let (read_kb, conc) = if storm {
        (vec![65536], vec![256])
    } else {
        (
            list("--read-kb", "64,256,1024,4096,16384,65536"),
            list("--conc", "1,4,16,64,256"),
        )
    };
    let total_mb: u64 = opt("--total-mb").map_or(1024, |v| v.parse().unwrap());
    let reps: usize = opt("--reps").map_or(if storm { 3 } else { 1 }, |v| v.parse().unwrap());
    let modes = opt("--modes").unwrap_or("raw,sched".into());
    let (count, obj) = (16usize, 256u64 << 20);
    // SAFETY-free env defaults for the local rustfs container.
    let key = std::env::var("AWS_ACCESS_KEY_ID").unwrap_or("spike".into());
    let secret = std::env::var("AWS_SECRET_ACCESS_KEY").unwrap_or("spikespike".into());
    let raw_store: Arc<dyn ObjectStore> = Arc::new(
        AmazonS3Builder::new()
            .with_endpoint(&endpoint)
            .with_allow_http(true)
            .with_bucket_name(&bucket)
            .with_region("us-east-1")
            .with_access_key_id(&key)
            .with_secret_access_key(&secret)
            .build()?,
    );
    // s3_store reads credentials from the environment.
    // SAFETY: single-threaded at this point; nothing else reads the environment concurrently.
    unsafe {
        std::env::set_var("AWS_ACCESS_KEY_ID", &key);
        std::env::set_var("AWS_SECRET_ACCESS_KEY", &secret);
    }
    let arena_mb: usize = opt("--arena-mb").map_or(1024, |v| v.parse().unwrap());
    // The arena is pre-faulted: it must fit the budget, always.
    if (arena_mb as u64) << 20 > budget() {
        return Err(format!(
            "arena {arena_mb} MiB exceeds 25% of MemAvailable ({} MiB)",
            budget() >> 20
        )
        .into());
    }
    // --fixed-limit N pins the concurrency limit (no adaptation): forces 503 storms onto the
    // scheduler to exercise its throttle handling rather than its avoidance.
    let cfg = match opt("--fixed-limit").map(|v| v.parse::<usize>().unwrap()) {
        Some(n) => Config {
            initial_limit: n,
            min_limit: n,
            max_limit: n,
            max_inflight_bytes: usize::MAX,
            ..Default::default()
        },
        None => Config::default(),
    };
    let cfg = match opt("--initial-limit").map(|v| v.parse::<usize>().unwrap()) {
        Some(n) => Config {
            initial_limit: n,
            max_limit: cfg.max_limit.max(n),
            ..cfg
        },
        None => cfg,
    };
    let cfg = match opt("--part-mb").map(|v| v.parse::<usize>().unwrap()) {
        Some(mb) => Config {
            part_size: mb << 20,
            ..cfg
        },
        None => cfg,
    };
    let os_transport: Arc<dyn Transport> = Arc::new(ObjectStoreTransport::new(s3_store(
        Some(&endpoint),
        &bucket,
        "us-east-1",
    )?));
    let mut crt_report = None;
    let transport = if a.iter().any(|x| x == "--crt") {
        // --crt-part-mb lets the CRT split a scheduler part into its own (parallel) sub-requests.
        let crt_part =
            opt("--crt-part-mb").map_or(cfg.part_size, |v| v.parse::<usize>().unwrap() << 20);
        let zero_copy = !a.iter().any(|x| x == "--crt-copy");
        let (t, r) = crt_transport(&endpoint, &bucket, crt_part, zero_copy, &os_transport).await?;
        crt_report = Some(r);
        t
    } else {
        os_transport
    };
    println!("transport: {}", transport.name());
    let s = Scheduler::new(transport, Arena::heap(arena_mb << 20), cfg);
    println!(
        "{:>8} {:>5} {:>6} {:>7} {:>7} {:>8} {:>8} {:>8} {:>6}  sched state",
        "read_KiB", "conc", "mode", "GB/s", "req/s", "p50_ms", "p99_ms", "cpu_s/GB", "errors"
    );
    let mut seed = 0x1234_5678u64;
    for &rk in &read_kb {
        for &c in &conc {
            let rb = rk << 10;
            // raw holds up to conc x read bytes (object_store concatenates bodies); the scheduler is
            // bounded by its arena.
            if modes.contains("raw") && c * rb > budget() {
                println!(
                    "{rk:>8} {c:>5}   skip: raw would hold {} MiB > budget {} MiB",
                    (c * rb) >> 20,
                    budget() >> 20
                );
                continue;
            }
            let n = ((total_mb << 20) / rb).max(c * 4).min(20_000);
            for _ in 0..reps {
                for mode in modes.split(',') {
                    let reqs = reads(n, rb, count, obj, &mut seed);
                    let (cell, state) = match mode {
                        "raw" => (raw(&raw_store, &reqs, rb, c as usize).await, String::new()),
                        _ => {
                            let before = s.stats();
                            let cell = sched(&s, &reqs, rb, c as usize).await;
                            let st = s.stats();
                            (
                                cell,
                                format!(
                                    "limit {:.0} base {:.0}ms parts {} throttles {} retries {} hedges {}/{}",
                                    st.limit,
                                    st.baseline_ttfb.as_secs_f64() * 1e3,
                                    st.parts - before.parts,
                                    st.throttles - before.throttles,
                                    st.retries - before.retries,
                                    st.hedge_wins - before.hedge_wins,
                                    st.hedges - before.hedges,
                                ),
                            )
                        }
                    };
                    println!(
                        "{:>8} {:>5} {:>6} {:>7.3} {:>7.0} {:>8.1} {:>8.1} {:>8.2} {:>6}  {}",
                        rk,
                        c,
                        mode,
                        cell.gbps,
                        cell.reqps,
                        cell.p50,
                        cell.p99,
                        cell.cpu_per_gb,
                        cell.errors,
                        state
                    );
                }
            }
        }
    }
    println!("scheduler totals: {}", s.stats());
    if let Some(r) = crt_report {
        println!("{}", r());
    }
    Ok(())
}
