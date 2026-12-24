use forebay_core::{Arena, Buf};
use forebay_io::sim::{Faulty, SimConfig, SimStore, expected};
use forebay_io::{
    Cache, Config, ErrorKind, FileTransport, HedgeConfig, Read, Scheduler, StreamOpts,
};
use futures::StreamExt;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn fast_sim() -> SimConfig {
    SimConfig {
        rtt: Duration::from_millis(2),
        conn_bw: 2e9,
        server_bw: 20e9,
        knee: 1000,
        max_concurrent: 10_000,
        ..Default::default()
    }
}

fn sched(sim: SimConfig, cfg: Config, arena_mb: usize) -> (Scheduler, Arc<SimStore>) {
    let store = Arc::new(SimStore::new(sim));
    let s = Scheduler::new(store.clone(), Arena::heap(arena_mb << 20), cfg);
    (s, store)
}

async fn run_many(s: &Scheduler, reads: Vec<Read>, conc: usize) {
    futures::stream::iter(reads)
        .map(|r| {
            let s = s.clone();
            async move {
                let b = s.read(r.clone()).await.unwrap();
                assert_eq!(&b[..], &expected(&r.object, r.range.start, r.len())[..]);
            }
        })
        .buffer_unordered(conc)
        .collect::<Vec<_>>()
        .await;
}

/// `read_into` fills the caller's buffer (here one piece of a separate arena, as a batch slot would be) in parts,
/// takes none of the scheduler's own memory, and reports a range past the object's end as an error.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_into_fills_the_callers_buffer_in_parts() {
    let cfg = Config {
        part_size: 64 << 10,
        ..Default::default()
    };
    let sim = SimConfig {
        object_size: 1 << 20,
        ..fast_sim()
    };
    let (s, store) = sched(sim, cfg, 1);
    let batch = Arena::heap(4 << 20);
    let mut whole = batch.alloc(3 << 20).await.unwrap();
    for (len, at) in [(1usize, 0u64), (65_537, 100), (300_000, 7_000)] {
        let dst = whole.split_to(1 << 20).split_to(len);
        let b = s
            .read_into(Read::new("a", at..at + len as u64), dst)
            .await
            .unwrap();
        assert_eq!(&b[..], &expected("a", at, len)[..], "len {len}");
    }
    assert_eq!(s.arena().stats().used, 0, "no scheduler memory used");
    let st = s.stats();
    assert_eq!((st.requests, st.failures), (3, 0));
    assert_eq!(store.counters.requests.load(Ordering::Relaxed), st.parts);
    assert!(st.parts > 3, "large reads were split: {st}");
    // Past the end: some parts fail, and the call returns only once every part has finished.
    let past = (1u64 << 20) - 1000..(1 << 20) + (255 << 10);
    let dst = batch
        .alloc(past.end as usize - past.start as usize)
        .await
        .unwrap();
    let e = s.read_into(Read::new("a", past), dst).await.unwrap_err();
    assert_eq!(e.kind, ErrorKind::NotFound);
    assert_eq!(s.stats().failures, 1);
}

/// With `inline_first`, a one-part `read_into` is polled on the calling task first: the bytes and the accounting are
/// the same as through a task of its own, and a multi-part read still splits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_into_inline_first_reads_the_same() {
    let cfg = Config {
        part_size: 64 << 10,
        inline_first: true,
        ..Default::default()
    };
    let sim = SimConfig {
        object_size: 1 << 20,
        ..fast_sim()
    };
    let (s, _) = sched(sim, cfg, 1);
    let batch = Arena::heap(2 << 20);
    for (len, at) in [(8196usize, 4096u64), (65_536, 12_345), (200_000, 50)] {
        let dst = batch.alloc(len).await.unwrap();
        let b = s
            .read_into(Read::new("a", at..at + len as u64), dst)
            .await
            .unwrap();
        assert_eq!(&b[..], &expected("a", at, len)[..], "len {len}");
    }
    let st = s.stats();
    assert_eq!((st.requests, st.failures), (3, 0));
    assert!(st.parts >= 1 + 1 + 4, "the large read was split: {st}");
}

fn random_reads(n: usize, len: u64, objects: usize, seed: u64) -> Vec<Read> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let off = (x >> 20) % (1 << 28);
            Read::new(format!("obj/{}", x % objects as u64), off..off + len)
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bytes_are_correct_single_and_multipart() {
    let cfg = Config {
        part_size: 64 << 10,
        ..Default::default()
    };
    let (s, store) = sched(fast_sim(), cfg, 64);
    for len in [1u64, 4095, 4096, 65_536, 65_537, 1_000_000, 3 << 20] {
        let r = Read::new("a", 12_345..12_345 + len);
        let b = s.read_mut(r.clone()).await.unwrap();
        assert_eq!(b.len() as u64, len);
        assert_eq!(
            &b[..],
            &expected("a", 12_345, len as usize)[..],
            "len {len}"
        );
    }
    let st = s.stats();
    assert_eq!(st.requests, 7);
    assert!(st.parts > 7, "large reads were split: {st}");
    assert_eq!(st.failures, 0);
    assert_eq!(store.counters.requests.load(Ordering::Relaxed), st.parts);
    assert_eq!(s.arena().stats().used, 0, "all buffers returned");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_many_coalesces_nearby_ranges() {
    let (s, store) = sched(fast_sim(), Config::default(), 64);
    let reads = vec![
        Read::new("x", 1000..2000),
        Read::new("y", 0..10),
        Read::new("x", 0..500),
        Read::new("x", 2100..3000),             // gap 100 B -> merged
        Read::new("x", 10_000_000..10_000_100), // far -> separate
    ];
    let out = s.read_many(reads.clone()).await;
    for (r, b) in reads.iter().zip(&out) {
        let b = b.as_ref().unwrap();
        assert_eq!(&b[..], &expected(&r.object, r.range.start, r.len())[..]);
    }
    assert_eq!(store.counters.requests.load(Ordering::Relaxed), 3);
    let st = s.stats();
    assert_eq!(st.coalesced_reads, 2);
    assert_eq!(st.overread_bytes, 500 + 100);
}

/// The coalescing gap comes from the transport (local files 16 KiB, remote stores 256 KiB, wrappers
/// their inner one's), and `Config::coalesce_gap` overrides it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coalesce_gap_from_the_transport() {
    use forebay_io::{InflateTransport, Transport};
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gap-files");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f"), expected("f", 0, 1 << 20)).unwrap();
    let file: Arc<dyn Transport> = Arc::new(FileTransport::new(&dir));
    let sim: Arc<dyn Transport> = Arc::new(SimStore::new(fast_sim()));
    assert_eq!(file.coalesce_gap(), 16 << 10);
    assert_eq!(sim.coalesce_gap(), 256 << 10);
    assert_eq!(
        InflateTransport::new(Arc::new(FileTransport::new(&dir))).coalesce_gap(),
        16 << 10
    );
    assert_eq!(
        Faulty::new(SimStore::new(fast_sim()), 0.0, 0.0, 1).coalesce_gap(),
        256 << 10
    );
    // Three 1 KiB reads 8 KiB, then 64 KiB, apart: on a local file only the near pair merges, unless
    // the config's gap covers the far one too.
    let reads = vec![
        Read::new("f", 0..1024),
        Read::new("f", 9216..10_240),
        Read::new("f", 75_776..76_800),
    ];
    for (gap, merged, over) in [(None, 1, 8192), (Some(64 << 10), 2, 8192 + 65_536)] {
        let cfg = Config {
            coalesce_gap: gap,
            ..Default::default()
        };
        assert_eq!(cfg.gap(&*file), gap.unwrap_or(16 << 10));
        let s = Scheduler::new(file.clone(), Arena::heap(16 << 20), cfg);
        assert_eq!(s.coalesce_gap(), gap.unwrap_or(16 << 10));
        for (r, b) in reads.iter().zip(s.read_many(reads.clone()).await) {
            assert!(b.unwrap()[..] == expected("f", r.range.start, r.len())[..]);
        }
        let st = s.stats();
        assert_eq!((st.coalesced_reads, st.overread_bytes), (merged, over));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn survives_slowdown_storm() {
    let sim = SimConfig {
        max_concurrent: 8,
        ..fast_sim()
    };
    let cfg = Config {
        initial_limit: 64,
        hedge: None,
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 256);
    run_many(&s, random_reads(600, 256 << 10, 4, 7), 128).await;
    let st = s.stats();
    assert_eq!(st.failures, 0);
    assert!(st.throttles > 0, "storm happened: {st}");
    assert!(st.limit <= 16.0, "limit backed off to the server cap: {st}");
    // Once backed off, most requests go through without a 503. (Requests are the reads' parts:
    // 600 reads of up to 256 KiB are ~940 part requests; a fixed 300 failed ~3 runs in 5 at 336.)
    assert!(
        store.counters.throttled.load(Ordering::Relaxed) < st.parts / 2,
        "{st}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn retries_transient_errors() {
    let store = Arc::new(Faulty::new(SimStore::new(fast_sim()), 0.05, 0.15, 3));
    let cfg = Config {
        retry: forebay_io::Retry {
            first_wait: Duration::from_millis(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let s = Scheduler::new(store.clone(), Arena::heap(64 << 20), cfg);
    run_many(&s, random_reads(400, 64 << 10, 4, 9), 32).await;
    let st = s.stats();
    assert_eq!(st.failures, 0, "{st}");
    // Every injected failure was retried, except on hedges (whose failure just leaves the primary).
    assert!(
        st.retries + st.hedges >= store.injected.load(Ordering::Relaxed),
        "{st}"
    );
    assert!(st.transient_errors > 20 && st.throttles > 5, "{st}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn not_found_is_not_retried() {
    let sim = SimConfig {
        object_size: 1 << 20,
        ..fast_sim()
    };
    let (s, _) = sched(sim, Config::default(), 8);
    let e = s
        .read(Read::new("a", (1 << 20) - 10..(1 << 20) + 10))
        .await
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::NotFound);
    let st = s.stats();
    assert_eq!((st.failures, st.retries), (1, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limit_grows_under_demand() {
    let sim = SimConfig {
        rtt: Duration::from_millis(5),
        ..fast_sim()
    };
    let cfg = Config {
        initial_limit: 4,
        hedge: None,
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 64);
    // How many reads the search takes depends on the machine: noise in the goodput rejects a probe, and the search
    // tries again after a pause. So the demand lasts until the limit has grown, up to 20,000 reads.
    for seed in 11..21 {
        run_many(&s, random_reads(2000, 4096, 4, seed), 256).await;
        if s.stats().limit >= 64.0 {
            break;
        }
    }
    let st = s.stats();
    assert!(st.limit >= 64.0, "{st}");
    let peak = store.counters.peak_active.load(Ordering::Relaxed);
    assert!(peak >= 40, "the limit is used: {peak} in flight, {st}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[cfg_attr(
    windows,
    ignore = "2 ms delays in the simulated store: Windows sleeps in ~15 ms steps"
)]
async fn limit_settles_near_server_knee() {
    // Past 16 concurrent requests every extra one adds 2 ms of server queueing to TTFB.
    let sim = SimConfig {
        rtt: Duration::from_millis(5),
        knee: 16,
        queue_delay: Duration::from_millis(2),
        ..fast_sim()
    };
    let cfg = Config {
        initial_limit: 8,
        hedge: None,
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 64);
    run_many(&s, random_reads(3000, 4096, 4, 13), 256).await;
    let st = s.stats();
    let peak = store.counters.peak_active.load(Ordering::Relaxed);
    assert!(st.limit >= 8.0 && st.limit <= 40.0, "{st}, peak {peak}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hedging_cuts_straggler_tail() {
    // Far longer than a read takes on a slow machine, so that timer and scheduling noise cannot look like a straggler.
    let straggler_delay = Duration::from_secs(3);
    let sim = SimConfig {
        rtt: Duration::from_millis(3),
        straggler_p: 0.03,
        straggler_delay,
        ..fast_sim()
    };
    let cfg = Config {
        hedge: Some(HedgeConfig {
            max_fraction: 0.1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 64);
    // Tight deadlines: a straggler would miss them, so it is worth a hedge.
    let reads = random_reads(1500, 64 << 10, 4, 17);
    futures::stream::iter(reads)
        .map(|r| {
            let s = s.clone();
            async move {
                let r = r.deadline(Instant::now() + Duration::from_millis(30));
                let b = s.read(r.clone()).await.unwrap();
                assert_eq!(&b[..], &expected(&r.object, r.range.start, r.len())[..]);
            }
        })
        .buffer_unordered(16)
        .collect::<Vec<_>>()
        .await;
    let st = s.stats();
    let stragglers = store.counters.stragglers.load(Ordering::Relaxed);
    assert!(stragglers > 20);
    assert!(
        st.hedge_wins * 3 >= stragglers * 2,
        "{stragglers} stragglers, {st}"
    );
    // 3% of the reads straggle, so without hedges the p99 is over `straggler_delay`.
    assert!(st.latency_p99 < straggler_delay / 3, "{st}");
    assert_eq!(s.arena().stats().used, 0, "losing hedges freed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_hedges_without_deadlines() {
    let sim = SimConfig {
        rtt: Duration::from_millis(3),
        straggler_p: 0.05,
        straggler_delay: Duration::from_millis(100),
        ..fast_sim()
    };
    let (s, _) = sched(sim, Config::default(), 64);
    run_many(&s, random_reads(600, 64 << 10, 4, 29), 16).await;
    assert_eq!(s.stats().hedges, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn arena_backpressure_bounds_memory() {
    let (s, _) = sched(fast_sim(), Config::default(), 4);
    run_many(&s, random_reads(200, 1 << 20, 4, 19), 64).await;
    let a = s.arena().stats();
    assert!(a.waits > 0, "{a:?}");
    assert!(a.peak_used <= 4 << 20);
    assert_eq!(a.used, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_reads_hold_no_memory() {
    // 64 callers, 2 admitted at a time, and no read can finish before 200 ms: while they are all
    // pending only the 2 admitted reads may hold arena memory, not the whole queue.
    let cfg = Config {
        initial_limit: 2,
        min_limit: 2,
        max_limit: 2,
        ..Default::default()
    };
    let sim = SimConfig {
        rtt: Duration::from_millis(200),
        ..fast_sim()
    };
    let (s, _) = sched(sim, cfg, 128);
    let reads = random_reads(64, 1 << 20, 4, 23);
    let run = tokio::spawn({
        let s = s.clone();
        async move { run_many(&s, reads, 64).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let a = s.arena().stats();
    assert_eq!(a.used, 2 << 20, "{a:?}");
    run.await.unwrap();
    assert_eq!(s.arena().stats().used, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_delivers_every_byte_once() {
    let (s, _) = sched(fast_sim(), Config::default(), 64);
    // Unaligned start and an end that is not a chunk boundary.
    let (start, len) = (12_345u64, (5 << 20) + 777);
    let want = expected("obj/s", start, len as usize);
    for ordered in [false, true] {
        let o = StreamOpts {
            chunk: 1 << 20,
            window: 3,
            ordered,
        };
        let chunks: Vec<_> = s
            .read_stream(Read::new("obj/s", start..start + len), o)
            .map(|c| c.unwrap())
            .collect()
            .await;
        assert_eq!(chunks.len(), 6);
        if ordered {
            assert!(chunks.windows(2).all(|w| w[0].offset < w[1].offset));
        }
        let mut got = vec![0u8; len as usize];
        let mut seen = 0;
        for c in &chunks {
            let at = (c.offset - start) as usize;
            assert_eq!(at % (1 << 20), 0, "chunks start on chunk boundaries");
            got[at..at + c.buf.len()].copy_from_slice(&c.buf);
            seen += c.buf.len();
        }
        assert_eq!(seen, len as usize);
        assert!(got == *want, "ordered={ordered}");
    }
    assert_eq!(s.arena().stats().used, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_memory_is_bounded_by_window() {
    let (s, _) = sched(fast_sim(), Config::default(), 256);
    let o = StreamOpts {
        chunk: 1 << 20,
        window: 4,
        ordered: false,
    };
    let mut st = s.read_stream(Read::new("obj/big", 0..64 << 20), o);
    let mut n = 0;
    while let Some(c) = st.next().await {
        let c = c.unwrap();
        // A slow consumer: the stream must not run ahead while it works.
        tokio::time::sleep(Duration::from_millis(2)).await;
        n += c.buf.len();
    }
    assert_eq!(n, 64 << 20);
    let a = s.arena().stats();
    // Streamed (one request per 8 MiB segment, 2 segments in flight): the window, one partly
    // filled chunk per segment, and the chunk the consumer holds.
    assert!(a.peak_used <= (4 + 2 + 1) << 20, "{a:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_ends_after_first_error() {
    let sim = SimConfig {
        object_size: 3 << 20,
        ..fast_sim()
    };
    let (s, _) = sched(sim, Config::default(), 16);
    let o = StreamOpts {
        chunk: 1 << 20,
        window: 2,
        ordered: true,
    };
    // Chunks 0-2 exist, 3-5 are past the end of the object. Streamed, the range is one request,
    // which fails before any byte: correct chunks (if any) first, then exactly one error.
    let items: Vec<_> = s.read_stream(Read::new("a", 0..6 << 20), o).collect().await;
    let (last, ok) = items.split_last().unwrap();
    assert!(
        ok.len() <= 3 && ok.iter().all(|c| c.is_ok()),
        "{}",
        items.len()
    );
    assert_eq!(last.as_ref().unwrap_err().kind, ErrorKind::NotFound);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_uses_one_request_per_segment() {
    let cfg = Config {
        part_size: 8 << 20,
        ..Default::default()
    };
    let (s, store) = sched(fast_sim(), cfg, 64);
    let o = StreamOpts {
        chunk: 1 << 20,
        window: 4,
        ordered: true,
    };
    let chunks: Vec<_> = s
        .read_stream(Read::new("obj/r", 0..32 << 20), o)
        .map(|c| c.unwrap())
        .collect()
        .await;
    assert_eq!(chunks.len(), 32);
    assert!(
        chunks
            .windows(2)
            .all(|w| w[0].offset + (1 << 20) == w[1].offset)
    );
    for c in &chunks {
        assert!(*c.buf == *expected("obj/r", c.offset, 1 << 20));
    }
    // 32 MiB in 8 MiB segments: 4 requests, not 32.
    assert_eq!(store.counters.requests.load(Ordering::Relaxed), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_resumes_broken_bodies() {
    let sim = SimConfig {
        stream_break_p: 0.5,
        ..fast_sim()
    };
    let cfg = Config {
        retry: forebay_io::Retry {
            first_wait: Duration::from_millis(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 64);
    let (start, len) = (4096u64, 48u64 << 20);
    for ordered in [false, true] {
        let o = StreamOpts {
            chunk: 1 << 20,
            window: 6,
            ordered,
        };
        let mut seen = [false; 48];
        let mut st = s.read_stream(Read::new("obj/b", start..start + len), o);
        while let Some(c) = st.next().await {
            let c = c.unwrap();
            let i = ((c.offset - start) >> 20) as usize;
            assert!(!seen[i], "chunk {i} delivered twice");
            seen[i] = true;
            assert!(*c.buf == *expected("obj/b", c.offset, c.buf.len()));
        }
        assert!(seen.iter().all(|&x| x), "ordered={ordered}");
    }
    let st = s.stats();
    assert!(st.retries > 0, "{st}");
    // Resumed, not restarted: the server sent little more than the payload.
    let sent = store.counters.bytes.load(Ordering::Relaxed);
    assert!(sent < 2 * 2 * len, "server sent {sent} B for 2 x {len} B");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_cancels_on_drop() {
    let (s, store) = sched(fast_sim(), Config::default(), 64);
    let o = StreamOpts::default();
    let mut st = s.read_stream(Read::new("obj/c", 0..256 << 20), o);
    st.next().await.unwrap().unwrap();
    drop(st);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(s.arena().stats().used, 0);
    let sent = store.counters.bytes.load(Ordering::Relaxed);
    assert!(sent < 64 << 20, "kept downloading after drop: {sent} B");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_stream_files_chunk_per_read() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("stream-files");
    std::fs::create_dir_all(&dir).unwrap();
    let len = (6 << 20) + 123;
    std::fs::write(dir.join("f"), expected("f", 0, len)).unwrap();
    let s = Scheduler::new(
        Arc::new(FileTransport::new(&dir)),
        Arena::heap(64 << 20),
        Config::default(),
    );
    let o = StreamOpts {
        chunk: 1 << 20,
        window: 3,
        ordered: true,
    };
    let chunks: Vec<_> = s
        .read_stream(Read::new("f", 0..len as u64), o.clone())
        .map(|c| c.unwrap())
        .collect()
        .await;
    assert_eq!(chunks.len(), 7);
    let got: Vec<u8> = chunks.iter().flat_map(|c| c.buf.iter().copied()).collect();
    assert!(got == expected("f", 0, len));
    // Past the end: correct chunks, then the error.
    let items: Vec<_> = s
        .read_stream(Read::new("f", 0..(len as u64) + (2 << 20)), o)
        .collect()
        .await;
    let (last, ok) = items.split_last().unwrap();
    assert_eq!(ok.len(), 6);
    assert!(ok.iter().all(|c| c.is_ok()));
    assert!(last.is_err());
}

struct ToyCache(Mutex<HashMap<(String, u64, u64), Vec<u8>>>, Arena);

impl Cache for ToyCache {
    fn get(&self, object: &str, range: Range<u64>) -> Option<Buf> {
        let m = self.0.lock().unwrap();
        let v = m.get(&(object.to_string(), range.start, range.end))?;
        let mut b = self.1.alloc_blocking(v.len()).ok()?;
        b.copy_from_slice(v);
        Some(b.freeze())
    }
    fn put(&self, object: &str, offset: u64, data: &[u8]) {
        self.0.lock().unwrap().insert(
            (object.to_string(), offset, offset + data.len() as u64),
            data.to_vec(),
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_hook_is_consulted() {
    let store = Arc::new(SimStore::new(fast_sim()));
    let cache = Arc::new(ToyCache(Default::default(), Arena::heap(1 << 20)));
    let s =
        Scheduler::new(store.clone(), Arena::heap(8 << 20), Config::default()).with_cache(cache);
    let r = Read::new("c", 100..5000);
    let a = s.read(r.clone()).await.unwrap();
    let b = s.read(r.clone()).await.unwrap();
    let m = s.read_mut(r.clone()).await.unwrap();
    assert_eq!(&a[..], &b[..]);
    assert_eq!(&a[..], &m[..]);
    assert_eq!(store.counters.requests.load(Ordering::Relaxed), 1);
    assert_eq!(s.stats().cache_hits, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn file_transport_reads_ranges() {
    // On disk (target dir), not tmpfs: O_DIRECT needs a real filesystem to mean anything.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("forebay-io-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Not a multiple of 4 KiB, so direct reads near the end take the buffered tail.
    let size = (3 << 20) + 123;
    let data = expected("f", 0, size);
    std::fs::write(dir.join("f.bin"), &data).unwrap();
    // (O_DIRECT is Linux's.)
    for direct in [false, cfg!(target_os = "linux")] {
        for inline_first in [false, true] {
            let cfg = Config {
                part_size: 256 << 10,
                inline_first,
                ..Default::default()
            };
            let t = if direct {
                FileTransport::direct(&dir)
            } else {
                FileTransport::new(&dir)
            };
            let stats = t.stats();
            let s = Scheduler::new(Arc::new(t), Arena::heap(16 << 20), cfg);
            for (a, b) in [
                (0usize, 10usize),
                (5000, 1 << 20),
                (1, size),
                (0, size),
                (4096, 4096 * 3 + 7),
                (size - 4096 - 5, size),
            ] {
                let got = s
                    .read(Read::new("f.bin", a as u64..b as u64))
                    .await
                    .unwrap();
                assert_eq!(
                    &got[..],
                    &data[a..b],
                    "direct {direct} inline {inline_first} {a}..{b}"
                );
            }
            let e = s
                .read(Read::new("f.bin", size as u64 - 1..size as u64 + 1))
                .await
                .unwrap_err();
            assert_eq!(e.kind, ErrorKind::Fatal);
            let e = s.read(Read::new("missing", 0..1)).await.unwrap_err();
            assert_eq!(e.kind, ErrorKind::NotFound);
            let d = stats.direct_bytes.load(Ordering::Relaxed);
            let inline = stats.inline_bytes.load(Ordering::Relaxed);
            if direct {
                assert!(d > 0, "no O_DIRECT bytes");
                assert_eq!(inline, 0);
            } else {
                assert_eq!(d, 0);
                // The file was just written: its pages are cached, so reads are served inline (Linux:
                // elsewhere every read goes to the blocking pool).
                assert!(
                    inline > 0 || !cfg!(target_os = "linux"),
                    "no inline page-cache bytes"
                );
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limit_does_not_grow_past_demand() {
    // Only 16 reads are ever outstanding: the limit must not run away above that.
    let cfg = Config {
        initial_limit: 16,
        hedge: None,
        ..Default::default()
    };
    // Jittery latency makes goodput noisy, as on a real server.
    let sim = SimConfig {
        jitter: Duration::from_millis(4),
        ..fast_sim()
    };
    let (s, _) = sched(sim, cfg, 64);
    run_many(&s, random_reads(4000, 4096, 4, 23), 16).await;
    let st = s.stats();
    assert!(st.limit <= 24.0, "{st}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn io_progresses_while_caller_is_busy() {
    // A caller that starts a read and then stops polling for a while (a busy consumer) must not
    // stall the transfer: the measured TTFB stays at the server's, not the caller's delay.
    let (s, _) = sched(fast_sim(), Config::default(), 8);
    let mut f = Box::pin(s.read(Read::new("busy", 0..4096)));
    assert!(futures::poll!(f.as_mut()).is_pending());
    std::thread::sleep(Duration::from_millis(200));
    let b = f.await.unwrap();
    assert_eq!(&b[..], &expected("busy", 0, 4096)[..]);
    assert!(
        s.stats().ttfb_p50 < Duration::from_millis(50),
        "{}",
        s.stats()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_many_mut_merges_disjoint_and_splits_writable() {
    let (s, _store) = sched(fast_sim(), Config::default(), 64);
    let reads = vec![
        Read::new("v", 5000..9000),
        Read::new("v", 0..4000),    // gap 1000 B -> merged with the next
        Read::new("v", 9000..9500), // adjacent
        Read::new("v", 8000..8800), // overlaps 5000..9000 -> its group is read range by range
        Read::new("w", 0..10),
    ];
    let mut out = s.read_many_mut(reads.clone()).await;
    for (r, b) in reads.iter().zip(&mut out) {
        let b = b.as_mut().unwrap();
        let len = (r.range.end - r.range.start) as usize;
        assert_eq!(
            &b[..],
            &expected(&r.object, r.range.start, len)[..],
            "{r:?}"
        );
        b[0] ^= 0xff; // writable
    }
    let st = s.stats();
    // The overlapping group (v) falls back to 4 requests; w is one.
    assert_eq!(st.requests, 5, "{st}");
    drop(out);
    assert_eq!(s.arena().stats().used, 0, "all buffers returned");
    let reads = vec![
        Read::new("v", 0..4000),
        Read::new("v", 5000..9000),
        Read::new("v", 9000..9500),
    ];
    let out = s.read_many_mut(reads.clone()).await;
    for (r, b) in reads.iter().zip(&out) {
        let len = (r.range.end - r.range.start) as usize;
        assert_eq!(
            &b.as_ref().unwrap()[..],
            &expected(&r.object, r.range.start, len)[..]
        );
    }
    assert_eq!(s.stats().requests, 6, "disjoint ranges: one merged request");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[cfg_attr(
    windows,
    ignore = "40 ms deadlines against the simulated store: Windows sleeps in ~15 ms steps"
)]
async fn hedging_covers_parts_of_multipart_reads() {
    // 8-part reads; a straggling part gets a hedge into scratch; when it wins, the primary is
    // cancelled, returns its piece, and the hedge's bytes are copied in: every byte still correct.
    // (the delay: as in `hedging_cuts_straggler_tail`)
    let straggler_delay = Duration::from_secs(3);
    let sim = SimConfig {
        rtt: Duration::from_millis(3),
        straggler_p: 0.03,
        straggler_delay,
        ..fast_sim()
    };
    let cfg = Config {
        part_size: 64 << 10,
        hedge: Some(HedgeConfig {
            max_fraction: 0.1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (s, store) = sched(sim, cfg, 128);
    // Warm up: no hedge before there is a latency history for the part size.
    run_many(&s, random_reads(40, 512 << 10, 4, 43), 8).await;
    s.reset_histograms();
    let (h0, w0) = (s.stats().hedges, s.stats().hedge_wins);
    let slow = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let reads = random_reads(250, 512 << 10, 4, 41);
    let t = Instant::now();
    futures::stream::iter(reads)
        .map(|r| {
            let (s, slow) = (s.clone(), slow.clone());
            async move {
                let r = r.deadline(Instant::now() + Duration::from_millis(40));
                let t = Instant::now();
                let b = s.read(r.clone()).await.unwrap();
                if t.elapsed() > straggler_delay / 3 {
                    slow.fetch_add(1, Ordering::Relaxed);
                }
                assert_eq!(&b[..], &expected(&r.object, r.range.start, r.len())[..]);
            }
        })
        .buffer_unordered(8)
        .collect::<Vec<_>>()
        .await;
    let st = s.stats();
    let (slow, wins) = (slow.load(Ordering::Relaxed), st.hedge_wins - w0);
    let cancelled = store.counters.cancelled.load(Ordering::Relaxed);
    assert!(
        store.counters.stragglers.load(Ordering::Relaxed) > 20,
        "{st}"
    );
    assert!(st.hedges - h0 > 30 && wins > 30, "{st}");
    // A losing primary is stopped at the store, or before it was sent when it still waited for admission.
    let unsent = ((40 + 250) * 8 + st.retries).saturating_sub(st.parts);
    assert!(
        cancelled + unsent >= wins,
        "primaries cancelled: {cancelled}, never sent: {unsent}, {st}"
    );
    // Unhedged, ~22% of 8-part reads would straggle (1 - 0.97^8); hedged, only reads whose hedge
    // straggled too (~3% of hedges).
    assert!(
        slow <= 10,
        "{slow} of 250 reads slow; {st}; {:?}",
        t.elapsed()
    );
    assert_eq!(s.arena().stats().used, 0, "scratch and pieces freed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn latency_excludes_consumer_stalls() {
    // The caller polls a read once (the transfer starts in its own task), then is busy for 200 ms:
    // the recorded latency is the transfer's, not the caller's.
    let (s, _) = sched(fast_sim(), Config::default(), 64);
    for i in 0..5u64 {
        let r = Read::new("obj/0", i << 20..(i << 20) + (64 << 10));
        let mut f = std::pin::pin!(s.read(r));
        assert!(futures::poll!(f.as_mut()).is_pending());
        tokio::time::sleep(Duration::from_millis(200)).await;
        f.await.unwrap();
    }
    let st = s.stats();
    assert!(st.latency_p99 < Duration::from_millis(50), "{st}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn new_workload_restarts_the_limit_search() {
    // Small reads, then 16x larger ones: the limiter starts a fresh slow-start search for them
    // instead of creeping up from the old workload's limit.
    let (s, _) = sched(fast_sim(), Config::default(), 256);
    run_many(&s, random_reads(400, 32 << 10, 4, 51), 4).await;
    let before = s.stats().limit_restarts;
    run_many(&s, random_reads(200, 512 << 10, 4, 53), 32).await;
    let st = s.stats();
    assert!(st.limit_restarts > before, "{st}");
}
