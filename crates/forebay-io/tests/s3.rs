//! Transports against a real S3-compatible endpoint (CI runs rustfs as a service container).
//!
//! Skipped (passes) unless `FOREBAY_S3_ENDPOINT` is set. Also needs `FOREBAY_S3_BUCKET` (an existing
//! bucket; default `ci`) and credentials in `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`. The CRT
//! checks need `--features crt`.
//!
//!   FOREBAY_S3_ENDPOINT=http://localhost:9000 FOREBAY_S3_BUCKET=bench \
//!     cargo test -p forebay-io --features crt --test s3
#![cfg(feature = "object-store")]

use forebay_core::Arena;
use forebay_io::sim::expected;
use forebay_io::{
    Config, ErrorKind, ObjectStoreTransport, Read, Scheduler, StreamOpts, Transport, s3_store,
};
use futures::StreamExt;
use object_store::{ObjectStoreExt, PutPayload, path::Path};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Test objects: (name, size). Contents are `sim::expected(name, ..)`, so any range is checkable.
const OBJECTS: [(&str, usize); 2] = [("forebay-ci/a", 40 << 20), ("forebay-ci/b", 3 << 20)];

struct Env {
    #[cfg_attr(not(feature = "crt"), allow(dead_code))]
    endpoint: String,
    #[cfg_attr(not(feature = "crt"), allow(dead_code))]
    bucket: String,
    store: Arc<ObjectStoreTransport>,
}

/// Connect and upload the test objects (idempotent), or `None` when no endpoint is configured.
async fn setup() -> Option<Env> {
    let Ok(endpoint) = std::env::var("FOREBAY_S3_ENDPOINT") else {
        eprintln!("FOREBAY_S3_ENDPOINT not set: skipping S3 checks");
        return None;
    };
    let bucket = std::env::var("FOREBAY_S3_BUCKET").unwrap_or("forebay-ci".into());
    let store = s3_store(Some(&endpoint), &bucket, "us-east-1").expect("store");
    for (name, size) in OBJECTS {
        let p = Path::from(name);
        if store.head(&p).await.map(|m| m.size as usize).ok() != Some(size) {
            let data = expected(name, 0, size);
            store.put(&p, PutPayload::from(data)).await.expect("upload");
        }
    }
    Some(Env {
        endpoint,
        bucket,
        store: Arc::new(ObjectStoreTransport::new(store)),
    })
}

/// Wait until every arena allocation has come back (transports may release buffers a little after
/// a read is dropped).
async fn drained(arena: &Arena, what: &str) {
    let t = Instant::now();
    while arena.stats().used > 0 {
        assert!(
            t.elapsed() < Duration::from_secs(10),
            "arena leak after {what}: {:?}",
            arena.stats()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// The checks every transport must pass, through the scheduler.
async fn check_transport(t: Arc<dyn Transport>, part_size: usize) {
    let arena = Arena::heap(128 << 20);
    let sched = Scheduler::new(t.clone(), arena.clone(), Config::default());
    let (a, alen) = OBJECTS[0];
    // Ranged reads: tiny, unaligned, one part, more than a part (split / CRT copy fallback).
    for (off, len) in [
        (0u64, 4096usize),
        (12_345, 1 << 20),
        (3 << 20, part_size),
        (5 << 20, part_size + (1 << 20)),
        ((alen - 777) as u64, 777),
    ] {
        let b = sched
            .read(Read::new(a, off..off + len as u64))
            .await
            .unwrap();
        assert!(
            *b == *expected(a, off, len),
            "{}: read {off}+{len}",
            t.name()
        );
    }
    // Missing object: NotFound, not retried forever, and the transport hands the buffer back.
    let e = sched
        .read(Read::new("forebay-ci/missing", 0..1 << 20))
        .await
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::NotFound, "{}: {e}", t.name());
    let f = t
        .get(
            "forebay-ci/missing".into(),
            0,
            arena.alloc(1 << 20).await.unwrap(),
        )
        .await
        .err()
        .expect("missing object must fail");
    assert!(f.buf.is_some(), "{}: error lost its buffer", t.name());
    drop(f);
    // Streamed reads: unaligned start, several segments, both orders.
    let (off, len) = (12_345u64, 3 * part_size as u64 + (1 << 20) + 77);
    for ordered in [true, false] {
        let o = StreamOpts {
            chunk: 1 << 20,
            window: 4,
            ordered,
        };
        let mut st = sched.read_stream(Read::new(a, off..off + len), o);
        let mut n = 0u64;
        while let Some(c) = st.next().await {
            let c = c.unwrap();
            assert!(
                *c.buf == *expected(a, c.offset, c.buf.len()),
                "{}: streamed chunk at {}",
                t.name(),
                c.offset
            );
            n += c.buf.len() as u64;
        }
        assert_eq!(n, len, "{}: streamed bytes (ordered={ordered})", t.name());
    }
    // A stream dropped early, and reads dropped mid-download, give their memory back.
    let mut st = sched.read_stream(Read::new(a, 0..alen as u64), StreamOpts::default());
    st.next().await.unwrap().unwrap();
    drop(st);
    drained(&arena, "a dropped stream").await;
    for _ in 0..8 {
        let f = t.get(a.into(), 0, arena.alloc(part_size).await.unwrap());
        let _ = tokio::time::timeout(Duration::from_millis(30), f).await;
    }
    drained(&arena, "cancelled reads").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn object_store_transport() {
    let Some(env) = setup().await else { return };
    check_transport(env.store, Config::default().part_size).await;
}

#[cfg(feature = "crt")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crt_transport_zero_copy() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(env) = setup().await else { return };
    let part = Config::default().part_size;
    let t = forebay_io::CrtTransport::for_endpoint(&env.endpoint, "us-east-1", &env.bucket, part)
        .expect("crt client");
    let stats = t.stats();
    check_transport(Arc::new(t), part).await;
    let (zc, copied) = (
        stats.zero_copy_bytes.load(Relaxed),
        stats.copied_bytes.load(Relaxed),
    );
    // Everything lands in place except the deliberate two-part read (copy fallback).
    assert!(zc > 4 * copied, "zero-copy {zc} B vs copied {copied} B");
    assert_eq!(stats.unreturned.load(Relaxed), 0);
}
