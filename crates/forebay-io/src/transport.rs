//! Transports move one byte range of one object into a caller-provided arena buffer — or, for
//! streamed reads ([`Transport::get_stream`]), one request's body into a [`ChunkSink`] that cuts it
//! into chunk buffers as it arrives.
//!
//! Transports are deliberately dumb: no retries, no splitting, no concurrency control. All of that is
//! the scheduler's job, so it sees every throttle and every latency sample. A transport only
//! classifies failures ([`ErrorKind`]) and reports time-to-first-byte, the scheduler's congestion
//! signal.
use forebay_core::{Arena, Buf, BufMut};
use futures::SinkExt;
use futures::channel::mpsc;
use futures::future::BoxFuture;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Server asked us to slow down (HTTP 503 SlowDown, 429). Retry after backing off; never fatal.
    Throttled,
    /// Connection reset, timeout, 5xx, short body: retry.
    Transient,
    /// A store kept failing past the retry time ([`crate::Retry::timeout`]): it is down, not the object.
    Unavailable,
    /// A file is not the size it had when it was indexed, so the index's byte ranges are not its.
    Changed,
    /// Object or range does not exist.
    NotFound,
    /// Anything else (auth, bad request): do not retry.
    Fatal,
    /// The caller cancelled the request ([`Transport::get_cancellable`]); the buffer comes back.
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct Error {
    pub kind: ErrorKind,
    pub msg: String,
}

impl Error {
    pub fn new(kind: ErrorKind, msg: impl Into<String>) -> Self {
        Error {
            kind,
            msg: msg.into(),
        }
    }
    pub fn is_retryable(&self) -> bool {
        matches!(self.kind, ErrorKind::Throttled | ErrorKind::Transient)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.msg)
    }
}

impl std::error::Error for Error {}

/// A completed transfer: the filled buffer and the time to first byte.
pub struct Filled {
    pub buf: BufMut,
    pub ttfb: Duration,
}

/// A failed transfer. The buffer comes back when the transport still owns it, so a retry need not
/// re-enter the arena queue.
pub struct Failed {
    pub err: Error,
    pub buf: Option<BufMut>,
}

impl Failed {
    pub fn new(err: Error, buf: Option<BufMut>) -> Self {
        Failed { err, buf }
    }
}

pub type GetResult = Result<Filled, Failed>;

/// Fetch `[offset, offset + dst.len())` of `object` into `dst`, entirely.
///
/// The future owns `dst`; dropping the future cancels the transfer (the buffer is freed once the
/// transport has let go of it).
pub trait Transport: Send + Sync + 'static {
    fn get(&self, object: Arc<str>, offset: u64, dst: BufMut) -> BoxFuture<'static, GetResult>;
    /// [`Transport::get`] that `cancel` may end early: a transport that supports it stops and
    /// returns `Err(Failed { err: Cancelled, buf: Some(dst) })`, so the caller gets its destination
    /// back intact (a piece of a multi-part read whose hedge won). Dropping a `get` instead would
    /// lose the buffer, and some transports (blocking file reads, CRT's loaned buffers) may still
    /// be writing into it. Default: ignores `cancel` (completes normally).
    fn get_cancellable(
        &self,
        object: Arc<str>,
        offset: u64,
        dst: BufMut,
        cancel: Cancel,
    ) -> BoxFuture<'static, GetResult> {
        let _ = cancel;
        self.get(object, offset, dst)
    }
    /// [`Transport::get`] for a caller that takes its reads one after another ([`crate::Config::inline_first`]): the
    /// transport may run a short read that blocks on the calling task, where handing it to another thread costs more
    /// than the read. Default: `get`.
    fn get_inline(
        &self,
        object: Arc<str>,
        offset: u64,
        dst: BufMut,
    ) -> BoxFuture<'static, GetResult> {
        self.get(object, offset, dst)
    }
    fn name(&self) -> &str;
    /// True when a request's time to first byte includes queueing at a server, so a rising time means
    /// congestion and the scheduler cuts concurrency. False for local files: a read's time is its whole
    /// transfer, and more reads in flight fill the device's own queue, so concurrency follows goodput alone.
    fn latency_signals_congestion(&self) -> bool {
        true
    }
    /// True for a store reached over a network, whose errors may pass: they are retried for
    /// [`crate::Retry::timeout`]. A failing local read is retried a few times only.
    fn remote(&self) -> bool {
        true
    }
    /// True when [`Transport::get_stream`] is implemented: one request whose body is cut into
    /// chunks as it arrives (remote stores). Otherwise streamed reads issue one `get` per chunk,
    /// which is the better choice for local files (chunks are read in parallel).
    fn streams(&self) -> bool {
        false
    }
    /// The default coalescing gap of reads through this transport ([`crate::Config::coalesce_gap`]
    /// None): two reads of one object merge into one request when at most this many bytes lie
    /// between them, and the request also fetches those bytes. A remote request costs a round trip,
    /// worth hundreds of KiB of transfer, so remote stores merge across wide gaps (256 KiB, the
    /// default). A local file read costs a system call, and every byte of the gap is still copied,
    /// so local files merge only near neighbours ([`FileTransport`]: 16 KiB).
    fn coalesce_gap(&self) -> u64 {
        256 << 10
    }
    /// Fetch `[sink.offset(), sink.end())` of `object` as one request, writing the body into `sink`
    /// as it arrives ([`ChunkSink::write`], then [`ChunkSink::finish`]). On failure the sink comes
    /// back so the scheduler can resume after the last delivered chunk.
    fn get_stream(&self, object: Arc<str>, sink: ChunkSink) -> BoxFuture<'static, StreamResult> {
        let _ = object;
        Box::pin(async move {
            Err(StreamFailed::new(
                Error::new(ErrorKind::Fatal, "transport does not stream"),
                sink,
            ))
        })
    }
}

/// A cancellation request for [`Transport::get_cancellable`] (cheap to clone; idempotent).
#[derive(Clone, Default)]
pub struct Cancel(Arc<CancelInner>);

#[derive(Default)]
struct CancelInner {
    flag: std::sync::atomic::AtomicBool,
    notify: tokio::sync::Notify,
}

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0
            .flag
            .store(true, std::sync::atomic::Ordering::Release);
        self.0.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Completes once cancelled.
    pub async fn cancelled(&self) {
        loop {
            let n = self.0.notify.notified();
            let mut n = std::pin::pin!(n);
            n.as_mut().enable(); // registered before the check: a cancel in between still wakes it
            if self.is_cancelled() {
                return;
            }
            n.await;
        }
    }
}

/// The error a cancellable transport returns when cancelled.
pub fn cancelled_error() -> Error {
    Error::new(ErrorKind::Cancelled, "cancelled")
}

/// One delivered piece of a streamed read.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// Object offset of the first byte.
    pub offset: u64,
    pub buf: Buf,
}

/// A finished streamed request.
pub struct StreamDone {
    pub ttfb: Duration,
}

/// A failed streamed request; `sink` knows how much was delivered.
pub struct StreamFailed {
    pub err: Error,
    pub sink: ChunkSink,
}

impl StreamFailed {
    pub fn new(err: Error, sink: ChunkSink) -> Box<Self> {
        Box::new(StreamFailed { err, sink })
    }
}

/// Boxed failure: the sink is large and failures are rare.
pub type StreamResult = Result<StreamDone, Box<StreamFailed>>;

/// Where a streamed request's body goes: cuts it into chunk-sized arena buffers and hands each to
/// the consumer as soon as it is full. Bounded by the channel: when the consumer falls behind,
/// `write` waits, and the transport stops reading the body (TCP backpressure).
pub struct ChunkSink {
    arena: Arena,
    chunk: usize,
    /// Chunks the consumer side can hold for this request (channel capacity).
    window: usize,
    /// Offset of the first byte not yet delivered (start of `cur`).
    delivered: u64,
    end: u64,
    cur: Option<(BufMut, usize)>,
    tx: mpsc::Sender<Result<Chunk, Error>>,
}

impl ChunkSink {
    /// Deliver `[start, end)` in `chunk`-sized pieces (the last may be shorter) to `tx`.
    pub fn new(
        arena: Arena,
        chunk: usize,
        window: usize,
        start: u64,
        end: u64,
        tx: mpsc::Sender<Result<Chunk, Error>>,
    ) -> Self {
        assert!(chunk > 0 && start <= end);
        ChunkSink {
            arena,
            chunk,
            window: window.max(1),
            delivered: start,
            end,
            cur: None,
            tx,
        }
    }

    /// Where the next request should start: after the last delivered chunk.
    pub fn offset(&self) -> u64 {
        self.delivered
    }

    pub fn end(&self) -> u64 {
        self.end
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk
    }

    /// Bytes a transport may fetch ahead of [`ChunkSink::offset`] (its own read-ahead window).
    pub fn window_bytes(&self) -> usize {
        self.window * self.chunk
    }

    /// The arena chunk buffers come from (for transports that receive straight into chunks).
    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    /// Hand over an already filled buffer as the next chunk (zero-copy transports). Falls back to
    /// copying through [`ChunkSink::write`] if a partly filled chunk is pending.
    pub async fn deliver(&mut self, buf: BufMut) -> Result<(), Error> {
        if self.cur.is_some() {
            return self.write(&buf).await;
        }
        if buf.len() as u64 > self.end - self.delivered {
            return Err(Error::new(
                ErrorKind::Fatal,
                format!("server sent more than the {} B asked for", self.end),
            ));
        }
        // A larger received buffer is cut into chunk-sized pieces of the same allocation (no copy;
        // its memory returns once every piece is dropped).
        let mut buf = buf;
        while !buf.is_empty() {
            let piece = buf.split_to(self.chunk.min(buf.len()));
            let len = piece.len() as u64;
            let c = Chunk {
                offset: self.delivered,
                buf: piece.freeze(),
            };
            self.tx
                .send(Ok(c))
                .await
                .map_err(|_| Error::new(ErrorKind::Fatal, "stream dropped by consumer"))?;
            self.delivered += len;
        }
        Ok(())
    }

    /// True when the consumer has gone away (stop the transfer).
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    /// Append body bytes. Waits for arena memory and for the consumer.
    pub async fn write(&mut self, mut data: &[u8]) -> Result<(), Error> {
        while !data.is_empty() {
            let (buf, at) = match &mut self.cur {
                Some(c) => c,
                None => {
                    let left = self.end - self.delivered;
                    if left == 0 {
                        return Err(Error::new(
                            ErrorKind::Fatal,
                            format!("server sent more than the {} B asked for", self.end),
                        ));
                    }
                    let n = (self.chunk as u64).min(left) as usize;
                    let b = self
                        .arena
                        .alloc(n)
                        .await
                        .map_err(|e| Error::new(ErrorKind::Fatal, e.to_string()))?;
                    self.cur.insert((b, 0))
                }
            };
            let n = (buf.len() - *at).min(data.len());
            buf[*at..*at + n].copy_from_slice(&data[..n]);
            *at += n;
            data = &data[n..];
            if *at == buf.len() {
                let (b, _) = self.cur.take().expect("current chunk");
                let len = b.len() as u64;
                let c = Chunk {
                    offset: self.delivered,
                    buf: b.freeze(),
                };
                self.tx
                    .send(Ok(c))
                    .await
                    .map_err(|_| Error::new(ErrorKind::Fatal, "stream dropped by consumer"))?;
                self.delivered += len;
            }
        }
        Ok(())
    }

    /// The body ended: everything must have been delivered.
    pub fn finish(&mut self) -> Result<(), Error> {
        if self.delivered != self.end {
            let got = self.delivered + self.cur.as_ref().map_or(0, |c| c.1 as u64);
            return Err(Error::new(
                ErrorKind::Transient,
                format!("short body: ended at {got}, expected {}", self.end),
            ));
        }
        Ok(())
    }

    /// Drop a partly filled chunk (before a retry resumes at [`ChunkSink::offset`]).
    pub fn discard_partial(&mut self) {
        self.cur = None;
    }

    /// Pass a final error to the consumer.
    pub async fn fail(&mut self, e: Error) {
        let _ = self.tx.send(Err(e)).await;
    }
}

/// Copy a streamed body into `dst`, checking the length.
pub(crate) fn copy_chunk(dst: &mut BufMut, at: &mut usize, chunk: &[u8]) -> Result<(), Error> {
    let end = *at + chunk.len();
    if end > dst.len() {
        return Err(Error::new(
            ErrorKind::Fatal,
            format!("server sent {end} B for a {} B range", dst.len()),
        ));
    }
    dst[*at..end].copy_from_slice(chunk);
    *at = end;
    Ok(())
}

#[cfg(feature = "object-store")]
pub use self::object_store_impl::ObjectStoreTransport;

#[cfg(feature = "object-store")]
mod object_store_impl {
    use super::*;
    use futures::StreamExt;
    use object_store::{GetOptions, GetRange, ObjectStore, path::Path};
    use std::time::Instant;

    /// Any `object_store` backend (S3, GCS, Azure, local, memory). Build the store with retries disabled
    /// (`RetryConfig { max_retries: 0, .. }`) so throttles reach the scheduler; see [`s3_store`].
    pub struct ObjectStoreTransport {
        store: Arc<dyn ObjectStore>,
        name: String,
    }

    impl ObjectStoreTransport {
        pub fn new(store: Arc<dyn ObjectStore>) -> Self {
            let name = format!("object_store:{store}");
            ObjectStoreTransport { store, name }
        }
    }

    /// The HTTP status and body an error reports. `object_store` keeps the type that carries them private, so they
    /// are read from its debug text: `Status { status: 503, body: Some("...") }`.
    fn status(e: &object_store::Error) -> Option<(u16, String)> {
        let s = format!("{e:?}");
        let at = s.split_once("Status { status: ")?.1;
        let (code, body) = at.split_at_checked(3)?;
        Some((code.parse().ok()?, body.to_string()))
    }

    pub(crate) fn classify(e: &object_store::Error) -> ErrorKind {
        use object_store::Error as E;
        match e {
            E::NotFound { .. } => return ErrorKind::NotFound,
            E::PermissionDenied { .. } | E::Unauthenticated { .. } => return ErrorKind::Fatal,
            _ => {}
        }
        match status(e) {
            Some((429 | 503, _)) => ErrorKind::Throttled,
            Some((_, body)) if body.contains("SlowDown") => ErrorKind::Throttled,
            // S3 answers 400 RequestTimeout when a connection stalls.
            Some((400, body)) if body.contains("RequestTimeout") => ErrorKind::Transient,
            Some((408 | 500.., _)) => ErrorKind::Transient,
            Some((404 | 410, _)) => ErrorKind::NotFound,
            Some(_) => ErrorKind::Fatal,
            // A connection that failed or broke off.
            None => ErrorKind::Transient,
        }
    }

    /// Send a store request again, up to 3 times, when it fails for a reason that may pass: for the few requests made
    /// while a dataset opens, where a wrong address must fail soon. Waits 0.1 s, 0.4 s and 1.6 s.
    pub async fn retry_brief<T, F, Fut>(f: F) -> object_store::Result<T>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = object_store::Result<T>>,
    {
        let mut wait = Duration::from_millis(100);
        for _ in 0..3 {
            match f().await {
                Err(e) if matches!(classify(&e), ErrorKind::Throttled | ErrorKind::Transient) => {
                    tokio::time::sleep(wait).await;
                    wait *= 4;
                }
                r => return r,
            }
        }
        f().await
    }

    impl Transport for ObjectStoreTransport {
        fn get(&self, object: Arc<str>, offset: u64, dst: BufMut) -> BoxFuture<'static, GetResult> {
            self.get_cancellable(object, offset, dst, Cancel::new())
        }
        fn get_cancellable(
            &self,
            object: Arc<str>,
            offset: u64,
            mut dst: BufMut,
            cancel: Cancel,
        ) -> BoxFuture<'static, GetResult> {
            let store = self.store.clone();
            Box::pin(async move {
                let t0 = Instant::now();
                let end = offset + dst.len() as u64;
                let opts = GetOptions {
                    range: Some(GetRange::Bounded(offset..end)),
                    ..Default::default()
                };
                let path = Path::from(&*object);
                let got = tokio::select! {
                    r = store.get_opts(&path, opts) => r,
                    _ = cancel.cancelled() => return Err(Failed::new(cancelled_error(), Some(dst))),
                };
                let r = match got {
                    Ok(r) => r,
                    Err(e) => {
                        return Err(Failed::new(
                            Error::new(classify(&e), e.to_string()),
                            Some(dst),
                        ));
                    }
                };
                let ttfb = t0.elapsed();
                let mut body = r.into_stream();
                let mut at = 0usize;
                loop {
                    let chunk = tokio::select! {
                        c = body.next() => c,
                        _ = cancel.cancelled() => {
                            return Err(Failed::new(cancelled_error(), Some(dst)));
                        }
                    };
                    let Some(chunk) = chunk else { break };
                    let res = match chunk {
                        Ok(c) => copy_chunk(&mut dst, &mut at, &c),
                        Err(e) => Err(Error::new(classify(&e), e.to_string())),
                    };
                    if let Err(e) = res {
                        return Err(Failed::new(e, Some(dst)));
                    }
                }
                if at != dst.len() {
                    let e = Error::new(
                        ErrorKind::Transient,
                        format!("short body: {at} of {} B", dst.len()),
                    );
                    return Err(Failed::new(e, Some(dst)));
                }
                Ok(Filled { buf: dst, ttfb })
            })
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn streams(&self) -> bool {
            true
        }
        fn get_stream(
            &self,
            object: Arc<str>,
            mut sink: ChunkSink,
        ) -> BoxFuture<'static, StreamResult> {
            let store = self.store.clone();
            Box::pin(async move {
                let t0 = Instant::now();
                let opts = GetOptions {
                    range: Some(GetRange::Bounded(sink.offset()..sink.end())),
                    ..Default::default()
                };
                let fail = |err, sink| Err(StreamFailed::new(err, sink));
                let r = match store.get_opts(&Path::from(&*object), opts).await {
                    Ok(r) => r,
                    Err(e) => return fail(Error::new(classify(&e), e.to_string()), sink),
                };
                let ttfb = t0.elapsed();
                let mut body = r.into_stream();
                while let Some(piece) = body.next().await {
                    let res = match piece {
                        Ok(c) => sink.write(&c).await,
                        Err(e) => Err(Error::new(classify(&e), e.to_string())),
                    };
                    if let Err(e) = res {
                        return fail(e, sink);
                    }
                }
                match sink.finish() {
                    Ok(()) => Ok(StreamDone { ttfb }),
                    Err(e) => fail(e, sink),
                }
            })
        }
    }

    /// S3 (or S3-compatible) store configured for use under the scheduler: no internal retries,
    /// a large connection pool.
    pub fn s3_store(
        endpoint: Option<&str>,
        bucket: &str,
        region: &str,
    ) -> object_store::Result<Arc<dyn ObjectStore>> {
        use object_store::aws::AmazonS3Builder;
        use object_store::{ClientOptions, RetryConfig};
        let mut b = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .with_region(region)
            .with_retry(RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .with_client_options(
                ClientOptions::new()
                    .with_pool_max_idle_per_host(1024)
                    .with_allow_http(endpoint.is_some_and(|e| e.starts_with("http://"))),
            );
        if let Some(e) = endpoint {
            b = b.with_endpoint(e);
        }
        Ok(Arc::new(b.build()?))
    }

    /// A remote dataset's store: the store, a local cache key for its manifest, and the dataset's
    /// path inside the store (object names are relative to the store root).
    pub struct Remote {
        pub store: Arc<dyn ObjectStore>,
        pub key: String,
        pub prefix: String,
    }

    /// The store of a remote dataset URI: `s3://bucket/prefix` (S3 or an S3-compatible
    /// `endpoint`) or `http(s)://host/path` (plain HTTP ranged GETs, e.g. a static file server or
    /// a CDN; read-only, no listing). None for local paths.
    pub fn remote_store(
        uri: &str,
        endpoint: Option<&str>,
        region: &str,
    ) -> object_store::Result<Option<Remote>> {
        if let Some(rest) = uri.strip_prefix("s3://") {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            let prefix = prefix.trim_end_matches('/').to_string();
            return Ok(Some(Remote {
                store: s3_store(endpoint, bucket, region)?,
                key: format!("{bucket}/{prefix}"),
                prefix,
            }));
        }
        let Some((scheme, rest)) = uri
            .split_once("://")
            .filter(|(s, _)| *s == "http" || *s == "https")
        else {
            return Ok(None);
        };
        use object_store::http::HttpBuilder;
        use object_store::{ClientOptions, RetryConfig};
        let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
        let store = HttpBuilder::new()
            .with_url(format!("{scheme}://{host}"))
            .with_retry(RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .with_client_options(
                ClientOptions::new()
                    .with_pool_max_idle_per_host(1024)
                    .with_allow_http(scheme == "http"),
            )
            .build()?;
        let prefix = path.trim_end_matches('/').to_string();
        Ok(Some(Remote {
            store: Arc::new(store),
            key: format!("http/{host}/{prefix}"),
            prefix,
        }))
    }
}

#[cfg(feature = "object-store")]
pub(crate) use self::object_store_impl::classify;
#[cfg(feature = "object-store")]
pub use self::object_store_impl::{Remote, remote_store, retry_brief, s3_store};

#[cfg(all(test, feature = "object-store"))]
mod remote_tests {
    use super::*;

    #[test]
    fn remote_store_parses_schemes() {
        assert!(
            remote_store("/local/path", None, "us-east-1")
                .unwrap()
                .is_none()
        );
        let r = remote_store("http://127.0.0.1:1/a/b/", None, "us-east-1")
            .unwrap()
            .unwrap();
        assert_eq!(
            (r.key.as_str(), r.prefix.as_str()),
            ("http/127.0.0.1:1/a/b", "a/b")
        );
        let r = remote_store("s3://bucket/x/y", Some("http://127.0.0.1:1"), "us-east-1")
            .unwrap()
            .unwrap();
        assert_eq!((r.key.as_str(), r.prefix.as_str()), ("bucket/x/y", "x/y"));
    }
}

/// Direct-IO alignment (logical block size of common devices; 4 KiB covers 512 B devices too).
const DIRECT_ALIGN: usize = 4096;

/// Counters for [`FileTransport`].
#[derive(Debug, Default)]
pub struct FileStats {
    /// Bytes read inline from the page cache (`preadv2(RWF_NOWAIT)`), never leaving the IO task.
    pub inline_bytes: std::sync::atomic::AtomicU64,
    /// Bytes read with buffered `pread` on the blocking pool (page-cache misses).
    pub blocking_bytes: std::sync::atomic::AtomicU64,
    /// Bytes read with `O_DIRECT` (device DMA straight into the arena, page cache bypassed).
    pub direct_bytes: std::sync::atomic::AtomicU64,
}

struct OpenFile {
    buffered: std::fs::File,
    direct: Option<std::fs::File>,
}

/// Local files (page cache or local NVMe). Object names are paths relative to `root`.
///
/// Buffered mode ([`FileTransport::new`]): each read first tries `preadv2(RWF_NOWAIT)` on the IO task,
/// which copies whatever is already in the page cache without blocking; only the rest goes to the
/// blocking pool. Page-cache hits therefore cost one kernel copy and no thread handoff.
///
/// Where Linux refuses such reads (a gVisor sandbox, some filesystems), small ones of [`Transport::get_inline`] run on
/// the IO task while recent ones were fast, and on the blocking pool while they are slow (a cold disk).
///
/// Direct mode ([`FileTransport::direct`]): reads whose offset is 4 KiB-aligned use `O_DIRECT` for
/// their 4 KiB-aligned body (the device DMAs into the arena; no CPU copy, no page-cache pollution);
/// unaligned reads and the unaligned tail are read buffered. Lay datasets out on 4 KiB boundaries to
/// make every read direct.
///
/// A file is opened on the IO task while opens are fast, and on the blocking pool while they are slow (a network
/// filesystem, a cold disk): there, many open at once.
pub struct FileTransport {
    files: Arc<Files>,
    nowait_ok: Arc<std::sync::atomic::AtomicBool>,
    /// The mean time of recent small blocking reads, in nanoseconds.
    read_ns: Arc<std::sync::atomic::AtomicU64>,
    stats: Arc<FileStats>,
}

/// The files under a transport's root, and the ones it holds open.
struct Files {
    root: std::path::PathBuf,
    direct: bool,
    /// The sizes files must have when they open.
    sizes: Option<Sizes>,
    /// Never locked while a file opens or closes, so a slow open holds up no other read.
    open: std::sync::RwLock<OpenFiles>,
    /// The mean time of recent opens, in nanoseconds.
    open_ns: std::sync::atomic::AtomicU64,
}

/// The sizes of a dataset's files when it was indexed, by [`crate::object_hash`], sorted: loaded when the first file opens.
pub struct Sizes {
    load: Box<dyn Fn() -> Vec<(u64, u64)> + Send + Sync>,
    by_hash: std::sync::OnceLock<Vec<(u64, u64)>>,
}

impl Sizes {
    /// `load` returns `(object_hash(object), bytes)` of each file, in any order.
    pub fn new(load: impl Fn() -> Vec<(u64, u64)> + Send + Sync + 'static) -> Self {
        Sizes {
            load: Box::new(load),
            by_hash: Default::default(),
        }
    }

    fn get(&self, object: &str) -> Option<u64> {
        let all = self.by_hash.get_or_init(|| {
            let mut v = (self.load)();
            v.sort_unstable();
            v
        });
        let h = crate::object_hash(object);
        let i = all.binary_search_by_key(&h, |e| e.0).ok()?;
        Some(all[i].1)
    }
}

/// Open files by object, at most `open_cap()` of them: a folder of a million images would otherwise keep a
/// million descriptors open. The oldest is closed first; a read in flight holds its own `Arc`, so closing it
/// here never closes it under the read.
#[derive(Default)]
struct OpenFiles {
    by_object: std::collections::HashMap<Arc<str>, Arc<OpenFile>>,
    order: std::collections::VecDeque<Arc<str>>,
}

/// Opens slower than this go to the blocking pool: well above a cached open (a few microseconds) and the
/// handoff to the pool (tens).
const SLOW_OPEN_NS: u64 = 100_000;

/// Without non-blocking reads, reads of at most this many bytes may run on the IO task. The pool copies larger ones
/// in parallel, which saves as much as the handoff costs.
const SMALL_READ: usize = 32 << 10;

/// Small blocking reads slower than this go to the blocking pool, which runs many at once: below the 20 us or so
/// where the two take as long.
const SLOW_READ_NS: u64 = 15_000;

/// Move the mean `ns` an eighth of the way to `took`. (An estimate: concurrent updates may drop each other's.)
fn track(ns: &std::sync::atomic::AtomicU64, took: std::time::Duration) {
    use std::sync::atomic::Ordering;
    let mean = ns.load(Ordering::Relaxed);
    ns.store(
        mean - mean / 8 + took.as_nanos() as u64 / 8,
        Ordering::Relaxed,
    );
}

/// The most files a transport keeps open: an eighth of the process's descriptor limit (several transports and
/// the rest of the process share it), within 64 to 4096.
fn open_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        #[cfg(unix)]
        {
            let mut lim = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: getrlimit writes one rlimit struct we own.
            if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } == 0 {
                return ((lim.rlim_cur / 8) as usize).clamp(64, 4096);
            }
        }
        1024
    })
}

impl FileTransport {
    pub fn new(root: impl Into<std::path::PathBuf>) -> Self {
        Self::with(root.into(), false)
    }

    fn with(root: std::path::PathBuf, direct: bool) -> Self {
        FileTransport {
            files: Arc::new(Files {
                root,
                direct,
                sizes: None,
                open: Default::default(),
                open_ns: Default::default(),
            }),
            nowait_ok: Arc::new(std::sync::atomic::AtomicBool::new(cfg!(
                target_os = "linux"
            ))),
            // (the first reads run on the pool, where their time is measured)
            read_ns: Arc::new((2 * SLOW_READ_NS).into()),
            stats: Default::default(),
        }
    }

    /// `O_DIRECT` reads where aligned (see the type docs).
    pub fn direct(root: impl Into<std::path::PathBuf>) -> Self {
        Self::with(root.into(), true)
    }

    /// Refuse a file whose size is not the one in `sizes` ([`ErrorKind::Changed`]).
    pub fn expecting(mut self, sizes: Sizes) -> Self {
        Arc::get_mut(&mut self.files)
            .expect("a new transport's files are its own")
            .sizes = Some(sizes);
        self
    }

    pub fn stats(&self) -> Arc<FileStats> {
        self.stats.clone()
    }
}

impl Files {
    /// `object`'s file, if it is held open.
    fn held(&self, object: &Arc<str>) -> Option<Arc<OpenFile>> {
        self.open.read().unwrap().by_object.get(object).cloned()
    }

    fn opens_are_slow(&self) -> bool {
        self.open_ns.load(std::sync::atomic::Ordering::Relaxed) > SLOW_OPEN_NS
    }

    /// Open `object` and hold it open. Two reads that miss at once may both open it; the first is kept.
    fn open(&self, object: &Arc<str>) -> Result<Arc<OpenFile>, Error> {
        let t0 = std::time::Instant::now();
        let path = self.root.join(&**object);
        let err = |e: std::io::Error| {
            let kind = if e.kind() == std::io::ErrorKind::NotFound {
                ErrorKind::NotFound
            } else {
                ErrorKind::Fatal
            };
            Error::new(kind, format!("{object}: {e}"))
        };
        let buffered = std::fs::File::open(&path).map_err(err)?;
        if let Some(was) = self.sizes.as_ref().and_then(|s| s.get(object)) {
            let is = buffered.metadata().map_err(err)?.len();
            if is != was {
                return Err(Error::new(
                    ErrorKind::Changed,
                    format!(
                        "{} changed since the dataset was indexed: it has {is} bytes and had {was}. Index the dataset again",
                        path.display()
                    ),
                ));
            }
        }
        let direct = if self.direct {
            open_direct(&path).map_err(err)?
        } else {
            None
        };
        let f = Arc::new(OpenFile { buffered, direct });
        track(&self.open_ns, t0.elapsed());
        // (declared before the lock, so the files close after it is released)
        let mut evicted = Vec::new();
        let mut m = self.open.write().unwrap();
        if let Some(f) = m.by_object.get(object) {
            return Ok(f.clone());
        }
        while m.by_object.len() >= open_cap() {
            match m.order.pop_front() {
                Some(old) => evicted.extend(m.by_object.remove(&old)),
                None => break,
            }
        }
        m.by_object.insert(object.clone(), f.clone());
        m.order.push_back(object.clone());
        Ok(f)
    }
}

#[cfg(target_os = "linux")]
fn open_direct(path: &std::path::Path) -> std::io::Result<Option<std::fs::File>> {
    use std::os::unix::fs::OpenOptionsExt;
    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
    {
        Ok(f) => Ok(Some(f)),
        // Filesystem without direct IO: read buffered.
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_: &std::path::Path) -> std::io::Result<Option<std::fs::File>> {
    Ok(None)
}

/// Copy what the page cache already holds of `[offset, offset + dst.len())` without blocking.
/// Returns the bytes read (a prefix of `dst`); stops at the first byte that would need IO.
#[cfg(target_os = "linux")]
fn read_cached(
    file: &std::fs::File,
    dst: &mut [u8],
    offset: u64,
    nowait_ok: &std::sync::atomic::AtomicBool,
) -> usize {
    use std::os::unix::io::AsRawFd;
    use std::sync::atomic::Ordering;
    let mut done = 0;
    while done < dst.len() && nowait_ok.load(Ordering::Relaxed) {
        let iov = libc::iovec {
            iov_base: dst[done..].as_mut_ptr() as *mut libc::c_void,
            iov_len: dst.len() - done,
        };
        // SAFETY: one valid iovec over the unfilled part of `dst`; fd is open for reading.
        let n = unsafe {
            libc::preadv2(
                file.as_raw_fd(),
                &iov,
                1,
                (offset + done as u64) as libc::off_t,
                libc::RWF_NOWAIT,
            )
        };
        if n > 0 {
            done += n as usize;
            continue;
        }
        if n < 0 {
            let e = std::io::Error::last_os_error().raw_os_error();
            if matches!(
                e,
                Some(libc::EOPNOTSUPP) | Some(libc::EINVAL) | Some(libc::ENOSYS)
            ) {
                // Kernel or filesystem without non-blocking buffered reads: stop trying.
                nowait_ok.store(false, Ordering::Relaxed);
            }
        }
        break; // 0 = EOF (the blocking path reports it), EAGAIN = needs IO
    }
    done
}

#[cfg(not(target_os = "linux"))]
fn read_cached(
    _: &std::fs::File,
    _: &mut [u8],
    _: u64,
    _: &std::sync::atomic::AtomicBool,
) -> usize {
    0
}

/// Fill `dst` from `f` at `offset` without moving a shared file position (positioned reads: `pread` on Unix,
/// `ReadFile` with an offset on Windows).
fn read_exact_at(f: &std::fs::File, dst: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(f, dst, offset)
    }
    #[cfg(windows)]
    {
        let (mut done, mut dst) = (0u64, dst);
        while !dst.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(f, dst, offset + done) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    dst = &mut dst[n..];
                    done += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Blocking read of `dst` at `offset`: `O_DIRECT` for the aligned body when possible, buffered else.
/// Returns bytes read direct.
fn read_blocking(f: &OpenFile, dst: &mut [u8], offset: u64) -> std::io::Result<u64> {
    let mut body = 0;
    if let Some(d) = &f.direct
        && (offset as usize).is_multiple_of(DIRECT_ALIGN)
        && (dst.as_ptr() as usize).is_multiple_of(DIRECT_ALIGN)
    {
        body = dst.len() / DIRECT_ALIGN * DIRECT_ALIGN;
        if body > 0 && read_exact_at(d, &mut dst[..body], offset).is_err() {
            // E.g. the file ends inside the body (short direct read) or the fs refuses: buffered.
            body = 0;
        }
    }
    read_exact_at(&f.buffered, &mut dst[body..], offset + body as u64)?;
    Ok(body as u64)
}

impl FileTransport {
    /// Read `dst` at `offset`; `may_block`: small reads may block the calling task ([`Transport::get_inline`]).
    fn read(
        &self,
        object: Arc<str>,
        offset: u64,
        mut dst: BufMut,
        may_block: bool,
    ) -> BoxFuture<'static, GetResult> {
        use std::sync::atomic::Ordering;
        let (stats, nowait_ok, read_ns, direct) = (
            self.stats.clone(),
            self.nowait_ok.clone(),
            self.read_ns.clone(),
            self.files.direct,
        );
        let held = self.files.held(&object);
        let files = self.files.clone();
        Box::pin(async move {
            let file = match held {
                Some(f) => Ok(f),
                None if files.opens_are_slow() => {
                    let object = object.clone();
                    tokio::task::spawn_blocking(move || files.open(&object))
                        .await
                        .unwrap_or_else(|e| Err(Error::new(ErrorKind::Fatal, e.to_string())))
                }
                None => files.open(&object),
            };
            let file = match file {
                Ok(f) => f,
                Err(e) => return Err(Failed::new(e, Some(dst))),
            };
            let t0 = std::time::Instant::now();
            // Direct mode skips the page cache entirely, so there is nothing to find inline.
            let cached = if direct {
                0
            } else {
                read_cached(&file.buffered, &mut dst, offset, &nowait_ok)
            };
            stats
                .inline_bytes
                .fetch_add(cached as u64, Ordering::Relaxed);
            if cached == dst.len() {
                return Ok(Filled {
                    buf: dst,
                    ttfb: t0.elapsed(),
                });
            }
            let small = may_block
                && cfg!(target_os = "linux")
                && !direct
                && !nowait_ok.load(Ordering::Relaxed)
                && dst.len() <= SMALL_READ;
            let inline = small && read_ns.load(Ordering::Relaxed) <= SLOW_READ_NS;
            let read = move || {
                let t0 = std::time::Instant::now();
                let r = read_blocking(&file, &mut dst[cached..], offset + cached as u64);
                if small {
                    track(&read_ns, t0.elapsed());
                }
                (r, dst)
            };
            let r = if inline {
                Ok(read())
            } else {
                tokio::task::spawn_blocking(read).await
            };
            match r {
                Ok((Ok(direct_bytes), buf)) => {
                    let rest = (buf.len() - cached) as u64;
                    stats
                        .direct_bytes
                        .fetch_add(direct_bytes, Ordering::Relaxed);
                    stats
                        .blocking_bytes
                        .fetch_add(rest - direct_bytes, Ordering::Relaxed);
                    Ok(Filled {
                        buf,
                        ttfb: t0.elapsed(),
                    })
                }
                Ok((Err(e), buf)) => {
                    let kind = if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        ErrorKind::Fatal
                    } else {
                        ErrorKind::Transient
                    };
                    Err(Failed::new(
                        Error::new(kind, format!("{object}: {e}")),
                        Some(buf),
                    ))
                }
                Err(e) => Err(Failed::new(
                    Error::new(ErrorKind::Fatal, e.to_string()),
                    None,
                )),
            }
        })
    }
}

impl Transport for FileTransport {
    fn get(&self, object: Arc<str>, offset: u64, dst: BufMut) -> BoxFuture<'static, GetResult> {
        self.read(object, offset, dst, false)
    }
    fn get_inline(
        &self,
        object: Arc<str>,
        offset: u64,
        dst: BufMut,
    ) -> BoxFuture<'static, GetResult> {
        self.read(object, offset, dst, true)
    }
    fn name(&self) -> &str {
        if self.files.direct {
            "file-direct"
        } else {
            "file"
        }
    }
    fn latency_signals_congestion(&self) -> bool {
        false
    }
    fn remote(&self) -> bool {
        false
    }
    fn coalesce_gap(&self) -> u64 {
        16 << 10
    }
}

#[cfg(feature = "crt")]
pub use self::crt_impl::{CrtStats, CrtTransport};

#[cfg(feature = "crt")]
mod crt_impl {
    use super::*;
    use forebay_core::{Loan, LoanWatch};
    use futures::StreamExt;
    use mountpoint_s3_client::config::{
        Cancellation, CancellationToken, MemoryPool, MetaRequest, S3ClientConfig,
    };
    use mountpoint_s3_client::error::{GetObjectError, ObjectClientError};
    use mountpoint_s3_client::types::{
        ClientBackpressureHandle, GetObjectParams, GetObjectResponse,
    };
    use mountpoint_s3_client::{NewClientError, ObjectClient, S3CrtClient};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// Zero-copy counters for [`CrtTransport`].
    #[derive(Debug, Default)]
    pub struct CrtStats {
        /// Bytes the CRT wrote straight into arena buffers.
        pub zero_copy_bytes: AtomicU64,
        /// Bytes copied from CRT pool buffers into the arena.
        pub copied_bytes: AtomicU64,
        /// CRT buffer reservations served from the heap (no loan matched).
        pub heap_reservations: AtomicU64,
        /// Reads whose buffer the CRT had not released in time (returned without a buffer).
        pub unreturned: AtomicU64,
    }

    /// Buffer pool given to the CRT. A read registers its destination (as a [`Loan`]) under the meta
    /// request's custom id; a reservation for that id covering the whole destination receives the
    /// loan, so the CRT receives straight into the arena. Anything else gets a heap buffer and the
    /// transport copies, as without the pool. One scheduler part must be one CRT part (CRT part size
    /// >= scheduler part size) for the loan to match.
    #[derive(Clone, Default)]
    struct ArenaPool {
        loans: Arc<Mutex<HashMap<u64, Reg>>>,
        stats: Arc<CrtStats>,
    }

    /// What a meta request's custom id is registered for.
    enum Reg {
        /// `get`: one destination, lent whole to a reservation of exactly its size.
        Loan(Loan),
        /// `get_stream`: every reservation gets a fresh arena buffer (one CRT part = one chunk).
        Stream(StreamReg),
    }

    /// Arena buffers lent to the CRT for one streamed request, keyed by address so a delivered part
    /// can be matched back to its buffer.
    #[derive(Clone)]
    struct StreamReg {
        arena: forebay_core::Arena,
        lent: Arc<Mutex<Vec<(usize, BufMut, LoanWatch)>>>,
    }

    enum Grant {
        Loan(Loan),
        Stream(StreamReg),
    }

    enum PoolBuf {
        Loan(Loan),
        Heap(Box<[u8]>),
    }

    impl AsMut<[u8]> for PoolBuf {
        fn as_mut(&mut self) -> &mut [u8] {
            match self {
                PoolBuf::Loan(l) => l.as_mut(),
                PoolBuf::Heap(h) => h,
            }
        }
    }

    impl MemoryPool for ArenaPool {
        type Buffer = PoolBuf;
        fn get_buffer_async(
            &self,
            size: usize,
            meta_request: &MetaRequest,
            _token: CancellationToken,
        ) -> impl Future<Output = Result<PoolBuf, Cancellation>> + Send {
            let grant = meta_request.custom_id().and_then(|id| {
                let mut m = self.loans.lock().unwrap();
                match m.get(&id) {
                    // Only a reservation for the whole destination can take it: the pool is not
                    // told where in the range a smaller reservation's data goes.
                    Some(Reg::Loan(l)) if l.len() == size => match m.remove(&id) {
                        Some(Reg::Loan(l)) => Some(Grant::Loan(l)),
                        _ => None,
                    },
                    Some(Reg::Stream(r)) => Some(Grant::Stream(r.clone())),
                    _ => None,
                }
            });
            let stats = self.stats.clone();
            async move {
                let heap = |stats: &CrtStats| {
                    stats.heap_reservations.fetch_add(1, Ordering::Relaxed);
                    PoolBuf::Heap(vec![0u8; size].into_boxed_slice())
                };
                Ok(match grant {
                    Some(Grant::Loan(l)) => PoolBuf::Loan(l),
                    // Waits for arena memory: the stream's memory bound applies to the CRT too.
                    Some(Grant::Stream(r)) => match r.arena.alloc(size).await {
                        Ok(mut b) => {
                            // SAFETY: `b` sits untouched in `lent` until its watch reports the
                            // loan returned (see `get_stream`).
                            let (loan, watch) = unsafe { b.loan() };
                            r.lent.lock().unwrap().push((b.as_ptr() as usize, b, watch));
                            PoolBuf::Loan(loan)
                        }
                        Err(_) => heap(&stats),
                    },
                    None => heap(&stats),
                })
            }
        }
        fn trim(&self) -> bool {
            false
        }
    }

    /// Unregisters a read's loan when the read ends or is dropped, so an unclaimed loan never
    /// outlives its read.
    struct Registration {
        pool: ArenaPool,
        id: u64,
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            self.pool.loans.lock().unwrap().remove(&self.id);
        }
    }

    /// AWS CRT S3 client (mountpoint-s3-client). Configure its part size >= the scheduler's so every
    /// scheduler part is one CRT request; the CRT's own retries should be limited (see
    /// `S3ClientConfig::max_attempts`). Built with [`CrtTransport::zero_copy`], the CRT receives
    /// straight into the arena (one copy fewer per byte).
    pub struct CrtTransport {
        client: Arc<S3CrtClient>,
        bucket: String,
        pool: Option<ArenaPool>,
        next_id: AtomicU64,
        /// The client was built with read backpressure (required for `get_stream`).
        backpressure: bool,
    }

    impl CrtTransport {
        /// Copying transport around an existing client.
        pub fn new(client: S3CrtClient, bucket: impl Into<String>) -> Self {
            CrtTransport {
                client: Arc::new(client),
                bucket: bucket.into(),
                pool: None,
                next_id: AtomicU64::new(1),
                backpressure: false,
            }
        }

        /// Zero-copy transport: builds the client with a pool that lends arena buffers to the CRT,
        /// and with read backpressure so it can stream ([`Transport::get_stream`]: each CRT part
        /// lands in its own arena buffer and is handed over as a chunk, no copy, when the CRT part
        /// size equals the stream's chunk size; otherwise parts are copied into chunks).
        pub fn zero_copy(
            config: S3ClientConfig,
            bucket: impl Into<String>,
        ) -> Result<Self, NewClientError> {
            let pool = ArenaPool::default();
            // Window 1 B: each request starts with its first part; `get` then opens the window to
            // its whole range, `get_stream` to its read-ahead.
            let config = config
                .memory_pool(pool.clone())
                .read_backpressure(true)
                .initial_read_window(1);
            let client = S3CrtClient::new(config)?;
            Ok(CrtTransport {
                pool: Some(pool),
                backpressure: true,
                ..CrtTransport::new(client, bucket)
            })
        }

        /// Zero-copy streaming transport for an S3-compatible endpoint (path-style addressing),
        /// with CRT retries off (the scheduler retries) and CRT part size `part_size`.
        pub fn for_endpoint(
            endpoint: &str,
            region: &str,
            bucket: impl Into<String>,
            part_size: usize,
        ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
            use mountpoint_s3_client::config::{AddressingStyle, Allocator, EndpointConfig, Uri};
            let ep = EndpointConfig::new(region)
                .endpoint(Uri::new_from_str(&Allocator::default(), endpoint)?)
                .addressing_style(AddressingStyle::Path);
            let config = S3ClientConfig::new()
                .endpoint_config(ep)
                .part_size(part_size)
                .max_attempts(std::num::NonZeroUsize::new(1).expect("1 > 0"));
            Ok(CrtTransport::zero_copy(config, bucket)?)
        }

        /// Zero-copy counters (all zero for a copying transport).
        pub fn stats(&self) -> Arc<CrtStats> {
            self.pool
                .as_ref()
                .map_or_else(Default::default, |p| p.stats.clone())
        }
    }

    fn classify<E: std::fmt::Debug>(e: &ObjectClientError<GetObjectError, E>) -> ErrorKind {
        match e {
            ObjectClientError::ServiceError(GetObjectError::NoSuchKey(_)) => ErrorKind::NotFound,
            ObjectClientError::ServiceError(_) => ErrorKind::Fatal,
            _ => {
                let s = format!("{e:?}");
                if s.contains("SlowDown") || s.contains("503") || s.contains("Throttl") {
                    ErrorKind::Throttled
                } else {
                    ErrorKind::Transient
                }
            }
        }
    }

    /// Wait (bounded) for the CRT to drop a loan; it releases buffers on its event loop shortly
    /// after the last body part is delivered.
    async fn reclaim(watch: &LoanWatch) -> bool {
        let t = Instant::now();
        let mut pause = Duration::from_micros(20);
        while !watch.returned() {
            if t.elapsed() > Duration::from_secs(5) {
                return false;
            }
            tokio::time::sleep(pause).await;
            pause = (pause * 2).min(Duration::from_millis(5));
        }
        true
    }

    impl Transport for CrtTransport {
        fn get(
            &self,
            object: Arc<str>,
            offset: u64,
            mut dst: BufMut,
        ) -> BoxFuture<'static, GetResult> {
            let (client, bucket) = (self.client.clone(), self.bucket.clone());
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let lent = self.pool.clone().map(|pool| {
                // SAFETY: until the watch reports the loan returned, `dst`'s bytes are only
                // written through raw pointers into ranges the CRT did not receive into (heap
                // fallback parts), and only read after `reclaim`.
                let (loan, watch) = unsafe { dst.loan() };
                pool.loans.lock().unwrap().insert(id, Reg::Loan(loan));
                (Registration { pool, id }, watch)
            });
            let base = dst.as_mut_ptr();
            let len = dst.len();
            // Raw pointer is !Send; carry it as an address.
            let base_addr = base as usize;
            let stats = self.pool.as_ref().map(|p| p.stats.clone());
            Box::pin(async move {
                let t0 = Instant::now();
                let end = offset + len as u64;
                let params = GetObjectParams::new()
                    .range(Some(offset..end))
                    .custom_id(Some(id));
                let res: Result<Duration, Error> = async {
                    let mut resp = client
                        .get_object(&bucket, &object, &params)
                        .await
                        .map_err(|e| Error::new(classify(&e), e.to_string()))?;
                    // Past the end: mountpoint reports EmptyReadWindow if the response is polled
                    // between the last part and completion while the window ends exactly at the
                    // range end (the range bounds the request, so nothing more is fetched).
                    if let Some(h) = resp.backpressure_handle() {
                        h.ensure_read_window(end + 1);
                    }
                    let mut ttfb = None;
                    let mut got = 0usize;
                    while let Some(part) = resp.next().await {
                        ttfb.get_or_insert_with(|| t0.elapsed());
                        let part = part.map_err(|e| Error::new(classify(&e), e.to_string()))?;
                        let at = (part.offset - offset) as usize;
                        let n = part.data.len();
                        if at + n > len {
                            return Err(Error::new(
                                ErrorKind::Fatal,
                                "CRT part outside requested range",
                            ));
                        }
                        let target = (base_addr + at) as *mut u8;
                        if std::ptr::eq(part.data.as_ptr(), target) {
                            if let Some(s) = &stats {
                                s.zero_copy_bytes.fetch_add(n as u64, Ordering::Relaxed);
                            }
                        } else {
                            // SAFETY: [at, at+n) is inside dst and was not received in place (the
                            // loan only ever covers a whole single-part range), so nothing else
                            // writes it.
                            unsafe { std::ptr::copy_nonoverlapping(part.data.as_ptr(), target, n) };
                            if let Some(s) = &stats {
                                s.copied_bytes.fetch_add(n as u64, Ordering::Relaxed);
                            }
                        }
                        got += n;
                    }
                    if got != len {
                        return Err(Error::new(
                            ErrorKind::Transient,
                            format!("short body: {got} of {len} B"),
                        ));
                    }
                    Ok(ttfb.unwrap_or_else(|| t0.elapsed()))
                }
                .await;
                // Give the buffer back only once the CRT has let go of it.
                let dst = match lent {
                    None => Some(dst),
                    Some((reg, watch)) => {
                        drop(reg);
                        if reclaim(&watch).await {
                            Some(dst)
                        } else {
                            if let Some(s) = &stats {
                                s.unreturned.fetch_add(1, Ordering::Relaxed);
                            }
                            // Dropping dst is safe: the loan keeps the memory until the CRT frees it.
                            None
                        }
                    }
                };
                match (res, dst) {
                    (Ok(ttfb), Some(buf)) => Ok(Filled { buf, ttfb }),
                    (Ok(_), None) => Err(Failed::new(
                        Error::new(ErrorKind::Transient, "CRT did not release the buffer"),
                        None,
                    )),
                    (Err(e), buf) => Err(Failed::new(e, buf)),
                }
            })
        }
        fn name(&self) -> &str {
            "crt"
        }
        fn streams(&self) -> bool {
            self.pool.is_some() && self.backpressure
        }
        fn get_stream(
            &self,
            object: Arc<str>,
            mut sink: ChunkSink,
        ) -> BoxFuture<'static, StreamResult> {
            let (client, bucket) = (self.client.clone(), self.bucket.clone());
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let pool = self
                .pool
                .clone()
                .expect("streams() requires the zero-copy pool");
            let stats = pool.stats.clone();
            let reg = StreamReg {
                arena: sink.arena().clone(),
                lent: Default::default(),
            };
            pool.loans
                .lock()
                .unwrap()
                .insert(id, Reg::Stream(reg.clone()));
            // Unregistered on return or drop; buffers still lent are freed when the CRT lets go.
            let registration = Registration { pool, id };
            Box::pin(async move {
                let _registration = registration;
                let t0 = Instant::now();
                let (start, end) = (sink.offset(), sink.end());
                let params = GetObjectParams::new()
                    .range(Some(start..end))
                    .custom_id(Some(id));
                macro_rules! fail {
                    ($e:expr) => {
                        return Err(StreamFailed::new($e, sink))
                    };
                }
                let mut resp = match client.get_object(&bucket, &object, &params).await {
                    Ok(r) => r,
                    Err(e) => fail!(Error::new(classify(&e), e.to_string())),
                };
                let ttfb = t0.elapsed();
                // Read-ahead = what the consumer side can hold; opened as chunks are handed over.
                let ahead = sink.window_bytes() as u64;
                // Never clamped to the range end (see `get`: EmptyReadWindow at completion).
                let mut bp = resp.backpressure_handle().cloned();
                if let Some(h) = &mut bp {
                    h.ensure_read_window(start + ahead.max(1));
                }
                let mut next = start;
                while let Some(part) = resp.next().await {
                    let part = match part {
                        Ok(p) => p,
                        Err(e) => fail!(Error::new(classify(&e), e.to_string())),
                    };
                    let n = part.data.len();
                    if part.offset != next || next + n as u64 > end {
                        fail!(Error::new(
                            ErrorKind::Fatal,
                            "CRT part out of order or range"
                        ));
                    }
                    next += n as u64;
                    let addr = part.data.as_ptr() as usize;
                    let hit = {
                        let mut l = reg.lent.lock().unwrap();
                        l.iter().position(|e| e.0 == addr).map(|i| l.swap_remove(i))
                    };
                    let res = match hit {
                        Some((_, mut buf, watch)) => {
                            // Received in place: release the CRT's handle, wait for the loan to
                            // come back, then the buffer is ours to hand over.
                            drop(part);
                            if !reclaim(&watch).await {
                                stats.unreturned.fetch_add(1, Ordering::Relaxed);
                                fail!(Error::new(
                                    ErrorKind::Transient,
                                    "CRT did not release a part buffer"
                                ));
                            }
                            buf.truncate(n);
                            stats.zero_copy_bytes.fetch_add(n as u64, Ordering::Relaxed);
                            sink.deliver(buf).await
                        }
                        None => {
                            stats.copied_bytes.fetch_add(n as u64, Ordering::Relaxed);
                            sink.write(&part.data).await
                        }
                    };
                    if let Err(e) = res {
                        fail!(e);
                    }
                    if let Some(h) = &mut bp {
                        h.ensure_read_window(sink.offset() + ahead.max(1));
                    }
                }
                match sink.finish() {
                    Ok(()) => Ok(StreamDone { ttfb }),
                    Err(e) => fail!(e),
                }
            })
        }
    }
}

#[cfg(test)]
mod open_file_cap_tests {
    use super::*;

    #[test]
    fn open_files_stay_under_the_cap() {
        let dir = std::env::temp_dir().join(format!("forebay-open-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = open_cap() + 50;
        for i in 0..n {
            std::fs::write(dir.join(format!("{i}.bin")), [i as u8; 16]).unwrap();
        }
        let t = FileTransport::new(&dir);
        for i in 0..n {
            t.files
                .open(&Arc::from(format!("{i}.bin").as_str()))
                .unwrap();
        }
        let m = t.files.open.read().unwrap();
        assert_eq!(m.by_object.len(), open_cap());
        assert_eq!(m.order.len(), open_cap());
        assert!(
            !m.by_object.contains_key("0.bin")
                && m.by_object.contains_key(format!("{}.bin", n - 1).as_str())
        );
        drop(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_of_another_size_is_refused() {
        let dir = std::env::temp_dir().join(format!("forebay-sizes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.bin"), [0u8; 16]).unwrap();
        std::fs::write(dir.join("b.bin"), [0u8; 17]).unwrap();
        std::fs::write(dir.join("c.bin"), [0u8; 3]).unwrap();
        let sizes = Sizes::new(|| {
            ["b.bin", "a.bin"]
                .map(|o| (crate::object_hash(o), 16))
                .to_vec()
        });
        let t = FileTransport::new(&dir).expecting(sizes);
        let kind = |o: &str| t.files.open(&Arc::from(o)).map(|_| ()).map_err(|e| e.kind);
        assert_eq!(kind("a.bin"), Ok(()));
        assert_eq!(kind("b.bin"), Err(ErrorKind::Changed));
        // A file with no size recorded opens.
        assert_eq!(kind("c.bin"), Ok(()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A named pipe: opening it to read waits for a writer, as a slow filesystem's open waits.
    #[cfg(unix)]
    fn pipe_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("forebay-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("fast.bin"), [7u8; 16]).unwrap();
        let c = std::ffi::CString::new(dir.join("slow.bin").to_str().unwrap()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        dir
    }

    #[cfg(unix)]
    #[test]
    fn a_slow_open_holds_up_no_other() {
        let dir = pipe_dir("slow-open");
        let t = FileTransport::new(&dir);
        let files = t.files.clone();
        let slow = std::thread::spawn(move || files.open(&Arc::from("slow.bin")).map(|_| ()));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let (tx, rx) = std::sync::mpsc::channel();
        let files = t.files.clone();
        std::thread::spawn(move || tx.send(files.open(&Arc::from("fast.bin")).map(|_| ())));
        let fast = rx.recv_timeout(std::time::Duration::from_secs(10));
        // (the writer lets the slow open finish, whatever the other did)
        drop(
            std::fs::OpenOptions::new()
                .write(true)
                .open(dir.join("slow.bin"))
                .unwrap(),
        );
        slow.join().unwrap().unwrap();
        fast.expect("the open waited for another file's").unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Without non-blocking reads, a small `get_inline` stays on the IO task while reads are fast and goes to the pool
    /// while they are slow; a large one, and every `get`, goes to the pool.
    #[cfg(target_os = "linux")]
    #[test]
    fn small_reads_skip_the_pool_while_they_are_fast() {
        use std::sync::atomic::Ordering;
        let dir = pipe_dir("small-read-inline");
        std::fs::write(dir.join("big.bin"), vec![7u8; SMALL_READ + 1]).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_time()
            .build()
            .unwrap();
        for (may_block, read_ns, len, inline) in [
            (true, 0, SMALL_READ, true),
            (false, 0, SMALL_READ, false),
            (true, 0, SMALL_READ + 1, false),
            (true, 100 * SLOW_READ_NS, SMALL_READ, false),
        ] {
            let t = FileTransport::new(&dir);
            t.nowait_ok.store(false, Ordering::Relaxed);
            t.read_ns.store(read_ns, Ordering::Relaxed);
            rt.block_on(async {
                let arena = forebay_core::Arena::heap(1 << 20);
                // The pool's only thread is busy: a read that finishes now ran on the IO task.
                let (free, busy) = std::sync::mpsc::channel::<()>();
                let holds = tokio::task::spawn_blocking(move || busy.recv());
                let dst = arena.alloc(len).await.unwrap();
                let mut get = match may_block {
                    true => t.get_inline(Arc::from("big.bin"), 0, dst),
                    false => t.get(Arc::from("big.bin"), 0, dst),
                };
                let early =
                    tokio::time::timeout(std::time::Duration::from_millis(50), &mut get).await;
                assert_eq!(early.is_ok(), inline, "read_ns {read_ns}, {len} bytes");
                free.send(()).unwrap();
                let r = match early {
                    Ok(r) => r,
                    Err(_) => get.await,
                };
                assert!(r.ok().unwrap().buf.iter().all(|&b| b == 7));
                holds.await.unwrap().unwrap();
            });
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn slow_opens_leave_the_io_task_free() {
        let dir = pipe_dir("slow-open-pool");
        let t = FileTransport::new(&dir);
        t.files
            .open_ns
            .store(10 * SLOW_OPEN_NS, std::sync::atomic::Ordering::Relaxed);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let arena = forebay_core::Arena::heap(1 << 20);
            let slow =
                tokio::spawn(t.get(Arc::from("slow.bin"), 0, arena.alloc(16).await.unwrap()));
            tokio::task::yield_now().await;
            // One thread runs both reads: this one ends only if the slow open is elsewhere.
            let r = t
                .get(Arc::from("fast.bin"), 0, arena.alloc(16).await.unwrap())
                .await;
            assert_eq!(&r.ok().unwrap().buf[..], &[7u8; 16]);
            assert!(!slow.is_finished());
            let w = std::fs::OpenOptions::new()
                .write(true)
                .open(dir.join("slow.bin"))
                .unwrap();
            // (a pipe has no positioned reads)
            assert!(slow.await.unwrap().is_err());
            drop(w);
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
