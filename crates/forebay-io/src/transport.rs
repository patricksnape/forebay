//! Transports move one byte range of one object into a caller-provided arena buffer.
//!
//! Transports are deliberately dumb: no retries, no splitting, no concurrency control. All of that is
//! the scheduler's job, so it sees every throttle and every latency sample. A transport only
//! classifies failures ([`ErrorKind`]) and reports time-to-first-byte, the scheduler's congestion
//! signal.
use forebay_core::BufMut;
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
    /// Object or range does not exist.
    NotFound,
    /// Anything else (auth, bad request): do not retry.
    Fatal,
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
    fn name(&self) -> &str;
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

    fn classify(e: &object_store::Error) -> ErrorKind {
        if matches!(e, object_store::Error::NotFound { .. }) {
            return ErrorKind::NotFound;
        }
        // RetryError (which carries the status) is crate-private, so classify from the error chain.
        let s = format!("{e:?}");
        if s.contains("SlowDown")
            || s.contains("503")
            || s.contains("SERVICE_UNAVAILABLE")
            || s.contains("429")
            || s.contains("TOO_MANY_REQUESTS")
        {
            ErrorKind::Throttled
        } else if s.contains("400")
            || s.contains("401")
            || s.contains("403")
            || s.contains("InvalidRange")
            || s.contains("416")
        {
            ErrorKind::Fatal
        } else {
            ErrorKind::Transient
        }
    }

    impl Transport for ObjectStoreTransport {
        fn get(
            &self,
            object: Arc<str>,
            offset: u64,
            mut dst: BufMut,
        ) -> BoxFuture<'static, GetResult> {
            let store = self.store.clone();
            Box::pin(async move {
                let t0 = Instant::now();
                let end = offset + dst.len() as u64;
                let opts = GetOptions {
                    range: Some(GetRange::Bounded(offset..end)),
                    ..Default::default()
                };
                let r = match store.get_opts(&Path::from(&*object), opts).await {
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
                while let Some(chunk) = body.next().await {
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
}

#[cfg(feature = "object-store")]
pub use self::object_store_impl::s3_store;

/// Local files (page cache or local NVMe): `pread` straight into the arena on the blocking pool, one
/// kernel copy and no user-space copy. Object names are paths relative to `root`.
pub struct FileTransport {
    root: std::path::PathBuf,
    files: std::sync::Mutex<std::collections::HashMap<Arc<str>, Arc<std::fs::File>>>,
}

impl FileTransport {
    pub fn new(root: impl Into<std::path::PathBuf>) -> Self {
        FileTransport {
            root: root.into(),
            files: Default::default(),
        }
    }

    fn open(&self, object: &Arc<str>) -> Result<Arc<std::fs::File>, Error> {
        let mut m = self.files.lock().unwrap();
        if let Some(f) = m.get(object) {
            return Ok(f.clone());
        }
        let f = std::fs::File::open(self.root.join(&**object)).map_err(|e| {
            let kind = if e.kind() == std::io::ErrorKind::NotFound {
                ErrorKind::NotFound
            } else {
                ErrorKind::Fatal
            };
            Error::new(kind, format!("{object}: {e}"))
        })?;
        let f = Arc::new(f);
        m.insert(object.clone(), f.clone());
        Ok(f)
    }
}

impl Transport for FileTransport {
    fn get(&self, object: Arc<str>, offset: u64, mut dst: BufMut) -> BoxFuture<'static, GetResult> {
        let file = self.open(&object);
        Box::pin(async move {
            let file = match file {
                Ok(f) => f,
                Err(e) => return Err(Failed::new(e, Some(dst))),
            };
            let t0 = std::time::Instant::now();
            let r = tokio::task::spawn_blocking(move || {
                use std::os::unix::fs::FileExt;
                let r = file.read_exact_at(&mut dst, offset);
                (r, dst)
            })
            .await;
            match r {
                Ok((Ok(()), buf)) => Ok(Filled {
                    buf,
                    ttfb: t0.elapsed(),
                }),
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
    fn name(&self) -> &str {
        "file"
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
    use mountpoint_s3_client::types::GetObjectParams;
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
        loans: Arc<Mutex<HashMap<u64, Loan>>>,
        stats: Arc<CrtStats>,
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
            let loan = meta_request.custom_id().and_then(|id| {
                let mut m = self.loans.lock().unwrap();
                // Only a reservation for the whole destination can take it: the pool is not told
                // where in the range a smaller reservation's data goes.
                if m.get(&id).is_some_and(|l| l.len() == size) {
                    m.remove(&id)
                } else {
                    None
                }
            });
            let buf = match loan {
                Some(l) => PoolBuf::Loan(l),
                None => {
                    self.stats.heap_reservations.fetch_add(1, Ordering::Relaxed);
                    PoolBuf::Heap(vec![0u8; size].into_boxed_slice())
                }
            };
            std::future::ready(Ok(buf))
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
    }

    impl CrtTransport {
        /// Copying transport around an existing client.
        pub fn new(client: S3CrtClient, bucket: impl Into<String>) -> Self {
            CrtTransport {
                client: Arc::new(client),
                bucket: bucket.into(),
                pool: None,
                next_id: AtomicU64::new(1),
            }
        }

        /// Zero-copy transport: builds the client with a pool that lends arena buffers to the CRT.
        pub fn zero_copy(
            config: S3ClientConfig,
            bucket: impl Into<String>,
        ) -> Result<Self, NewClientError> {
            let pool = ArenaPool::default();
            let client = S3CrtClient::new(config.memory_pool(pool.clone()))?;
            Ok(CrtTransport {
                pool: Some(pool),
                ..CrtTransport::new(client, bucket)
            })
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
                pool.loans.lock().unwrap().insert(id, loan);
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
    }
}
