//! Simulated object store for tests and offline experiments: fixed RTT, per-connection bandwidth cap,
//! a shared server bandwidth, a server-side queue that inflates time-to-first-byte past a knee, a hard
//! concurrency cap that answers 503 SlowDown, and optional stragglers. Object contents are a
//! deterministic function of (object name, byte position), so any range can be verified.
use crate::transport::{
    Cancel, ChunkSink, Error, ErrorKind, Failed, Filled, GetResult, StreamDone, StreamFailed,
    StreamResult, Transport, cancelled_error,
};
use forebay_core::BufMut;
use futures::future::BoxFuture;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct SimConfig {
    /// Time to first byte with an idle server.
    pub rtt: Duration,
    /// Single-connection throughput cap (bytes/s): models the BDP limit of one TCP stream.
    pub conn_bw: f64,
    /// Aggregate server throughput (bytes/s), shared fairly by active transfers.
    pub server_bw: f64,
    /// Concurrent requests the server handles without queueing.
    pub knee: usize,
    /// Extra TTFB per request above the knee (server queueing).
    pub queue_delay: Duration,
    /// Above this many concurrent requests the server answers 503 SlowDown (after `rtt`).
    pub max_concurrent: usize,
    /// Probability that a request is a straggler, and its extra delay.
    pub straggler_p: f64,
    pub straggler_delay: Duration,
    /// Uniform random extra TTFB in [0, jitter) per request (measurement noise).
    pub jitter: Duration,
    /// Object size (all objects); reads past the end are `NotFound`.
    pub object_size: u64,
    /// Probability that a streamed body breaks part-way (transient error after some bytes).
    pub stream_break_p: f64,
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            rtt: Duration::from_millis(20),
            conn_bw: 100e6,
            server_bw: 2e9,
            knee: 64,
            queue_delay: Duration::from_micros(500),
            max_concurrent: 256,
            straggler_p: 0.0,
            straggler_delay: Duration::from_millis(500),
            jitter: Duration::ZERO,
            object_size: 1 << 30,
            stream_break_p: 0.0,
            seed: 1,
        }
    }
}

/// Counters observed by the simulated server.
#[derive(Debug, Default)]
pub struct SimCounters {
    pub requests: AtomicU64,
    pub throttled: AtomicU64,
    pub stragglers: AtomicU64,
    pub bytes: AtomicU64,
    pub peak_active: AtomicUsize,
    /// Requests that stopped early because the caller cancelled them.
    pub cancelled: AtomicU64,
}

pub struct SimStore {
    cfg: SimConfig,
    active: Arc<AtomicUsize>,
    pub counters: Arc<SimCounters>,
    rng: Mutex<u64>,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

/// Fill `dst` with the simulated contents of `object` starting at `offset`.
pub fn fill_expected(object: &str, offset: u64, dst: &mut [u8]) {
    let h = name_hash(object);
    let mut pos = offset;
    let mut i = 0;
    while i < dst.len() {
        let w = mix(h ^ (pos >> 3)).to_le_bytes();
        let start = (pos & 7) as usize;
        let n = (8 - start).min(dst.len() - i);
        dst[i..i + n].copy_from_slice(&w[start..start + n]);
        i += n;
        pos += n as u64;
    }
}

/// Simulated contents of `object[offset..offset+len]`.
pub fn expected(object: &str, offset: u64, len: usize) -> Vec<u8> {
    let mut v = vec![0; len];
    fill_expected(object, offset, &mut v);
    v
}

struct Active(Arc<AtomicUsize>);
impl Drop for Active {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl SimStore {
    pub fn new(cfg: SimConfig) -> Self {
        let seed = cfg.seed;
        SimStore {
            cfg,
            active: Arc::new(AtomicUsize::new(0)),
            counters: Default::default(),
            rng: Mutex::new(seed | 1),
        }
    }

    fn uniform(&self) -> f64 {
        let mut s = self.rng.lock().unwrap();
        *s = mix(*s);
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Transport for SimStore {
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
        let cfg = self.cfg.clone();
        let c = self.counters.clone();
        c.requests.fetch_add(1, Ordering::Relaxed);
        let n = self.active.fetch_add(1, Ordering::Relaxed) + 1;
        c.peak_active.fetch_max(n, Ordering::Relaxed);
        let guard = Active(self.active.clone());
        let straggle = self.uniform() < cfg.straggler_p;
        let jitter = cfg.jitter.mul_f64(self.uniform());
        let active = self.active.clone();
        Box::pin(async move {
            let _guard = guard;
            let t0 = std::time::Instant::now();
            if n > cfg.max_concurrent {
                tokio::time::sleep(cfg.rtt).await;
                c.throttled.fetch_add(1, Ordering::Relaxed);
                let e = Error::new(ErrorKind::Throttled, "503 SlowDown (simulated)");
                return Err(Failed::new(e, Some(dst)));
            }
            if offset + dst.len() as u64 > cfg.object_size {
                tokio::time::sleep(cfg.rtt).await;
                return Err(Failed::new(
                    Error::new(ErrorKind::NotFound, "range past end"),
                    Some(dst),
                ));
            }
            let queued = n.saturating_sub(cfg.knee) as u32;
            let mut ttfb = cfg.rtt + cfg.queue_delay * queued + jitter;
            if straggle {
                c.stragglers.fetch_add(1, Ordering::Relaxed);
                ttfb += cfg.straggler_delay;
            }
            tokio::select! {
                _ = tokio::time::sleep(ttfb) => {}
                _ = cancel.cancelled() => {
                    c.cancelled.fetch_add(1, Ordering::Relaxed);
                    return Err(Failed::new(cancelled_error(), Some(dst)));
                }
            }
            let ttfb = t0.elapsed();
            let share = cfg.server_bw / active.load(Ordering::Relaxed).max(1) as f64;
            let bw = cfg.conn_bw.min(share);
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs_f64(dst.len() as f64 / bw)) => {}
                _ = cancel.cancelled() => {
                    c.cancelled.fetch_add(1, Ordering::Relaxed);
                    return Err(Failed::new(cancelled_error(), Some(dst)));
                }
            }
            fill_expected(&object, offset, &mut dst);
            c.bytes.fetch_add(dst.len() as u64, Ordering::Relaxed);
            Ok(Filled { buf: dst, ttfb })
        })
    }
    fn name(&self) -> &str {
        "sim"
    }
    fn streams(&self) -> bool {
        true
    }
    fn get_stream(
        &self,
        object: Arc<str>,
        mut sink: ChunkSink,
    ) -> BoxFuture<'static, StreamResult> {
        let cfg = self.cfg.clone();
        let c = self.counters.clone();
        c.requests.fetch_add(1, Ordering::Relaxed);
        let n = self.active.fetch_add(1, Ordering::Relaxed) + 1;
        c.peak_active.fetch_max(n, Ordering::Relaxed);
        let guard = Active(self.active.clone());
        let jitter = cfg.jitter.mul_f64(self.uniform());
        // Break after this fraction of the body (if at all).
        let break_at = (self.uniform() < cfg.stream_break_p).then(|| self.uniform());
        let active = self.active.clone();
        Box::pin(async move {
            let _guard = guard;
            let t0 = std::time::Instant::now();
            let (start, end) = (sink.offset(), sink.end());
            let fail = |kind, msg: &str, sink| Err(StreamFailed::new(Error::new(kind, msg), sink));
            if n > cfg.max_concurrent {
                tokio::time::sleep(cfg.rtt).await;
                c.throttled.fetch_add(1, Ordering::Relaxed);
                return fail(ErrorKind::Throttled, "503 SlowDown (simulated)", sink);
            }
            if end > cfg.object_size {
                tokio::time::sleep(cfg.rtt).await;
                return fail(ErrorKind::NotFound, "range past end", sink);
            }
            let queued = n.saturating_sub(cfg.knee) as u32;
            tokio::time::sleep(cfg.rtt + cfg.queue_delay * queued + jitter).await;
            let ttfb = t0.elapsed();
            // The body arrives in 256 KiB pieces, paced at this connection's share of bandwidth.
            let len = end - start;
            let stop = break_at.map_or(len, |f| (len as f64 * f) as u64);
            let mut piece = vec![0u8; 256 << 10];
            let body_t0 = tokio::time::Instant::now();
            let mut sent = 0u64;
            while sent < len {
                if sent >= stop {
                    return fail(ErrorKind::Transient, "connection reset (simulated)", sink);
                }
                let k = (piece.len() as u64).min(len - sent) as usize;
                fill_expected(&object, start + sent, &mut piece[..k]);
                let share = cfg.server_bw / active.load(Ordering::Relaxed).max(1) as f64;
                let bw = cfg.conn_bw.min(share);
                tokio::time::sleep_until(
                    body_t0 + Duration::from_secs_f64((sent + k as u64) as f64 / bw),
                )
                .await;
                if let Err(e) = sink.write(&piece[..k]).await {
                    return Err(StreamFailed::new(e, sink));
                }
                c.bytes.fetch_add(k as u64, Ordering::Relaxed);
                sent += k as u64;
            }
            match sink.finish() {
                Ok(()) => Ok(StreamDone { ttfb }),
                Err(e) => Err(StreamFailed::new(e, sink)),
            }
        })
    }
}

/// Wraps a transport and injects failures: throttles and transient errors with fixed probabilities.
pub struct Faulty<T> {
    pub inner: T,
    pub throttle_p: f64,
    pub transient_p: f64,
    rng: Mutex<u64>,
    pub injected: AtomicU64,
}

impl<T> Faulty<T> {
    pub fn new(inner: T, throttle_p: f64, transient_p: f64, seed: u64) -> Self {
        Faulty {
            inner,
            throttle_p,
            transient_p,
            rng: Mutex::new(seed | 1),
            injected: AtomicU64::new(0),
        }
    }
}

impl<T> Faulty<T> {
    /// The failure to inject into the next request, if any.
    fn draw(&self) -> Option<ErrorKind> {
        let u = {
            let mut s = self.rng.lock().unwrap();
            *s = mix(*s);
            (*s >> 11) as f64 / (1u64 << 53) as f64
        };
        if u < self.throttle_p {
            Some(ErrorKind::Throttled)
        } else if u < self.throttle_p + self.transient_p {
            Some(ErrorKind::Transient)
        } else {
            None
        }
    }
}

impl<T: Transport> Transport for Faulty<T> {
    fn get(&self, object: Arc<str>, offset: u64, dst: BufMut) -> BoxFuture<'static, GetResult> {
        match self.draw() {
            Some(k) => {
                self.injected.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move { Err(Failed::new(Error::new(k, "injected"), Some(dst))) })
            }
            None => self.inner.get(object, offset, dst),
        }
    }
    fn name(&self) -> &str {
        "faulty"
    }
    fn latency_signals_congestion(&self) -> bool {
        self.inner.latency_signals_congestion()
    }
    fn remote(&self) -> bool {
        self.inner.remote()
    }
    fn coalesce_gap(&self) -> u64 {
        self.inner.coalesce_gap()
    }
    fn streams(&self) -> bool {
        self.inner.streams()
    }
    fn get_stream(&self, object: Arc<str>, sink: ChunkSink) -> BoxFuture<'static, StreamResult> {
        match self.draw() {
            Some(k) => {
                self.injected.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move { Err(StreamFailed::new(Error::new(k, "injected"), sink)) })
            }
            None => self.inner.get_stream(object, sink),
        }
    }
}
