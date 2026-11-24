//! Read scheduler: turns byte-range reads into transport requests.
//!
//! * **Arena before transport.** Every request lands in an arena allocation taken before it is sent;
//!   the arena capacity bounds memory in flight and is the backpressure. Single-part reads allocate
//!   only once admitted by the limiter, so queued reads hold no memory: buffers being written stay
//!   few and cache-resident (allocating at queue time kept every queued read's buffer live and made
//!   page-cache copies ~2.6x dearer per byte, notes results-m3/d2-runtime.txt). A read never holds a
//!   permit while blocked on memory. Multi-part reads still allocate the whole destination first.
//! * **Parts.** Reads larger than `part_size` are split into parts fetched in parallel straight into
//!   disjoint pieces of the one destination buffer (no reassembly copy).
//! * **Coalescing.** [`Scheduler::read_many`] merges nearby ranges of the same object.
//! * **Streaming.** [`Scheduler::read_stream`] delivers a read as small chunks, each in its own
//!   arena buffer, with a bounded window per stream: memory per consumer is `window x chunk` however
//!   large the read, and each chunk is handed over while still cache-resident (the consumer takes it
//!   and the buffer is reused at once). Use it for PCIe/DRAM-bound consumers (H2D of tensors); use
//!   [`Scheduler::read`] when the consumer needs the whole range contiguous (a video packet).
//! * **Concurrency control.** A limiter admits parts in deadline order. Its limit adapts: it grows
//!   while there is queued demand and time-to-first-byte (TTFB) stays near the observed baseline, is
//!   cut when TTFB inflates (server queueing), and halved on 503 SlowDown. In-flight bytes are capped
//!   too (the bandwidth-delay product).
//! * **Retries** with jittered exponential backoff; throttles are never fatal (bounded by
//!   `request_timeout`).
//! * **Hedging.** A single-part read that runs much longer than recent reads of its size, and whose
//!   deadline would be missed, gets a duplicate request into a second buffer; the first to finish
//!   wins (no copy) and the other is cancelled. Budgeted to a small fraction of requests.
//! * **Cache hook** consulted before the transport (implementations come in v1).
pub use crate::transport::Chunk;
use crate::transport::{ChunkSink, Error, ErrorKind, Transport};
use forebay_core::stats::Histogram;
use forebay_core::{Arena, Buf, BufMut};
use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct Config {
    /// Reads larger than this are split into parallel parts.
    pub part_size: usize,
    /// `read_many`: merge ranges of one object whose gap is at most this many bytes...
    pub coalesce_gap: u64,
    /// ...as long as the merged read stays at most this large.
    pub max_coalesced: usize,
    pub initial_limit: usize,
    pub min_limit: usize,
    pub max_limit: usize,
    /// Cap on bytes requested but not yet received (~ target bandwidth x RTT).
    pub max_inflight_bytes: usize,
    /// Mean TTFB above `ceiling x baseline + slack` is treated as congestion (server queueing) and
    /// cuts the limit even while goodput still rises. Below it, the limit follows goodput.
    pub latency_ceiling: f64,
    pub latency_slack: Duration,
    /// A probe (limit raised) is kept only if goodput rose by more than this fraction.
    pub probe_gain: f64,
    /// Attempts for transient errors (throttles are retried until `request_timeout`).
    pub max_transient_attempts: u32,
    pub backoff_base: Duration,
    pub backoff_max: Duration,
    pub request_timeout: Duration,
    pub hedge: Option<HedgeConfig>,
    /// Poll each single-part read once on the caller's task before spawning it. Reads that complete
    /// immediately (page-cache hits on `FileTransport`, cache-hook hits) then skip a task spawn and
    /// two cross-thread wakeups: 64 KiB page-cache reads, 1 in flight, 2.8 -> 8.7 GB/s. But reads
    /// that complete inline run one after another on the caller's task, so a caller issuing many
    /// reads from one task loses parallel copies (64 KiB x16 in flight: 16 -> 8.7 GB/s). For
    /// sequential readers; off by default.
    pub inline_first: bool,
}

#[derive(Debug, Clone)]
pub struct HedgeConfig {
    /// Hedge once a read has run `multiplier x` the recent p95 latency of reads of its size...
    pub multiplier: f64,
    /// ...but never sooner than this.
    pub min_delay: Duration,
    /// At most this fraction of reads may be hedged (token bucket).
    pub max_fraction: f64,
    /// Hedge only reads whose deadline would otherwise be missed; reads without a deadline are never
    /// hedged. When false, every straggling read may be hedged.
    pub deadline_aware: bool,
}

impl Default for HedgeConfig {
    fn default() -> Self {
        HedgeConfig {
            multiplier: 3.0,
            min_delay: Duration::from_millis(20),
            max_fraction: 0.05,
            deadline_aware: true,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            part_size: 8 << 20,
            coalesce_gap: 256 << 10,
            max_coalesced: 64 << 20,
            initial_limit: 16,
            min_limit: 2,
            max_limit: 512,
            max_inflight_bytes: 512 << 20,
            latency_ceiling: 8.0,
            latency_slack: Duration::from_millis(5),
            probe_gain: 0.05,
            max_transient_attempts: 5,
            backoff_base: Duration::from_millis(20),
            backoff_max: Duration::from_secs(2),
            request_timeout: Duration::from_secs(120),
            hedge: Some(HedgeConfig::default()),
            inline_first: false,
        }
    }
}

/// How [`Scheduler::read_stream`] cuts a read into chunks.
#[derive(Debug, Clone)]
pub struct StreamOpts {
    /// Chunk size in bytes (rounded up to the arena granule, so chunk offsets stay page-aligned when
    /// the read start is). ~1 MiB keeps a few chunks per core within L3.
    pub chunk: usize,
    /// Chunks in flight or delivered-but-not-yet-taken per stream. The stream fetches ahead only as
    /// the consumer pulls, so this bounds the stream's memory.
    pub window: usize,
    /// Deliver chunks in offset order (sequential consumers) instead of as they complete.
    pub ordered: bool,
}

impl Default for StreamOpts {
    fn default() -> Self {
        StreamOpts {
            chunk: 1 << 20,
            window: 4,
            ordered: false,
        }
    }
}

/// One byte-range read.
#[derive(Debug, Clone)]
pub struct Read {
    pub object: Arc<str>,
    pub range: Range<u64>,
    /// When the consumer needs the bytes. Earlier deadlines are admitted first.
    pub deadline: Option<Instant>,
}

impl Read {
    pub fn new(object: impl Into<Arc<str>>, range: Range<u64>) -> Self {
        Read {
            object: object.into(),
            range,
            deadline: None,
        }
    }
    pub fn deadline(mut self, d: Instant) -> Self {
        self.deadline = Some(d);
        self
    }
    pub fn len(&self) -> usize {
        (self.range.end - self.range.start) as usize
    }
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

/// Cache consulted before the transport. Implementations (DRAM, NVMe) come in v1.
pub trait Cache: Send + Sync + 'static {
    /// A buffer holding exactly `object[range]`, if cached.
    fn get(&self, object: &str, range: Range<u64>) -> Option<Buf>;
    /// Offer freshly fetched bytes `object[offset..offset + data.len()]`.
    fn put(&self, object: &str, offset: u64, data: &[u8]);
}

// ---------------------------------------------------------------------------------------------
// Limiter

struct Waiter {
    size: usize,
    waker: Option<Waker>,
    admitted: bool,
}

struct LimState {
    limit: f64,
    inflight: usize,
    inflight_bytes: usize,
    /// (deadline key, seq) -> waiter
    queue: BTreeMap<(u64, u64), Waiter>,
    seq: u64,
    // congestion estimate
    base: f64,
    base_cur: f64,
    base_prev: f64,
    window_start: Instant,
    epoch_start: Instant,
    epoch_sum: f64,
    epoch_n: u32,
    epoch_bytes: u64,
    epoch_demand: bool,
    /// Most parts in flight at once during this epoch.
    epoch_peak: usize,
    /// Goodput and limit of the epoch before the current probe.
    prev_goodput: f64,
    prev_limit: f64,
    probing: bool,
    hold: u32,
    slow_start: bool,
    last_cut: Instant,
}

struct Limiter {
    cfg: Config,
    epoch0: Instant,
    st: Mutex<LimState>,
}

const BASE_WINDOW: Duration = Duration::from_secs(10);

impl Limiter {
    fn new(cfg: Config) -> Self {
        let now = Instant::now();
        Limiter {
            st: Mutex::new(LimState {
                limit: cfg.initial_limit as f64,
                inflight: 0,
                inflight_bytes: 0,
                queue: BTreeMap::new(),
                seq: 0,
                base: f64::INFINITY,
                base_cur: f64::INFINITY,
                base_prev: f64::INFINITY,
                window_start: now,
                epoch_start: now,
                epoch_sum: 0.0,
                epoch_n: 0,
                epoch_bytes: 0,
                epoch_demand: false,
                epoch_peak: 0,
                prev_goodput: 0.0,
                prev_limit: cfg.initial_limit as f64,
                probing: false,
                hold: 0,
                slow_start: true,
                last_cut: now,
            }),
            cfg,
            epoch0: now,
        }
    }

    fn key(&self, deadline: Option<Instant>) -> u64 {
        deadline.map_or(u64::MAX, |d| {
            d.saturating_duration_since(self.epoch0).as_nanos() as u64
        })
    }

    fn fits(&self, s: &LimState, size: usize) -> bool {
        s.inflight == 0
            || (s.inflight < s.limit.floor().max(1.0) as usize
                && s.inflight_bytes + size <= self.cfg.max_inflight_bytes)
    }

    /// Admit waiters from the head of the queue while capacity allows.
    fn pump(&self, s: &mut LimState) {
        let keys: Vec<(u64, u64)> = s
            .queue
            .iter()
            .filter(|(_, w)| !w.admitted)
            .map(|(k, _)| *k)
            .collect();
        for k in keys {
            let size = s.queue[&k].size;
            if !self.fits(s, size) {
                s.epoch_demand = true;
                break;
            }
            s.inflight += 1;
            s.inflight_bytes += size;
            s.epoch_peak = s.epoch_peak.max(s.inflight);
            let w = s.queue.get_mut(&k).unwrap();
            w.admitted = true;
            if let Some(wk) = w.waker.take() {
                wk.wake();
            }
        }
    }

    fn release(&self, size: usize) {
        let mut s = self.st.lock().unwrap();
        s.inflight -= 1;
        s.inflight_bytes -= size;
        self.pump(&mut s);
    }

    /// Outside the queue (hedges): admitted immediately, counted in flight.
    fn force(&self, size: usize) {
        let mut s = self.st.lock().unwrap();
        s.inflight += 1;
        s.inflight_bytes += size;
    }

    /// Goodput hill climbing, one decision per epoch (>= max(limit, 16) completions and >= 3 baseline
    /// TTFBs). With queued demand the limit is probed upwards (x1.5 in slow start, then x1.2); a probe
    /// is kept if goodput rose by more than `probe_gain`, otherwise the limit reverts and holds for a
    /// few epochs. A mean TTFB above the latency ceiling cuts the limit by 20%.
    fn on_success(&self, ttfb: Duration, bytes: usize) {
        let t = ttfb.as_secs_f64();
        let now = Instant::now();
        let mut s = self.st.lock().unwrap();
        if now.duration_since(s.window_start) > BASE_WINDOW {
            s.base_prev = s.base_cur;
            s.base_cur = f64::INFINITY;
            s.window_start = now;
        }
        s.base_cur = s.base_cur.min(t);
        s.base = s.base_cur.min(s.base_prev);
        s.epoch_sum += t;
        s.epoch_n += 1;
        s.epoch_bytes += bytes as u64;
        let elapsed = now.duration_since(s.epoch_start).as_secs_f64();
        if s.epoch_n < (s.limit as u32).max(16) || elapsed < 3.0 * s.base {
            return;
        }
        let goodput = s.epoch_bytes as f64 / elapsed.max(1e-6);
        let avg = s.epoch_sum / s.epoch_n as f64;
        let (lo, hi) = (self.cfg.min_limit as f64, self.cfg.max_limit as f64);
        if avg > self.cfg.latency_ceiling * s.base + self.cfg.latency_slack.as_secs_f64() {
            s.limit = (s.limit * 0.8).max(lo);
            s.probing = false;
            s.slow_start = false;
            s.hold = 2;
        } else if s.probing {
            // A probe counts only if it was used (more parts in flight than the old limit) and paid.
            let used = s.epoch_peak as f64 > s.prev_limit;
            if used && goodput > s.prev_goodput * (1.0 + self.cfg.probe_gain) {
                s.prev_goodput = goodput;
                s.prev_limit = s.limit;
                let f = if s.slow_start { 1.5 } else { 1.2 };
                if s.epoch_demand {
                    s.limit = (s.limit * f).max(s.limit + 1.0).min(hi);
                } else {
                    s.probing = false;
                }
            } else {
                s.limit = s.prev_limit;
                s.probing = false;
                s.slow_start = false;
                s.hold = 3;
            }
        } else if s.hold > 0 {
            s.hold -= 1;
            s.prev_goodput = goodput;
        } else if s.epoch_demand && s.limit < hi {
            s.prev_goodput = goodput;
            s.prev_limit = s.limit;
            let f = if s.slow_start { 1.5 } else { 1.2 };
            s.limit = (s.limit * f).max(s.limit + 1.0).min(hi);
            s.probing = true;
        } else {
            s.prev_goodput = goodput;
        }
        s.epoch_start = now;
        s.epoch_sum = 0.0;
        s.epoch_n = 0;
        s.epoch_bytes = 0;
        s.epoch_peak = s.inflight;
        // Demand = a waiter that could not be admitted (admitted waiters stay queued until polled).
        s.epoch_demand = s.queue.values().any(|w| !w.admitted);
        self.pump(&mut s);
    }

    fn on_throttle(&self) {
        let now = Instant::now();
        let mut s = self.st.lock().unwrap();
        let min_gap = if s.base.is_finite() {
            Duration::from_secs_f64(s.base).max(Duration::from_millis(20))
        } else {
            Duration::from_millis(50)
        };
        if now.duration_since(s.last_cut) >= min_gap {
            s.limit = (s.limit * 0.5).max(self.cfg.min_limit as f64);
            s.slow_start = false;
            s.probing = false;
            s.hold = 2;
            s.prev_limit = s.limit;
            s.last_cut = now;
            s.epoch_start = now;
            s.epoch_sum = 0.0;
            s.epoch_n = 0;
            s.epoch_bytes = 0;
        }
    }

    fn acquire(self: &Arc<Self>, size: usize, deadline: Option<Instant>) -> Acquire {
        Acquire {
            lim: self.clone(),
            size,
            key: self.key(deadline),
            id: None,
            done: false,
        }
    }
}

struct Acquire {
    lim: Arc<Limiter>,
    size: usize,
    key: u64,
    id: Option<(u64, u64)>,
    done: bool,
}

/// An admitted slot; releases on drop.
struct Permit {
    lim: Arc<Limiter>,
    size: usize,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.lim.release(self.size);
    }
}

impl Future for Acquire {
    type Output = Permit;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Permit> {
        let this = self.get_mut();
        let lim = this.lim.clone();
        let mut s = lim.st.lock().unwrap();
        let id = match this.id {
            Some(id) => id,
            None => {
                s.seq += 1;
                let id = (this.key, s.seq);
                s.queue.insert(
                    id,
                    Waiter {
                        size: this.size,
                        waker: None,
                        admitted: false,
                    },
                );
                this.id = Some(id);
                lim.pump(&mut s);
                id
            }
        };
        let w = s.queue.get_mut(&id).expect("waiter");
        if w.admitted {
            s.queue.remove(&id);
            this.done = true;
            return Poll::Ready(Permit {
                lim: this.lim.clone(),
                size: this.size,
            });
        }
        w.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl Drop for Acquire {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        if let Some(id) = self.id {
            let mut s = self.lim.st.lock().unwrap();
            if let Some(w) = s.queue.remove(&id)
                && w.admitted
            {
                s.inflight -= 1;
                s.inflight_bytes -= w.size;
                self.lim.pump(&mut s);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Stats

/// Live counters; read with [`Scheduler::stats`].
#[derive(Default)]
pub struct Counters {
    pub requests: AtomicU64,
    pub parts: AtomicU64,
    pub bytes: AtomicU64,
    pub retries: AtomicU64,
    pub throttles: AtomicU64,
    pub transient_errors: AtomicU64,
    pub failures: AtomicU64,
    pub hedges: AtomicU64,
    pub hedge_wins: AtomicU64,
    pub coalesced_reads: AtomicU64,
    pub overread_bytes: AtomicU64,
    pub cache_hits: AtomicU64,
    /// Request latency (read() call to bytes ready), microseconds.
    pub latency_us: Histogram,
    /// Per-part transport latency, microseconds.
    pub part_latency_us: Histogram,
    pub ttfb_us: Histogram,
}

#[derive(Debug, Clone)]
pub struct StatsSnapshot {
    pub requests: u64,
    pub parts: u64,
    pub bytes: u64,
    pub retries: u64,
    pub throttles: u64,
    pub transient_errors: u64,
    pub failures: u64,
    pub hedges: u64,
    pub hedge_wins: u64,
    pub coalesced_reads: u64,
    pub overread_bytes: u64,
    pub cache_hits: u64,
    pub limit: f64,
    pub inflight: usize,
    pub queued: usize,
    pub baseline_ttfb: Duration,
    pub latency_p50: Duration,
    pub latency_p99: Duration,
    pub ttfb_p50: Duration,
    pub ttfb_p99: Duration,
}

impl std::fmt::Display for StatsSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} reads ({} parts, {:.1} MB), limit {:.0} (in flight {}, queued {}), latency p50 {:.1} / p99 {:.1} ms, ttfb p50 {:.1} / p99 {:.1} ms (base {:.1}), retries {} (throttles {}, transient {}), failures {}, hedges {} (won {}), coalesced {} (+{:.1} MB over-read), cache hits {}",
            self.requests,
            self.parts,
            self.bytes as f64 / 1e6,
            self.limit,
            self.inflight,
            self.queued,
            self.latency_p50.as_secs_f64() * 1e3,
            self.latency_p99.as_secs_f64() * 1e3,
            self.ttfb_p50.as_secs_f64() * 1e3,
            self.ttfb_p99.as_secs_f64() * 1e3,
            self.baseline_ttfb.as_secs_f64() * 1e3,
            self.retries,
            self.throttles,
            self.transient_errors,
            self.failures,
            self.hedges,
            self.hedge_wins,
            self.coalesced_reads,
            self.overread_bytes as f64 / 1e6,
            self.cache_hits,
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Scheduler

/// Recent single-part latencies by size class (log2 of bytes), for the hedging threshold.
struct Recent {
    by_class: Vec<Vec<f64>>,
    pos: Vec<usize>,
}

const RECENT: usize = 64;

impl Recent {
    fn new() -> Self {
        Recent {
            by_class: vec![Vec::new(); 40],
            pos: vec![0; 40],
        }
    }
    fn class(bytes: usize) -> usize {
        (usize::BITS - bytes.max(1).leading_zeros()).min(39) as usize
    }
    fn record(&mut self, bytes: usize, secs: f64) {
        let c = Self::class(bytes);
        let v = &mut self.by_class[c];
        if v.len() < RECENT {
            v.push(secs);
        } else {
            v[self.pos[c]] = secs;
            self.pos[c] = (self.pos[c] + 1) % RECENT;
        }
    }
    fn p95(&self, bytes: usize) -> Option<f64> {
        let v = &self.by_class[Self::class(bytes)];
        if v.len() < 16 {
            return None;
        }
        let mut s = v.clone();
        s.sort_by(f64::total_cmp);
        Some(s[(s.len() as f64 * 0.95) as usize - 1])
    }
}

struct Inner {
    cfg: Config,
    transport: Arc<dyn Transport>,
    arena: Arena,
    cache: std::sync::OnceLock<Arc<dyn Cache>>,
    lim: Arc<Limiter>,
    c: Counters,
    recent: Mutex<Recent>,
    hedge_tokens: Mutex<f64>,
    rng: Mutex<u64>,
}

/// Cheap to clone (shared handle).
#[derive(Clone)]
pub struct Scheduler(Arc<Inner>);

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);
impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl Scheduler {
    pub fn new(transport: Arc<dyn Transport>, arena: Arena, cfg: Config) -> Self {
        assert!(cfg.part_size > 0 && cfg.min_limit >= 1 && cfg.max_limit >= cfg.min_limit);
        Scheduler(Arc::new(Inner {
            lim: Arc::new(Limiter::new(cfg.clone())),
            cfg,
            transport,
            arena,
            cache: std::sync::OnceLock::new(),
            c: Counters::default(),
            recent: Mutex::new(Recent::new()),
            hedge_tokens: Mutex::new(4.0),
            rng: Mutex::new(0x2545f4914f6cdd1d),
        }))
    }

    /// Attach a cache (before first use).
    pub fn with_cache(self, cache: Arc<dyn Cache>) -> Self {
        self.set_cache(cache);
        self
    }

    /// Attach a cache (once; also after the scheduler is shared, e.g. when what it caches is only
    /// planned later). Panics if a cache is already set.
    pub fn set_cache(&self, cache: Arc<dyn Cache>) {
        if self.0.cache.set(cache).is_err() {
            panic!("the scheduler already has a cache");
        }
    }

    pub fn arena(&self) -> &Arena {
        &self.0.arena
    }

    pub fn config(&self) -> &Config {
        &self.0.cfg
    }

    pub fn counters(&self) -> &Counters {
        &self.0.c
    }

    pub fn stats(&self) -> StatsSnapshot {
        let c = &self.0.c;
        let l = self.0.lim.st.lock().unwrap();
        let us = |v: u64| Duration::from_micros(v);
        StatsSnapshot {
            requests: c.requests.load(Ordering::Relaxed),
            parts: c.parts.load(Ordering::Relaxed),
            bytes: c.bytes.load(Ordering::Relaxed),
            retries: c.retries.load(Ordering::Relaxed),
            throttles: c.throttles.load(Ordering::Relaxed),
            transient_errors: c.transient_errors.load(Ordering::Relaxed),
            failures: c.failures.load(Ordering::Relaxed),
            hedges: c.hedges.load(Ordering::Relaxed),
            hedge_wins: c.hedge_wins.load(Ordering::Relaxed),
            coalesced_reads: c.coalesced_reads.load(Ordering::Relaxed),
            overread_bytes: c.overread_bytes.load(Ordering::Relaxed),
            cache_hits: c.cache_hits.load(Ordering::Relaxed),
            limit: l.limit,
            inflight: l.inflight,
            queued: l.queue.len(),
            baseline_ttfb: if l.base.is_finite() {
                Duration::from_secs_f64(l.base)
            } else {
                Duration::ZERO
            },
            latency_p50: us(c.latency_us.quantile(0.5)),
            latency_p99: us(c.latency_us.quantile(0.99)),
            ttfb_p50: us(c.ttfb_us.quantile(0.5)),
            ttfb_p99: us(c.ttfb_us.quantile(0.99)),
        }
    }

    /// Reset latency histograms (e.g. between benchmark phases); counters keep running.
    pub fn reset_histograms(&self) {
        self.0.c.latency_us.reset();
        self.0.c.part_latency_us.reset();
        self.0.c.ttfb_us.reset();
    }

    /// Read into a shared buffer.
    pub async fn read(&self, r: Read) -> Result<Buf, Error> {
        if let Some(b) = self.cache_get(&r) {
            return Ok(b);
        }
        let b = self.fetch(&r).await?.freeze();
        if let Some(c) = self.0.cache.get() {
            c.put(&r.object, r.range.start, &b);
        }
        Ok(b)
    }

    /// Read into a unique, writable buffer (e.g. for in-place bitstream rewriting).
    pub async fn read_mut(&self, r: Read) -> Result<BufMut, Error> {
        if let Some(b) = self.cache_get(&r) {
            return match b.try_mut() {
                Ok(m) => Ok(m),
                Err(b) => {
                    let mut m = self.alloc(b.len()).await?;
                    m.copy_from_slice(&b);
                    Ok(m)
                }
            };
        }
        let b = self.fetch(&r).await?;
        if let Some(c) = self.0.cache.get() {
            c.put(&r.object, r.range.start, &b);
        }
        Ok(b)
    }

    /// Read many ranges into unique, writable buffers, merging nearby disjoint ranges of the same
    /// object into one request (see [`coalesce_disjoint`]) whose buffer is split per range without
    /// a copy. Results are in request order.
    pub async fn read_many_mut(&self, reqs: Vec<Read>) -> Vec<Result<BufMut, Error>> {
        let cfg = &self.0.cfg;
        let groups = coalesce_disjoint(&reqs, cfg.coalesce_gap, cfg.max_coalesced);
        let mut out: Vec<Option<Result<BufMut, Error>>> = (0..reqs.len()).map(|_| None).collect();
        let futs = groups.into_iter().map(|(g, members)| {
            let s = self.clone();
            let useful: u64 = members.iter().map(|&i| reqs_len(&reqs[i])).sum();
            async move {
                if members.len() > 1 {
                    s.0.c
                        .coalesced_reads
                        .fetch_add(members.len() as u64 - 1, Ordering::Relaxed);
                    s.0.c.overread_bytes.fetch_add(
                        (g.range.end - g.range.start).saturating_sub(useful),
                        Ordering::Relaxed,
                    );
                }
                let base = g.range.start;
                (members, base, s.read_mut(g).await)
            }
        });
        for (members, base, res) in futures::future::join_all(futs).await {
            match res {
                Err(e) => {
                    for i in members {
                        out[i] = Some(Err(e.clone()));
                    }
                }
                Ok(mut buf) => {
                    // Members are disjoint and ascending: peel each off the front (gaps dropped).
                    let mut at = base;
                    for i in members {
                        let r = &reqs[i].range;
                        drop(buf.split_to((r.start - at) as usize));
                        out[i] = Some(Ok(buf.split_to((r.end - r.start) as usize)));
                        at = r.end;
                    }
                }
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    /// Read many ranges, coalescing nearby ranges of the same object into single reads. Results are
    /// in request order; coalesced results share one allocation.
    pub async fn read_many(&self, reqs: Vec<Read>) -> Vec<Result<Buf, Error>> {
        let cfg = &self.0.cfg;
        let groups = coalesce(&reqs, cfg.coalesce_gap, cfg.max_coalesced);
        let mut out: Vec<Option<Result<Buf, Error>>> = (0..reqs.len()).map(|_| None).collect();
        let futs = groups.into_iter().map(|(g, members)| {
            let s = self.clone();
            let useful: u64 = members.iter().map(|&i| reqs_len(&reqs[i])).sum();
            async move {
                if members.len() > 1 {
                    s.0.c
                        .coalesced_reads
                        .fetch_add(members.len() as u64 - 1, Ordering::Relaxed);
                    s.0.c.overread_bytes.fetch_add(
                        (g.range.end - g.range.start).saturating_sub(useful),
                        Ordering::Relaxed,
                    );
                }
                let base = g.range.start;
                let res = s.read(g).await;
                (members, base, res)
            }
        });
        for (members, base, res) in futures::future::join_all(futs).await {
            for i in members {
                let r = &reqs[i].range;
                out[i] = Some(match &res {
                    Ok(b) => Ok(b.slice((r.start - base) as usize..(r.end - base) as usize)),
                    Err(e) => Err(e.clone()),
                });
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    /// Read `r` as a stream of chunks (see [`StreamOpts`]). The stream ends after the first error,
    /// which it yields. Dropping the stream cancels what is still in flight.
    ///
    /// * Transports that stream ([`Transport::streams`], remote stores): the read is cut into
    ///   `part_size` segments, each **one request** whose body is cut into chunks as it arrives.
    ///   At least two segments are in flight per stream, so the next request's TTFB overlaps the
    ///   current body; a body that breaks is resumed after its last delivered chunk. Memory is about
    ///   `window` chunks plus one partly filled chunk per segment in flight. A segment holds its
    ///   limiter permit for the whole body (the connection is busy), including while its consumer
    ///   is slow. No hedging and no cache hook on this path.
    /// * Otherwise (local files): every chunk is a normal read (cache hook, admission, retries,
    ///   hedging), up to `window` at once — parallel copies, no request cost.
    pub fn read_stream(
        &self,
        r: Read,
        o: StreamOpts,
    ) -> futures::stream::BoxStream<'static, Result<Chunk, Error>> {
        use futures::StreamExt;
        let chunk = o.chunk.max(1).next_multiple_of(forebay_core::GRANULE) as u64;
        let window = o.window.max(1);
        let Read {
            object,
            range,
            deadline,
        } = r;
        let end_after_error = |s: futures::stream::BoxStream<'static, Result<Chunk, Error>>| {
            s.scan(false, |failed, c| {
                let out = (!*failed).then(|| {
                    *failed = c.is_err();
                    c
                });
                std::future::ready(out)
            })
            .boxed()
        };
        if self.0.transport.streams() {
            self.0.c.requests.fetch_add(1, Ordering::Relaxed);
            let seg = (self.0.cfg.part_size as u64)
                .max(chunk)
                .next_multiple_of(chunk);
            let nseg = (range.end - range.start).div_ceil(seg) as usize;
            let chunks_per_seg = (seg / chunk) as usize;
            let k = window.div_ceil(chunks_per_seg).max(2).min(nseg.max(1));
            let cap = (window / k).max(1);
            let inner = self.0.clone();
            let segs = (range.start..range.end)
                .step_by(seg as usize)
                .map(move |a| (a, (a + seg).min(range.end)));
            let open = move |(a, b): (u64, u64)| {
                let (tx, rx) = futures::channel::mpsc::channel(cap);
                let sink = ChunkSink::new(inner.arena.clone(), chunk as usize, cap, a, b, tx);
                let task = AbortOnDrop(tokio::spawn(stream_segment(
                    inner.clone(),
                    object.clone(),
                    sink,
                    deadline,
                )));
                Segment { _task: task, rx }
            };
            let segs = futures::stream::iter(segs).map(open);
            let chunks = if o.ordered {
                // Up to k-1 segments started ahead of the one being drained.
                segs.map(std::future::ready)
                    .buffered((k - 1).max(1))
                    .flatten()
                    .boxed()
            } else {
                segs.flatten_unordered(k).boxed()
            };
            return end_after_error(chunks);
        }
        let starts = (range.start..range.end).step_by(chunk as usize);
        let s = self.clone();
        let reads = futures::stream::iter(starts).map(move |start| {
            let s = s.clone();
            let mut sub = Read::new(object.clone(), start..(start + chunk).min(range.end));
            sub.deadline = deadline;
            async move { s.read(sub).await.map(|buf| Chunk { offset: start, buf }) }
        });
        let chunks = if o.ordered {
            reads.buffered(window).boxed()
        } else {
            reads.buffer_unordered(window).boxed()
        };
        end_after_error(chunks)
    }

    fn cache_get(&self, r: &Read) -> Option<Buf> {
        let c = self.0.cache.get()?;
        let b = c.get(&r.object, r.range.clone())?;
        self.0.c.cache_hits.fetch_add(1, Ordering::Relaxed);
        self.0.c.requests.fetch_add(1, Ordering::Relaxed);
        Some(b)
    }

    async fn alloc(&self, len: usize) -> Result<BufMut, Error> {
        self.0
            .arena
            .alloc(len)
            .await
            .map_err(|e| Error::new(ErrorKind::Fatal, e.to_string()))
    }

    async fn fetch(&self, r: &Read) -> Result<BufMut, Error> {
        if r.is_empty() {
            // Nothing to transfer (an empty blob, a ragged item with no rows): an empty buffer.
            return self
                .0
                .arena
                .alloc(0)
                .await
                .map_err(|e| Error::new(ErrorKind::Fatal, e.to_string()));
        }
        let t0 = Instant::now();
        self.0.c.requests.fetch_add(1, Ordering::Relaxed);
        let len = r.len();
        let res = if len <= self.0.cfg.part_size {
            // Own task: the transfer must progress even while the caller is not polling (a busy
            // consumer would otherwise stall the socket and inflate TTFB, misleading the limiter).
            // Optionally poll once inline first (see `Config::inline_first`).
            let (inner, obj, start, deadline) =
                (self.0.clone(), r.object.clone(), r.range.start, r.deadline);
            let mut f = Box::pin(fetch_single(inner, obj, start, len, deadline));
            let first = if self.0.cfg.inline_first {
                std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx))).await
            } else {
                Poll::Pending
            };
            match first {
                Poll::Ready(r) => r,
                Poll::Pending => match AbortOnDrop(tokio::spawn(f)).await {
                    Ok(r) => r,
                    Err(e) => Err(Error::new(ErrorKind::Fatal, format!("read task: {e}"))),
                },
            }
        } else {
            // Split into parts; each part runs as its own task so body copies spread over workers.
            let mut buf = self.alloc(len).await?;
            let ps = self.0.cfg.part_size;
            let mut pieces = Vec::with_capacity(len.div_ceil(ps));
            let mut off = 0usize;
            while !buf.is_empty() {
                let n = ps.min(buf.len());
                pieces.push((off, buf.split_to(n)));
                off += n;
            }
            let handles: Vec<_> = pieces
                .into_iter()
                .map(|(off, p)| {
                    let inner = self.0.clone();
                    let obj = r.object.clone();
                    let start = r.range.start + off as u64;
                    let deadline = r.deadline;
                    AbortOnDrop(tokio::spawn(async move {
                        run_part(inner, obj, start, Dst::Buf(p), deadline).await
                    }))
                })
                .collect();
            let mut whole: Option<BufMut> = None;
            let mut err = None;
            for h in handles {
                let r = match h.await {
                    Ok(r) => r,
                    Err(e) => Err(Error::new(ErrorKind::Fatal, format!("part task: {e}"))),
                };
                match r {
                    Ok(p) => match &mut whole {
                        None => whole = Some(p),
                        Some(w) => {
                            if w.unsplit(p).is_err() {
                                err.get_or_insert(Error::new(
                                    ErrorKind::Fatal,
                                    "parts not adjacent",
                                ));
                            }
                        }
                    },
                    Err(e) => {
                        err.get_or_insert(e);
                    }
                }
            }
            match err {
                Some(e) => Err(e),
                None => Ok(whole.expect("at least one part")),
            }
        };
        match &res {
            Ok(_) => {
                self.0.c.bytes.fetch_add(len as u64, Ordering::Relaxed);
                self.0.c.latency_us.record(t0.elapsed().as_micros() as u64);
            }
            Err(_) => {
                self.0.c.failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }
}

/// How [`Scheduler::read_many`] merges `reqs`: ranges of one object at most `gap` bytes apart, up
/// to `max` bytes per merged read. Returns each merged read with the request indices it serves
/// (also used to predict a plan's GETs without reading).
pub fn coalesce(reqs: &[Read], gap: u64, max: usize) -> Vec<(Read, Vec<usize>)> {
    let mut order: Vec<usize> = (0..reqs.len()).collect();
    order.sort_by(|&a, &b| {
        (&reqs[a].object, reqs[a].range.start).cmp(&(&reqs[b].object, reqs[b].range.start))
    });
    let mut groups: Vec<(Read, Vec<usize>)> = Vec::new();
    for i in order {
        let r = &reqs[i];
        if let Some((g, members)) = groups.last_mut()
            && g.object == r.object
            && r.range.start <= g.range.end + gap
            && (r.range.end.max(g.range.end) - g.range.start) as usize <= max
        {
            g.range.end = g.range.end.max(r.range.end);
            g.deadline = match (g.deadline, r.deadline) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            members.push(i);
            continue;
        }
        groups.push((r.clone(), vec![i]));
    }
    groups
}

/// [`coalesce`] for writable reads: a merged read is split into its members, so they must not
/// overlap; groups with overlapping members are read member by member. Members ascend.
pub fn coalesce_disjoint(reqs: &[Read], gap: u64, max: usize) -> Vec<(Read, Vec<usize>)> {
    let mut out = Vec::new();
    for (g, members) in coalesce(reqs, gap, max) {
        let disjoint = members
            .windows(2)
            .all(|w| reqs[w[0]].range.end <= reqs[w[1]].range.start);
        if disjoint {
            out.push((g, members));
        } else {
            out.extend(members.into_iter().map(|i| (reqs[i].clone(), vec![i])));
        }
    }
    out
}

fn reqs_len(r: &Read) -> u64 {
    r.range.end - r.range.start
}

impl<T> Future for AbortOnDrop<T> {
    type Output = Result<T, tokio::task::JoinError>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().0).poll(cx)
    }
}

impl Inner {
    fn jitter(&self) -> f64 {
        let mut s = self.rng.lock().unwrap();
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }

    fn backoff(&self, attempt: u32) -> Duration {
        let cap = self
            .cfg
            .backoff_base
            .saturating_mul(1u32 << attempt.min(16))
            .min(self.cfg.backoff_max);
        cap.mul_f64(0.5 + 0.5 * self.jitter())
    }

    fn take_hedge_token(&self) -> bool {
        let mut t = self.hedge_tokens.lock().unwrap();
        if *t >= 1.0 {
            *t -= 1.0;
            true
        } else {
            false
        }
    }

    fn earn_hedge_token(&self) {
        if let Some(h) = &self.cfg.hedge {
            let mut t = self.hedge_tokens.lock().unwrap();
            *t = (*t + h.max_fraction).min(16.0);
        }
    }
}

/// One attempt of one part through the limiter. Returns the buffer on error for retry.
/// One streamed segment as seen by the consumer: its chunks, and the task producing them (aborted
/// when the consumer drops the stream).
struct Segment {
    _task: AbortOnDrop<()>,
    rx: futures::channel::mpsc::Receiver<Result<Chunk, Error>>,
}

impl futures::Stream for Segment {
    type Item = Result<Chunk, Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.rx).poll_next(cx)
    }
}

/// Fetch one segment as one request (resumed after the last delivered chunk on retryable errors),
/// delivering chunks through `sink`. A final error is passed to the consumer.
async fn stream_segment(
    inner: Arc<Inner>,
    object: Arc<str>,
    mut sink: ChunkSink,
    deadline: Option<Instant>,
) {
    let t_start = Instant::now();
    let (mut transient, mut throttled) = (0u32, 0u32);
    loop {
        let len = (sink.end() - sink.offset()) as usize;
        if len == 0 {
            return;
        }
        let permit = inner.lim.acquire(len, deadline).await;
        inner.c.parts.fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let r = inner.transport.get_stream(object.clone(), sink).await;
        drop(permit);
        let e = match r {
            Ok(done) => {
                inner.lim.on_success(done.ttfb, len);
                inner.c.ttfb_us.record(done.ttfb.as_micros() as u64);
                inner
                    .c
                    .part_latency_us
                    .record(t0.elapsed().as_micros() as u64);
                inner.c.bytes.fetch_add(len as u64, Ordering::Relaxed);
                // A segment is the streamed path's unit of "read" in the stats.
                inner
                    .c
                    .latency_us
                    .record(t_start.elapsed().as_micros() as u64);
                return;
            }
            Err(f) => {
                let f = *f;
                sink = f.sink;
                f.err
            }
        };
        if sink.is_closed() {
            return; // consumer gone
        }
        sink.discard_partial();
        let n = match e.kind {
            ErrorKind::Throttled => {
                inner.c.throttles.fetch_add(1, Ordering::Relaxed);
                inner.lim.on_throttle();
                throttled += 1;
                throttled
            }
            ErrorKind::Transient if transient + 1 < inner.cfg.max_transient_attempts => {
                inner.c.transient_errors.fetch_add(1, Ordering::Relaxed);
                transient += 1;
                transient
            }
            _ => {
                inner.c.failures.fetch_add(1, Ordering::Relaxed);
                sink.fail(e).await;
                return;
            }
        };
        if t_start.elapsed() > inner.cfg.request_timeout {
            inner.c.failures.fetch_add(1, Ordering::Relaxed);
            let msg = format!("gave up after {:?}: {}", inner.cfg.request_timeout, e.msg);
            sink.fail(Error::new(e.kind, msg)).await;
            return;
        }
        inner.c.retries.fetch_add(1, Ordering::Relaxed);
        tokio::time::sleep(inner.backoff(n)).await;
    }
}

/// Where a part lands: an existing buffer, or `n` bytes to allocate once admitted.
enum Dst {
    Buf(BufMut),
    Alloc(usize),
}

impl Dst {
    fn len(&self) -> usize {
        match self {
            Dst::Buf(b) => b.len(),
            Dst::Alloc(n) => *n,
        }
    }
}

/// Admit, then make sure there is a destination. Never holds a permit while waiting for memory:
/// if the arena cannot serve the read right away, the permit goes back while it waits.
async fn admit(
    inner: &Arc<Inner>,
    dst: Dst,
    deadline: Option<Instant>,
) -> Result<(Permit, BufMut), Error> {
    let size = dst.len();
    let permit = inner.lim.acquire(size, deadline).await;
    let n = match dst {
        Dst::Buf(b) => return Ok((permit, b)),
        Dst::Alloc(n) => n,
    };
    let fatal = |e: forebay_core::AllocError| Error::new(ErrorKind::Fatal, e.to_string());
    if let Some(b) = inner.arena.try_alloc(n).map_err(fatal)? {
        return Ok((permit, b));
    }
    drop(permit);
    let b = inner.arena.alloc(n).await.map_err(fatal)?;
    Ok((inner.lim.acquire(size, deadline).await, b))
}

async fn attempt(
    inner: &Arc<Inner>,
    object: &Arc<str>,
    offset: u64,
    dst: Dst,
    deadline: Option<Instant>,
) -> Result<BufMut, (Error, Option<BufMut>)> {
    let size = dst.len();
    let (permit, buf) = admit(inner, dst, deadline).await.map_err(|e| (e, None))?;
    let t0 = Instant::now();
    inner.c.parts.fetch_add(1, Ordering::Relaxed);
    let r = inner.transport.get(object.clone(), offset, buf).await;
    drop(permit);
    match r {
        Ok(f) => {
            inner.lim.on_success(f.ttfb, size);
            inner.c.ttfb_us.record(f.ttfb.as_micros() as u64);
            inner
                .c
                .part_latency_us
                .record(t0.elapsed().as_micros() as u64);
            Ok(f.buf)
        }
        Err(f) => Err((f.err, f.buf)),
    }
}

/// A part (or a whole small read) with retries.
async fn run_part(
    inner: Arc<Inner>,
    object: Arc<str>,
    offset: u64,
    mut dst: Dst,
    deadline: Option<Instant>,
) -> Result<BufMut, Error> {
    let t_start = Instant::now();
    let mut transient = 0u32;
    let mut throttled = 0u32;
    loop {
        let had_buf = matches!(dst, Dst::Buf(_));
        let len = dst.len();
        match attempt(&inner, &object, offset, dst, deadline).await {
            Ok(b) => return Ok(b),
            Err((e, b)) => {
                dst = match b {
                    Some(b) => Dst::Buf(b),
                    // No buffer back. A piece of a multi-part read cannot be re-allocated alone;
                    // a single-part read retries into a fresh allocation. Allocation errors (and
                    // other fatal errors) are final.
                    None if had_buf => {
                        return Err(Error::new(e.kind, format!("{} (buffer lost)", e.msg)));
                    }
                    None if e.kind == ErrorKind::Fatal => return Err(e),
                    None => Dst::Alloc(len),
                };
                let n = match e.kind {
                    ErrorKind::Throttled => {
                        inner.c.throttles.fetch_add(1, Ordering::Relaxed);
                        inner.lim.on_throttle();
                        throttled += 1;
                        throttled
                    }
                    ErrorKind::Transient => {
                        inner.c.transient_errors.fetch_add(1, Ordering::Relaxed);
                        transient += 1;
                        if transient >= inner.cfg.max_transient_attempts {
                            return Err(e);
                        }
                        transient
                    }
                    _ => return Err(e),
                };
                if t_start.elapsed() > inner.cfg.request_timeout {
                    return Err(Error::new(
                        e.kind,
                        format!("gave up after {:?}: {}", inner.cfg.request_timeout, e.msg),
                    ));
                }
                inner.c.retries.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(inner.backoff(n)).await;
            }
        }
    }
}

/// A read that fits in one part: retries, plus a hedged duplicate when it straggles.
async fn fetch_single(
    inner: Arc<Inner>,
    object: Arc<str>,
    offset: u64,
    len: usize,
    deadline: Option<Instant>,
) -> Result<BufMut, Error> {
    let t0 = Instant::now();
    let hedge_cfg = inner.cfg.hedge.clone();
    inner.earn_hedge_token();
    let primary = run_part(
        inner.clone(),
        object.clone(),
        offset,
        Dst::Alloc(len),
        deadline,
    );
    let Some(h) = hedge_cfg else {
        return primary.await;
    };
    if h.deadline_aware && deadline.is_none() {
        // Never hedged (see below): skip the p95 estimate, which clones and sorts recent samples.
        return primary.await;
    }
    let mut primary = std::pin::pin!(primary);
    // Wait for the primary, or until it has run long enough to look like a straggler.
    let threshold = inner.recent.lock().unwrap().p95(len);
    // When to hedge: once the read looks like a straggler (multiplier x recent p95 of its size), and
    // -- deadline-aware -- not before the point where waiting any longer would miss the deadline
    // (deadline - expected time of a fresh request). Reads without a deadline are not hedged: a hedge
    // cancels the loser mid-body, which costs its connection, so hedging without need is not free.
    let hedge_at = threshold.and_then(|p| {
        let straggler = t0 + Duration::from_secs_f64(p * h.multiplier).max(h.min_delay);
        match (h.deadline_aware, deadline) {
            (false, _) => Some(straggler),
            (true, None) => None,
            (true, Some(d)) => {
                Some(straggler.max(d.checked_sub(Duration::from_secs_f64(p)).unwrap_or(d)))
            }
        }
    });
    let res = tokio::select! {
        r = &mut primary => Some(r),
        _ = sleep_until_maybe(hedge_at) => None,
    };
    let res = match res {
        Some(r) => r,
        None => {
            let scratch = if inner.take_hedge_token() {
                inner.arena.try_alloc(len).ok().flatten()
            } else {
                None
            };
            match scratch {
                None => primary.await,
                Some(scratch) => {
                    inner.c.hedges.fetch_add(1, Ordering::Relaxed);
                    let hedge = async {
                        // Hedges bypass the queue: they exist to beat it.
                        inner.lim.force(len);
                        let permit = Permit {
                            lim: inner.lim.clone(),
                            size: len,
                        };
                        let r = inner.transport.get(object.clone(), offset, scratch).await;
                        drop(permit);
                        r
                    };
                    tokio::select! {
                        r = &mut primary => r,
                        r = hedge => match r {
                            Ok(f) => {
                                inner.c.hedge_wins.fetch_add(1, Ordering::Relaxed);
                                Ok(f.buf)
                            }
                            // Hedge failed: keep waiting for the primary.
                            Err(_) => primary.await,
                        },
                    }
                }
            }
        }
    };
    if res.is_ok() {
        inner
            .recent
            .lock()
            .unwrap()
            .record(len, t0.elapsed().as_secs_f64());
    }
    res
}

async fn sleep_until_maybe(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at.into()).await,
        None => std::future::pending::<()>().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn epoch(lim: &Limiter, bytes: usize) {
        for _ in 0..16 {
            lim.on_success(Duration::ZERO, bytes);
        }
    }

    #[test]
    fn unused_probe_is_reverted() {
        let lim = Limiter::new(Config {
            initial_limit: 4,
            ..Default::default()
        });
        lim.st.lock().unwrap().epoch_demand = true;
        epoch(&lim, 1000);
        let l1 = lim.st.lock().unwrap().limit;
        assert!(l1 > 4.0, "demand => probe up ({l1})");
        // Goodput jumps (noise), but nothing ever used the extra slots: the probe must not stick.
        lim.st.lock().unwrap().epoch_demand = true;
        epoch(&lim, 100_000);
        let s = lim.st.lock().unwrap();
        assert_eq!(s.limit, 4.0);
        assert!(!s.probing);
    }

    #[test]
    fn admitted_waiters_are_not_demand() {
        let lim = Arc::new(Limiter::new(Config {
            initial_limit: 4,
            ..Default::default()
        }));
        let mut cx = Context::from_waker(Waker::noop());
        // One admitted-but-not-yet-polled waiter at the end of an epoch.
        let mut a = Box::pin(lim.acquire(10, None));
        let mut s = lim.st.lock().unwrap();
        s.seq += 1;
        let id = (u64::MAX, s.seq);
        s.queue.insert(
            id,
            Waiter {
                size: 10,
                waker: None,
                admitted: true,
            },
        );
        s.inflight += 1;
        s.inflight_bytes += 10;
        drop(s);
        epoch(&lim, 1000);
        assert!(!lim.st.lock().unwrap().epoch_demand);
        lim.st.lock().unwrap().queue.remove(&id);
        let _ = a.as_mut().poll(&mut cx);
    }
}
