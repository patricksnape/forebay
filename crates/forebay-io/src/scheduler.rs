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
//! * **Retries** with jittered exponential backoff ([`Retry`]), gentler when throttled (bounded by
//!   [`Retry::timeout`]).
//! * **Hedging.** A read (or a part of a multi-part read) that runs much longer than recent reads of
//!   its size, and whose deadline would be missed, gets a duplicate request into a second buffer;
//!   the first to finish wins and the other is cancelled. A single-part read keeps the winner's
//!   buffer (no copy); a part must land in its piece of the shared destination, so when its hedge
//!   wins the primary is cancelled cooperatively ([`Transport::get_cancellable`]), hands its piece
//!   back and the hedge's bytes are copied in (transports that cannot cancel finish the primary:
//!   correct, no gain). Budgeted to a small fraction of requests.
//! * **Cache hook** consulted before the transport (implementations come in v1).
pub use crate::transport::Chunk;
use crate::transport::{Cancel, ChunkSink, Error, ErrorKind, Transport, cancelled_error};
use forebay_core::logger::Throttle;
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
    /// `read_many`: merge ranges of one object whose gap is at most this many bytes (None: the
    /// transport's, [`Transport::coalesce_gap`])...
    pub coalesce_gap: Option<u64>,
    /// ...as long as the merged read stays at most this large.
    pub max_coalesced: usize,
    pub initial_limit: usize,
    pub min_limit: usize,
    pub max_limit: usize,
    /// Cap on bytes requested but not yet received (~ target bandwidth x RTT).
    pub max_inflight_bytes: usize,
    /// Mean TTFB above `ceiling x baseline + slack` is treated as congestion (server queueing) and
    /// cuts the limit even while goodput still rises. Below it, the limit follows goodput. Transports whose
    /// latency is the transfer itself (local files) follow goodput alone.
    pub latency_ceiling: f64,
    pub latency_slack: Duration,
    /// A probe (limit raised) is kept only if goodput rose by more than this fraction.
    pub probe_gain: f64,
    /// How reads that fail are sent again.
    pub retry: Retry,
    pub hedge: Option<HedgeConfig>,
    /// Poll each single-part read once on the caller's task before spawning it. Reads that complete
    /// immediately (page-cache hits on `FileTransport`, cache-hook hits) then skip a task spawn and
    /// two cross-thread wakeups: 64 KiB page-cache reads, 1 in flight, 2.8 -> 8.7 GB/s. But reads
    /// that complete inline run one after another on the caller's task, so a caller issuing many
    /// reads from one task loses parallel copies (64 KiB x16 in flight: 16 -> 8.7 GB/s). For
    /// sequential readers; off by default.
    pub inline_first: bool,
}

/// How a failing read is sent again: after a wait that doubles each time, with jitter.
#[derive(Debug, Clone, PartialEq)]
pub struct Retry {
    /// A read of a remote store that has failed for this long gives up ([`ErrorKind::Unavailable`]).
    pub timeout: Duration,
    /// The first wait after a failed connection or a server error, and the longest.
    pub first_wait: Duration,
    pub max_wait: Duration,
    /// The same when the store asks for fewer requests (429, 503, SlowDown).
    pub overload_first_wait: Duration,
    pub overload_max_wait: Duration,
}

impl Default for Retry {
    fn default() -> Self {
        Retry {
            timeout: Duration::from_secs(1800),
            first_wait: Duration::from_millis(20),
            max_wait: Duration::from_secs(2),
            overload_first_wait: Duration::from_millis(500),
            overload_max_wait: Duration::from_secs(30),
        }
    }
}

impl Retry {
    /// Attempts of a local read: its errors rarely pass.
    const LOCAL_ATTEMPTS: u32 = 5;
    /// The longest `timeout` of a store that has not answered yet.
    const FIRST_ANSWER: Duration = Duration::from_secs(120);

    /// The wait before attempt `n` (from 1) after an error of `kind`, scaled by `jitter` (0 to 1) to between half
    /// and all of it.
    fn wait(&self, kind: ErrorKind, n: u32, jitter: f64) -> Duration {
        let (first, max) = match kind {
            ErrorKind::Throttled => (self.overload_first_wait, self.overload_max_wait),
            _ => (self.first_wait, self.max_wait),
        };
        let cap = first
            .saturating_mul(1u32 << n.saturating_sub(1).min(16))
            .min(max);
        cap.mul_f64(0.5 + 0.5 * jitter)
    }

    /// `f`, a request to a remote store, sent again until it succeeds, fails for good, or `timeout` has passed since
    /// its first failure.
    #[cfg(feature = "object-store")]
    pub async fn run<T, F, Fut>(&self, f: F) -> Result<T, Error>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = object_store::Result<T>>,
    {
        let mut since = None;
        for n in 1u32.. {
            let e = match f().await {
                Ok(v) => return Ok(v),
                Err(e) => Error::new(crate::transport::classify(&e), e.to_string()),
            };
            if !e.is_retryable() {
                return Err(e);
            }
            let since: Instant = *since.get_or_insert_with(Instant::now);
            let left = self.timeout.saturating_sub(since.elapsed());
            if left.is_zero() {
                return Err(Error::unavailable(n, since, &e));
            }
            failing(&e, n);
            // (requests of different tasks spread by the clock's low digits)
            let jitter = f64::from(since.elapsed().subsec_nanos() % 1000) / 1000.0;
            tokio::time::sleep(self.wait(e.kind, n, jitter).min(left)).await;
        }
        unreachable!("attempts run out")
    }
}

/// Log a request that is sent again after its `n`th failure, `e`: a warning every ten seconds at most, with how many
/// there were.
fn failing(e: &Error, n: u32) {
    static WARNED: Throttle = Throttle::new(10_000);
    if let Some(requests) = WARNED.pass() {
        let what = match e.kind {
            ErrorKind::Throttled => "the store asks for fewer requests",
            _ => "requests to storage fail",
        };
        log::warn!(
            "{what}: {requests} sent again since the last such warning, the newest after {}",
            e.msg
        );
    } else {
        log::debug!("failure {n} of a request, to be sent again: {}", e.msg);
    }
}

impl Error {
    /// The final error of a request that failed `failed` times since `since`, last with `last`.
    fn unavailable(failed: u32, since: Instant, last: &Error) -> Self {
        Error::new(
            ErrorKind::Unavailable,
            format!(
                "the store failed {failed} times in {} ms (forebay.tuning.Retry(timeout_ms=) sets how long): {}",
                since.elapsed().as_millis(),
                last.msg
            ),
        )
    }
}

/// One read's failures so far.
#[derive(Default)]
struct Failing {
    since: Option<Instant>,
    throttled: u32,
    transient: u32,
}

impl Failing {
    /// What follows the failure `e`: the wait before the next attempt, or the final error.
    fn next(&mut self, inner: &Inner, e: Error) -> Result<Duration, Error> {
        let r = &inner.cfg.retry;
        let n = match e.kind {
            ErrorKind::Throttled => {
                inner.c.throttles.fetch_add(1, Ordering::Relaxed);
                inner.lim.on_throttle();
                self.throttled += 1;
                self.throttled
            }
            ErrorKind::Transient => {
                inner.c.transient_errors.fetch_add(1, Ordering::Relaxed);
                self.transient += 1;
                self.transient
            }
            _ => return Err(e),
        };
        let since = *self.since.get_or_insert_with(Instant::now);
        let failed = self.throttled + self.transient;
        if !inner.transport.remote() && self.transient >= Retry::LOCAL_ATTEMPTS {
            return Err(e);
        }
        // (a store that never answered is more likely a wrong address than an outage)
        let limit = match inner.answered.load(Ordering::Relaxed) {
            true => r.timeout,
            false => r.timeout.min(Retry::FIRST_ANSWER),
        };
        let left = limit.saturating_sub(since.elapsed());
        if left.is_zero() {
            return Err(Error::unavailable(failed, since, &e));
        }
        inner.c.retries.fetch_add(1, Ordering::Relaxed);
        failing(&e, failed);
        // The last attempt is at the timeout.
        Ok(r.wait(e.kind, n, inner.jitter()).min(left))
    }

    /// Wait, counted as time the reads waited on a failing store.
    async fn sleep(inner: &Inner, wait: Duration) {
        tokio::time::sleep(wait).await;
        inner
            .c
            .retry_wait_us
            .fetch_add(wait.as_micros() as u64, Ordering::Relaxed);
    }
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

impl Config {
    /// The coalescing gap of reads through `transport`: [`Config::coalesce_gap`], else the
    /// transport's ([`Transport::coalesce_gap`]).
    pub fn gap(&self, transport: &dyn Transport) -> u64 {
        self.coalesce_gap
            .unwrap_or_else(|| transport.coalesce_gap())
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            part_size: 8 << 20,
            coalesce_gap: None,
            max_coalesced: 64 << 20,
            initial_limit: 16,
            min_limit: 2,
            max_limit: 512,
            max_inflight_bytes: 512 << 20,
            latency_ceiling: 8.0,
            latency_slack: Duration::from_millis(5),
            probe_gain: 0.05,
            retry: Retry::default(),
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
    /// Whether a read of `len` bytes could be kept: a streamed read is gathered for `put_owned`
    /// only then.
    fn admits(&self, len: u64) -> bool {
        let _ = len;
        false
    }
    /// [`Cache::put`] of bytes the cache may keep without a copy.
    fn put_owned(&self, object: &str, offset: u64, data: Vec<u8>) {
        self.put(object, offset, &data);
    }
    /// Offer a merged read's whole span, `object[offset..offset + data.len()]`: the cache may keep
    /// the other reads inside it that it expects (the requests themselves are offered with `put`).
    fn offer_span(&self, object: &str, offset: u64, data: &[u8]) {
        let _ = (object, offset, data);
    }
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
    /// Long-term baseline: each finished window's minimum, but rising at most BASE_DRIFT per
    /// window, so a long saturated stretch (every TTFB inflated by our own queueing) cannot pass
    /// itself off as the new normal, while a real change of path latency is followed in ~1 min.
    base_long: f64,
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
    /// Mean part size of recent epochs (EWMA): a workload change (4x either way) restarts the
    /// search from slow start, as does a restart after the limiter sat idle (`idle_since`).
    ref_size: f64,
    idle_since: Option<Instant>,
    /// Times the search restarted (workload change or idle).
    restarts: u64,
}

impl LimState {
    /// Search again from the current limit in slow start (a new workload: the limit learnt for the
    /// last one is a starting point, not an answer).
    fn restart(&mut self, now: Instant) {
        self.slow_start = true;
        self.probing = false;
        self.hold = 0;
        self.prev_goodput = 0.0;
        self.prev_limit = self.limit;
        self.epoch_start = now;
        self.epoch_sum = 0.0;
        self.epoch_n = 0;
        self.epoch_bytes = 0;
        self.restarts += 1;
    }
}

struct Limiter {
    cfg: Config,
    /// The transport's latency carries server queueing ([`Transport::latency_signals_congestion`]): the latency
    /// ceiling applies.
    latency_congestion: bool,
    epoch0: Instant,
    st: Mutex<LimState>,
}

const BASE_WINDOW: Duration = Duration::from_secs(10);
/// Most the long-term TTFB baseline may rise per BASE_WINDOW.
const BASE_DRIFT: f64 = 1.1;
/// No reads in flight or queued for this long: the next reads start a new search.
const IDLE_RESTART: Duration = Duration::from_secs(1);

impl Limiter {
    fn new(cfg: Config, latency_congestion: bool) -> Self {
        let now = Instant::now();
        Limiter {
            latency_congestion,
            st: Mutex::new(LimState {
                limit: cfg.initial_limit as f64,
                inflight: 0,
                inflight_bytes: 0,
                queue: BTreeMap::new(),
                seq: 0,
                base: f64::INFINITY,
                base_cur: f64::INFINITY,
                base_prev: f64::INFINITY,
                base_long: f64::INFINITY,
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
                ref_size: 0.0,
                idle_since: None,
                restarts: 0,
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
        if let Some(t) = s.idle_since
            && s.queue.values().any(|w| !w.admitted)
        {
            s.idle_since = None;
            let now = Instant::now();
            if now.duration_since(t) > IDLE_RESTART {
                s.restart(now);
            }
        }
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

    /// Admit a read of `size` that fits with nobody queued (what [`Limiter::pump`] does for a queue of one).
    fn admit_now(&self, s: &mut LimState, size: usize) {
        if let Some(t) = s.idle_since.take() {
            let now = Instant::now();
            if now.duration_since(t) > IDLE_RESTART {
                s.restart(now);
            }
        }
        s.inflight += 1;
        s.inflight_bytes += size;
        s.epoch_peak = s.epoch_peak.max(s.inflight);
    }

    fn release(&self, size: usize) {
        let mut s = self.st.lock().unwrap();
        s.inflight -= 1;
        s.inflight_bytes -= size;
        self.pump(&mut s);
        if s.inflight == 0 && s.queue.is_empty() && s.idle_since.is_none() {
            s.idle_since = Some(Instant::now());
        }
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
            if s.base_cur.is_finite() {
                s.base_long = if s.base_long.is_finite() {
                    s.base_cur.min(s.base_long * BASE_DRIFT)
                } else {
                    s.base_cur
                };
            }
            s.base_prev = s.base_cur;
            s.base_cur = f64::INFINITY;
            s.window_start = now;
        }
        s.base_cur = s.base_cur.min(t);
        s.base = if s.base_long.is_finite() {
            // Never above the long-term baseline (which rises at most BASE_DRIFT per window).
            s.base_cur.min(s.base_prev).min(s.base_long)
        } else {
            s.base_cur.min(s.base_prev)
        };
        s.epoch_sum += t;
        s.epoch_n += 1;
        s.epoch_bytes += bytes as u64;
        let elapsed = now.duration_since(s.epoch_start).as_secs_f64();
        if s.epoch_n < (s.limit as u32).max(16) || elapsed < 3.0 * s.base {
            return;
        }
        let goodput = s.epoch_bytes as f64 / elapsed.max(1e-6);
        let avg = s.epoch_sum / s.epoch_n as f64;
        let mean_size = s.epoch_bytes as f64 / s.epoch_n as f64;
        let changed =
            s.ref_size > 0.0 && (mean_size > 4.0 * s.ref_size || 4.0 * mean_size < s.ref_size);
        s.ref_size = if s.ref_size == 0.0 || changed {
            mean_size
        } else {
            0.8 * s.ref_size + 0.2 * mean_size
        };
        if changed {
            s.restart(now);
            s.epoch_peak = s.inflight;
            s.epoch_demand = s.queue.values().any(|w| !w.admitted);
            self.pump(&mut s);
            return;
        }
        let (lo, hi) = (self.cfg.min_limit as f64, self.cfg.max_limit as f64);
        if self.latency_congestion
            && avg > self.cfg.latency_ceiling * s.base + self.cfg.latency_slack.as_secs_f64()
        {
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
            None if s.queue.is_empty() && lim.fits(&s, this.size) => {
                // Nobody waits and the read fits: admitted without joining the queue.
                lim.admit_now(&mut s, this.size);
                this.done = true;
                return Poll::Ready(Permit {
                    lim: this.lim.clone(),
                    size: this.size,
                });
            }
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
    /// Time reads spent waiting to be sent again, summed over reads.
    pub retry_wait_us: AtomicU64,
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
    pub retry_wait: Duration,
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
    /// Times the limit search restarted from slow start (workload change, after idling).
    pub limit_restarts: u64,
}

impl std::fmt::Display for StatsSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} reads ({} parts, {:.1} MB), limit {:.0} (in flight {}, queued {}), latency p50 {:.1} / p99 {:.1} ms, ttfb p50 {:.1} / p99 {:.1} ms (base {:.1}), retries {} (throttles {}, transient {}, waited {:.0} ms), failures {}, hedges {} (won {}), coalesced {} (+{:.1} MB over-read), cache hits {}, limit restarts {}",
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
            self.retry_wait.as_secs_f64() * 1e3,
            self.failures,
            self.hedges,
            self.hedge_wins,
            self.coalesced_reads,
            self.overread_bytes as f64 / 1e6,
            self.cache_hits,
            self.limit_restarts,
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
    /// The coalescing gap in effect (`cfg`'s, else the transport's).
    gap: u64,
    transport: Arc<dyn Transport>,
    arena: Arena,
    cache: std::sync::OnceLock<Arc<dyn Cache>>,
    lim: Arc<Limiter>,
    c: Counters,
    recent: Mutex<Recent>,
    hedge_tokens: Mutex<f64>,
    rng: Mutex<u64>,
    /// The transport has answered a read.
    answered: std::sync::atomic::AtomicBool,
}

/// Cheap to clone (shared handle).
#[derive(Clone)]
pub struct Scheduler(Arc<Inner>);

/// A [`Scheduler`] that does not keep it alive (a background task's handle).
#[derive(Clone)]
pub struct WeakScheduler(std::sync::Weak<Inner>);

impl WeakScheduler {
    pub fn upgrade(&self) -> Option<Scheduler> {
        self.0.upgrade().map(Scheduler)
    }
}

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
            lim: Arc::new(Limiter::new(
                cfg.clone(),
                transport.latency_signals_congestion(),
            )),
            gap: cfg.gap(&*transport),
            cfg,
            transport,
            arena,
            cache: std::sync::OnceLock::new(),
            c: Counters::default(),
            recent: Mutex::new(Recent::new()),
            hedge_tokens: Mutex::new(4.0),
            rng: Mutex::new(0x2545f4914f6cdd1d),
            answered: Default::default(),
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

    pub fn downgrade(&self) -> WeakScheduler {
        WeakScheduler(Arc::downgrade(&self.0))
    }

    pub fn config(&self) -> &Config {
        &self.0.cfg
    }

    /// The coalescing gap in effect: the config's, else the transport's.
    pub fn coalesce_gap(&self) -> u64 {
        self.0.gap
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
            retry_wait: us(c.retry_wait_us.load(Ordering::Relaxed)),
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
            limit_restarts: l.restarts,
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
        self.cache_put(&r, &b);
        Ok(b)
    }

    /// Read into a unique, writable buffer (e.g. for in-place bitstream rewriting).
    pub async fn read_mut(&self, r: Read) -> Result<BufMut, Error> {
        if let Some(b) = self.cache_get(&r) {
            return self.unique(b).await;
        }
        let b = self.fetch(&r).await?;
        self.cache_put(&r, &b);
        Ok(b)
    }

    /// `b` as a unique, writable buffer (a copy when it is shared).
    async fn unique(&self, b: Buf) -> Result<BufMut, Error> {
        match b.try_mut() {
            Ok(m) => Ok(m),
            Err(b) => {
                let mut m = self.alloc(b.len()).await?;
                m.copy_from_slice(&b);
                Ok(m)
            }
        }
    }

    /// Offer a merged read's span (its gaps hold other rows the plan may read soon).
    fn offer_span(&self, g: &Read, b: &[u8]) {
        if let Some(c) = self.0.cache.get() {
            c.offer_span(&g.object, g.range.start, b);
        }
    }

    fn cache_put(&self, r: &Read, b: &[u8]) {
        if let Some(c) = self.0.cache.get() {
            c.put(&r.object, r.range.start, b);
        }
    }

    /// Look every request up in the cache: the hits go into `out`, and the misses come back (their
    /// indices and reads), to be coalesced and fetched. Requests are cached one by one, so a
    /// request's cache entry does not depend on what it was merged with.
    fn split_hits<T>(
        &self,
        reqs: &[Read],
        out: &mut [Option<Result<T, Error>>],
        hit: impl Fn(Buf) -> T,
    ) -> (Vec<usize>, Vec<Read>) {
        let (mut idx, mut miss) = (Vec::new(), Vec::new());
        for (i, r) in reqs.iter().enumerate() {
            match self.cache_get(r) {
                Some(b) => out[i] = Some(Ok(hit(b))),
                None => {
                    idx.push(i);
                    miss.push(r.clone());
                }
            }
        }
        (idx, miss)
    }

    /// Read many ranges into unique, writable buffers, merging nearby disjoint ranges of the same
    /// object into one request (see [`coalesce_disjoint`]) whose buffer is split per range without
    /// a copy. Results are in request order.
    pub async fn read_many_mut(&self, all: Vec<Read>) -> Vec<Result<BufMut, Error>> {
        let cfg = &self.0.cfg;
        let mut shared: Vec<Option<Result<Buf, Error>>> = (0..all.len()).map(|_| None).collect();
        let (idx, reqs) = self.split_hits(&all, &mut shared, |b| b);
        let mut out: Vec<Option<Result<BufMut, Error>>> = Vec::with_capacity(all.len());
        for h in shared {
            out.push(match h {
                Some(Ok(b)) => Some(self.unique(b).await),
                _ => None,
            });
        }
        let groups = coalesce_disjoint(&reqs, self.0.gap, cfg.max_coalesced);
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
                let res = s.fetch(&g).await;
                if let Ok(b) = &res {
                    s.offer_span(&g, b);
                }
                (members, base, res)
            }
        });
        for (members, base, res) in futures::future::join_all(futs).await {
            match res {
                Err(e) => {
                    for i in members {
                        out[idx[i]] = Some(Err(e.clone()));
                    }
                }
                Ok(mut buf) => {
                    // Members are disjoint and ascending: peel each off the front (gaps dropped).
                    let mut at = base;
                    for i in members {
                        let r = &reqs[i].range;
                        drop(buf.split_to((r.start - at) as usize));
                        let b = buf.split_to((r.end - r.start) as usize);
                        self.cache_put(&reqs[i], &b);
                        out[idx[i]] = Some(Ok(b));
                        at = r.end;
                    }
                }
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    /// Read many ranges, coalescing nearby ranges of the same object into single reads. Results are
    /// in request order; coalesced results share one allocation.
    pub async fn read_many(&self, all: Vec<Read>) -> Vec<Result<Buf, Error>> {
        let cfg = &self.0.cfg;
        let mut out: Vec<Option<Result<Buf, Error>>> = (0..all.len()).map(|_| None).collect();
        let (idx, reqs) = self.split_hits(&all, &mut out, |b| b);
        let groups = coalesce(&reqs, self.0.gap, cfg.max_coalesced);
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
                let res = s.fetch(&g).await.map(BufMut::freeze);
                if let Ok(b) = &res {
                    s.offer_span(&g, b);
                }
                (members, base, res)
            }
        });
        for (members, base, res) in futures::future::join_all(futs).await {
            for i in members {
                let r = &reqs[i].range;
                out[idx[i]] = Some(match &res {
                    Ok(b) => {
                        let b = b.slice((r.start - base) as usize..(r.end - base) as usize);
                        self.cache_put(&reqs[i], &b);
                        Ok(b)
                    }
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
            // A cached read comes back whole, as chunks of the cached buffer.
            if let Some(b) = self.cache_get(&Read::new(object.clone(), range.clone())) {
                let n = b.len();
                let c = chunk as usize;
                let chunks: Vec<Result<Chunk, Error>> = (0..n)
                    .step_by(c)
                    .map(|a| {
                        Ok(Chunk {
                            offset: range.start + a as u64,
                            buf: b.slice(a..(a + c).min(n)),
                        })
                    })
                    .collect();
                return futures::stream::iter(chunks).boxed();
            }
            self.0.c.requests.fetch_add(1, Ordering::Relaxed);
            // With a cache that could keep it, the chunks are gathered as they come and offered
            // whole at the end.
            let len = range.end - range.start;
            let gather = self
                .0
                .cache
                .get()
                .filter(|c| c.admits(len))
                .cloned()
                .map(|c| (c, Arc::new(Mutex::new((vec![0u8; len as usize], 0usize)))));
            let (gobj, gstart) = (object.clone(), range.start);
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
            let chunks = match gather {
                None => chunks,
                Some((cache, acc)) => chunks
                    .map(move |c| {
                        if let Ok(ch) = &c {
                            let mut g = acc.lock().unwrap();
                            let at = (ch.offset - gstart) as usize;
                            g.0[at..at + ch.buf.len()].copy_from_slice(&ch.buf);
                            g.1 += ch.buf.len();
                            if g.1 == g.0.len() {
                                cache.put_owned(&gobj, gstart, std::mem::take(&mut g.0));
                            }
                        }
                        c
                    })
                    .boxed(),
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

    /// Count a read its caller served from the cache itself (e.g. straight into device memory).
    pub fn count_cache_hit(&self) {
        self.0.c.cache_hits.fetch_add(1, Ordering::Relaxed);
        self.0.c.requests.fetch_add(1, Ordering::Relaxed);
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
                Poll::Ready(r) => (r, Instant::now()),
                Poll::Pending => {
                    let timed = async move {
                        let r = f.await;
                        (r, Instant::now())
                    };
                    match AbortOnDrop(tokio::spawn(timed)).await {
                        Ok(r) => r,
                        Err(e) => (Err(lost("read task", &e)), Instant::now()),
                    }
                }
            }
        } else {
            // Split into parts; each part runs as its own task so body copies spread over workers.
            let buf = self.alloc(len).await?;
            self.fetch_parts(r, buf).await
        };
        self.account(len, t0, res)
    }

    /// Read `r` into `dst`, the caller's buffer of exactly `r.len()` bytes (for instance a slot of an output
    /// batch, so the bytes land where they are used without a second copy). Bypasses the cache. Split into
    /// parts of at most `part_size` like any read; every part has finished, or failed, when this returns.
    pub async fn read_into(&self, r: Read, mut dst: BufMut) -> Result<BufMut, Error> {
        assert_eq!(dst.len(), r.len(), "read_into: destination length");
        let len = r.len();
        if len == 0 {
            self.0.c.requests.fetch_add(1, Ordering::Relaxed);
            return Ok(dst);
        }
        if let Some(b) = self.cache_get(&r) {
            dst.copy_from_slice(&b);
            return Ok(dst);
        }
        let t0 = Instant::now();
        self.0.c.requests.fetch_add(1, Ordering::Relaxed);
        let res = if len <= self.0.cfg.part_size && self.0.cfg.inline_first {
            // One part, polled once here first (`Config::inline_first`): a local read the page cache holds
            // completes without a task of its own; otherwise it gets one, as below.
            let mut f = Box::pin(fetch_part(
                self.0.clone(),
                r.object.clone(),
                r.range.start,
                dst,
                r.deadline,
            ));
            match std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx))).await {
                Poll::Ready(x) => (x, Instant::now()),
                Poll::Pending => {
                    match AbortOnDrop(tokio::spawn(async move { (f.await, Instant::now()) })).await
                    {
                        Ok(x) => x,
                        Err(e) => (Err(lost("part task", &e)), Instant::now()),
                    }
                }
            }
        } else {
            self.fetch_parts(&r, dst).await
        };
        let res = self.account(len, t0, res);
        if let Ok(b) = &res {
            self.cache_put(&r, b);
        }
        res
    }

    /// Fetch `r` into `buf` as parts of at most `part_size`, each on its own task; returns the buffer whole
    /// and when the last part completed.
    async fn fetch_parts(&self, r: &Read, mut buf: BufMut) -> (Result<BufMut, Error>, Instant) {
        let t0 = Instant::now();
        let len = r.len();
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
                    let r = fetch_part(inner, obj, start, p, deadline).await;
                    (r, Instant::now())
                }))
            })
            .collect();
        let mut whole: Option<BufMut> = None;
        let mut err = None;
        let mut done = t0;
        for h in handles {
            let r = match h.await {
                Ok((r, at)) => {
                    done = done.max(at);
                    r
                }
                Err(e) => Err(lost("part task", &e)),
            };
            match r {
                Ok(p) => match &mut whole {
                    None => whole = Some(p),
                    Some(w) => {
                        if w.unsplit(p).is_err() {
                            err.get_or_insert(Error::new(ErrorKind::Fatal, "parts not adjacent"));
                        }
                    }
                },
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
        }
        match err {
            Some(e) => (Err(e), done),
            None => (Ok(whole.expect("at least one part")), done),
        }
    }

    fn account(
        &self,
        len: usize,
        t0: Instant,
        res: (Result<BufMut, Error>, Instant),
    ) -> Result<BufMut, Error> {
        // Latency to when the transfer completed (inside the read's tasks), not to when this
        // caller got round to polling: a busy consumer no longer inflates it.
        let (res, done) = res;
        match &res {
            Ok(_) => {
                self.0.c.bytes.fetch_add(len as u64, Ordering::Relaxed);
                self.0
                    .c
                    .latency_us
                    .record(done.saturating_duration_since(t0).as_micros() as u64);
            }
            Err(_) => {
                self.0.c.failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }
}

/// The error of a read whose task ended without a result: cancelled when the runtime is shutting down, else a panic.
fn lost(what: &str, e: &tokio::task::JoinError) -> Error {
    let kind = match e.is_cancelled() {
        true => ErrorKind::Cancelled,
        false => ErrorKind::Fatal,
    };
    Error::new(kind, format!("{what}: {e}"))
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
    let mut failing = Failing::default();
    loop {
        let from = sink.offset();
        let len = (sink.end() - from) as usize;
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
                inner.answered.store(true, Ordering::Relaxed);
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
        // Chunks that arrived mean the store answers: the clock starts again.
        if sink.offset() > from {
            failing = Failing::default();
        }
        match failing.next(&inner, e) {
            Ok(wait) => Failing::sleep(&inner, wait).await,
            Err(e) => {
                inner.c.failures.fetch_add(1, Ordering::Relaxed);
                sink.fail(e).await;
                return;
            }
        }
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
    cancel: Option<&Cancel>,
) -> Result<BufMut, (Error, Option<BufMut>)> {
    let size = dst.len();
    let (permit, buf) = match (cancel, dst) {
        // A cancellable piece may be cancelled while it still waits for admission.
        (Some(c), Dst::Buf(b)) => {
            tokio::select! {
                p = inner.lim.acquire(size, deadline) => (p, b),
                _ = c.cancelled() => return Err((cancelled_error(), Some(b))),
            }
        }
        (_, dst) => admit(inner, dst, deadline).await.map_err(|e| (e, None))?,
    };
    let t0 = Instant::now();
    inner.c.parts.fetch_add(1, Ordering::Relaxed);
    let r = match cancel {
        Some(c) => {
            inner
                .transport
                .get_cancellable(object.clone(), offset, buf, c.clone())
                .await
        }
        None if inner.cfg.inline_first => {
            inner
                .transport
                .get_inline(object.clone(), offset, buf)
                .await
        }
        None => inner.transport.get(object.clone(), offset, buf).await,
    };
    drop(permit);
    match r {
        Ok(f) => {
            inner.lim.on_success(f.ttfb, size);
            inner.answered.store(true, Ordering::Relaxed);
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
    dst: Dst,
    deadline: Option<Instant>,
) -> Result<BufMut, Error> {
    run_part_c(inner, object, offset, dst, deadline, None)
        .await
        .map_err(|(e, _)| e)
}

/// [`run_part`] that `cancel` may stop: once cancelled it does not retry, and returns the error
/// with its destination (when the transport gave it back).
async fn run_part_c(
    inner: Arc<Inner>,
    object: Arc<str>,
    offset: u64,
    mut dst: Dst,
    deadline: Option<Instant>,
    cancel: Option<Cancel>,
) -> Result<BufMut, (Error, Option<BufMut>)> {
    let mut failing = Failing::default();
    loop {
        let had_buf = matches!(dst, Dst::Buf(_));
        let len = dst.len();
        match attempt(&inner, &object, offset, dst, deadline, cancel.as_ref()).await {
            Ok(b) => return Ok(b),
            Err((e, b)) if cancel.as_ref().is_some_and(|c| c.is_cancelled()) => {
                return Err((e, b));
            }
            Err((e, b)) => {
                dst = match b {
                    Some(b) => Dst::Buf(b),
                    // No buffer back. A piece of a multi-part read cannot be re-allocated alone;
                    // a single-part read retries into a fresh allocation. Allocation errors (and
                    // other fatal errors) are final.
                    None if had_buf => {
                        return Err((Error::new(e.kind, format!("{} (buffer lost)", e.msg)), None));
                    }
                    None if e.kind == ErrorKind::Fatal => return Err((e, None)),
                    None => Dst::Alloc(len),
                };
                match failing.next(&inner, e) {
                    Ok(wait) => Failing::sleep(&inner, wait).await,
                    Err(e) => return Err((e, None)),
                }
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
    if hedge_cfg.is_none()
        || hedge_cfg
            .as_ref()
            .is_some_and(|h| h.deadline_aware && deadline.is_none())
    {
        // Never hedged (see hedge_time): skip the p95 estimate, which clones and sorts samples.
        return primary.await;
    }
    let mut primary = std::pin::pin!(primary);
    // Wait for the primary, or until it has run long enough to look like a straggler.
    let hedge_at = hedge_time(&inner, len, deadline, t0);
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

/// When to hedge a read of `len` bytes started at `t0`: once it looks like a straggler (multiplier x
/// recent p95 of its size), and -- deadline-aware -- not before the point where waiting any longer
/// would miss the deadline (deadline - expected time of a fresh request). Reads without a deadline
/// are not hedged when deadline-aware: a hedge cancels the loser mid-body, which costs its
/// connection, so hedging without need is not free. None: do not hedge (or no history yet).
fn hedge_time(
    inner: &Inner,
    len: usize,
    deadline: Option<Instant>,
    t0: Instant,
) -> Option<Instant> {
    let h = inner.cfg.hedge.as_ref()?;
    if h.deadline_aware && deadline.is_none() {
        return None;
    }
    let p = inner.recent.lock().unwrap().p95(len)?;
    let straggler = t0 + Duration::from_secs_f64(p * h.multiplier).max(h.min_delay);
    match (h.deadline_aware, deadline) {
        (false, _) => Some(straggler),
        (true, None) => None,
        (true, Some(d)) => {
            Some(straggler.max(d.checked_sub(Duration::from_secs_f64(p)).unwrap_or(d)))
        }
    }
}

/// A part of a multi-part read, into its piece of the shared destination: retries, plus a hedged
/// duplicate (into scratch) when it straggles. If the hedge wins, the primary is cancelled, hands
/// its piece back, and the hedge's bytes are copied into it.
async fn fetch_part(
    inner: Arc<Inner>,
    object: Arc<str>,
    offset: u64,
    piece: BufMut,
    deadline: Option<Instant>,
) -> Result<BufMut, Error> {
    let t0 = Instant::now();
    let len = piece.len();
    let record = |inner: &Inner, ok: bool| {
        if ok {
            inner
                .recent
                .lock()
                .unwrap()
                .record(len, t0.elapsed().as_secs_f64());
        }
    };
    let Some(hedge_at) = hedge_time(&inner, len, deadline, t0) else {
        if inner.cfg.hedge.is_some() {
            inner.earn_hedge_token();
        }
        let r = run_part(inner.clone(), object, offset, Dst::Buf(piece), deadline).await;
        record(&inner, r.is_ok());
        return r;
    };
    inner.earn_hedge_token();
    let cancel = Cancel::new();
    let primary = run_part_c(
        inner.clone(),
        object.clone(),
        offset,
        Dst::Buf(piece),
        deadline,
        Some(cancel.clone()),
    );
    let mut primary = std::pin::pin!(primary);
    let early = tokio::select! {
        r = &mut primary => Some(r),
        _ = tokio::time::sleep_until(hedge_at.into()) => None,
    };
    let res = match early {
        Some(r) => r.map_err(|(e, _)| e),
        None => {
            let scratch = if inner.take_hedge_token() {
                inner.arena.try_alloc(len).ok().flatten()
            } else {
                None
            };
            match scratch {
                None => primary.await.map_err(|(e, _)| e),
                Some(scratch) => {
                    inner.c.hedges.fetch_add(1, Ordering::Relaxed);
                    let hedge = async {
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
                        r = &mut primary => r.map_err(|(e, _)| e),
                        h = hedge => match h {
                            Ok(f) => {
                                cancel.cancel();
                                match primary.await {
                                    Ok(b) => Ok(b), // finished before it saw the cancel
                                    Err((_, Some(mut b))) => {
                                        b.copy_from_slice(&f.buf);
                                        inner.c.hedge_wins.fetch_add(1, Ordering::Relaxed);
                                        Ok(b)
                                    }
                                    Err((e, None)) => Err(e),
                                }
                            }
                            Err(_) => primary.await.map_err(|(e, _)| e),
                        },
                    }
                }
            }
        }
    };
    record(&inner, res.is_ok());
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
    fn workload_change_restarts_the_search() {
        let lim = Limiter::new(
            Config {
                initial_limit: 4,
                ..Default::default()
            },
            true,
        );
        {
            let mut s = lim.st.lock().unwrap();
            s.slow_start = false;
        }
        epoch(&lim, 1000);
        epoch(&lim, 1200);
        assert_eq!(lim.st.lock().unwrap().restarts, 0);
        epoch(&lim, 64_000); // 50x larger reads: a new workload
        let s = lim.st.lock().unwrap();
        assert_eq!(s.restarts, 1);
        assert!(s.slow_start && !s.probing && s.hold == 0);
    }

    #[test]
    fn idle_restarts_the_search() {
        let lim = Arc::new(Limiter::new(
            Config {
                initial_limit: 4,
                ..Default::default()
            },
            true,
        ));
        lim.st.lock().unwrap().slow_start = false;
        lim.force(10);
        lim.release(10); // nothing in flight or queued: idle from now
        lim.st.lock().unwrap().idle_since = Some(Instant::now() - Duration::from_secs(5));
        let mut cx = Context::from_waker(Waker::noop());
        let mut a = std::pin::pin!(lim.acquire(10, None));
        assert!(a.as_mut().poll(&mut cx).is_ready());
        let s = lim.st.lock().unwrap();
        assert_eq!(s.restarts, 1);
        assert!(s.slow_start);
    }

    #[test]
    fn latency_cuts_only_where_it_signals_congestion() {
        // A 50 us page-cache hit sets the baseline; then 1 MiB transfers of 30 ms each. Over a store that is
        // queueing (cut by 20% per epoch); over local files it is the transfer itself (no cut).
        let ms = Duration::from_millis;
        let run = |congestion: bool| {
            let lim = Limiter::new(Config::default(), congestion);
            lim.on_success(Duration::from_micros(50), 4096);
            {
                let mut s = lim.st.lock().unwrap();
                s.epoch_start = Instant::now() - ms(500);
            }
            for _ in 0..16 {
                lim.on_success(ms(30), 1 << 20);
            }
            lim.st.lock().unwrap().limit
        };
        assert!(run(true) < 16.0);
        assert!(run(false) >= 16.0);
    }

    #[test]
    fn baseline_rises_slowly_under_saturation() {
        // 10 ms baseline, then every TTFB 100 ms (our own queueing): the baseline may rise 10% per
        // window, not jump to 100 ms after two windows (which hid the congestion before).
        let lim = Limiter::new(Config::default(), true);
        let ms = Duration::from_millis;
        let rotate = |lim: &Limiter| {
            lim.st.lock().unwrap().window_start = Instant::now() - BASE_WINDOW - ms(1);
        };
        lim.on_success(ms(10), 1000);
        rotate(&lim);
        lim.on_success(ms(10), 1000);
        for _ in 0..5 {
            rotate(&lim);
            lim.on_success(ms(100), 1000);
        }
        let b = lim.st.lock().unwrap().base;
        assert!(
            b > 0.0105 && b < 0.010 * BASE_DRIFT.powi(5) + 1e-6,
            "base {b}"
        );
        for _ in 0..40 {
            rotate(&lim);
            lim.on_success(ms(100), 1000);
        }
        // A lasting change is followed eventually.
        let b = lim.st.lock().unwrap().base;
        assert!((b - 0.1).abs() < 1e-6, "base {b}");
    }

    #[test]
    fn unused_probe_is_reverted() {
        let lim = Limiter::new(
            Config {
                initial_limit: 4,
                ..Default::default()
            },
            true,
        );
        lim.st.lock().unwrap().epoch_demand = true;
        epoch(&lim, 1000);
        let l1 = lim.st.lock().unwrap().limit;
        assert!(l1 > 4.0, "demand => probe up ({l1})");
        // Goodput jumps (noise), but nothing ever used the extra slots: the probe must not stick.
        // (3x, not more: a 4x change of read size is a new workload, which restarts the search.)
        lim.st.lock().unwrap().epoch_demand = true;
        epoch(&lim, 3000);
        let s = lim.st.lock().unwrap();
        assert_eq!(s.limit, 4.0);
        assert!(!s.probing);
    }

    #[test]
    fn admitted_waiters_are_not_demand() {
        let lim = Arc::new(Limiter::new(
            Config {
                initial_limit: 4,
                ..Default::default()
            },
            true,
        ));
        let mut cx = Context::from_waker(Waker::noop());
        // One admitted-but-not-yet-polled waiter at the end of an epoch.
        let mut a = std::pin::pin!(lim.acquire(10, None));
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

#[cfg(test)]
mod retry_tests {
    use super::*;

    #[test]
    fn waits_double_to_their_limit_and_are_longer_when_throttled() {
        let r = Retry::default();
        let ms = |kind, n| r.wait(kind, n, 1.0).as_millis();
        assert_eq!(
            [1, 2, 3, 20].map(|n| ms(ErrorKind::Transient, n)),
            [20, 40, 80, 2_000]
        );
        assert_eq!(
            [1, 2, 3, 20].map(|n| ms(ErrorKind::Throttled, n)),
            [500, 1_000, 2_000, 30_000]
        );
        assert_eq!(r.wait(ErrorKind::Transient, 1, 0.0).as_millis(), 10);
    }
}
