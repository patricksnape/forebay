//! Tracing spans for every stage of forebay (the engines, the planner, the join and the Python per-batch glue),
//! two backends:
//! - NVTX ranges (domain "forebay") when Nsight Systems is attached: `nsys profile -t cuda,nvtx
//!   --sample=process-tree python train.py` shows decode / extra / copy / NVDEC spans beside CUDA calls
//!   and CPU samples. This crate knows no CUDA: the extension hands it the NVTX calls ([`set_nvtx`]);
//! - a built-in recorder, on between [`start`] and [`dump`] (Python: `with forebay.trace(path):`):
//!   spans are kept in memory (up to the given cap) and [`dump`] writes Chrome trace JSON, which
//!   ui.perfetto.dev and chrome://tracing open.
//!
//! Timestamps are CLOCK_MONOTONIC (Python's time.monotonic_ns), so spans from Python join the same
//! timeline via [`record`]. With neither backend active a span is one relaxed load.
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

struct Event {
    name: &'static str,
    tid: u32,
    t0: u64,
    t1: u64,
    arg: Option<(&'static str, u64)>,
}

/// The active backends: NVTX | RECORD.
static STATE: AtomicU8 = AtomicU8::new(0);
const NVTX: u8 = 1;
const RECORD: u8 = 2;
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static THREADS: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());
static DROPPED: AtomicUsize = AtomicUsize::new(0);

/// The NVTX calls a span makes: open a range on this thread, close its innermost one.
#[derive(Clone, Copy)]
pub struct Nvtx {
    pub push: fn(&CStr),
    pub pop: fn(),
}

static NVTX_CALLS: OnceLock<Nvtx> = OnceLock::new();

/// Send every span to NVTX too, through `calls` (the extension sets them once, when a tool collects NVTX ranges;
/// later calls keep the first).
pub fn set_nvtx(calls: Nvtx) {
    NVTX_CALLS.get_or_init(|| calls);
    STATE.fetch_or(NVTX, Relaxed);
}

fn state() -> u8 {
    STATE.load(Relaxed)
}

fn nvtx() -> &'static Nvtx {
    NVTX_CALLS
        .get()
        .expect("NVTX is on only once its calls are set")
}

/// Start recording spans in memory, discarding any not yet dumped. Of more than `max_events`, the first are kept and
/// the rest counted, or with `newest` the older half makes room.
pub fn start(max_events: usize, newest: bool) {
    NEWEST.store(newest, Relaxed);
    MAX.store(max_events, Relaxed);
    EVENTS.lock().unwrap().clear();
    DROPPED.store(0, Relaxed);
    STATE.fetch_or(RECORD, Relaxed);
}

/// Stop recording (spans so far are kept for [`dump`]).
pub fn stop() {
    STATE.fetch_and(!RECORD, Relaxed);
}

/// Now on the clock of Python's `time.monotonic_ns` (Linux: CLOCK_MONOTONIC; Windows: the performance
/// counter), ns: spans recorded from Python and from Rust share it.
pub fn now_ns() -> u64 {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        use windows_sys::Win32::System::Performance::{
            QueryPerformanceCounter, QueryPerformanceFrequency,
        };
        static FREQ: OnceLock<i64> = OnceLock::new();
        let freq = *FREQ.get_or_init(|| {
            let mut f = 0;
            // SAFETY: writes the frequency it is given (never fails on XP and later).
            unsafe { QueryPerformanceFrequency(&mut f) };
            f.max(1)
        });
        let mut t = 0;
        // SAFETY: writes the counter it is given (never fails on XP and later).
        unsafe { QueryPerformanceCounter(&mut t) };
        // (CPython's conversion: ticks x 1e9 / frequency, without overflow)
        (t as i128 * 1_000_000_000 / freq as i128) as u64
    }
    #[cfg(not(windows))]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: clock_gettime writes the timespec it is given.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }
}

/// The calling thread's OS id.
fn os_tid() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: no preconditions.
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: gettid has no preconditions.
        // (the syscall, not glibc's gettid(): that is glibc 2.30+, and wheels target manylinux_2_28)
        (unsafe { libc::syscall(libc::SYS_gettid) }) as u32
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        NEXT.fetch_add(1, Relaxed) as u32
    }
}

fn tid() -> u32 {
    thread_local! {
        static TID: u32 = {
            let t = os_tid();
            let name = std::thread::current().name().unwrap_or("thread").to_string();
            THREADS.lock().unwrap().push((t, name));
            t
        };
    }
    TID.with(|t| *t)
}

static MAX: AtomicUsize = AtomicUsize::new(0);
static NEWEST: AtomicBool = AtomicBool::new(false);

fn push_event(e: Event) {
    let mut ev = EVENTS.lock().unwrap();
    let max = MAX.load(Relaxed);
    if ev.len() >= max {
        if !NEWEST.load(Relaxed) {
            DROPPED.fetch_add(1, Relaxed);
            return;
        }
        ev.drain(..max.div_ceil(2));
    }
    ev.push(e);
}

/// A span: open from [`span`] until dropped (on the thread that opened it).
#[must_use = "a span ends when dropped"]
pub struct Span {
    name: &'static CStr,
    t0: u64,
    st: u8,
    arg: Option<(&'static str, u64)>,
}

/// Open a span named `name` (a stage, `engine.stage`: "image.decode.jpeg", "join.wait", "plan.window.batch", ...).
#[inline]
pub fn span(name: &'static CStr) -> Span {
    let st = state();
    if st & NVTX != 0 {
        (nvtx().push)(name);
    }
    Span {
        name,
        t0: if st & RECORD != 0 { now_ns() } else { 0 },
        st,
        arg: None,
    }
}

impl Span {
    /// Attach one numeric argument (bytes, row, ...) shown with the span in the recorder's trace.
    pub fn arg(mut self, key: &'static str, v: u64) -> Self {
        self.arg = Some((key, v));
        self
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if self.st & NVTX != 0 {
            (nvtx().pop)();
        }
        if self.st & RECORD != 0 {
            push_event(Event {
                name: self.name.to_str().unwrap_or("?"),
                tid: tid(),
                t0: self.t0,
                t1: now_ns(),
                arg: self.arg,
            });
        }
    }
}

/// The start of a span that ends on another thread or after an `await` (an NVTX range closes on the thread that
/// opened it: such a span goes to the recorder only): [`stamp`] now, [`Stamp::end`] when it ends.
#[must_use = "a stamp records its span when ended"]
pub struct Stamp(Option<u64>);

/// Now, when the recorder is on (else one relaxed load and nothing to record).
#[inline]
pub fn stamp() -> Stamp {
    Stamp((state() & RECORD != 0).then(now_ns))
}

impl Stamp {
    /// Record the span `name` from the stamp to now, on this thread.
    #[inline]
    pub fn end(self, name: &'static str) {
        if let Some(t0) = self.0 {
            push_event(Event {
                name,
                tid: tid(),
                t0,
                t1: now_ns(),
                arg: None,
            });
        }
    }
}

/// Record a finished span from outside the engine (Python's consumer wait, ...) on this thread.
pub fn record(name: &str, t0_ns: u64, t1_ns: u64) {
    if state() & RECORD == 0 {
        return;
    }
    // Names from Python are few and fixed: intern them for the process.
    static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let name = {
        let mut n = NAMES.lock().unwrap();
        match n.iter().find(|s| **s == name) {
            Some(s) => *s,
            None => {
                let s: &'static str = Box::leak(name.to_string().into_boxed_str());
                n.push(s);
                s
            }
        }
    };
    push_event(Event {
        name,
        tid: tid(),
        t0: t0_ns,
        t1: t1_ns,
        arg: None,
    });
}

/// Write `events` as Chrome trace events, separated by commas, with the names of their threads. `pid` is a JSON value;
/// `shift_ns` is added to every time.
fn write_events(
    f: &mut impl std::io::Write,
    events: &[&Event],
    pid: &str,
    shift_ns: i64,
) -> std::io::Result<()> {
    let clean = |s: &str| s.replace(['"', '\\'], "_");
    let used: std::collections::HashSet<u32> = events.iter().map(|e| e.tid).collect();
    let mut sep = "";
    for (t, name) in THREADS.lock().unwrap().iter() {
        if used.contains(t) {
            let name = clean(name);
            write!(
                f,
                "{sep}{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":{pid},\"tid\":{t},\"args\":{{\"name\":\"{name}\"}}}}"
            )?;
            sep = ",\n";
        }
    }
    for e in events {
        // (whole and thousandths apart: an f64 of us since 1970 has no thousandths)
        let t0 = e.t0 as i64 + shift_ns;
        write!(
            f,
            "{sep}{{\"ph\":\"X\",\"name\":\"{}\",\"pid\":{pid},\"tid\":{},\"ts\":{}.{:03},\"dur\":{:.3}",
            clean(e.name),
            e.tid,
            t0.div_euclid(1000),
            t0.rem_euclid(1000),
            e.t1.saturating_sub(e.t0) as f64 / 1e3
        )?;
        match e.arg {
            Some((k, v)) => write!(f, ",\"args\":{{\"{k}\":{v}}}}}")?,
            None => write!(f, "}}")?,
        }
        sep = ",\n";
    }
    Ok(())
}

/// Stop recording and write the recorded spans as Chrome trace JSON to `path` (`None`: nowhere) and clear them;
/// returns the span count and the number dropped over the cap.
pub fn dump(path: Option<&std::path::Path>) -> std::io::Result<(usize, usize)> {
    use std::io::Write;
    stop();
    let ev = std::mem::take(&mut *EVENTS.lock().unwrap());
    if let Some(path) = path {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        write!(f, "{{\"displayTimeUnit\":\"ms\",\"traceEvents\":[")?;
        let all: Vec<&Event> = ev.iter().collect();
        write_events(&mut f, &all, &std::process::id().to_string(), 0)?;
        writeln!(f, "]}}")?;
        f.flush()?;
    }
    Ok((ev.len(), DROPPED.swap(0, Relaxed)))
}

/// The spans recorded so far that overlap `from_ns..to_ns`, as Chrome trace events separated by commas, for another
/// profiler's trace: `pid` and `shift_ns` as in [`write_events`]. Recording goes on.
pub fn events_between(from_ns: u64, to_ns: u64, pid: &str, shift_ns: i64) -> (Vec<u8>, usize) {
    let ev = EVENTS.lock().unwrap();
    let within: Vec<&Event> = ev
        .iter()
        .filter(|e| e.t1 >= from_ns && e.t0 <= to_ns)
        .collect();
    let mut out = Vec::with_capacity(within.len() * 120);
    write_events(&mut out, &within, pid, shift_ns).expect("writing to memory");
    (out, within.len())
}

#[cfg(test)]
mod tests {
    #[test]
    fn records_and_dumps() {
        super::start(1000, false);
        {
            let _s = super::span(c"test.outer").arg("bytes", 7);
            let _t = super::span(c"test.inner");
        }
        let t = super::now_ns();
        super::record("py.wait", t, t + 1000);
        super::stamp().end("test.stamp");
        let p = std::env::temp_dir().join(format!("forebay-trace-{}.json", std::process::id()));
        let (part, n) = super::events_between(t, t + 1000, "\"fb\"", 1_000_000);
        let part = String::from_utf8(part).unwrap();
        let ts = t + 1_000_000;
        assert!(n >= 1 && part.contains(&format!("\"ts\":{}.{:03}", ts / 1000, ts % 1000)));
        assert!(part.contains("\"pid\":\"fb\"") && part.contains("thread_name"));
        assert!(super::dump(Some(&p)).unwrap().0 >= 3);
        super::start(4, true);
        for i in 0..6 {
            super::record("n", i, i + 1);
        }
        let (newest, _) = super::events_between(5, 6, "1", 0);
        assert!(String::from_utf8(newest).unwrap().contains("0.005"));
        assert!(super::dump(None).unwrap().0 <= 4);
        assert_eq!(super::state() & super::RECORD, 0);
        let s = std::fs::read_to_string(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert!(s.contains("\"test.outer\"") && s.contains("\"bytes\":7") && s.contains("py.wait"));
        assert!(s.contains("\"test.stamp\""));
        assert!(s.starts_with("{\"displayTimeUnit\""));
    }

    #[test]
    fn nvtx_ranges_pair_on_the_thread_that_opened_them() {
        use std::cell::Cell;
        thread_local! {
            // (per thread: the other tests' spans, on their own threads, push and pop too)
            static OPEN: Cell<isize> = const { Cell::new(0) };
        }
        super::set_nvtx(super::Nvtx {
            push: |_| OPEN.with(|o| o.set(o.get() + 1)),
            pop: || OPEN.with(|o| o.set(o.get() - 1)),
        });
        {
            let _s = super::span(c"test.nvtx");
            assert_eq!(OPEN.with(Cell::get), 1);
            // (a stamp is the recorder's only)
            super::stamp().end("test.nvtx.stamp");
            assert_eq!(OPEN.with(Cell::get), 1);
        }
        assert_eq!(OPEN.with(Cell::get), 0);
    }
}
