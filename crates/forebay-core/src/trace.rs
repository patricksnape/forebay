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
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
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

/// Start recording spans in memory (at most `max_events`; later ones are counted and dropped),
/// discarding any not yet dumped.
pub fn start(max_events: usize) {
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

fn push_event(e: Event) {
    let mut ev = EVENTS.lock().unwrap();
    if ev.len() < MAX.load(Relaxed) {
        ev.push(e);
    } else {
        DROPPED.fetch_add(1, Relaxed);
    }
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

/// Stop recording, write the recorded spans as Chrome trace JSON to `path` and clear them; returns
/// the span count and the number dropped over the cap.
pub fn dump(path: &std::path::Path) -> std::io::Result<(usize, usize)> {
    stop();
    use std::io::Write;
    let ev = std::mem::take(&mut *EVENTS.lock().unwrap());
    let threads = THREADS.lock().unwrap().clone();
    let pid = std::process::id();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(f, "{{\"displayTimeUnit\":\"ms\",\"traceEvents\":[")?;
    let mut first = true;
    let mut sep = |f: &mut std::io::BufWriter<std::fs::File>| -> std::io::Result<()> {
        if !first {
            f.write_all(b",\n")?;
        }
        first = false;
        Ok(())
    };
    for (t, name) in &threads {
        sep(&mut f)?;
        let name = name.replace(['"', '\\'], "_");
        write!(
            f,
            "{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":{pid},\"tid\":{t},\"args\":{{\"name\":\"{name}\"}}}}"
        )?;
    }
    for e in &ev {
        sep(&mut f)?;
        write!(
            f,
            "{{\"ph\":\"X\",\"name\":\"{}\",\"pid\":{pid},\"tid\":{},\"ts\":{:.3},\"dur\":{:.3}",
            e.name.replace(['"', '\\'], "_"),
            e.tid,
            e.t0 as f64 / 1e3,
            e.t1.saturating_sub(e.t0) as f64 / 1e3
        )?;
        match e.arg {
            Some((k, v)) => write!(f, ",\"args\":{{\"{k}\":{v}}}}}")?,
            None => write!(f, "}}")?,
        }
    }
    writeln!(f, "]}}")?;
    f.flush()?;
    Ok((ev.len(), DROPPED.swap(0, Relaxed)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn records_and_dumps() {
        super::start(1000);
        {
            let _s = super::span(c"test.outer").arg("bytes", 7);
            let _t = super::span(c"test.inner");
        }
        let t = super::now_ns();
        super::record("py.wait", t, t + 1000);
        super::stamp().end("test.stamp");
        let p = std::env::temp_dir().join(format!("forebay-trace-{}.json", std::process::id()));
        assert!(super::dump(&p).unwrap().0 >= 3);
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
