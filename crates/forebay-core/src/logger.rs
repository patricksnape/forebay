//! The logger behind the `log` facade that forebay's crates log through.
//!
//! A record below the level costs its call site one relaxed load and a branch. An enabled one is formatted by its
//! caller, queued and written to the [`Sink`] by a thread of its own, so no engine thread waits for a terminal, a file
//! or Python. An error is written before the call that logs it returns, when the sink is native.
//!
//! Records of [`Level::Info`] and above are also kept in memory whatever the sink's level ([`recent`]), for the moments
//! after something went wrong: a fatal signal writes them out ([`report_crashes`]).
//!
//! What each level is for, in code that loops thousands of times a second:
//! - error: the run stops;
//! - warning: the run goes on, and something needs attention;
//! - info: once per pipeline, dataset or device ([`info_once!`](crate::info_once)), never per step or sample;
//! - debug: anything else, up to a record per step or failed sample.
//!
//! An event that can repeat is reported at info or warning through a [`Throttle`].
//!
//! A Rust program that uses the crates directly may install any other `log` logger instead.
use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use log::{Level, LevelFilter};

/// Records waiting for the writer; past it, records below an error are counted and dropped.
const QUEUED: usize = 8192;
/// Records kept for [`recent`].
const KEPT: usize = 512;

/// One log record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// Nanoseconds since the Unix epoch.
    pub time_ns: u64,
    pub level: Level,
    /// The part of forebay that logged it, such as `forebay.io`.
    pub target: String,
    /// The name of the thread that logged it.
    pub thread: String,
    pub message: String,
}

/// Where records go.
pub trait Sink: Send {
    fn write(&mut self, r: &Record);

    /// Whether any thread may write to it at any time. A sink that runs Python is not: a thread that logs may hold
    /// what it needs.
    fn native(&self) -> bool {
        true
    }
}

/// Lines on standard error.
pub struct Stderr;

impl Sink for Stderr {
    fn write(&mut self, r: &Record) {
        // (one write per line, so lines of several processes do not mix)
        let _ = std::io::stderr().write_all(line(r).as_bytes());
    }
}

/// Lines at the end of a file.
pub struct File(pub std::fs::File);

impl Sink for File {
    fn write(&mut self, r: &Record) {
        let _ = self.0.write_all(line(r).as_bytes());
    }
}

struct Queue {
    waiting: VecDeque<Record>,
    dropped: u64,
    recent: VecDeque<Record>,
    /// The writer thread runs.
    writer: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    waiting: VecDeque::new(),
    dropped: 0,
    recent: VecDeque::new(),
    writer: false,
});
static WAKE: Condvar = Condvar::new();
/// The sink. Taken before [`QUEUE`] by whoever writes, so records keep their order.
static OUT: Mutex<Option<Box<dyn Sink>>> = Mutex::new(None);
/// The sink's level, as `LevelFilter as u8`.
static LEVEL: AtomicU8 = AtomicU8::new(LevelFilter::Info as u8);
static NATIVE: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// This thread is writing records: what it logs meanwhile is queued only.
    static WRITING: Cell<bool> = const { Cell::new(false) };
    static FORKING: RefCell<Option<Locks>> = const { RefCell::new(None) };
}

type Locks = (
    MutexGuard<'static, Option<Box<dyn Sink>>>,
    MutexGuard<'static, Queue>,
);

/// (a panic under one of these locks leaves nothing half-done that matters more than the next record)
fn lock<T>(m: &'static Mutex<T>) -> MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Logger;

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        // Other crates' chatter is not forebay's. Symphonia logs an error for every packet or page it cannot
        // parse, and forebay reports the sample that failed.
        m.target().starts_with("forebay")
            || (m.level() <= Level::Warn && !m.target().starts_with("symphonia"))
    }

    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            submit(r.level(), area(r.target()), r.args().to_string());
        }
    }

    fn flush(&self) {
        flush();
    }
}

/// `forebay_io::scheduler` as `forebay.io`: the crate, as users know the parts of forebay.
fn area(target: &str) -> String {
    let krate = target.split("::").next().unwrap_or(target);
    krate.replacen("forebay_", "forebay.", 1)
}

/// Install the logger (info and above on standard error) and log panics through it. Later calls do nothing.
pub fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        *lock(&OUT) = Some(Box::new(Stderr));
        if log::set_logger(&Logger).is_ok() {
            log::set_max_level(LevelFilter::Info);
            std::panic::set_hook(Box::new(log_panic));
        }
    });
}

/// Write records of `level` and above.
pub fn set_level(level: LevelFilter) {
    LEVEL.store(level as u8, Relaxed);
    log::set_max_level(level.max(LevelFilter::Info));
}

/// Write records to `sink` (`None`: nowhere) from now on; those logged before go to the old one.
pub fn set_sink(sink: Option<Box<dyn Sink>>) {
    flush();
    NATIVE.store(sink.as_ref().is_none_or(|s| s.native()), Relaxed);
    let old = std::mem::replace(&mut *lock(&OUT), sink);
    drop(old);
}

/// An info record the first time its text is logged, a debug record after: engines start again every epoch.
/// Used through [`info_once!`](crate::info_once).
pub fn once(target: &str, message: std::fmt::Arguments) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    if !log::log_enabled!(target: target, Level::Info) {
        return;
    }
    let message = message.to_string();
    let first = {
        let mut seen = lock(&SEEN);
        let seen = seen.get_or_insert_with(HashSet::new);
        // (past the cap, a text that is new counts as seen: quiet rather than noisy)
        !seen.contains(&message) && seen.len() < 4096 && seen.insert(message.clone())
    };
    let level = if first { Level::Info } else { Level::Debug };
    log::log!(target: target, level, "{message}");
}

/// Log at info the first time a text is logged, and at debug after that.
#[macro_export]
macro_rules! info_once {
    ($($arg:tt)+) => {
        $crate::logger::once(module_path!(), format_args!($($arg)+))
    };
}

/// Lets an event that repeats through once per period.
pub struct Throttle {
    period_ms: u64,
    /// When the next one may pass, ms on [`crate::trace::now_ns`]'s clock.
    next: AtomicU64,
    held: AtomicU64,
}

impl Throttle {
    pub const fn new(period_ms: u64) -> Self {
        Throttle {
            period_ms,
            next: AtomicU64::new(0),
            held: AtomicU64::new(0),
        }
    }

    /// How many events there were since the last that passed, this one included; `None` when it is held back.
    pub fn pass(&self) -> Option<u64> {
        let held = self.held.fetch_add(1, Relaxed) + 1;
        let now = crate::trace::now_ns() / 1_000_000;
        let next = self.next.load(Relaxed);
        let mine = now >= next
            && self
                .next
                .compare_exchange(next, now + self.period_ms, Relaxed, Relaxed)
                .is_ok();
        mine.then(|| {
            self.held.fetch_sub(held, Relaxed);
            held
        })
    }
}

/// A wait that warns when it takes long: after 30 s, then each time it has doubled.
pub struct Wait {
    /// The first [`check`](Wait::check): a wait that ends before it reads no clock.
    since: Option<Instant>,
    next: Duration,
}

impl Default for Wait {
    fn default() -> Self {
        Wait {
            since: None,
            next: Duration::from_secs(30),
        }
    }
}

impl Wait {
    /// Warn that `what` is still waited for, when it is time to. Call it from the wait's polling loop.
    pub fn check(&mut self, what: impl FnOnce() -> String) {
        let waited = self.since.get_or_insert_with(Instant::now).elapsed();
        if waited >= self.next {
            self.next *= 2;
            log::warn!("waited {} s for {}", waited.as_secs(), what());
        }
    }
}

/// Whether the sink is one any thread may write to ([`Sink::native`]).
pub fn native() -> bool {
    NATIVE.load(Relaxed)
}

/// Whether a record of `level` is written or kept.
pub fn enabled(level: Level) -> bool {
    level <= log::max_level()
}

/// Log a record of `target`, whatever its level.
pub fn submit(level: Level, target: String, message: String) {
    let r = Record {
        time_ns: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64),
        level,
        target,
        thread: std::thread::current()
            .name()
            .unwrap_or_default()
            .to_string(),
        message,
    };
    let written = level as u8 <= LEVEL.load(Relaxed);
    let mut q = lock(&QUEUE);
    if level <= Level::Info {
        CRASH_RING.push(line(&r).as_bytes());
        if q.recent.len() == KEPT {
            q.recent.pop_front();
        }
        q.recent.push_back(r.clone());
    }
    if !written {
        return;
    }
    if q.waiting.len() >= QUEUED && level > Level::Error {
        q.dropped += 1;
        return;
    }
    q.waiting.push_back(r);
    if !q.writer {
        q.writer = std::thread::Builder::new()
            .name("forebay-log".into())
            .spawn(writer)
            .is_ok();
    }
    drop(q);
    WAKE.notify_one();
    if level == Level::Error && native() {
        flush();
    }
}

fn writer() {
    loop {
        let mut q = lock(&QUEUE);
        while q.waiting.is_empty() {
            q = WAKE.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        drop(q);
        flush();
    }
}

/// Whether this thread is inside a sink's `write`, which must not replace the sink.
pub fn writing() -> bool {
    WRITING.get()
}

/// Write every record logged so far. Holding Python's GIL here can deadlock with a sink that runs Python.
pub fn flush() {
    if WRITING.replace(true) {
        return;
    }
    // (cleared on a panic of the sink too)
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            WRITING.set(false);
        }
    }
    let _done = Done;
    let mut out = lock(&OUT);
    let (records, dropped) = {
        let mut q = lock(&QUEUE);
        (
            std::mem::take(&mut q.waiting),
            std::mem::take(&mut q.dropped),
        )
    };
    let Some(sink) = out.as_mut() else { return };
    for r in &records {
        sink.write(r);
    }
    if dropped > 0
        && let Some(last) = records.back()
    {
        sink.write(&Record {
            level: Level::Warn,
            target: "forebay.log".into(),
            message: format!("{dropped} records were dropped: they came faster than the sink took"),
            ..last.clone()
        });
    }
}

/// The newest records of [`Level::Info`] and above, oldest first, whatever the sink's level.
pub fn recent() -> Vec<Record> {
    lock(&QUEUE).recent.iter().cloned().collect()
}

/// Before `fork`: hold the logger's locks, so that the child does not inherit them from another thread.
pub fn before_fork() {
    flush();
    let out = lock(&OUT);
    FORKING.set(Some((out, lock(&QUEUE))));
}

/// After `fork`, in the parent and in the child (which has no writer thread yet).
pub fn after_fork(child: bool) {
    if let Some((_out, mut q)) = FORKING.take()
        && child
    {
        q.writer = false;
        q.waiting.clear();
    }
}

/// `r` as a line of text: UTC time, level, target, process, thread, message.
pub fn line(r: &Record) -> String {
    let (s, ms) = (r.time_ns / 1_000_000_000, r.time_ns / 1_000_000 % 1000);
    let (y, m, d) = civil((s / 86400) as i64);
    let level = match r.level {
        Level::Error => "ERROR",
        Level::Warn => "WARNING",
        Level::Info => "INFO",
        _ => "DEBUG",
    };
    let mut out = String::with_capacity(96 + r.message.len());
    let _ = writeln!(
        out,
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z {level:<7} {} [{}{}{}] {}",
        s / 3600 % 24,
        s / 60 % 60,
        s % 60,
        r.target,
        std::process::id(),
        if r.thread.is_empty() { "" } else { " " },
        r.thread,
        r.message.trim_end(),
    );
    out
}

/// (year, month, day) of a day counted from 1970-01-01 (Howard Hinnant's `civil_from_days`).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The panic hook: an error with the panic's place, and its backtrace the first time that place panics.
fn log_panic(p: &std::panic::PanicHookInfo) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let what = p
        .payload()
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| p.payload().downcast_ref::<&str>().copied())
        .unwrap_or("no message");
    let at = p.location().map_or(String::new(), |l| l.to_string());
    let first = lock(&SEEN)
        .get_or_insert_with(HashSet::new)
        .insert(at.clone());
    let trace = if first {
        format!("\n{}", std::backtrace::Backtrace::force_capture())
    } else {
        String::new()
    };
    let message = format!("panicked at {at}: {what}{trace}");
    if WRITING.get() {
        // A sink panicked: this thread holds the logger's locks.
        let _ = writeln!(std::io::stderr(), "forebay.log: {message}");
        return;
    }
    submit(Level::Error, "forebay.panic".into(), message);
}

/// The text of the newest records, in memory a signal handler can read.
struct Ring {
    bytes: [AtomicU8; Ring::LEN],
    /// Bytes ever pushed.
    end: AtomicUsize,
}

static CRASH_RING: Ring = Ring {
    bytes: [const { AtomicU8::new(0) }; Ring::LEN],
    end: AtomicUsize::new(0),
};

impl Ring {
    const LEN: usize = 1 << 15;

    /// Append `text` (callers hold [`QUEUE`]). Of a long text, its start: a backtrace is in the log already.
    fn push(&self, text: &[u8]) {
        let end = self.end.load(Relaxed);
        let mut n = 0;
        for &b in text.iter().take(1024) {
            self.bytes[(end + n) % Ring::LEN].store(b, Relaxed);
            n += 1;
        }
        if text.len() > 1024 {
            self.bytes[(end + n) % Ring::LEN].store(b'\n', Relaxed);
            n += 1;
        }
        self.end.store(end + n, Relaxed);
    }

    /// Give the whole lines held to `f`, piece by piece. Allocates nothing and takes no lock.
    fn read(&self, mut f: impl FnMut(&[u8])) {
        let end = self.end.load(Relaxed);
        let mut at = end.saturating_sub(Ring::LEN);
        if at > 0 {
            while at < end && self.bytes[at % Ring::LEN].load(Relaxed) != b'\n' {
                at += 1;
            }
            at += 1;
        }
        let mut piece = [0u8; 512];
        while at < end {
            let n = (end - at).min(piece.len());
            for (i, b) in piece[..n].iter_mut().enumerate() {
                *b = self.bytes[(at + i) % Ring::LEN].load(Relaxed);
            }
            f(&piece[..n]);
            at += n;
        }
    }
}

#[cfg(unix)]
mod crash {
    //! The recent records, written when a fatal signal ends the process.
    use std::cell::UnsafeCell;
    use std::mem::MaybeUninit;
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};

    const SIGNALS: [libc::c_int; 5] = [
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGFPE,
        libc::SIGABRT,
    ];

    /// The actions before ours, one per signal.
    struct Before(UnsafeCell<[MaybeUninit<libc::sigaction>; SIGNALS.len()]>);
    // SAFETY: written by `install` alone, under its lock and before the handler that reads it is set.
    unsafe impl Sync for Before {}
    static BEFORE: Before = Before(UnsafeCell::new(
        [const { MaybeUninit::uninit() }; SIGNALS.len()],
    ));
    static ON: AtomicBool = AtomicBool::new(false);
    static FD: AtomicI32 = AtomicI32::new(2);
    static INSTALL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn put(b: &[u8]) {
        // SAFETY: write is async-signal-safe, and reads the slice it is given.
        unsafe { libc::write(FD.load(Relaxed), b.as_ptr().cast(), b.len()) };
    }

    extern "C" fn handler(
        sig: libc::c_int,
        info: *mut libc::siginfo_t,
        _context: *mut libc::c_void,
    ) {
        let i = SIGNALS.iter().position(|&s| s == sig).unwrap_or(0);
        if ON.swap(false, Relaxed) {
            let name: &[u8] = match sig {
                libc::SIGSEGV => b"SIGSEGV",
                libc::SIGBUS => b"SIGBUS",
                libc::SIGILL => b"SIGILL",
                libc::SIGFPE => b"SIGFPE",
                _ => b"SIGABRT",
            };
            put(b"forebay: the process got ");
            put(name);
            put(b". What forebay logged before it (the crash itself may be elsewhere):\n");
            super::CRASH_RING.read(put);
            put(b"forebay: end of the log\n");
        }
        // The action before ours takes over: a core dump, Python's faulthandler.
        // SAFETY: sigaction and raise are async-signal-safe; `install` wrote the action before it set this handler.
        unsafe {
            libc::sigaction(sig, (*BEFORE.0.get())[i].as_ptr(), std::ptr::null_mut());
            // A fault happens again on return; a signal that was sent must be sent again. macOS does not tell the
            // two apart, so there every signal is sent again.
            if cfg!(target_vendor = "apple") || info.is_null() || (*info).si_code <= 0 {
                libc::raise(sig);
            }
        }
    }

    pub fn install(fd: Option<i32>) {
        let _one = INSTALL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fd) = fd else {
            ON.store(false, Relaxed);
            return;
        };
        FD.store(fd, Relaxed);
        if ON.swap(true, Relaxed) {
            return;
        }
        for (i, &sig) in SIGNALS.iter().enumerate() {
            // SAFETY: a zeroed sigaction with its handler, mask and flags set is valid; the old action is written
            // before the new handler can read it.
            unsafe {
                let mut now: libc::sigaction = std::mem::zeroed();
                if libc::sigaction(sig, std::ptr::null(), &mut now) != 0
                    || now.sa_sigaction == handler as *const () as usize
                {
                    continue;
                }
                (*BEFORE.0.get())[i] = MaybeUninit::new(now);
                let mut ours: libc::sigaction = std::mem::zeroed();
                ours.sa_sigaction = handler as *const () as usize;
                ours.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut ours.sa_mask);
                libc::sigaction(sig, &ours, std::ptr::null_mut());
            }
        }
    }
}

/// Write the recent records to file descriptor `fd` when a fatal signal (a segmentation fault, an abort) ends the
/// process, before the action that was set for the signal runs; `None` stops it. Does nothing on Windows.
pub fn report_crashes(fd: Option<i32>) {
    #[cfg(unix)]
    crash::install(fd);
    #[cfg(not(unix))]
    let _ = fd;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct Kept(Arc<Mutex<Vec<Record>>>);

    impl Sink for Kept {
        fn write(&mut self, r: &Record) {
            // (other tests of this process log too, from threads of their own names)
            if r.thread.is_empty() || r.thread.ends_with("recent_keeps_info") {
                self.0.lock().unwrap().push(r.clone());
            }
        }
    }

    /// (one test: the logger is the process's)
    #[test]
    fn records_reach_the_sink_in_order_and_recent_keeps_info() {
        install();
        let got = Arc::new(Mutex::new(Vec::new()));
        set_level(LevelFilter::Debug);
        set_sink(Some(Box::new(Kept(got.clone()))));
        let hs: Vec<_> = (0..4)
            .map(|t| std::thread::spawn(move || (0..200).for_each(|i| log::debug!("{t} {i}"))))
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        log::error!(target: "forebay_io::scheduler", "gave up");
        // An error is written when the call returns.
        let all = got.lock().unwrap().clone();
        let last = all.last().unwrap();
        assert_eq!((&*last.target, &*last.message), ("forebay.io", "gave up"));
        assert_eq!(all.len(), 801);
        for t in 0..4 {
            let of: Vec<_> = all
                .iter()
                .filter_map(|r| r.message.strip_prefix(&format!("{t} ")))
                .map(|i| i.parse::<u32>().unwrap())
                .collect();
            assert!(of.is_sorted(), "thread {t}: {of:?}");
        }

        got.lock().unwrap().clear();
        set_level(LevelFilter::Warn);
        assert!(enabled(Level::Info) && !enabled(Level::Debug));
        log::info!("kept in memory");
        log::warn!(target: "hyper", "another crate's warning");
        log::info!(target: "hyper", "another crate's chatter");
        flush();
        let messages = |r: &[Record]| r.iter().map(|r| r.message.clone()).collect::<Vec<_>>();
        assert_eq!(messages(&got.lock().unwrap()), ["another crate's warning"]);
        let recent = messages(&recent());
        assert!(recent.contains(&"kept in memory".into()));
        assert!(!recent.contains(&"another crate's chatter".into()));

        got.lock().unwrap().clear();
        for _ in 0..2 {
            assert!(crate::caught(|| -> u8 { panic!("index {}", 7) }).is_err());
        }
        let panics = messages(&got.lock().unwrap());
        assert!(panics[0].contains("logger.rs") && panics[0].contains("index 7\n"));
        assert!(!panics[1].contains('\n'), "a place's backtrace comes once");

        let mut ring = Vec::new();
        CRASH_RING.read(|b| ring.extend_from_slice(b));
        assert!(String::from_utf8_lossy(&ring).contains("kept in memory"));

        set_level(LevelFilter::Info);
        got.lock().unwrap().clear();
        for _ in 0..3 {
            info_once!("opened {}", 1);
        }
        flush();
        assert_eq!(messages(&got.lock().unwrap()), ["opened 1"]);
        set_sink(Some(Box::new(Stderr)));
    }

    #[test]
    fn a_throttle_passes_the_first_and_counts_the_rest() {
        let t = Throttle::new(50);
        assert_eq!(t.pass(), Some(1));
        assert_eq!((t.pass(), t.pass()), (None, None));
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(t.pass(), Some(3));
    }

    #[test]
    fn the_ring_keeps_the_newest_whole_lines() {
        let r = Box::new(Ring {
            bytes: [const { AtomicU8::new(0) }; Ring::LEN],
            end: AtomicUsize::new(0),
        });
        for i in 0..5000 {
            r.push(format!("line {i}\n").as_bytes());
        }
        let mut b = Vec::new();
        r.read(|p| b.extend_from_slice(p));
        let text = String::from_utf8(b).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(*lines.last().unwrap(), "line 4999");
        let first: usize = lines[0].strip_prefix("line ").unwrap().parse().unwrap();
        assert_eq!(lines.len(), 5000 - first);
    }

    #[test]
    fn a_line_has_the_utc_time() {
        let r = Record {
            time_ns: 1_798_000_123_456_000_000,
            level: Level::Warn,
            target: "forebay.io".into(),
            thread: "t".into(),
            message: "slow".into(),
        };
        assert_eq!(
            line(&r),
            format!(
                "2026-12-23T04:28:43.456Z WARNING forebay.io [{} t] slow\n",
                std::process::id()
            )
        );
    }
}
