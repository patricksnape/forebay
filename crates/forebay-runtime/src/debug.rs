//! Debug switches and test hooks, set explicitly through the API (forebay.debug(...) and
//! forebay._forebay.inject_failures(...) in Python), never from environment variables.
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

static LOG: AtomicBool = AtomicBool::new(false);
static VERIFY: AtomicBool = AtomicBool::new(false);
static NO_SKIP: AtomicBool = AtomicBool::new(false);

/// Feed every packet (no non-reference skipping): to tell a skipping bug from a decode one.
pub fn set_no_skip(on: bool) {
    NO_SKIP.store(on, Relaxed);
}

pub fn no_skip() -> bool {
    NO_SKIP.load(Relaxed)
}

/// Print each skipped / failed item's reason to stderr.
pub fn set_log(on: bool) {
    LOG.store(on, Relaxed);
}

pub fn log_enabled() -> bool {
    LOG.load(Relaxed)
}

/// Check every video clip's frames against a separate decode of each frame (slow; tests only).
pub fn set_verify(on: bool) {
    VERIFY.store(on, Relaxed);
}

pub fn verify_enabled() -> bool {
    VERIFY.load(Relaxed)
}

/// `msg` on stderr when logging is on.
pub fn log(engine: &str, msg: std::fmt::Arguments) {
    if log_enabled() {
        eprintln!("forebay {engine}: {msg}");
    }
}

/// Where a test-injected failure happens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fault {
    /// The row's reads fail (image, video, audio).
    Io,
    /// The row's decode fails (video; patches: the volume's).
    Decode,
}

fn faults() -> &'static Mutex<HashSet<(Fault, u64)>> {
    static F: OnceLock<Mutex<HashSet<(Fault, u64)>>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Test hook: rows whose reads / decodes fail from now on (replaces the previous set).
pub fn inject_failures(io_rows: &[u64], decode_rows: &[u64]) {
    let mut f = faults().lock().unwrap();
    f.clear();
    f.extend(io_rows.iter().map(|&r| (Fault::Io, r)));
    f.extend(decode_rows.iter().map(|&r| (Fault::Decode, r)));
}

/// Whether a test injected `fault` for `row` (cheap when nothing is injected).
pub fn injected(fault: Fault, row: u64) -> bool {
    let f = faults().lock().unwrap();
    !f.is_empty() && f.contains(&(fault, row))
}
