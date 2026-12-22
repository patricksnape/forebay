//! `forebay.log`: the level and sink of the engine's logger (forebay_core::logger), and records from Python code.
use std::sync::Mutex;

use forebay_core::logger::{self, Level, LevelFilter, Record, Sink};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// A record as Python gets it: (time in ns since the epoch, level, target, thread, message).
type RecordT = (u64, &'static str, String, String, String);

fn level_of(name: &str) -> PyResult<Level> {
    match name {
        "error" => Ok(Level::Error),
        "warning" => Ok(Level::Warn),
        "info" => Ok(Level::Info),
        "debug" => Ok(Level::Debug),
        _ => Err(PyValueError::new_err(format!("log level {name:?}"))),
    }
}

fn record(r: &Record) -> RecordT {
    let level = match r.level {
        Level::Error => "error",
        Level::Warn => "warning",
        Level::Info => "info",
        _ => "debug",
    };
    (
        r.time_ns,
        level,
        r.target.clone(),
        r.thread.clone(),
        r.message.clone(),
    )
}

/// Records handed to a Python function, on the logger's thread.
struct PythonSink(Py<PyAny>);

impl Sink for PythonSink {
    fn write(&mut self, r: &Record) {
        Python::attach(|py| {
            if let Err(e) = self.0.call1(py, record(r)) {
                e.write_unraisable(py, Some(self.0.bind(py)));
            }
        });
    }

    fn native(&self) -> bool {
        false
    }
}

/// The crash report: whether it is on, and the log file it goes to (standard error without one).
static CRASH: Mutex<(bool, Option<std::fs::File>)> = Mutex::new((false, None));

fn apply(c: &(bool, Option<std::fs::File>)) {
    #[cfg(unix)]
    let fd = {
        use std::os::fd::AsRawFd;
        c.1.as_ref().map_or(2, |f| f.as_raw_fd())
    };
    #[cfg(not(unix))]
    let fd = 2;
    logger::report_crashes(c.0.then_some(fd));
}

fn use_sink(py: Python, sink: Option<Box<dyn Sink>>, file: Option<std::fs::File>) -> PyResult<()> {
    if logger::writing() {
        return Err(PyRuntimeError::new_err(
            "forebay.log.set_sink cannot be called from a sink",
        ));
    }
    // (detached: the logger's thread may be waiting to run a Python sink)
    py.detach(|| {
        logger::set_sink(sink);
        let mut c = CRASH.lock().unwrap();
        // The report's descriptor moves before the file it named closes.
        let old = std::mem::replace(&mut c.1, file);
        apply(&c);
        drop(old);
    });
    Ok(())
}

/// Write records of `level` ("debug", "info", "warning", "error") and above.
#[pyfunction]
fn log_set_level(level: &str) -> PyResult<()> {
    logger::set_level(level_of(level)?.to_level_filter());
    Ok(())
}

#[pyfunction]
fn log_to_stderr(py: Python) -> PyResult<()> {
    use_sink(py, Some(Box::new(logger::Stderr)), None)
}

/// Append records to the file at `path`.
#[pyfunction]
fn log_to_file(py: Python, path: std::path::PathBuf) -> PyResult<()> {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let crash = f.try_clone()?;
    use_sink(py, Some(Box::new(logger::File(f))), Some(crash))
}

/// Call `sink` with each record's fields, on the logger's thread.
#[pyfunction]
fn log_to_python(py: Python, sink: Py<PyAny>) -> PyResult<()> {
    use_sink(py, Some(Box::new(PythonSink(sink))), None)
}

#[pyfunction]
fn log_to_nothing(py: Python) -> PyResult<()> {
    use_sink(py, None, None)
}

/// Write the recent records when a fatal signal ends the process.
#[pyfunction]
fn log_report_crashes(enabled: bool) {
    let mut c = CRASH.lock().unwrap();
    c.0 = enabled;
    apply(&c);
}

/// Whether a record of `level` is written or kept.
#[pyfunction]
fn log_enabled(level: &str) -> PyResult<bool> {
    Ok(logger::enabled(level_of(level)?))
}

/// Log `message` from Python code. `once`: at debug when the same text was logged before.
#[pyfunction]
#[pyo3(signature = (level, target, message, once=false))]
fn log_message(level: &str, target: &str, message: String, once: bool) -> PyResult<()> {
    let level = level_of(level)?;
    if once {
        logger::once(target, format_args!("{message}"));
    } else {
        log::log!(target: target, level, "{message}");
    }
    Ok(())
}

/// Write every record logged so far.
#[pyfunction]
fn log_flush(py: Python) {
    py.detach(logger::flush);
}

/// The newest records of level info and above, oldest first.
#[pyfunction]
fn log_recent() -> Vec<RecordT> {
    logger::recent().iter().map(record).collect()
}

/// At exit: write what waits. A Python sink cannot run after the interpreter ends, so later records go to standard
/// error.
#[pyfunction]
fn log_at_exit(py: Python) {
    py.detach(|| {
        if !logger::native() {
            logger::set_sink(Some(Box::new(logger::Stderr)));
        } else {
            logger::flush();
        }
    });
}

#[pyfunction]
fn log_before_fork(py: Python) {
    py.detach(logger::before_fork);
}

#[pyfunction]
fn log_after_fork(child: bool) {
    logger::after_fork(child);
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    logger::install();
    // (the level of a new process: what `forebay.log.set_level` changes)
    debug_assert!(log::max_level() >= LevelFilter::Info);
    m.add_function(wrap_pyfunction!(log_set_level, m)?)?;
    m.add_function(wrap_pyfunction!(log_to_stderr, m)?)?;
    m.add_function(wrap_pyfunction!(log_to_file, m)?)?;
    m.add_function(wrap_pyfunction!(log_to_python, m)?)?;
    m.add_function(wrap_pyfunction!(log_to_nothing, m)?)?;
    m.add_function(wrap_pyfunction!(log_report_crashes, m)?)?;
    m.add_function(wrap_pyfunction!(log_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(log_message, m)?)?;
    m.add_function(wrap_pyfunction!(log_flush, m)?)?;
    m.add_function(wrap_pyfunction!(log_recent, m)?)?;
    m.add_function(wrap_pyfunction!(log_at_exit, m)?)?;
    m.add_function(wrap_pyfunction!(log_before_fork, m)?)?;
    m.add_function(wrap_pyfunction!(log_after_fork, m)?)?;
    Ok(())
}
