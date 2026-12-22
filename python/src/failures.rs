//! Failed samples and the exceptions they raise, as Python sees them.
use forebay_runtime::failures::FailureLog as Log;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pyo3::create_exception!(
    forebay._forebay,
    StepLost,
    PyRuntimeError,
    "Every sample of a step failed. Args: the message, the step."
);
pyo3::create_exception!(
    forebay._forebay,
    ReadStopped,
    PyRuntimeError,
    "An engine stopped because its reads fail. Args: the message."
);

/// The failures of one run, shared by its lanes (`failure_log=`).
#[pyclass(module = "forebay._forebay", frozen)]
#[derive(Clone, Default)]
pub struct FailureLog(pub(crate) Log);

/// (source, step, row, stage, reason) of a failed sample.
type FailureRow = (String, u64, u64, &'static str, String);

#[pymethods]
impl FailureLog {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// The same log, recording as `source` (a batch key).
    fn named(&self, source: &str) -> Self {
        FailureLog(self.0.named(source))
    }

    /// Record a sample that failed in Python.
    fn record(&self, step: u64, row: u64, reason: &str) {
        self.0
            .record(step, row, forebay_runtime::failures::Why::decode(reason));
    }

    /// (step, reason) of the first step with a failure that stops the run: a store that is down, or a file that
    /// changed since it was indexed.
    fn stop(&self) -> Option<(u64, String)> {
        self.0.stop()
    }

    /// The warnings made since the last call, as (source, message): one per source and run.
    fn take_warnings(&self) -> Vec<(String, String)> {
        self.0.take_warnings()
    }

    /// The newest failures, oldest first. Lanes work ahead: a step may not be delivered yet.
    fn failures(&self) -> Vec<FailureRow> {
        self.0
            .failures()
            .into_iter()
            .map(|f| {
                (
                    f.source.to_string(),
                    f.step,
                    f.row,
                    f.why.stage.name(),
                    f.why.reason,
                )
            })
            .collect()
    }
}

/// The `failure_log=` keyword of a lane's options (a log of its own without one).
pub(crate) fn log_kw(kw: Option<&Bound<'_, PyDict>>) -> PyResult<Log> {
    Ok(
        crate::engine::kwarg(kw, "failure_log", None::<Py<FailureLog>>)?
            .map(|l| l.get().0.clone())
            .unwrap_or_default(),
    )
}

/// An engine's error as the exception its cause calls for: [`StepLost`] for a step whose every sample failed,
/// [`ReadStopped`] when reading failed, else a `RuntimeError`.
pub(crate) fn engine_err(e: impl std::error::Error + 'static) -> PyErr {
    let message = e.to_string();
    let mut at: Option<&(dyn std::error::Error + 'static)> = Some(&e);
    while let Some(x) = at {
        if let Some(forebay_source::Error::Lost { step, .. }) = x.downcast_ref() {
            return StepLost::new_err((message, *step));
        }
        if read_failed(x) {
            return ReadStopped::new_err(message);
        }
        at = x.source();
    }
    PyRuntimeError::new_err(message)
}

/// Whether `e` is an engine's read error.
fn read_failed(e: &(dyn std::error::Error + 'static)) -> bool {
    macro_rules! any {
        ($($c:ident),*) => { $(matches!(e.downcast_ref(), Some($c::Error::Read(_))))||* };
    }
    any!(
        forebay_runtime,
        forebay_image,
        forebay_video,
        forebay_tensor,
        forebay_tokens,
        forebay_audio,
        forebay_boxes
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("StepLost", m.py().get_type::<StepLost>())?;
    m.add("ReadStopped", m.py().get_type::<ReadStopped>())?;
    m.add_class::<FailureLog>()
}
