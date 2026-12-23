//! Why samples failed: the record an engine keeps of each sample it could not read or decode, for error messages and
//! `pipe.failed_samples()`.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use forebay_core::logger::Throttle;

/// Failures kept per log: the newest.
const KEPT: usize = 1024;

/// Where a sample failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Its bytes could not be read.
    Read,
    /// Its bytes were read, and are not what the source decodes.
    Decode,
}

impl Stage {
    /// The value of `forebay.errors.Stage`.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Read => "read",
            Stage::Decode => "decode",
        }
    }
}

/// Why one sample failed, before its slot is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Why {
    pub stage: Stage,
    pub reason: String,
    /// Not the sample's fault (the store is down, a file changed, an option is too small): the run stops, whatever
    /// its failure budget.
    pub stops: bool,
    /// The read was cut off because the engine is closing: no one is told.
    pub closing: bool,
}

impl From<forebay_io::Error> for Why {
    fn from(e: forebay_io::Error) -> Self {
        match e.kind {
            forebay_io::ErrorKind::Unavailable | forebay_io::ErrorKind::Changed => Why {
                stops: true,
                ..Why::read(e.msg)
            },
            forebay_io::ErrorKind::Cancelled => Why {
                closing: true,
                ..Why::read(e)
            },
            _ => Why::read(e),
        }
    }
}

impl Why {
    pub fn read(e: impl std::fmt::Display) -> Self {
        Why {
            stage: Stage::Read,
            reason: e.to_string(),
            stops: false,
            closing: false,
        }
    }

    pub fn decode(e: impl std::fmt::Display) -> Self {
        Why {
            stage: Stage::Decode,
            reason: e.to_string(),
            stops: false,
            closing: false,
        }
    }

    /// A sample the pipeline's options cannot hold: every use of it would fail, so the run stops.
    pub fn option(e: impl std::fmt::Display) -> Self {
        Why {
            stops: true,
            ..Why::decode(e)
        }
    }
}

impl Why {
    /// The same, with what was being done in front of the reason.
    pub fn within(mut self, what: &str) -> Self {
        self.reason = format!("{what}: {}", self.reason);
        self
    }
}

/// A failed sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// The batch key of the source that failed.
    pub source: Arc<str>,
    pub step: u64,
    pub row: u64,
    pub why: Why,
}

/// A source and its warning.
type SourceWarning = (Arc<str>, Option<String>);

/// The failures of a run, shared by its engines: each records under its own source name.
#[derive(Debug, Clone)]
pub struct FailureLog {
    source: Arc<str>,
    kept: Arc<Mutex<VecDeque<Failure>>>,
    /// The first step with a failure that stops the run, and the reason.
    stop: Arc<Mutex<Option<(u64, String)>>>,
    /// Each source's one warning: None once it is taken.
    warnings: Arc<Mutex<Vec<SourceWarning>>>,
}

impl Default for FailureLog {
    fn default() -> Self {
        FailureLog {
            source: "".into(),
            kept: Arc::default(),
            stop: Arc::default(),
            warnings: Arc::default(),
        }
    }
}

impl FailureLog {
    /// The same log, recording as `source`.
    pub fn named(&self, source: &str) -> Self {
        FailureLog {
            source: source.into(),
            kept: self.kept.clone(),
            stop: self.stop.clone(),
            warnings: self.warnings.clone(),
        }
    }

    /// Record a failed sample, and log it: each at debug, a count with the newest every ten seconds, and one that
    /// will stop the run as a warning. A read cut off by the engine's closing is neither. Engines work ahead, so `step` may not be delivered yet.
    pub fn record(&self, step: u64, row: u64, why: Why) {
        if why.closing {
            return;
        }
        static SUMMARY: Throttle = Throttle::new(10_000);
        let what = format_args!(
            "{:?}, step {step}, row {row}: {} failed: {}",
            &*self.source,
            why.stage.name(),
            why.reason
        );
        if why.stops {
            // (the loop logs the error when it gets to that step; every later read of a store that is down fails too)
            static STOPS: Throttle = Throttle::new(10_000);
            if STOPS.pass().is_some() {
                log::warn!("the run will stop at a failed sample: {what}");
            }
        } else if let Some(n) = SUMMARY.pass() {
            log::info!("{n} samples failed, the newest {what}");
        } else {
            log::debug!("{what}");
        }
        if why.stops {
            let mut out = self.stop.lock().unwrap();
            if out.as_ref().is_none_or(|o| step < o.0) {
                *out = Some((step, why.reason.clone()));
            }
        }
        let mut kept = self.kept.lock().unwrap();
        if kept.len() == KEPT {
            kept.pop_front();
        }
        kept.push_back(Failure {
            source: self.source.clone(),
            step,
            row,
            why,
        });
    }

    /// The first step with a failure that stops the run, and the reason. Engines work ahead, so the step may not be
    /// delivered yet.
    pub fn stop(&self) -> Option<(u64, String)> {
        self.stop.lock().unwrap().clone()
    }

    /// Warn of samples that are delivered, but not as their dataset describes them: the first message of each source
    /// is kept, and its later ones are not made.
    pub fn warn(&self, message: impl FnOnce() -> String) {
        let mut w = self.warnings.lock().unwrap();
        if w.iter().all(|(s, _)| *s != self.source) {
            w.push((self.source.clone(), Some(message())));
        }
    }

    /// The warnings made since the last call, each with its source.
    pub fn take_warnings(&self) -> Vec<(String, String)> {
        let mut w = self.warnings.lock().unwrap();
        w.iter_mut()
            .filter_map(|(s, m)| Some((s.to_string(), m.take()?)))
            .collect()
    }

    /// The failures kept, oldest first.
    pub fn failures(&self) -> Vec<Failure> {
        self.kept.lock().unwrap().iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_source_warns_once() {
        let log = FailureLog::default();
        let (a, b) = (log.named("a"), log.named("b"));
        a.warn(|| "first".into());
        a.warn(|| "second".into());
        assert_eq!(log.take_warnings(), [("a".into(), "first".into())]);
        a.warn(|| "third".into());
        b.warn(|| "other".into());
        assert_eq!(log.take_warnings(), [("b".into(), "other".into())]);
    }

    #[test]
    fn sources_share_a_log_that_keeps_the_newest() {
        let log = FailureLog::default();
        let (image, mask) = (log.named("image"), log.named("mask"));
        image.record(0, 5, Why::read("no such file"));
        mask.record(1, 6, Why::decode("not a PNG"));
        let got = log.failures();
        assert_eq!(got.len(), 2);
        assert_eq!((&*got[0].source, got[0].row), ("image", 5));
        assert_eq!((&*got[1].source, got[1].why.stage), ("mask", Stage::Decode));
        for i in 0..KEPT as u64 {
            image.record(2, i, Why::read("gone"));
        }
        let got = log.failures();
        assert_eq!((got.len(), got[0].step), (KEPT, 2));
    }
    #[test]
    fn a_read_cut_off_by_closing_is_not_a_failed_sample() {
        let log = FailureLog::default();
        let e = forebay_io::Error::new(forebay_io::ErrorKind::Cancelled, "cancelled");
        log.record(0, 1, e.into());
        assert!(log.kept.lock().unwrap().is_empty());
    }
}
