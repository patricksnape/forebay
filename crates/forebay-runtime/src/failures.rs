//! Why samples failed: the record an engine keeps of each sample it could not read or decode, for error messages and
//! `pipe.failed_samples()`.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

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
    /// The store is down ([`forebay_io::ErrorKind::Unavailable`]): the run stops, whatever its failure budget.
    pub unavailable: bool,
}

impl From<forebay_io::Error> for Why {
    fn from(e: forebay_io::Error) -> Self {
        match e.kind {
            forebay_io::ErrorKind::Unavailable => Why {
                unavailable: true,
                ..Why::read(e.msg)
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
            unavailable: false,
        }
    }

    pub fn decode(e: impl std::fmt::Display) -> Self {
        Why {
            stage: Stage::Decode,
            reason: e.to_string(),
            unavailable: false,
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

/// The failures of a run, shared by its engines: each records under its own source name.
#[derive(Debug, Clone)]
pub struct FailureLog {
    source: Arc<str>,
    kept: Arc<Mutex<VecDeque<Failure>>>,
    /// The first step with a read that a store's outage failed, and the reason.
    outage: Arc<Mutex<Option<(u64, String)>>>,
}

impl Default for FailureLog {
    fn default() -> Self {
        FailureLog {
            source: "".into(),
            kept: Arc::default(),
            outage: Arc::default(),
        }
    }
}

impl FailureLog {
    /// The same log, recording as `source`.
    pub fn named(&self, source: &str) -> Self {
        FailureLog {
            source: source.into(),
            kept: self.kept.clone(),
            outage: self.outage.clone(),
        }
    }

    /// Record a failed sample, and print it when `forebay.debug(log=True)` is on. Engines work ahead, so `step` may
    /// not be delivered yet.
    pub fn record(&self, step: u64, row: u64, why: Why) {
        crate::debug::log(
            &self.source,
            format_args!(
                "step {step}, row {row}: {} failed: {}",
                why.stage.name(),
                why.reason
            ),
        );
        if why.unavailable {
            let mut out = self.outage.lock().unwrap();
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

    /// The first step that a store's outage failed, and the reason. Engines work ahead, so the step may not be
    /// delivered yet.
    pub fn outage(&self) -> Option<(u64, String)> {
        self.outage.lock().unwrap().clone()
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
}
