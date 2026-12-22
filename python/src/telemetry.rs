//! The times a loop keeps about itself: two histograms of fixed size, filled with one call per batch.
use pyo3::prelude::*;

/// Buckets per doubling: each time is kept to within 5%.
const PER_OCTAVE: f64 = 8.0;
const LEAST_S: f64 = 1e-7;
/// From 0.1 us to 30 hours.
const BUCKETS: usize = 40 * PER_OCTAVE as usize;

fn bucket(seconds: f64) -> usize {
    // (a time below the least, or NaN, is a negative or NaN index: 0 as usize)
    (((seconds / LEAST_S).log2() * PER_OCTAVE) as usize).min(BUCKETS - 1)
}

/// How long a loop waited for each batch, and the time from each batch to the next.
#[pyclass]
pub struct LoopTimes {
    waits: [u64; BUCKETS],
    steps: [u64; BUCKETS],
}

#[pymethods]
impl LoopTimes {
    #[new]
    fn new() -> Self {
        LoopTimes {
            waits: [0; BUCKETS],
            steps: [0; BUCKETS],
        }
    }

    /// Count one batch: its wait and its step, in seconds.
    fn add(&mut self, wait_s: f64, step_s: f64) {
        self.waits[bucket(wait_s)] += 1;
        self.steps[bucket(step_s)] += 1;
    }

    /// The counts of the waits and of the steps, per bucket.
    fn counts(&self) -> (Vec<u64>, Vec<u64>) {
        (self.waits.to_vec(), self.steps.to_vec())
    }

    /// The time in seconds a bucket stands for.
    #[staticmethod]
    fn seconds(bucket: usize) -> f64 {
        LEAST_S * ((bucket as f64 + 0.5) / PER_OCTAVE).exp2()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LoopTimes>()
}
