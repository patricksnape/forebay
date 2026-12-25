//! Sets of rows (`forebay_plan::sets`): the plan the image and tensor engines take their steps from.
use std::sync::Arc;

use forebay_plan::sets::{Groups, SetConfig, SetPlan};
use forebay_plan::{Config, PerSample, Plan, Repeats, Sampler};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::{Values, parse_draws, parse_last, parse_shuffle};

/// The steps of a plan whose samples are random rows of a group, for one rank.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct SetPlanner {
    pub(crate) plan: Arc<SetPlan>,
    rank: u64,
}

#[pymethods]
impl SetPlanner {
    /// `rows`: every group's rows, group after group; group `g`'s are `rows[starts[g]..starts[g + 1]]`. `weights`: the
    /// expected uses of each group per epoch.
    #[new]
    #[pyo3(signature = (rows, starts, count, local, max_rows=None, sizes=1, weights=None, seed=0, dp_size=1, dp_rank=0,
        shuffle="global", draws="per-use", last="wrap", replacement=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        rows: Values<u64>,
        starts: Values<u64>,
        count: (u32, u32),
        local: u64,
        max_rows: Option<u64>,
        sizes: u32,
        weights: Option<Values<f64>>,
        seed: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        draws: &str,
        last: &str,
        replacement: bool,
    ) -> PyResult<Self> {
        let groups = Groups {
            rows: rows.0,
            starts: starts.0,
        };
        let n = groups.len() as u64;
        let sound = groups.starts.first() == Some(&0)
            && groups.starts.last() == Some(&(groups.rows.len() as u64))
            && groups.starts.is_sorted();
        if n == 0 || !sound {
            return Err(PyValueError::new_err("sets: groups that cover the rows"));
        }
        if weights.as_ref().is_some_and(|w| w.0.len() as u64 != n) {
            return Err(PyValueError::new_err("sets: a weight per group"));
        }
        let cfg = Config {
            seed,
            global_batch: 1,
            shuffle: parse_shuffle(shuffle, local as usize)?,
            sampler: Sampler::Whole,
            aug_epoch_offset: 0,
            draws: parse_draws(draws)?,
        };
        let sets = SetConfig {
            groups: Arc::new(groups),
            count,
            replacement,
            max_rows,
            local,
            world: dp_size,
            sizes,
            last: parse_last(last)?,
        };
        let plan = py
            .detach(|| {
                let repeats = weights.map_or_else(|| Repeats::once(n), |w| Repeats::weighted(&w.0));
                SetPlan::new(Plan::new(PerSample(n), repeats, cfg), sets)
            })
            .map_err(PyValueError::new_err)?;
        Ok(SetPlanner {
            plan: Arc::new(plan),
            rank: dp_rank,
        })
    }

    /// The groups.
    #[getter]
    fn len(&self) -> usize {
        self.plan.config().groups.len()
    }

    /// The most rows of a step of this rank.
    #[getter]
    fn most_rows(&self) -> u64 {
        self.plan.most_rows()
    }

    /// The first global step of epoch `e`.
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_first_step(e))
    }

    /// Epoch `e`'s samples over every rank.
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_samples(e))
    }

    /// Step `step`: its rows per sample, its output size's index, and this rank's samples and real samples.
    fn step(&self, py: Python<'_>, step: u64) -> (u32, u32, u64, u64) {
        let st = py.detach(|| self.plan.step(step));
        (st.count, st.size, st.samples, st.valid(self.rank))
    }

    /// This rank's real rows in step `step`.
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| {
            let st = self.plan.step(step);
            st.valid(self.rank) * st.count as u64
        })
    }

    /// The epoch of each row's position.
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| positions.iter().map(|&p| self.plan.epoch_of(p)).collect())
    }

    /// None: a step's positions are a running sum, not a function of the position alone.
    #[allow(unused_variables)]
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        None
    }

    /// Every real row of this rank's steps `[start, start + steps)`: step, slot, sample (its place in the step), size,
    /// row, position, epoch, draw.
    #[pyo3(signature = (steps, start=0))]
    fn tables<'py>(&self, py: Python<'py>, steps: u64, start: u64) -> PyResult<Bound<'py, PyDict>> {
        let mut u: [Vec<i64>; 8] = Default::default();
        py.detach(|| {
            for s in start..start + steps {
                let st = self.plan.step(s);
                let real = (st.valid(self.rank) * st.count as u64) as usize;
                let rows = self.plan.rows(&st, self.rank);
                for (i, r) in rows.iter().take(real).enumerate() {
                    for (c, v) in u.iter_mut().zip([
                        s as i64,
                        i as i64,
                        i as i64 / st.count as i64,
                        st.size as i64,
                        r.row as i64,
                        r.position as i64,
                        r.epoch as i64,
                        r.draw as i64,
                    ]) {
                        c.push(v);
                    }
                }
            }
        });
        let out = PyDict::new(py);
        for (k, v) in [
            "step", "slot", "sample", "size", "row", "position", "epoch", "draw",
        ]
        .into_iter()
        .zip(u)
        {
            out.set_item(k, v)?;
        }
        Ok(out)
    }
}

impl SetPlanner {
    /// The slot counts a rank's steps have, each once.
    pub(crate) fn slot_counts(&self) -> Vec<usize> {
        let mut n = self.plan.slot_counts();
        n.sort_unstable();
        n.dedup();
        n
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SetPlanner>()
}
