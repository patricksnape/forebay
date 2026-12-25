//! The media plan (joint image and clip batches, `forebay_plan::media`): planned and previewed from the manifest's
//! sizes and frame counts, and the feeds that drive the image and video engines from its steps.
use std::sync::Arc;

use forebay_plan::media::{Key, MediaConfig, MediaPlan, Medium};
use forebay_runtime::group::RowSelection;
use forebay_runtime::rows::RowUse;
use forebay_source::{Feed, Group, ReadyFeed};
use forebay_video::video::ClipFeed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::{Values, parse_draws, parse_last, parse_shuffle};

/// A media plan over a dataset's rows: each row's size and frame count and its expected uses per epoch.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct MediaPlanner {
    pub(crate) plan: Arc<MediaPlan>,
}

#[pymethods]
impl MediaPlanner {
    #[new]
    #[pyo3(signature = (heights, widths, frames, weights, tiers, buckets, batch, global_batch, world=1, seed=0,
        shuffle="global", draws="per-use", last="wrap", assigned=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        heights: Values<u32>,
        widths: Values<u32>,
        frames: Values<u32>,
        weights: Values<f64>,
        tiers: Vec<u32>,
        buckets: Vec<(u32, u32)>,
        batch: Vec<(u32, u32, u32)>,
        global_batch: u64,
        world: u64,
        seed: u64,
        shuffle: &str,
        draws: &str,
        last: &str,
        assigned: Option<Vec<u32>>,
    ) -> PyResult<Self> {
        if heights.0.len() != widths.0.len() {
            return Err(PyValueError::new_err(
                "media plan: a height and a width per row",
            ));
        }
        let cfg = MediaConfig {
            sizes: heights.0.into_iter().zip(widths.0).collect(),
            frames: frames.0,
            weights: weights.0,
            tiers,
            buckets,
            assigned,
            batch: batch
                .into_iter()
                .map(|(frames, bucket, n)| (Key { frames, bucket }, n))
                .collect(),
            last: parse_last(last)?,
            world,
            seed,
            shuffle: parse_shuffle(shuffle, (global_batch / world.max(1)) as usize)?,
            draws: parse_draws(draws)?,
            global_batch,
        };
        let plan = py
            .detach(|| MediaPlan::new(cfg))
            .map_err(PyValueError::new_err)?;
        Ok(MediaPlanner {
            plan: Arc::new(plan),
        })
    }

    /// The first global step of epoch `e`.
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_first_step(e))
    }

    /// Epoch `e`'s steps.
    fn epoch_steps(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_steps(e))
    }

    /// Epoch `e`'s samples.
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_samples(e))
    }

    /// Per row: its key's frames (0: never used) and bucket.
    fn keys(&self) -> (Vec<u32>, Vec<u32>) {
        let n = self.plan.config().sizes.len() as u64;
        (0..n)
            .map(|r| match self.plan.key(r) {
                Some(k) => (k.frames, k.bucket),
                None => (0, 0),
            })
            .unzip()
    }

    /// Every key a used row has: (frames, bucket, batch size per rank), in key order.
    fn used_keys(&self) -> Vec<(u32, u32, usize)> {
        self.plan
            .used_keys()
            .into_iter()
            .map(|(k, n)| (k.frames, k.bucket, n))
            .collect()
    }

    /// The rows of epoch `e` in stream order (each use once).
    fn order(&self, py: Python<'_>, e: u32) -> Vec<u64> {
        py.detach(|| {
            let first = self.plan.epoch_first_position(e);
            (first..first + self.stream_len(e))
                .map(|p| self.plan.sample(p).0)
                .collect()
        })
    }

    /// The medium (0 image, 1 clip) of each global step in `[start, start + steps)`.
    #[pyo3(signature = (steps, start=0))]
    fn media(&self, py: Python<'_>, steps: u64, start: u64) -> Vec<u8> {
        py.detach(|| {
            (start..start + steps)
                .map(|s| self.plan.medium(s) as u8)
                .collect()
        })
    }

    /// Rank `rank`'s batch of global step `s`: its medium (0 image, 1 clip), frames, which slots are real, and the
    /// weight of each real slot (one over the step's real samples over every rank).
    fn rank_step(
        &self,
        py: Python<'_>,
        s: u64,
        rank: usize,
    ) -> PyResult<(u8, u32, Vec<bool>, f64)> {
        let (_, st) = py.detach(|| self.plan.step(s));
        let rb = st
            .ranks
            .get(rank)
            .ok_or_else(|| PyValueError::new_err(format!("media plan: no rank {rank}")))?;
        Ok((
            st.medium as u8,
            rb.key.frames,
            rb.slots.iter().map(|x| x.real).collect(),
            1.0 / st.real().max(1) as f64,
        ))
    }

    /// The epoch of each stream position.
    fn epochs(&self, py: Python<'_>, positions: Values<u64>) -> Vec<u32> {
        py.detach(|| positions.0.iter().map(|&p| self.plan.epoch_of(p)).collect())
    }

    /// Every slot of global steps `[start, start + steps)`, every rank's: step, epoch (the step's), sample_epoch
    /// (the sample's own), rank, slot, medium, bucket, height, width, frames (the key's), cost (frames x height x
    /// width), row, position (its use), draw (its draw key: the seed and the use), real (not a filler) and weight
    /// (one over the step's real samples; 0 for a filler).
    #[pyo3(signature = (steps, start=0))]
    fn tables<'py>(&self, py: Python<'py>, steps: u64, start: u64) -> PyResult<Bound<'py, PyDict>> {
        let mut u: [Vec<u64>; 13] = Default::default();
        let (mut real, mut weight) = (Vec::new(), Vec::new());
        py.detach(|| {
            let cfg = self.plan.config();
            for t in start..start + steps {
                let (e, st) = self.plan.step(t);
                let n = st.real().max(1) as f64;
                for (r, rb) in st.ranks.iter().enumerate() {
                    let (h, w) = cfg.buckets[rb.key.bucket as usize];
                    for (k, sl) in rb.slots.iter().enumerate() {
                        let it = self.plan.item(sl.position);
                        for (c, v) in u.iter_mut().zip([
                            t,
                            e as u64,
                            it.epoch as u64,
                            r as u64,
                            k as u64,
                            st.medium as u64,
                            rb.key.bucket as u64,
                            h as u64,
                            w as u64,
                            rb.key.frames as u64,
                            it.unit,
                            sl.position,
                            it.draw,
                        ]) {
                            c.push(v);
                        }
                        real.push(sl.real);
                        weight.push(if sl.real { 1.0 / n } else { 0.0 });
                    }
                }
            }
        });
        let out = PyDict::new(py);
        let [
            step,
            epoch,
            sample_epoch,
            rank,
            slot,
            medium,
            bucket,
            height,
            width,
            frames,
            row,
            position,
            draw,
        ] = u;
        let cost: Vec<u64> = frames
            .iter()
            .zip(&height)
            .zip(&width)
            .map(|((f, h), w)| f * h * w)
            .collect();
        for (k, v) in [
            ("step", step),
            ("epoch", epoch),
            ("sample_epoch", sample_epoch),
            ("rank", rank),
            ("slot", slot),
            ("medium", medium),
            ("bucket", bucket),
            ("height", height),
            ("width", width),
            ("frames", frames),
            ("cost", cost),
            ("row", row),
            ("position", position),
            ("draw", draw),
        ] {
            out.set_item(k, v)?;
        }
        out.set_item("real", real)?;
        out.set_item("weight", weight)?;
        Ok(out)
    }
}

impl MediaPlanner {
    /// Epoch `e`'s own stream length (every sample it plans, whatever `Last`).
    fn stream_len(&self, e: u32) -> u64 {
        self.plan.epoch_first_position(e + 1) - self.plan.epoch_first_position(e)
    }
}

/// One rank's steps of one medium of a media plan (or of both), from a global step: what an engine fed by the plan
/// reads. Each engine numbers its own steps (`local`, from the count of its steps before the start: the global step
/// for an engine of both media); a batch's stream index is `local * batch + slot`, `batch` the largest batch size of
/// its keys.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct MediaFeed {
    plan: Arc<MediaPlan>,
    /// The medium whose steps the engine takes (None: every step).
    medium: Option<Medium>,
    rank: u64,
    start: u64,
    /// Per key of the medium, in key order: its index in the engine's buckets.
    index: Vec<(Key, u32)>,
    batch: u64,
}

#[pymethods]
impl MediaFeed {
    /// The steps of `medium` (0 image, 1 clip; None: every step) for `rank` from global step `start`. The engine's
    /// buckets are its media's used keys in key order.
    #[new]
    #[pyo3(signature = (planner, medium, rank, start))]
    fn new(planner: &MediaPlanner, medium: Option<u8>, rank: u64, start: u64) -> PyResult<Self> {
        let medium = match medium {
            None => None,
            Some(0) => Some(Medium::Image),
            Some(1) => Some(Medium::Clip),
            _ => {
                return Err(PyValueError::new_err(
                    "medium: 0 (image), 1 (clip) or None (both)",
                ));
            }
        };
        let keys: Vec<(Key, usize)> = planner
            .plan
            .used_keys()
            .into_iter()
            .filter(|(k, _)| medium.is_none_or(|m| k.medium() == m))
            .collect();
        let batch = keys.iter().map(|(_, n)| *n as u64).max().unwrap_or(1);
        Ok(MediaFeed {
            plan: planner.plan.clone(),
            medium,
            rank,
            start,
            index: keys
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (*k, i as u32))
                .collect(),
            batch,
        })
    }

    /// The engine's first step: its steps before the start.
    fn local_start(&self, py: Python<'_>) -> u64 {
        py.detach(|| self.first_local())
    }
}

impl MediaFeed {
    /// The engine's first step: its steps before the start.
    pub(crate) fn first_step(&self) -> u64 {
        self.first_local()
    }

    fn first_local(&self) -> u64 {
        match self.medium {
            None => self.start,
            Some(m) => (0..self.start)
                .filter(|&s| self.plan.medium(s) == m)
                .count() as u64,
        }
    }

    fn bucket(&self, k: Key) -> u32 {
        self.index
            .iter()
            .find(|(x, _)| *x == k)
            .map_or(0, |(_, i)| *i)
    }

    /// This rank's batches of the medium, in step order: (local step, bucket, slots' positions).
    fn batches(&self) -> impl Iterator<Item = (u64, u32, Vec<u64>)> + Send + use<> {
        let (plan, medium, rank) = (self.plan.clone(), self.medium, self.rank as usize);
        let index = self.index.clone();
        let mut local = self.first_local();
        (self.start..).filter_map(move |s| {
            if medium.is_some_and(|m| plan.medium(s) != m) {
                return None;
            }
            let (_, st) = plan.step(s);
            let rb = &st.ranks[rank];
            let bucket = index
                .iter()
                .find(|(x, _)| *x == rb.key)
                .map_or(0, |(_, i)| *i);
            let out = (local, bucket, rb.slots.iter().map(|x| x.position).collect());
            local += 1;
            Some(out)
        })
    }

    /// The image or tensor engine's groups.
    pub(crate) fn row_groups(&self) -> MediaRowGroups {
        MediaRowGroups {
            plan: self.plan.clone(),
            rank: self.rank,
            batches: Box::new(self.batches()),
        }
    }

    /// The video engine's clips, slot by slot.
    pub(crate) fn clips(&self) -> ClipFeed {
        let (plan, b) = (self.plan.clone(), self.batch);
        Box::new(self.batches().flat_map(move |(local, bucket, ps)| {
            let plan = plan.clone();
            ps.into_iter()
                .enumerate()
                .map(move |(i, p)| (local * b + i as u64, plan.item(p), bucket))
                .collect::<Vec<_>>()
        }))
    }

    /// The engine's buckets (its used keys, in key order) and their batch sizes.
    pub(crate) fn buckets(&self) -> Vec<(Key, usize)> {
        self.index
            .iter()
            .map(|(k, _)| (*k, self.plan.capacity(*k).unwrap_or(0)))
            .collect()
    }

    /// Each row's bucket in the engine (0 for a row of another medium or unused).
    pub(crate) fn row_buckets(&self) -> Vec<u32> {
        let n = self.plan.config().sizes.len() as u64;
        (0..n)
            .map(|r| match self.plan.key(r) {
                Some(k) if self.medium.is_none_or(|m| k.medium() == m) => self.bucket(k),
                _ => 0,
            })
            .collect()
    }

    pub(crate) fn largest_batch(&self) -> u64 {
        self.batch
    }

    pub(crate) fn plan(&self) -> &MediaPlan {
        &self.plan
    }
}

/// A media plan's steps of one rank as row groups (the image engine's feed, its image steps; the tensor engine's,
/// every step).
pub struct MediaRowGroups {
    plan: Arc<MediaPlan>,
    rank: u64,
    batches: Box<dyn Iterator<Item = (u64, u32, Vec<u64>)> + Send>,
}

impl Feed for MediaRowGroups {
    type Selection = RowSelection;
    type Handle = Group<RowSelection>;
    type Error = String;

    fn take_group(&mut self) -> Result<Group<RowSelection>, String> {
        let _span = forebay_core::trace::span(c"media.group");
        let (local, _, ps) = self
            .batches
            .next()
            .ok_or_else(|| "media plan: no more steps".to_string())?;
        let uses: Vec<RowUse> = ps
            .iter()
            .map(|&p| {
                let it = self.plan.item(p);
                RowUse {
                    row: it.unit,
                    position: p,
                    epoch: it.epoch,
                    copy: it.copy,
                    draw: it.draw,
                }
            })
            .collect();
        Ok(Group {
            step: local,
            rank: self.rank,
            slots: uses.len(),
            valid_prefix: uses.len(),
            selection: RowSelection {
                uses,
                window: None,
                size: None,
            },
        })
    }
}

impl ReadyFeed for MediaRowGroups {}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MediaPlanner>()?;
    m.add_class::<MediaFeed>()?;
    Ok(())
}
