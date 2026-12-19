//! The media plan (joint image and clip batches, `forebay_plan::media`): planned and previewed from the manifest's
//! sizes and frame counts; no engine reads it yet.
use forebay_plan::media::{MediaConfig, MediaPlan, Medium};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::{Values, parse_shuffle};

/// A media plan over a dataset's rows: each row's size and frame count and its expected uses per epoch.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct MediaPlanner {
    plan: MediaPlan,
}

#[pymethods]
impl MediaPlanner {
    #[new]
    #[pyo3(signature = (heights, widths, frames, weights, clip_frames, buckets, pixels, global_batch, world=1,
        seed=0, shuffle="global"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        heights: Values<u32>,
        widths: Values<u32>,
        frames: Values<u32>,
        weights: Values<f64>,
        clip_frames: u32,
        buckets: Vec<(u32, u32)>,
        pixels: u64,
        global_batch: u64,
        world: u64,
        seed: u64,
        shuffle: &str,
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
            clip_frames,
            buckets,
            pixels,
            global_batch,
            world,
            seed,
            shuffle: parse_shuffle(shuffle, (global_batch / world.max(1)) as usize)?,
        };
        let plan = py
            .detach(|| MediaPlan::new(cfg))
            .map_err(PyValueError::new_err)?;
        Ok(MediaPlanner { plan })
    }

    /// The first global step of epoch `e`.
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_first_step(e))
    }

    /// Epoch `e`'s steps.
    fn epoch_steps(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_steps(e))
    }

    /// Epoch `e`'s samples (each delivered once).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.plan.epoch_samples(e))
    }

    /// Per row: its medium (0 image, 1 clip, -1 never used) and its bucket.
    fn keys(&self) -> (Vec<i8>, Vec<u32>) {
        let n = self.plan.config().sizes.len() as u64;
        (0..n)
            .map(|r| match self.plan.key(r) {
                Some((m, b)) => (m as i8, b),
                None => (-1, 0),
            })
            .unzip()
    }

    /// A rank's capacity for a medium (0 image, 1 clip) and bucket (`None`: no row of them).
    fn capacity(&self, medium: u8, bucket: u32) -> Option<usize> {
        self.plan.capacity(medium_of(medium).ok()?, bucket)
    }

    /// The rows of epoch `e` in stream order (each use once).
    fn order(&self, py: Python<'_>, e: u32) -> Vec<u64> {
        py.detach(|| {
            let first = self.plan.epoch_first_position(e);
            (first..first + self.plan.epoch_samples(e))
                .map(|p| self.plan.sample(p).0)
                .collect()
        })
    }

    /// Every slot of global steps `[start, start + steps)`, every rank's: step, epoch, rank, slot, medium, bucket,
    /// height, width, frames (the bucket's size and the unit's frames), cost (frames x height x width), row,
    /// position (its use), draw (its draw key: the seed and the use), real (not a filler) and weight (one over
    /// the step's real samples; 0 for a filler).
    #[pyo3(signature = (steps, start=0))]
    fn tables<'py>(&self, py: Python<'py>, steps: u64, start: u64) -> PyResult<Bound<'py, PyDict>> {
        let mut u: [Vec<u64>; 11] = Default::default();
        let (mut real, mut weight) = (Vec::new(), Vec::new());
        py.detach(|| {
            let cfg = self.plan.config();
            for t in start..start + steps {
                let (e, st) = self.plan.step(t);
                let n = st.real().max(1) as f64;
                for (r, rb) in st.ranks.iter().enumerate() {
                    let (h, w) = cfg.buckets[rb.bucket as usize];
                    let frames = if rb.medium == Medium::Image {
                        1
                    } else {
                        cfg.clip_frames
                    };
                    for (k, sl) in rb.slots.iter().enumerate() {
                        let (row, _) = self.plan.sample(sl.position);
                        for (c, v) in u.iter_mut().zip([
                            t,
                            e as u64,
                            r as u64,
                            k as u64,
                            rb.medium as u64,
                            rb.bucket as u64,
                            h as u64,
                            w as u64,
                            frames as u64,
                            row,
                            sl.position,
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
            rank,
            slot,
            medium,
            bucket,
            height,
            width,
            frames,
            row,
            position,
        ] = u;
        let cost: Vec<u64> = frames
            .iter()
            .zip(&height)
            .zip(&width)
            .map(|((f, h), w)| f * h * w)
            .collect();
        let draw: Vec<u64> = position.iter().map(|&p| self.plan.sample(p).1).collect();
        for (k, v) in [
            ("step", step),
            ("epoch", epoch),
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

fn medium_of(m: u8) -> PyResult<Medium> {
    match m {
        0 => Ok(Medium::Image),
        1 => Ok(Medium::Clip),
        _ => Err(PyValueError::new_err("medium: 0 (image) or 1 (clip)")),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MediaPlanner>()?;
    Ok(())
}
