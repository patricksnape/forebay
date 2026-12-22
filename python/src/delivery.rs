//! The delivery thread's stages over the image engine's batches: `forebay_pipeline::delivery` runs them, so Python
//! receives finished batches.
use forebay_augment::augment_exec::AugmentExec;
use forebay_image::Error;
use forebay_image::image::{ImageBatch, ImageLane};
use forebay_pipeline::delivery::{Delivery, Stage, StageTime};
use forebay_plan::{Draws, draw_key};
use forebay_runtime::device::{BatchTensor, Imported};
use forebay_source::{Engine, Stop};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

use crate::engine::{err, locked};

/// How a batch's draw keys are made: `batch["draw"]`, from the plan.
#[derive(Clone, Copy)]
pub(crate) struct Keys {
    pub draws: Draws,
    pub seed: u64,
}

impl Keys {
    fn of(&self, b: &ImageBatch) -> Vec<u64> {
        b.positions
            .iter()
            .zip(&b.units)
            .zip(&b.epochs)
            .map(|((&p, &u), &e)| draw_key(self.draws, self.seed, u, e, p))
            .collect()
    }
}

/// `forebay.augment.Augment` on the engine's images.
pub(crate) struct Augment {
    pub exec: Arc<Mutex<AugmentExec>>,
    pub keys: Keys,
    pub occlude: bool,
}

impl Stage<ImageBatch, Error> for Augment {
    fn name(&self) -> &str {
        "Augment"
    }

    fn run(&mut self, b: &mut ImageBatch) -> Result<(), Error> {
        let draws = self.keys.of(b);
        let BatchTensor::Cuda(images) = &mut b.images else {
            return Err(Error::Other("augment: a batch on the GPU expected".into()));
        };
        let mut exec = self.exec.lock().unwrap();
        let x = Imported::borrow(images, exec.stream() as _)?;
        let out = exec
            .run(x, 1, &draws, 0, self.occlude)
            .map_err(|e| Error::Other(e.to_string()))?;
        // (the engine's tensor goes back to its pool once the kernels read it)
        b.images = BatchTensor::Cuda(out);
        Ok(())
    }
}

/// An image lane's delivery thread, once it has one.
#[derive(Default)]
pub(crate) struct ImageDelivery(Mutex<Option<Delivery<ImageBatch, Error>>>);

impl ImageDelivery {
    /// Start delivering `lane`'s batches after `stages`, `depth` of them ahead.
    pub(crate) fn start(
        &self,
        lane: Arc<Mutex<Option<ImageLane>>>,
        depth: usize,
        stages: Vec<Box<dyn Stage<ImageBatch, Error>>>,
        stop: Stop,
    ) -> PyResult<()> {
        let next = move || match lane.lock().unwrap().as_mut() {
            Some(l) => l.next_batch().map(Some),
            None => Ok(None),
        };
        let d = Delivery::start(depth, next, stages, stop).map_err(err)?;
        *self.0.lock().unwrap() = Some(d);
        Ok(())
    }

    /// The next finished batch; None when the lane has no delivery thread, `Some(None)` after its end.
    pub(crate) fn next(&self, py: Python<'_>) -> Option<Option<Result<ImageBatch, Error>>> {
        locked(py, &self.0, |d| d.as_mut().map(|d| d.next_batch()))
    }

    /// Each stage's name, host time in ns and batches so far.
    pub(crate) fn stage_times(&self, py: Python<'_>) -> Vec<StageTime> {
        locked(py, &self.0, |d| {
            d.as_ref().map(Delivery::stage_times).unwrap_or_default()
        })
    }

    /// End the thread, before its lane closes. The lane's stop must be set.
    pub(crate) fn close(&self) {
        let d = self.0.lock().unwrap().take();
        drop(d);
    }
}
