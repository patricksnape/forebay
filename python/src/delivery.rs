//! The delivery thread's stages over the image engine's batches: `forebay_pipeline::delivery` runs them, so Python
//! receives finished batches.
use forebay_augment::augment_exec::AugmentExec;
use forebay_augment::kernel_exec::KernelExec;
use forebay_image::Error;
use forebay_image::image::{ImageBatch, ImageLane};
use forebay_pipeline::delivery::{Delivery, Stage, StageTime};
use forebay_plan::augment::{MixupSpec, mixup_params};
use forebay_plan::kernel::KernelSpec;
use forebay_plan::{Draws, draw_key};
use forebay_runtime::device::{BatchTensor, DType, Imported};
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

/// An engine's batch with its samples' draw keys.
pub(crate) struct Keyed {
    pub batch: ImageBatch,
    pub draws: Vec<u64>,
}

/// Cut a batch to its real items, so that a stage never sees a partial epoch's padding.
fn trim(b: &mut ImageBatch) -> Result<(), Error> {
    let (n, held) = (b.valid as usize, b.positions.len());
    if n >= held {
        return Ok(());
    }
    b.images.narrow(n as i64)?;
    for (_, t) in &mut b.fields {
        if t.shape().first() == Some(&(held as i64)) {
            t.narrow(n as i64)?;
        }
    }
    b.positions.truncate(n);
    b.rows.truncate(n);
    b.units.truncate(n);
    b.epochs.truncate(n);
    b.crops.truncate(n);
    b.flips.truncate(n);
    b.image_sizes.truncate(n);
    b.zeroed.retain(|&s| s < n);
    b.replaced.retain(|&(s, _)| s < n);
    Ok(())
}

type BoxedStage = Box<dyn Stage<Keyed, Error>>;

/// `forebay.augment.Augment` on the engine's images.
struct Augment {
    exec: Arc<Mutex<AugmentExec>>,
    occlude: bool,
}

impl Stage<Keyed, Error> for Augment {
    fn name(&self) -> &str {
        "Augment"
    }

    fn run(&mut self, b: &mut Keyed) -> Result<(), Error> {
        let BatchTensor::Cuda(images) = &mut b.batch.images else {
            return Err(Error::Other("augment: a batch on the GPU expected".into()));
        };
        let mut exec = self.exec.lock().unwrap();
        let x = Imported::borrow(images, exec.stream() as _)?;
        let out = exec
            .run(x, 1, &b.draws, 0, self.occlude)
            .map_err(|e| Error::Other(e.to_string()))?;
        // (the engine's tensor goes back to its pool once the kernels read it)
        b.batch.images = BatchTensor::Cuda(out);
        Ok(())
    }
}

/// Column `name` of a batch: a dataset field, or an earlier stage's output.
fn column<'a>(
    fields: &'a mut [(String, BatchTensor)],
    name: &str,
) -> Result<&'a mut BatchTensor, Error> {
    fields
        .iter_mut()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| Error::Other(format!("the batch has no column {name:?}")))
}

/// `t`, for work on `stream`.
fn on_gpu(t: &mut BatchTensor, stream: u64) -> Result<Imported, Error> {
    match t {
        BatchTensor::Cuda(t) => Ok(Imported::borrow(t, stream as _)?),
        BatchTensor::Host(_) => Err(Error::Other("a batch on the GPU expected".into())),
    }
}

/// What a kernel stage reads.
#[derive(Clone)]
enum Input {
    Images,
    /// A dataset field, or an earlier stage's output.
    Column(String),
    /// A constant table.
    Table(Arc<[u8]>, DType, Vec<i64>),
}

/// `forebay.kernel.KernelStage`: the user's Triton kernels, whose outputs join the batch's columns.
struct Kernels {
    exec: Arc<Mutex<KernelExec>>,
    spec: KernelSpec,
    inputs: Vec<Input>,
    outputs: Vec<String>,
}

impl Stage<Keyed, Error> for Kernels {
    fn name(&self) -> &str {
        "KernelStage"
    }

    fn run(&mut self, b: &mut Keyed) -> Result<(), Error> {
        let mut exec = self.exec.lock().unwrap();
        let stream = exec.stream();
        let ImageBatch { images, fields, .. } = &mut b.batch;
        let mut xs = Vec::with_capacity(self.inputs.len());
        for i in &self.inputs {
            let t = match i {
                Input::Images => &mut *images,
                Input::Column(c) => column(fields, c)?,
                Input::Table(data, dtype, shape) => {
                    // SAFETY: the stage holds the table for its life, and `run` copies host inputs before it returns.
                    xs.push(unsafe { Imported::host(data, *dtype, shape.clone()) }?);
                    continue;
                }
            };
            xs.push(on_gpu(t, stream)?);
        }
        let out = exec
            .run(&self.spec, xs, &[], &b.draws)
            .map_err(|e| Error::Other(e.to_string()))?;
        fields.extend(
            self.outputs
                .iter()
                .cloned()
                .zip(out.into_iter().map(BatchTensor::Cuda)),
        );
        Ok(())
    }
}

/// `forebay.mixup.MixupStage`: the images mixed in pairs, and column `target` their soft labels.
struct Mixup {
    exec: Arc<Mutex<KernelExec>>,
    /// `forebay.mixup.kernels`: reads the images, lambdas, CutMix flags, boxes and labels, in this order.
    kernels: KernelSpec,
    spec: MixupSpec,
    label: String,
    target: String,
}

impl Stage<Keyed, Error> for Mixup {
    fn name(&self) -> &str {
        "MixupStage"
    }

    fn run(&mut self, b: &mut Keyed) -> Result<(), Error> {
        let ImageBatch { images, fields, .. } = &mut b.batch;
        let &[.., h, w] = images.shape() else {
            return Err(Error::Other("mixup: images expected".into()));
        };
        let p = mixup_params(&self.spec, &b.draws, h as u32, w as u32).map_err(Error::Other)?;
        let n = b.draws.len() as i64;
        let lam: Vec<u8> = p
            .lam
            .iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect();
        let cut: Vec<u8> = p
            .cutmix
            .iter()
            .flat_map(|&v| i32::from(v).to_le_bytes())
            .collect();
        let boxes: Vec<u8> = p
            .boxes
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut exec = self.exec.lock().unwrap();
        let stream = exec.stream();
        // SAFETY: the tables live to the end of this function, and `run` copies host inputs before it returns.
        let [lam, cut, boxes] = unsafe {
            [
                Imported::host(&lam, DType::F32, vec![n])?,
                Imported::host(&cut, DType::I32, vec![n])?,
                Imported::host(&boxes, DType::I64, vec![n, 4])?,
            ]
        };
        let xs = vec![
            on_gpu(images, stream)?,
            lam,
            cut,
            boxes,
            on_gpu(column(fields, &self.label)?, stream)?,
        ];
        let out = exec
            .run(&self.kernels, xs, &[], &b.draws)
            .map_err(|e| Error::Other(e.to_string()))?;
        let [mixed, target] = <[_; 2]>::try_from(out)
            .map_err(|o| Error::Other(format!("mixup: {} outputs, not 2", o.len())))?;
        *images = BatchTensor::Cuda(mixed);
        fields.push((self.target.clone(), BatchTensor::Cuda(target)));
        Ok(())
    }
}

/// A stage for `ImageLane.deliver`.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct DeliveryStage(Made);

#[derive(Clone)]
enum Made {
    Augment(Arc<Mutex<AugmentExec>>, bool),
    Kernels(Arc<Mutex<KernelExec>>, KernelSpec, Vec<Input>, Vec<String>),
    Mixup(
        Arc<Mutex<KernelExec>>,
        KernelSpec,
        MixupSpec,
        String,
        String,
    ),
}

impl DeliveryStage {
    fn boxed(&self) -> BoxedStage {
        match self.0.clone() {
            Made::Augment(exec, occlude) => Box::new(Augment { exec, occlude }),
            Made::Kernels(exec, spec, inputs, outputs) => Box::new(Kernels {
                exec,
                spec,
                inputs,
                outputs,
            }),
            Made::Mixup(exec, kernels, spec, label, target) => Box::new(Mixup {
                exec,
                kernels,
                spec,
                label,
                target,
            }),
        }
    }
}

/// A kernel stage's input: a column (None: the images), or a table's (bytes, dtype, shape).
#[derive(FromPyObject)]
pub(crate) enum InputArg {
    Column(Option<String>),
    Table((Vec<u8>, String, Vec<i64>)),
}

#[pymethods]
impl DeliveryStage {
    /// `Augment` on the images; `occlude`: with its `Occlude`.
    #[staticmethod]
    fn augment(exec: &crate::engine::AugmentExec, occlude: bool) -> Self {
        DeliveryStage(Made::Augment(exec.inner.clone(), occlude))
    }

    /// Mixup of the images and column `label`, with `exec` on `forebay.mixup.kernels`; `target`: the soft labels' key.
    #[staticmethod]
    fn mixup(
        exec: &crate::engine::KernelExec,
        spec: MixupSpec,
        label: String,
        target: String,
    ) -> Self {
        let (kernels, exec) = (exec.spec.clone(), exec.inner.clone());
        DeliveryStage(Made::Mixup(exec, kernels, spec, label, target))
    }

    /// The kernels of `exec` on `inputs`, in its spec's order; `outputs` names what they return.
    #[staticmethod]
    fn kernels(
        exec: &crate::engine::KernelExec,
        inputs: Vec<InputArg>,
        outputs: Vec<String>,
    ) -> PyResult<Self> {
        let inputs = inputs
            .into_iter()
            .map(|i| {
                Ok(match i {
                    InputArg::Column(None) => Input::Images,
                    InputArg::Column(Some(c)) => Input::Column(c),
                    InputArg::Table((data, dtype, shape)) => {
                        Input::Table(data.into(), DType::parse(&dtype).map_err(err)?, shape)
                    }
                })
            })
            .collect::<PyResult<_>>()?;
        Ok(DeliveryStage(Made::Kernels(
            exec.inner.clone(),
            exec.spec.clone(),
            inputs,
            outputs,
        )))
    }
}

/// An image lane's delivery thread, once it has one.
#[derive(Default)]
pub(crate) struct ImageDelivery(Mutex<Option<Delivery<Keyed, Error>>>);

impl ImageDelivery {
    /// Start delivering `lane`'s batches after `stages`, `depth` of them ahead, cut to their real items with
    /// `cut`.
    pub(crate) fn start(
        &self,
        lane: Arc<Mutex<Option<ImageLane>>>,
        keys: Keys,
        cut: bool,
        stages: &[PyRef<'_, DeliveryStage>],
        depth: usize,
        stop: Stop,
    ) -> PyResult<()> {
        let next = move || {
            let Some(batch) = lane.lock().unwrap().as_mut().map(|l| l.next_batch()) else {
                return Ok(None);
            };
            let mut batch = batch?;
            if cut {
                trim(&mut batch)?;
            }
            let draws = keys.of(&batch);
            Ok(Some(Keyed { batch, draws }))
        };
        let stages = stages.iter().map(|s| s.boxed()).collect();
        let d = Delivery::start(depth, next, stages, stop).map_err(err)?;
        *self.0.lock().unwrap() = Some(d);
        Ok(())
    }

    /// The next finished batch; None when the lane has no delivery thread, `Some(None)` after its end.
    pub(crate) fn next(&self, py: Python<'_>) -> Option<Option<Result<Keyed, Error>>> {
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
