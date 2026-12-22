//! The delivery thread's batches and stages: `forebay_pipeline::delivery` runs them over one engine or a join of
//! several, so Python receives finished batches.
use cudarc::driver::CudaStream;
use forebay_augment::augment_exec::AugmentExec;
use forebay_augment::geometric_exec::GeometricExec;
use forebay_augment::kernel_exec::KernelExec;
use forebay_image::image::{ImageBatch, ImageLane};
use forebay_pipeline::delivery::{Delivery, Stage, StageTime};
use forebay_pipeline::join::Joined;
use forebay_plan::augment::{GeoParams, MixupSpec, Role, crop_params, mixup_params};
use forebay_plan::kernel::KernelSpec;
use forebay_plan::{Draws, draw_key};
use forebay_runtime::decode::ValuePool;
use forebay_runtime::device::{BatchTensor, DType, Imported};
use forebay_source::{Engine, Stop};
use forebay_tensor::tensor::TensorBatch;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

use crate::engine::{err, locked};
use crate::join::{LaneError, Part};

/// What ends a delivery: the engine's or the join's error, displayed as its own, or a stage's.
#[derive(Debug)]
pub(crate) enum Error {
    Image(forebay_image::Error),
    Join(forebay_pipeline::join::Error<LaneError>),
    Stage(String),
    /// Data a stage cannot take: Python's ValueError.
    Value(String),
}

impl Error {
    pub(crate) fn raise(self) -> PyErr {
        match self {
            Error::Value(e) => PyValueError::new_err(e),
            e => crate::failures::engine_err(e),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Image(e) => e.fmt(f),
            Error::Join(e) => e.fmt(f),
            Error::Stage(e) | Error::Value(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Image(e) => Some(e),
            Error::Join(e) => Some(e),
            Error::Stage(_) | Error::Value(_) => None,
        }
    }
}

impl From<String> for Error {
    fn from(e: String) -> Self {
        Error::Stage(e)
    }
}

impl From<forebay_runtime::Error> for Error {
    fn from(e: forebay_runtime::Error) -> Self {
        Error::Stage(e.to_string())
    }
}

impl From<forebay_augment::Error> for Error {
    fn from(e: forebay_augment::Error) -> Self {
        Error::Stage(e.to_string())
    }
}

/// How a batch's draw keys are made: `batch["draw"]`, from the plan.
#[derive(Clone, Copy)]
pub(crate) struct Keys {
    pub draws: Draws,
    pub seed: u64,
}

impl Keys {
    fn of(&self, part: &Part) -> Result<Vec<u64>, Error> {
        let (positions, units, epochs) = match part {
            Part::Image(b) => (&b.positions, &b.units, &b.epochs),
            Part::Tensor(b) => (&b.positions, &b.rows, &b.epochs),
            _ => {
                return Err(Error::Stage(
                    "no stage runs on this engine's batches".into(),
                ));
            }
        };
        Ok(positions
            .iter()
            .zip(units)
            .zip(epochs)
            .map(|((&p, &u), &e)| draw_key(self.draws, self.seed, u, e, p))
            .collect())
    }
}

/// A batch on its way through the stages.
pub(crate) struct Batch {
    /// Each engine's part (one engine: one), in the join's order.
    pub parts: Vec<Part>,
    /// The join's decisions, and each decode member's buffers.
    pub joined: Option<(Joined, Vec<Arc<ValuePool>>)>,
    pub draws: Vec<u64>,
    /// The columns the stages have added.
    pub made: Vec<(String, BatchTensor)>,
}

/// Where a column of a batch is: (its engine's part, None: added by a stage; its name there, None: the images).
#[derive(Clone, FromPyObject)]
pub(crate) struct At(Option<usize>, Option<String>);

impl Batch {
    fn column(&mut self, at: &At) -> Result<&mut BatchTensor, Error> {
        fn named<'a>(
            columns: impl IntoIterator<Item = &'a mut (String, BatchTensor)>,
            name: &str,
        ) -> Option<&'a mut BatchTensor> {
            columns.into_iter().find(|(n, _)| n == name).map(|(_, t)| t)
        }
        let found = match (at.0, &at.1) {
            (None, Some(name)) => named(&mut self.made, name),
            (Some(i), name) => match (self.parts.get_mut(i), name) {
                (Some(Part::Image(b)), None) => Some(&mut b.images),
                (Some(Part::Image(b)), Some(name)) => named(&mut b.fields, name),
                (Some(Part::Tensor(b)), Some(name)) => {
                    named(b.tensors.iter_mut().chain(&mut b.fields), name)
                }
                _ => None,
            },
            (None, None) => None,
        };
        found.ok_or_else(|| {
            let name = at.1.as_deref().unwrap_or("image");
            Error::Stage(format!("the batch has no column {name:?}"))
        })
    }

    /// Column `at`, for work on `stream`.
    fn on_gpu(&mut self, at: &At, stream: &Arc<CudaStream>) -> Result<Imported, Error> {
        match self.column(at)? {
            BatchTensor::Cuda(t) => Ok(Imported::borrow(t, stream)?),
            BatchTensor::Host(_) => Err(Error::Stage("a batch on the GPU expected".into())),
        }
    }

    /// The height and width of the images at `at`.
    fn size(&mut self, at: &At) -> Result<(u32, u32), Error> {
        match self.column(at)?.shape() {
            &[.., h, w] => Ok((h as u32, w as u32)),
            s => Err(Error::Stage(format!("images expected, not {s:?}"))),
        }
    }
}

/// Keep the first `n` of each column's `held` items.
fn cut(columns: &mut [(String, BatchTensor)], held: usize, n: usize) -> Result<(), Error> {
    for (_, t) in columns {
        if t.shape().first() == Some(&(held as i64)) {
            t.narrow(n as i64)?;
        }
    }
    Ok(())
}

/// Cut a part to its real items, so that a stage never sees a partial epoch's padding.
fn trim(part: &mut Part) -> Result<(), Error> {
    match part {
        Part::Image(b) => trim_images(b),
        Part::Tensor(b) => trim_tensors(b),
        _ => Ok(()),
    }
}

fn trim_images(b: &mut ImageBatch) -> Result<(), Error> {
    let (n, held) = (b.valid as usize, b.positions.len());
    if n >= held {
        return Ok(());
    }
    b.images.narrow(n as i64)?;
    cut(&mut b.fields, held, n)?;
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

fn trim_tensors(b: &mut TensorBatch) -> Result<(), Error> {
    let (n, held) = (b.valid as usize, b.positions.len());
    if n >= held {
        return Ok(());
    }
    cut(&mut b.tensors, held, n)?;
    cut(&mut b.fields, held, n)?;
    b.positions.truncate(n);
    b.rows.truncate(n);
    b.epochs.truncate(n);
    b.ragged_lens.iter_mut().for_each(|l| l.truncate(n));
    b.zeroed.retain(|&s| s < n);
    b.replaced.retain(|&(s, _)| s < n);
    Ok(())
}

type BoxedStage = Box<dyn Stage<Batch, Error>>;

/// What moves the columns that follow the images, and each one's role.
type Moved = (Arc<Mutex<GeometricExec>>, Vec<(Role, At)>);

/// `forebay.augment.Augment`: the images augmented, and the columns that move with them.
#[derive(Clone)]
struct Augment {
    exec: Arc<Mutex<AugmentExec>>,
    /// Each image column, and whether the stage's `Occlude` covers it.
    images: Vec<(At, bool)>,
    followers: Option<Moved>,
}

impl Stage<Batch, Error> for Augment {
    fn name(&self) -> &str {
        "Augment"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let Some((first, _)) = self.images.first() else {
            return Err(Error::Stage("augment: no image column".into()));
        };
        let size = b.size(first)?;
        {
            let mut exec = self.exec.lock().unwrap();
            for (k, (at, occlude)) in self.images.iter().enumerate() {
                let x = b.on_gpu(at, exec.stream())?;
                let out = exec.run(x, 1, &b.draws, k as u32, *occlude)?;
                // (the engine's tensor goes back to its pool once the kernels read it)
                *b.column(at)? = BatchTensor::Cuda(out);
            }
        }
        let Some((exec, targets)) = &self.followers else {
            return Ok(());
        };
        let mut exec = exec.lock().unwrap();
        move_columns(b, &mut exec, targets, Some(size), None)
    }
}

/// `forebay.geometric.FollowCrops`: columns moved with the crops and flips the decoder drew for the images.
#[derive(Clone)]
struct FollowCrops {
    exec: Arc<Mutex<GeometricExec>>,
    images: At,
    /// Image columns that are masks, which the decoder crops itself: (batch key, where).
    masks: Vec<(String, At)>,
    targets: Vec<(Role, At)>,
}

impl FollowCrops {
    /// The crops and flips of the images at `at`.
    fn crops<'a>(b: &'a Batch, at: &At) -> Result<(&'a [[f32; 4]], &'a [bool]), Error> {
        match at.0.and_then(|i| b.parts.get(i)) {
            Some(Part::Image(p)) => Ok((&p.crops, &p.flips)),
            _ => Err(Error::Stage("transform: an image column expected".into())),
        }
    }
}

impl Stage<Batch, Error> for FollowCrops {
    fn name(&self) -> &str {
        "FollowCrops"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let (crops, flips) = Self::crops(b, &self.images)?;
        if crops.iter().flatten().any(|v| v.is_nan()) {
            return Err(Error::Value(
                "transform: moving columns with the decoder's crops needs each image's width and height in the \
                 dataset: index the files with forebay.index.files, which records them"
                    .into(),
            ));
        }
        for (name, at) in &self.masks {
            if Self::crops(b, at)?.0 != crops {
                return Err(Error::Value(format!(
                    "transform: mask column {name:?} drew other crops than its image: a mask is sized with its \
                     image only when both are stored at the same size"
                )));
            }
        }
        let boxes: Vec<[f64; 4]> = crops.iter().map(|c| c.map(f64::from)).collect();
        let flips = match flips {
            [] => vec![false; boxes.len()],
            f => f.to_vec(),
        };
        let params = crop_params(&boxes, &flips, b.size(&self.images)?)?;
        let mut exec = self.exec.lock().unwrap();
        move_columns(b, &mut exec, &self.targets, None, Some(params))
    }
}

/// Replace `targets` by what `exec` makes of them.
fn move_columns(
    b: &mut Batch,
    exec: &mut GeometricExec,
    targets: &[(Role, At)],
    size: Option<(u32, u32)>,
    params: Option<GeoParams>,
) -> Result<(), Error> {
    let stream = exec.stream().clone();
    let xs = targets
        .iter()
        .map(|(role, at)| Ok((*role, b.on_gpu(at, &stream)?)))
        .collect::<Result<_, Error>>()?;
    let moved = exec.run(xs, &b.draws, size, params)?;
    for ((_, at), t) in targets.iter().zip(moved) {
        *b.column(at)? = BatchTensor::Cuda(t);
    }
    Ok(())
}

/// What a kernel stage reads.
#[derive(Clone)]
enum Input {
    Column(At),
    /// A constant table.
    Table(Arc<[u8]>, DType, Vec<i64>),
}

/// `forebay.kernel.KernelStage`: the user's Triton kernels, whose outputs join the batch's columns.
#[derive(Clone)]
struct Kernels {
    /// The Python stage's.
    name: String,
    exec: Arc<Mutex<KernelExec>>,
    spec: KernelSpec,
    inputs: Vec<Input>,
    outputs: Vec<String>,
}

impl Stage<Batch, Error> for Kernels {
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let mut exec = self.exec.lock().unwrap();
        let stream = exec.stream().clone();
        let xs = self
            .inputs
            .iter()
            .map(|i| match i {
                Input::Column(at) => b.on_gpu(at, &stream),
                Input::Table(data, dtype, shape) => {
                    // SAFETY: the stage holds the table for its life, and `run` copies host inputs before it returns.
                    let table = unsafe { Imported::host(data, *dtype, shape.clone()) };
                    Ok(table?)
                }
            })
            .collect::<Result<_, Error>>()?;
        let out = exec.run(&self.spec, xs, &[], &b.draws)?;
        let out = out.into_iter().map(BatchTensor::Cuda);
        b.made.extend(self.outputs.iter().cloned().zip(out));
        Ok(())
    }
}

/// `forebay.mixup.MixupStage`: the images mixed in pairs, and column `target` their soft labels.
#[derive(Clone)]
struct Mixup {
    exec: Arc<Mutex<KernelExec>>,
    /// `forebay.mixup.kernels`: reads the images, lambdas, CutMix flags, boxes and labels, in this order.
    kernels: KernelSpec,
    spec: MixupSpec,
    images: At,
    label: At,
    target: String,
}

impl Stage<Batch, Error> for Mixup {
    fn name(&self) -> &str {
        "MixupStage"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let (h, w) = b.size(&self.images)?;
        let p = mixup_params(&self.spec, &b.draws, h, w)?;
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
        let stream = exec.stream().clone();
        // SAFETY: the tables live to the end of this function, and `run` copies host inputs before it returns.
        let [lam, cut, boxes] = unsafe {
            [
                Imported::host(&lam, DType::F32, vec![n])?,
                Imported::host(&cut, DType::I32, vec![n])?,
                Imported::host(&boxes, DType::I64, vec![n, 4])?,
            ]
        };
        let xs = vec![
            b.on_gpu(&self.images, &stream)?,
            lam,
            cut,
            boxes,
            b.on_gpu(&self.label, &stream)?,
        ];
        let out = exec.run(&self.kernels, xs, &[], &b.draws)?;
        let [mixed, target] = <[_; 2]>::try_from(out)
            .map_err(|o| Error::Stage(format!("mixup: {} outputs, not 2", o.len())))?;
        *b.column(&self.images)? = BatchTensor::Cuda(mixed);
        b.made
            .push((self.target.clone(), BatchTensor::Cuda(target)));
        Ok(())
    }
}

/// A stage for `ImageLane.deliver` or `Join.deliver`.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct DeliveryStage(Made);

#[derive(Clone)]
enum Made {
    Augment(Augment),
    FollowCrops(FollowCrops),
    Kernels(Kernels),
    Mixup(Mixup),
}

impl DeliveryStage {
    fn boxed(&self) -> BoxedStage {
        match self.0.clone() {
            Made::Augment(s) => Box::new(s),
            Made::FollowCrops(s) => Box::new(s),
            Made::Kernels(s) => Box::new(s),
            Made::Mixup(s) => Box::new(s),
        }
    }
}

/// A kernel stage's input: a column, or a table's (bytes, dtype, shape).
#[derive(FromPyObject)]
pub(crate) enum InputArg {
    Column(At),
    Table(Vec<u8>, String, Vec<i64>),
}

/// The columns that move with an `Augment` stage's images, and what moves them.
type Followers<'py> = (PyRef<'py, crate::engine::GeometricExec>, Vec<(Role, At)>);

#[pymethods]
impl DeliveryStage {
    /// `Augment` on `images`, each with whether its `Occlude` covers the column, and on its `followers`.
    #[staticmethod]
    #[pyo3(signature = (exec, images, followers=None))]
    fn augment(
        exec: &crate::engine::AugmentExec,
        images: Vec<(At, bool)>,
        followers: Option<Followers<'_>>,
    ) -> Self {
        DeliveryStage(Made::Augment(Augment {
            exec: exec.inner.clone(),
            images,
            followers: followers.map(|(e, t)| (e.inner.clone(), t)),
        }))
    }

    /// `targets` moved with the crops the decoder drew for `images`, as it did for the mask images `masks`.
    #[staticmethod]
    fn follow_crops(
        exec: &crate::engine::GeometricExec,
        images: At,
        masks: Vec<(String, At)>,
        targets: Vec<(Role, At)>,
    ) -> Self {
        DeliveryStage(Made::FollowCrops(FollowCrops {
            exec: exec.inner.clone(),
            images,
            masks,
            targets,
        }))
    }

    /// Mixup of `images` and `label`, with `exec` on `forebay.mixup.kernels`; `target`: the soft labels' key.
    #[staticmethod]
    fn mixup(
        exec: &crate::engine::KernelExec,
        spec: MixupSpec,
        images: At,
        label: At,
        target: String,
    ) -> Self {
        DeliveryStage(Made::Mixup(Mixup {
            exec: exec.inner.clone(),
            kernels: exec.spec.clone(),
            spec,
            images,
            label,
            target,
        }))
    }

    /// The kernels of `exec` on `inputs`, in its spec's order; `outputs` names what they return, and
    /// `name` is the stage's in reports.
    #[staticmethod]
    fn kernels(
        exec: &crate::engine::KernelExec,
        inputs: Vec<InputArg>,
        outputs: Vec<String>,
        name: String,
    ) -> PyResult<Self> {
        let inputs = inputs
            .into_iter()
            .map(|i| {
                Ok(match i {
                    InputArg::Column(at) => Input::Column(at),
                    InputArg::Table(data, dtype, shape) => {
                        Input::Table(data.into(), DType::parse(&dtype).map_err(err)?, shape)
                    }
                })
            })
            .collect::<PyResult<_>>()?;
        Ok(DeliveryStage(Made::Kernels(Kernels {
            name,
            exec: exec.inner.clone(),
            spec: exec.spec.clone(),
            inputs,
            outputs,
        })))
    }
}

/// How a delivery thread finishes batches.
pub(crate) struct Finish<'a, 'py> {
    pub keys: Keys,
    /// Cut each batch to its real items first.
    pub cut: bool,
    pub stages: &'a [PyRef<'py, DeliveryStage>],
    /// The finished batches it keeps ahead.
    pub depth: usize,
}

/// A delivery thread, once it is started.
#[derive(Default)]
pub(crate) struct Thread {
    delivery: Mutex<Option<Delivery<Batch, Error>>>,
    /// Its stages' times, once it has ended.
    ended: Mutex<Vec<StageTime>>,
}

/// The engines' next batch: its parts, and a join's decisions. None once they are closed.
type Next = Option<(Vec<Part>, Option<(Joined, Vec<Arc<ValuePool>>)>)>;

impl Thread {
    /// Deliver `lane`'s batches.
    pub(crate) fn over_images(
        &self,
        lane: Arc<Mutex<Option<ImageLane>>>,
        finish: Finish<'_, '_>,
        stop: Stop,
    ) -> PyResult<()> {
        let next = move || match lane.lock().unwrap().as_mut().map(|l| l.next_batch()) {
            Some(b) => Ok(Some((vec![Part::Image(b.map_err(Error::Image)?)], None))),
            None => Ok(None),
        };
        self.start(next, finish, stop)
    }

    /// Deliver what `next` gives. `stop` ends the thread; a wait inside `next` ends with its engines' own.
    pub(crate) fn start(
        &self,
        mut next: impl FnMut() -> Result<Next, Error> + Send + 'static,
        finish: Finish<'_, '_>,
        stop: Stop,
    ) -> PyResult<()> {
        let Finish { keys, cut, .. } = finish;
        let next = move || {
            let Some((mut parts, joined)) = next()? else {
                return Ok(None);
            };
            if cut {
                parts.iter_mut().try_for_each(trim)?;
            }
            let draws = match parts.first() {
                Some(p) => keys.of(p)?,
                None => Vec::new(),
            };
            Ok(Some(Batch {
                parts,
                joined,
                draws,
                made: Vec::new(),
            }))
        };
        let stages = finish.stages.iter().map(|s| s.boxed()).collect();
        let d = Delivery::start(finish.depth, next, stages, stop).map_err(err)?;
        *self.delivery.lock().unwrap() = Some(d);
        Ok(())
    }

    /// The next finished batch; None without a thread, `Some(None)` after its end.
    pub(crate) fn next(&self, py: Python<'_>) -> Option<Option<Result<Batch, Error>>> {
        locked(py, &self.delivery, |d| d.as_mut().map(|d| d.next_batch()))
    }

    /// Each stage's name, host time in ns and batches so far.
    pub(crate) fn stage_times(&self, py: Python<'_>) -> Vec<StageTime> {
        let running = locked(py, &self.delivery, |d| {
            d.as_ref().map(Delivery::stage_times)
        });
        running.unwrap_or_else(|| self.ended.lock().unwrap().clone())
    }

    /// End the thread, before its engines close. Their stops must be set.
    pub(crate) fn close(&self) {
        let Some(d) = self.delivery.lock().unwrap().take() else {
            return;
        };
        *self.ended.lock().unwrap() = d.stage_times();
        drop(d);
    }
}
