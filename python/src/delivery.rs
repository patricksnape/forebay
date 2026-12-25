//! The delivery thread's batches and stages: `forebay_pipeline::delivery` runs them over one engine or a join of
//! several, so Python receives finished batches.
use cudarc::driver::CudaStream;
use forebay_augment::augment_exec::AugmentExec;
use forebay_augment::geometric::boxes as boxes_moved;
use forebay_augment::geometric_exec::GeometricExec;
use forebay_augment::kernel_exec::KernelExec;
use forebay_image::image::{ImageBatch, ImageLane};
use forebay_pipeline::delivery::{Delivery, Stage, StageTime};
use forebay_pipeline::join::Joined;
use forebay_plan::augment::{
    BlockMaskSpec, GeoParams, MixupSpec, MosaicSpec, Role, block_masks, crop_params, mixup_params,
    mosaic_hsv_tables, mosaic_tables,
};
use forebay_plan::kernel::KernelSpec;
use forebay_plan::{Draws, draw_key};
use forebay_runtime::decode::ValuePool;
use forebay_runtime::device::{BatchTensor, DType, HostTensor, Imported};
use forebay_source::{Engine, Stop};
use forebay_tensor::tensor::{TensorBatch, TensorLane};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

use crate::engine::{err, locked};
use crate::join::{LaneError, Part};

/// What ends a delivery: the engine's or the join's error, displayed as its own, or a stage's.
#[derive(Debug)]
pub(crate) enum Error {
    Image(forebay_image::Error),
    Tensor(forebay_tensor::Error),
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
            Error::Tensor(e) => e.fmt(f),
            Error::Join(e) => e.fmt(f),
            Error::Stage(e) | Error::Value(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Image(e) => Some(e),
            Error::Tensor(e) => Some(e),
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
    /// The most rows of a sample: a row's position is its sample's times this, plus its place there.
    pub most: u64,
}

impl Keys {
    /// How many rows each sample of `part` has.
    fn rows(&self, part: &Part) -> usize {
        let positions = match part {
            Part::Image(b) => &b.positions,
            Part::Tensor(b) => &b.positions,
            _ => return 1,
        };
        let first = positions.first().map(|p| p / self.most.max(1));
        let same = |p: &&u64| Some(**p / self.most.max(1)) == first;
        positions.iter().take_while(same).count().max(1)
    }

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
    /// Every `rows` draws in turn are one sample's.
    pub rows: usize,
    /// The columns the stages have added.
    pub made: Vec<(String, BatchTensor)>,
    /// Columns moved in host memory: their tensors are out of date until the next stage, which reads these values
    /// and replaces them.
    host: Vec<(At, Vec<u8>)>,
    /// Where the elements a stage kept come from.
    pub kept: Vec<Kept>,
}

/// Each sample's kept elements, as the (sample, index there) each had before the stage.
pub(crate) struct Kept {
    pub key: String,
    pub from: Vec<[i64; 2]>,
    /// Elements per sample.
    pub counts: Vec<usize>,
}

/// Where a column of a batch is: (its engine's part, None: added by a stage; its name there, None: the images, or an
/// image engine's first output).
#[derive(Clone, PartialEq, FromPyObject)]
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
                (Some(Part::Image(b)), Some(name)) => {
                    match b.more.iter_mut().find(|o| o.name == *name) {
                        Some(o) => Some(&mut o.images),
                        None => named(&mut b.fields, name),
                    }
                }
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
    for o in &mut b.more {
        o.images.narrow(n as i64)?;
        o.crops.truncate(n);
        o.flips.truncate(n);
    }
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
    /// Mixed into the draw keys: the images' random group's (0: the samples' own draws).
    salt: u64,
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
        let draws: Vec<u64> = b.draws.iter().map(|d| d ^ self.salt).collect();
        {
            let mut exec = self.exec.lock().unwrap();
            for (k, (at, occlude)) in self.images.iter().enumerate() {
                let x = b.on_gpu(at, exec.stream())?;
                let out = exec.run(x, 1, &draws, k as u32, *occlude, b.rows)?;
                // (the engine's tensor goes back to its pool once the kernels read it)
                *b.column(at)? = BatchTensor::Cuda(out);
            }
        }
        let Some((exec, targets)) = &self.followers else {
            return Ok(());
        };
        let mut exec = exec.lock().unwrap();
        move_columns(b, &mut exec, targets, &draws, Some(size), None)
    }
}

/// What a decoder drew for its images: their crops and flips, and which of them are zeroed.
type Drawn<'a> = (Vec<[f32; 4]>, &'a [bool], &'a [usize]);

/// `forebay.geometric.FollowCrops`: columns moved with the crops and flips the decoder drew for the images.
#[derive(Clone)]
struct FollowCrops {
    exec: Arc<Mutex<GeometricExec>>,
    images: At,
    /// Image columns that are masks, which the decoder crops itself: (batch key, where).
    masks: Vec<(String, At)>,
    targets: Vec<(Role, At)>,
    /// Boxes that a mosaic replaces next, moved in host memory, where it reads them.
    host: Vec<At>,
}

impl FollowCrops {
    /// The crops and flips of the images at `at`, sized `(h, w)`, and which are zeroed. A zeroed image that was
    /// never read has no crop: the whole output, which moves nothing.
    fn crops<'a>(b: &'a Batch, at: &At, (h, w): (u32, u32)) -> Result<Drawn<'a>, Error> {
        let Some(Part::Image(p)) = at.0.and_then(|i| b.parts.get(i)) else {
            return Err(Error::Stage("transform: an image column expected".into()));
        };
        let (crops, flips) = match &at.1 {
            None => (&p.crops, &p.flips),
            Some(name) => {
                let found = p.more.iter().find(|o| o.name == *name);
                let o = found.ok_or_else(|| {
                    Error::Stage(format!("transform: {name:?} is not an image column"))
                })?;
                (&o.crops, &o.flips)
            }
        };
        let mut crops = crops.clone();
        for &s in &p.zeroed {
            if let Some(c) = crops.get_mut(s).filter(|c| c.iter().any(|v| v.is_nan())) {
                *c = [0.0, 0.0, w as f32, h as f32];
            }
        }
        Ok((crops, flips, &p.zeroed))
    }
}

impl Stage<Batch, Error> for FollowCrops {
    fn name(&self) -> &str {
        "FollowCrops"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let size = b.size(&self.images)?;
        let (crops, flips, zeroed) = Self::crops(b, &self.images, size)?;
        if crops.iter().flatten().any(|v| v.is_nan()) {
            return Err(Error::Value(
                "transform: moving columns with the decoder's crops needs each image's width and height in the \
                 dataset: index the files with forebay.index.files, which records them"
                    .into(),
            ));
        }
        for (name, at) in &self.masks {
            let drawn = Self::crops(b, at, size)?.0;
            let differs = |i: usize| drawn.get(i) != Some(&crops[i]) && !zeroed.contains(&i);
            if (0..crops.len()).any(differs) {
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
        let params = crop_params(&boxes, &flips, size)?;
        for at in &self.host {
            let t = b.column(at)?;
            let &[n, width, d] = t.shape() else {
                return Err(Error::Stage("transform: padded boxes expected".into()));
            };
            let maps: Vec<f32> = params
                .fwd
                .iter()
                .flatten()
                .flatten()
                .map(|&v| v as f32)
                .collect();
            let old = download(t)?;
            let old: Vec<f32> = old
                .as_chunks()
                .0
                .iter()
                .map(|&v| f32::from_le_bytes(v))
                .collect();
            if d < 4 || old.len() as i64 != n * width * d || maps.len() as i64 != n * 9 {
                return Err(Error::Stage(
                    "transform: float32 boxes of the batch's images expected".into(),
                ));
            }
            let mut moved = vec![0.0; old.len()];
            boxes_moved(&old, &maps, width as usize, d as usize, &mut moved);
            b.host
                .push((at.clone(), le_bytes(&moved, f32::to_le_bytes)));
        }
        if self.targets.is_empty() {
            return Ok(());
        }
        let mut exec = self.exec.lock().unwrap();
        // (the decoder's crops, not draws, move them)
        let draws = b.draws.clone();
        move_columns(b, &mut exec, &self.targets, &draws, None, Some(params))
    }
}

/// Replace `targets` by what `exec` makes of them.
fn move_columns(
    b: &mut Batch,
    exec: &mut GeometricExec,
    targets: &[(Role, At)],
    draws: &[u64],
    size: Option<(u32, u32)>,
    params: Option<GeoParams>,
) -> Result<(), Error> {
    let stream = exec.stream().clone();
    let xs = targets
        .iter()
        .map(|(role, at)| Ok((*role, b.on_gpu(at, &stream)?)))
        .collect::<Result<_, Error>>()?;
    let moved = exec.run(xs, draws, size, params)?;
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
    /// Where each goes: a column it replaces, or a new one.
    outputs: Vec<At>,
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
        for (at, t) in self
            .outputs
            .iter()
            .zip(out.into_iter().map(BatchTensor::Cuda))
        {
            match at {
                At(None, Some(name)) => b.made.push((name.clone(), t)),
                at => *b.column(at)? = t,
            }
        }
        Ok(())
    }
}

/// `forebay.masks.BlockMaskStage`: the masks of each image column's patches, on the images' GPU, and in host memory
/// how many patches each masks.
#[derive(Clone)]
struct BlockMasks {
    spec: BlockMaskSpec,
    images: Vec<MaskedImages>,
}

/// An image column, its random group's salt, and the keys of its masks and of their counts.
type MaskedImages = (At, u64, String, String);

impl Stage<Batch, Error> for BlockMasks {
    fn name(&self) -> &str {
        "BlockMaskStage"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let n = b.draws.len() as i64;
        let patches = (self.spec.grid.0 * self.spec.grid.1) as i64;
        for (at, salt, key, count) in &self.images {
            let draws: Vec<u64> = b.draws.iter().map(|d| d ^ salt).collect();
            let (masks, counts) = block_masks(&self.spec, &draws);
            let BatchTensor::Cuda(images) = b.column(at)? else {
                return Err(Error::Stage("a batch on the GPU expected".into()));
            };
            let made = images.sibling(&masks, DType::Bool, vec![n, patches])?;
            let held = HostTensor::zeros(vec![n], DType::I64)?;
            let bytes = le_bytes(&counts, i64::to_le_bytes);
            // SAFETY: `held` is new, n int64s of host memory that nothing else refers to.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), held.ptr(), bytes.len()) };
            b.made.push((key.clone(), BatchTensor::Cuda(made)));
            b.made.push((count.clone(), BatchTensor::Host(held)));
        }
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

/// A padded list column: (its rows, how many each sample has).
type Padded = (At, At);

/// `forebay.mosaic.MosaicStage`: each image and its boxes replaced by a mosaic of four.
#[derive(Clone)]
struct Mosaic {
    exec: Arc<Mutex<KernelExec>>,
    /// `forebay.mosaic.kernels`: reads the images and the tables prm, rect, lut, tabs and flip, in this order.
    kernels: KernelSpec,
    spec: MosaicSpec,
    /// [`mosaic_hsv_tables`]' bytes.
    tabs: Arc<[u8]>,
    images: At,
    boxes: Padded,
    /// The columns with one element per box, which move with them: (batch key, where).
    carried: Vec<(String, Padded)>,
    /// The key of where each kept box comes from.
    kept: Option<String>,
}

fn le_bytes<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

fn download(t: &BatchTensor) -> Result<Vec<u8>, Error> {
    let BatchTensor::Cuda(t) = t else {
        return Err(Error::Stage("a batch on the GPU expected".into()));
    };
    let mut out = vec![0; t.span_bytes()];
    t.copy_to_host(&mut out)?;
    Ok(out)
}

/// A padded list column in host memory.
struct HostRows {
    data: Vec<u8>,
    /// Bytes of one row.
    row: usize,
    /// Rows per sample, padding included.
    width: usize,
    lengths: Vec<usize>,
}

impl HostRows {
    /// A column's values: the last stage's in host memory, or copied down once the GPU has made them.
    fn read(b: &mut Batch, (rows, lengths): &Padded) -> Result<HostRows, Error> {
        let lengths = download(b.column(lengths)?)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| i64::from_le_bytes(v) as usize)
            .collect::<Vec<_>>();
        let moved = b.host.iter().position(|(at, _)| at == rows);
        let moved = moved.map(|i| b.host.swap_remove(i).1);
        let t = b.column(rows)?;
        let &[n, width, ..] = t.shape() else {
            return Err(Error::Stage(format!(
                "padded rows expected, not {:?}",
                t.shape()
            )));
        };
        let data = match moved {
            Some(v) => v,
            None => download(t)?,
        };
        let slots = (n * width) as usize;
        let rows = HostRows {
            row: data.len().checked_div(slots).unwrap_or(0),
            data,
            width: width as usize,
            lengths,
        };
        if rows.lengths.len() != n as usize || rows.lengths.iter().any(|&l| l > rows.width) {
            return Err(Error::Stage(
                "a padded column's lengths do not fit its rows".into(),
            ));
        }
        Ok(rows)
    }

    fn at(&self, sample: usize, i: usize) -> &[u8] {
        let k = (sample * self.width + i) * self.row;
        &self.data[k..k + self.row]
    }

    /// Replace column `to` by `rows`, padded with zeros to its width or to the most rows of a sample.
    fn write<'a>(
        &self,
        b: &mut Batch,
        to: &Padded,
        counts: &[usize],
        rows: impl Iterator<Item = &'a [u8]>,
    ) -> Result<(), Error> {
        let width = counts.iter().copied().fold(self.width, usize::max);
        let mut data = vec![0; counts.len() * width * self.row];
        let slots = counts
            .iter()
            .enumerate()
            .flat_map(|(s, &n)| (0..n).map(move |i| (s * width + i) * self.row));
        for (k, r) in slots.zip(rows) {
            data[k..k + self.row].copy_from_slice(r);
        }
        let replace = |t: &mut BatchTensor, data: &[u8], width: Option<usize>| {
            let BatchTensor::Cuda(old) = t else {
                return Err(Error::Stage("a batch on the GPU expected".into()));
            };
            let mut shape = old.shape.clone();
            if let Some(w) = width {
                shape[1] = w as i64;
            }
            *t = BatchTensor::Cuda(old.sibling(data, old.dtype, shape)?);
            Ok(())
        };
        replace(b.column(&to.0)?, &data, Some(width))?;
        let lengths = le_bytes(counts, |n| (n as i64).to_le_bytes());
        replace(b.column(&to.1)?, &lengths, None)
    }
}

impl Stage<Batch, Error> for Mosaic {
    fn name(&self) -> &str {
        "MosaicStage"
    }

    fn run(&mut self, b: &mut Batch) -> Result<(), Error> {
        let Some(Part::Image(p)) = self.images.0.and_then(|i| b.parts.get(i)) else {
            return Err(Error::Stage("mosaic: an image column expected".into()));
        };
        let sizes: Vec<(i64, i64)> = p.image_sizes.iter().map(|&[h, w]| (h, w)).collect();
        let boxes = HostRows::read(b, &self.boxes)?;
        let carried = self
            .carried
            .iter()
            .map(|(_, at)| HostRows::read(b, at))
            .collect::<Result<Vec<_>, _>>()?;
        for ((key, _), c) in self.carried.iter().zip(&carried) {
            if c.lengths != boxes.lengths {
                return Err(Error::Value(format!(
                    "Mosaic: companion {key:?} does not have one element per box in every image"
                )));
            }
        }
        // The boxes carry where they come from through the mosaic, and every column is gathered there.
        let from: Vec<[usize; 2]> = boxes
            .lengths
            .iter()
            .enumerate()
            .flat_map(|(s, &n)| (0..n).map(move |i| [s, i]))
            .collect();
        let mut ids = 0..from.len() as i64;
        let ids: Vec<Vec<i64>> = boxes
            .lengths
            .iter()
            .map(|&n| ids.by_ref().take(n).collect())
            .collect();
        let xyxy: Vec<Vec<f64>> = (0..boxes.lengths.len())
            .map(|s| {
                (0..boxes.lengths[s])
                    .flat_map(|i| boxes.at(s, i).as_chunks::<4>().0)
                    .map(|&v| f32::from_le_bytes(v).into())
                    .collect()
            })
            .collect();
        let t = mosaic_tables(&self.spec, &b.draws, &sizes, &xyxy, &ids).map_err(Error::Value)?;

        let n = b.draws.len() as i64;
        let prm = le_bytes(&t.prm, f64::to_le_bytes);
        let rect = le_bytes(&t.rect, i32::to_le_bytes);
        let flip = le_bytes(&t.flip, i32::to_le_bytes);
        let mut exec = self.exec.lock().unwrap();
        // SAFETY: the tables live to the end of this function, and `run` copies host inputs before it returns.
        let [prm, rect, lut, tabs, flip] = unsafe {
            [
                Imported::host(&prm, DType::F64, vec![n, 6])?,
                Imported::host(&rect, DType::I32, vec![n, 28])?,
                Imported::host(&t.lut, DType::U8, vec![n, 768])?,
                Imported::host(&self.tabs, DType::I32, vec![512])?,
                Imported::host(&flip, DType::I32, vec![n])?,
            ]
        };
        let images = b.on_gpu(&self.images, exec.stream())?;
        let xs = vec![images, prm, rect, lut, tabs, flip];
        let out = exec.run(&self.kernels, xs, &[], &b.draws)?;
        let [made] = <[_; 1]>::try_from(out)
            .map_err(|o| Error::Stage(format!("mosaic: {} outputs, not 1", o.len())))?;
        *b.column(&self.images)? = BatchTensor::Cuda(made);

        let counts: Vec<usize> = t.cls.iter().map(Vec::len).collect();
        let kept: Vec<[usize; 2]> = t
            .cls
            .iter()
            .flatten()
            .map(|&id| from[id as usize])
            .collect();
        let moved = le_bytes(&t.boxes.concat(), f32::to_le_bytes);
        boxes.write(
            b,
            &self.boxes,
            &counts,
            moved.as_chunks::<16>().0.iter().map(|r| &r[..]),
        )?;
        for ((_, at), c) in self.carried.iter().zip(&carried) {
            c.write(b, at, &counts, kept.iter().map(|&[s, i]| c.at(s, i)))?;
        }
        if let Some(key) = &self.kept {
            b.kept.push(Kept {
                key: key.clone(),
                from: kept.iter().map(|k| k.map(|v| v as i64)).collect(),
                counts,
            });
        }
        Ok(())
    }
}

/// A stage for the `deliver` of `ImageLane`, `TensorLane` or `Join`.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct DeliveryStage(Made);

#[derive(Clone)]
enum Made {
    Augment(Augment),
    BlockMasks(BlockMasks),
    FollowCrops(FollowCrops),
    Kernels(Kernels),
    Mixup(Mixup),
    Mosaic(Mosaic),
}

impl DeliveryStage {
    fn boxed(&self) -> BoxedStage {
        match self.0.clone() {
            Made::Augment(s) => Box::new(s),
            Made::BlockMasks(s) => Box::new(s),
            Made::FollowCrops(s) => Box::new(s),
            Made::Kernels(s) => Box::new(s),
            Made::Mixup(s) => Box::new(s),
            Made::Mosaic(s) => Box::new(s),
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
    #[pyo3(signature = (exec, images, followers=None, salt=0))]
    fn augment(
        exec: &crate::engine::AugmentExec,
        images: Vec<(At, bool)>,
        followers: Option<Followers<'_>>,
        salt: u64,
    ) -> Self {
        DeliveryStage(Made::Augment(Augment {
            exec: exec.inner.clone(),
            images,
            followers: followers.map(|(e, t)| (e.inner.clone(), t)),
            salt,
        }))
    }

    /// `targets` moved with the crops the decoder drew for `images`, as it did for the mask images `masks`.
    #[staticmethod]
    fn follow_crops(
        exec: &crate::engine::GeometricExec,
        images: At,
        masks: Vec<(String, At)>,
        targets: Vec<(Role, At)>,
        host: Vec<At>,
    ) -> Self {
        DeliveryStage(Made::FollowCrops(FollowCrops {
            exec: exec.inner.clone(),
            images,
            masks,
            targets,
            host,
        }))
    }

    /// The block masks of each of `images`: where it is, its random group's salt, and the keys of its masks and of how
    /// many patches each masks.
    #[staticmethod]
    fn block_masks(spec: BlockMaskSpec, images: Vec<MaskedImages>) -> Self {
        DeliveryStage(Made::BlockMasks(BlockMasks { spec, images }))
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

    /// Mosaics of `images` and `boxes`, with `exec` on `forebay.mosaic.kernels`. `carried`: the columns with one
    /// element per box, by batch key; each is (its rows, their lengths). `kept`: the key of the kept boxes' sources.
    #[staticmethod]
    fn mosaic(
        exec: &crate::engine::KernelExec,
        spec: MosaicSpec,
        images: At,
        boxes: Padded,
        carried: Vec<(String, Padded)>,
        kept: Option<String>,
    ) -> Self {
        DeliveryStage(Made::Mosaic(Mosaic {
            exec: exec.inner.clone(),
            kernels: exec.spec.clone(),
            spec,
            tabs: le_bytes(&mosaic_hsv_tables(), i32::to_le_bytes).into(),
            images,
            boxes,
            carried,
            kept,
        }))
    }

    /// The kernels of `exec` on `inputs`, in its spec's order; `outputs` says where what they return goes, and
    /// `name` is the stage's in reports.
    #[staticmethod]
    fn kernels(
        exec: &crate::engine::KernelExec,
        inputs: Vec<InputArg>,
        outputs: Vec<At>,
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

/// An engine's batches made ahead with no stage on them, once it is started.
pub(crate) struct Ahead<L: Engine>(Mutex<Option<Delivery<L::Batch, L::Error>>>);

impl<L: Engine> Default for Ahead<L> {
    fn default() -> Self {
        Ahead(Mutex::new(None))
    }
}

impl<L> Ahead<L>
where
    L: Engine<Batch: Send, Error: From<String> + Send> + Send + 'static,
{
    /// Keep up to `depth` of `lane`'s batches ready.
    pub(crate) fn start(
        &self,
        lane: Arc<Mutex<Option<L>>>,
        depth: usize,
        stop: Stop,
    ) -> PyResult<()> {
        let next = move || {
            let mut lane = lane.lock().unwrap();
            lane.as_mut().map(|l| l.next_batch()).transpose()
        };
        let d = Delivery::start(depth, next, Vec::new(), stop).map_err(err)?;
        *self.0.lock().unwrap() = Some(d);
        Ok(())
    }

    /// The next batch; None without a thread, `Some(None)` after its end.
    pub(crate) fn next(&self, py: Python<'_>) -> Option<Option<Result<L::Batch, L::Error>>> {
        locked(py, &self.0, |d| d.as_mut().map(|d| d.next_batch()))
    }

    /// End the thread, before its engine closes. The engine's stop must be set.
    pub(crate) fn close(&self) {
        drop(self.0.lock().unwrap().take());
    }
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

    /// Deliver `lane`'s batches.
    pub(crate) fn over_tensors(
        &self,
        lane: Arc<Mutex<Option<TensorLane>>>,
        finish: Finish<'_, '_>,
        stop: Stop,
    ) -> PyResult<()> {
        let next = move || match lane.lock().unwrap().as_mut().map(|l| l.next_batch()) {
            Some(b) => Ok(Some((vec![Part::Tensor(b.map_err(Error::Tensor)?)], None))),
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
            let (draws, rows) = match parts.first() {
                Some(p) => (keys.of(p)?, keys.rows(p)),
                None => (Vec::new(), 1),
            };
            Ok(Some(Batch {
                parts,
                joined,
                draws,
                rows,
                made: Vec::new(),
                host: Vec::new(),
                kept: Vec::new(),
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
