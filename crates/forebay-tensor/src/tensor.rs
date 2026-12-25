//! Tensor lane: precomputed tensors (latents, embeddings, features) as device batches.
//!
//! Each item's tensors are Lance blob columns of raw bytes with a fixed dtype and shape. IO streams
//! every tensor in ~1 MiB chunks (`read_stream`) into a pinned arena, `items_in_flight` items at
//! once; a copier thread copies each chunk straight into its place in the device batch tensor as it
//! lands and releases the chunk when the copy completes, so a whole tensor is never staged in host
//! memory and the staged bytes stay cache-resident (D1). Batches carry a ready event. How many
//! bytes are in flight is the main knob: see [`inflight`]. A compressed (FBZC) item decoded on the CPU
//! for a device batch goes into the lane's pinned staging ([`Staging`], `Tuning::tensor_pinned`), which
//! its copy reads directly.
//!
//! Small raw items for a GPU, and columns kept in device memory, are read a step at a time instead (the `packed`
//! module).
//!
//! On [`Device::Cpu`] no CUDA context exists: the arena is plain host memory, the copier copies
//! each chunk into a host batch buffer (handed out as a [`HostTensor`] that returns to the lane
//! when the consumer drops it).
use std::borrow::Borrow;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::Buf;
use forebay_core::logger::Wait;
use forebay_io::{Config as IoConfig, Read, Scheduler, StreamOpts};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::{Error, Result};
use forebay_core::arena::Region;
use forebay_gpu::pinned::PinnedRegion;
use forebay_runtime::dataset::Dataset;
use forebay_runtime::decode::ValuePool;
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Staging, Waiting,
};
use forebay_runtime::failures::Why;
use forebay_runtime::group::{PlanFeed, RowGroups, RowSelection};
use forebay_source::decoder::{Buffers, DType as SourceDType, Values};
use forebay_source::{
    Decision, Engine, Group, GroupKey, JoinPart, ReadyFeed, Recovery, Reports, Start, Stop,
};

/// How a tensor column's items are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TensorCodec {
    /// The item's bytes, read straight into place.
    #[default]
    Raw,
    /// An FBZC blob (`forebay_codec`): read compressed, decoded on the lane's CPU threads or, with
    /// [`TensorSpec::gpu_decompress`], on the GPU (nvCOMP + the unshuffle kernel).
    Fbzc,
}

/// One tensor column: blob column name, element type and per-item shape.
#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    /// How the column's items are stored (the manifest's lengths are the stored bytes).
    pub codec: TensorCodec,
    /// Decompress an FBZC column's items on the GPU (needs a CUDA device); else on the CPU.
    pub gpu_decompress: bool,
    /// Per-item shape; ragged: (max_len, *row) with items of up to max_len rows.
    pub shape: Vec<i64>,
    /// Items may hold fewer than shape[0] rows (whole rows): the rest of the slot is zero.
    pub ragged: bool,
}

impl TensorSpec {
    /// Bytes of a (full) item.
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * self.dtype.size()
    }

    /// Bytes of one row (ragged items hold whole rows).
    pub fn row_bytes(&self) -> usize {
        self.shape.iter().skip(1).product::<i64>() as usize * self.dtype.size()
    }

    /// Whether a stored item of `len` bytes can be read: raw items must fit; a compressed item's decoded size is
    /// known only from its blob.
    pub fn stored_ok(&self, len: usize) -> bool {
        match self.codec {
            TensorCodec::Raw => self.fits(len),
            TensorCodec::Fbzc => true,
        }
    }

    /// Whether a decoded item of `len` bytes fits this spec.
    pub fn fits(&self, len: usize) -> bool {
        if self.ragged {
            len <= self.bytes() && len.is_multiple_of(self.row_bytes().max(1))
        } else {
            len == self.bytes()
        }
    }
}

/// One step's layout: its slots, and each tensor's item shape and bytes.
#[derive(Debug, Clone)]
pub struct Layout {
    pub slots: usize,
    pub shapes: Vec<Vec<i64>>,
    pub bytes: Vec<usize>,
    /// The specs with this layout's shapes: what each of its items is read and checked as.
    pub specs: Arc<Vec<TensorSpec>>,
}

impl Layout {
    fn new(slots: usize, specs: &[TensorSpec], shapes: Vec<Vec<i64>>) -> Self {
        let bytes = specs
            .iter()
            .zip(&shapes)
            .map(|(s, sh)| sh.iter().product::<i64>().max(0) as usize * s.dtype.size())
            .collect();
        let specs = Arc::new(
            specs
                .iter()
                .zip(&shapes)
                .map(|(t, sh)| TensorSpec {
                    shape: sh.clone(),
                    ..t.clone()
                })
                .collect(),
        );
        Layout {
            slots,
            shapes,
            bytes,
            specs,
        }
    }
}

/// Steps whose slots and item shapes vary from step to step, each fixed within a step: a media plan's keys, each
/// with its batch size and, per tensor, its item shape (cached latents `[16, F', H', W']` per (frames, height,
/// width)). A step's layout is its rows' (every row of a step has the step's key).
#[derive(Debug, Clone)]
pub struct Keyed {
    /// Each row's layout: an index into `layouts`. `None`: a step has the layout of its number of slots (steps of
    /// sets of rows).
    pub of_row: Option<Arc<Vec<u32>>>,
    /// Per layout: its slots and each tensor's item shape.
    pub layouts: Vec<(usize, Vec<Vec<i64>>)>,
}

/// The lane's step layouts: [`TensorConfig::keyed`]'s, else one (the batch and the specs' shapes).
fn layouts(cfg: &TensorConfig) -> Vec<Layout> {
    match &cfg.keyed {
        Some(k) => k
            .layouts
            .iter()
            .map(|(n, shapes)| Layout::new(*n, &cfg.tensors, shapes.clone()))
            .collect(),
        None => vec![Layout::new(
            cfg.batch,
            &cfg.tensors,
            cfg.tensors.iter().map(|s| s.shape.clone()).collect(),
        )],
    }
}

/// The layout of a step of `rows` (0 without [`TensorConfig::keyed`]).
fn layout_of(keyed: Option<&Keyed>, rows: &[u64]) -> u32 {
    let (Some(k), Some(&first)) = (keyed, rows.first()) else {
        return 0;
    };
    match &k.of_row {
        Some(of) => of[first as usize],
        // (a step of another size than every layout's is refused when it begins)
        None => k
            .layouts
            .iter()
            .position(|(n, _)| *n == rows.len())
            .unwrap_or(0) as u32,
    }
}

/// Check the keyed layouts against the specs and the dataset's `rows`.
fn check_keyed(cfg: &TensorConfig, rows: u64) -> Result<()> {
    let Some(k) = &cfg.keyed else {
        return Ok(());
    };
    let bad = |m: String| Err(Error::Other(format!("tensor engine, keyed steps: {m}")));
    if cfg.plan_window.is_some() {
        return bad("a window plan makes its own batches".into());
    }
    if let Some(of) = &k.of_row {
        if of.len() as u64 != rows {
            return bad(format!("{} rows' layouts for {rows} rows", of.len()));
        }
        if let Some(&x) = of.iter().find(|&&x| x as usize >= k.layouts.len()) {
            return bad(format!("layout {x} of {}", k.layouts.len()));
        }
    }
    for (n, shapes) in &k.layouts {
        if *n == 0 || *n > cfg.batch || shapes.len() != cfg.tensors.len() {
            return bad(format!(
                "a layout of {n} slots and {} shapes (batch {}, {} tensors)",
                shapes.len(),
                cfg.batch,
                cfg.tensors.len()
            ));
        }
        for (s, sh) in cfg.tensors.iter().zip(shapes) {
            if sh.iter().any(|&d| d < 1) || (s.ragged && *sh != s.shape) {
                return bad(format!(
                    "{}: shape {sh:?} (axes of at least 1; a ragged column's shape is the same in every step)",
                    s.name
                ));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct TensorConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    pub tensors: Vec<TensorSpec>,
    pub batch: usize,
    pub seed: u64,
    pub start_step: u64,
    /// Data-parallel slice of every global step this lane reads.
    pub rank: forebay_runtime::Rank,
    pub shuffle: Shuffle,
    /// Items streaming at once (0: by the transport, see [`inflight`]).
    pub items_in_flight: usize,
    pub chunk: usize,
    /// Chunks in flight per tensor stream (0: by the transport).
    pub window: usize,
    pub arena_bytes: usize,
    /// Where batches are made: a CUDA device, or the CPU (host batches).
    pub device: Device,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Window plan (block reads + batches composed in memory with reuse and rules).
    pub plan_window: Option<forebay_runtime::window_io::WindowSpec>,
    /// Expected uses per epoch of each row (0 = excluded); None: every row once.
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// CPU threads that decode compressed items at once (0: this machine's cores).
    pub threads: usize,
    /// libnvcomp to load for GPU decompression (None: the loader's search path).
    pub nvcomp_lib: Option<PathBuf>,
    /// Dataset columns delivered with every batch (`Pipeline.fields`), gathered by the batch's rows.
    pub fields: Vec<forebay_runtime::device::FieldColumn>,
    /// What a failed example becomes (see [`forebay_source::example`]).
    pub failures: forebay_source::example::Policy,
    /// Where failed samples are recorded.
    pub failure_log: forebay_runtime::failures::FailureLog,
    /// Steps of several layouts (a media plan's keys), each step's from its rows; None: every step is `batch`
    /// items of the specs' shapes.
    pub keyed: Option<Keyed>,
    /// Steps of sets of rows, in place of the plan's (`batch` is then their most rows, and `keyed` their layouts).
    pub sets: Option<Arc<forebay_plan::sets::SetPlan>>,
}

impl TensorConfig {
    pub fn new(uri: impl Into<String>, batch: usize, tensors: Vec<TensorSpec>) -> Self {
        TensorConfig {
            draws: Default::default(),
            fields: Vec::new(),
            failures: Default::default(),
            failure_log: Default::default(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            tensors,
            batch,
            seed: 0,
            start_step: 0,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            items_in_flight: 0,
            chunk: 1 << 20,
            window: 0,
            arena_bytes: 256 << 20,
            device: Device::Cuda(0),
            max_batches_out: 3,
            io_limit: 32,
            plan_window: None,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            tuning: Default::default(),
            threads: 0,
            nvcomp_lib: None,
            keyed: None,
            sets: None,
        }
    }
}

pub struct TensorBatch {
    pub step: u64,
    /// One per [`TensorSpec`], shape [B, *spec.shape].
    pub tensors: Vec<(String, BatchTensor)>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub failures: usize,
    /// Failed examples replaced, whole, by another of the batch, as (slot, source slot) pairs.
    pub replaced: Vec<(usize, usize)>,
    /// Failed examples delivered zeroed, with their planned identity (slots; see [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
    /// The epoch of each item (its position's).
    pub epochs: Vec<u32>,
    /// This rank's real items in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
    /// The batch's dataset fields (`Pipeline.fields`): one tensor of its items' values per column.
    pub fields: Vec<(String, BatchTensor)>,
    /// Per tensor column: each item's rows (ragged columns; empty for the others).
    pub ragged_lens: Vec<Vec<i64>>,
}

/// (object, offset, len) per tensor column, per row.
use forebay_runtime::rows::Locs;

/// Open the tensor source: its dataset, object names, per-row tensor locations, and the rows'
/// `label` column if the manifest has one.
#[allow(clippy::type_complexity)]
fn open_tensors(
    cfg: &TensorConfig,
    rt: &tokio::runtime::Runtime,
) -> Result<(
    Dataset,
    Vec<Arc<str>>,
    Locs,
    Option<forebay_manifest::IntColumn>,
)> {
    let ds = Dataset::open(
        &cfg.uri,
        cfg.endpoint.as_deref(),
        &cfg.region,
        cfg.manifest.as_ref(),
        rt,
    )?;
    let (objects, locs) = forebay_runtime::rows::manifest_locs(
        &ds.manifest,
        &cfg.tensors
            .iter()
            .map(|t| t.name.clone())
            .collect::<Vec<_>>(),
        &cfg.uri,
    )?;
    let labels = forebay_manifest::Manifest::open(&ds.manifest)
        .ok()
        .and_then(|m| m.int_column("label"));
    Ok((ds, objects, locs, labels))
}

/// Repeats of the rows: cfg.weights (expected uses per epoch) or once each.
fn repeats_of(cfg: &TensorConfig, n: u64) -> Result<Repeats> {
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(w)),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} rows",
            w.len()
        ))),
        None => Ok(Repeats::once(n)),
    }
}

/// The window plan of a tensor dataset (blocks: runs of adjacent rows by their tensors' bytes).
fn tensor_window(cfg: &TensorConfig, locs: &Locs) -> Result<Option<Arc<forebay_plan::WindowPlan>>> {
    let Some(spec) = &cfg.plan_window else {
        return Ok(None);
    };
    let n = locs.len() as u64;
    if let Some(p) = forebay_runtime::window_io::shared_plan(spec, n)? {
        return Ok(Some(p));
    }
    // (window plans size their windows by every row's bytes: one pass over the rows)
    let lens: Vec<u64> = (0..n)
        .map(|r| locs.row(r).iter().map(|l| l.2 as u64).sum())
        .collect();
    Ok(Some(Arc::new(
        forebay_runtime::window_io::build_plan(
            cfg.seed,
            cfg.batch as u64 * cfg.rank.size,
            spec,
            &lens,
            repeats_of(cfg, n)?,
            || Arc::new(vec![0; n as usize]),
        )?
        .with_last(cfg.last),
    )))
}

/// Bytes in flight are the main knob, and the two kinds of source want opposite amounts. Local
/// files (page cache) want few: staged chunks then stay in L3 between the pread that fills them and
/// the DMA that drains them, instead of costing three DRAM passes per byte (latents, 8.4 MB items:
/// 32 MiB in flight 85% of pinned H2D, 64 MiB 60%, ~8 MiB 97%). Remote stores want latency x
/// bandwidth (rustfs + 20 ms: 32 MiB 0.5-0.8 GB/s, 64 MiB 0.95, the store's ceiling). Returns (items
/// in flight, chunks per tensor stream); a non-zero config value wins.
pub fn inflight(cfg: &TensorConfig) -> (usize, usize) {
    let t = &cfg.tuning;
    let local = !cfg.uri.contains("://") || cfg.uri.starts_with("file://");
    let chunk = t.chunk.unwrap_or(cfg.chunk);
    let window = match cfg.window {
        0 if local => t.local_window.unwrap_or(2),
        0 => t.remote_window.unwrap_or(8),
        w => w,
    }
    .max(1);
    let items = match cfg.items_in_flight {
        0 => {
            let per_item: usize = largest_items(cfg)
                .iter()
                .map(|b| (*b).clamp(1, window * chunk))
                .sum();
            let budget = if local {
                t.local_staged.unwrap_or(8 << 20)
            } else {
                t.remote_staged.unwrap_or(64 << 20)
            };
            (budget / per_item.max(1)).clamp(if local { 2 } else { 4 }, 64)
        }
        n => n,
    };
    (items, window)
}

/// Per tensor: its largest item over the lane's layouts.
fn largest_items(cfg: &TensorConfig) -> Vec<usize> {
    let ls = layouts(cfg);
    (0..cfg.tensors.len())
        .map(|c| ls.iter().map(|l| l.bytes[c]).max().unwrap_or(0))
        .collect()
}

/// Per tensor: its largest batch over the lane's layouts (the bytes of its batch buffers).
fn largest_batches(cfg: &TensorConfig) -> Vec<usize> {
    let ls = layouts(cfg);
    (0..cfg.tensors.len())
        .map(|c| ls.iter().map(|l| l.slots * l.bytes[c]).max().unwrap_or(0))
        .collect()
}

fn tensor_plan(cfg: &TensorConfig, shuffle: Shuffle, n: u64) -> Arc<Plan<PerSample>> {
    Arc::new(
        Plan::new(
            PerSample(n),
            repeats_of(cfg, n).expect("weights checked when the engine was built"),
            PlanConfig {
                seed: cfg.seed,
                global_batch: cfg.batch as u64 * cfg.rank.size,
                shuffle,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
                draws: cfg.draws,
            },
        )
        .with_last(cfg.last)
        .with_order(cfg.order.clone())
        .with_groups(cfg.mixture.clone()),
    )
}

/// The lane's groups: each step's rows, from the plan or the window plan.
fn row_groups(
    cfg: &TensorConfig,
    plan: &Arc<Plan<PerSample>>,
    window: Option<&Arc<forebay_plan::WindowPlan>>,
) -> RowGroups {
    RowGroups::new(
        plan.clone(),
        window.cloned(),
        cfg.batch as u64,
        cfg.rank,
        cfg.seed,
        cfg.draws,
    )
    .with_sets(cfg.sets.clone())
}

/// Per planned item, in step order.
#[derive(Debug, Clone, Default)]
pub struct TensorSampleTable {
    pub step: Vec<u64>,
    pub slot: Vec<u32>,
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub row: Vec<u64>,
    /// The row's `label` column (-1 without one).
    pub label: Vec<i64>,
    /// Bytes of the item's tensors, and whether every tensor has the configured size (else the
    /// lane fails the item).
    pub bytes: Vec<u64>,
    pub ok: Vec<bool>,
}

/// Per step: tensor reads and the GETs they take. The lane streams each tensor on its own, one
/// request per `part_size` segment (no merging across items or tensors).
#[derive(Debug, Clone, Default)]
pub struct TensorStepTable {
    pub step: Vec<u64>,
    pub samples: Vec<u32>,
    pub reads: Vec<u32>,
    pub bytes: Vec<u64>,
    pub gets: Vec<f64>,
    pub fetched: Vec<f64>,
}

/// What a tensor lane will read, without reading or a GPU.
/// The read arena (window plans: at least the window reader's).
fn arena_size(cfg: &TensorConfig) -> usize {
    match (cfg.tuning.read_arena, &cfg.plan_window) {
        (Some(b), _) => b,
        (None, Some(w)) => forebay_runtime::window_io::arena_bytes(w, cfg.arena_bytes),
        (None, None) => cfg.arena_bytes,
    }
}

/// Whether every row of the lane's (raw) columns stays in device memory (`Tuning::gpu_pool`).
fn pooled(cfg: &TensorConfig, rows: u64) -> bool {
    let cap = cfg.tuning.gpu_pool.unwrap_or(0) as u64;
    let need = rows * cfg.tensors.iter().map(|s| s.bytes() as u64).sum::<u64>();
    if cap > 0 && need > cap {
        log::warn!(
            "pools.gpu_pool_mb is off for the tensor columns: every row takes {} MiB, and the pool is {} MiB",
            need.div_ceil(1 << 20),
            cap >> 20
        );
    }
    need <= cap
}

/// Host batches per tensor on the CPU: the device pool's count, plus the max_batches_out batches
/// the consumer may hold as its HostTensors (as the image lane's staging).
fn host_outputs(cfg: &TensorConfig) -> usize {
    2 * cfg.max_batches_out.max(1)
}

/// What the tensor lane holds while it runs (see forebay_runtime::footprint).
pub fn footprint(cfg: &TensorConfig) -> Vec<forebay_runtime::footprint::Use> {
    use forebay_runtime::footprint::{Place, Use, staging_place};
    let gpu = cfg.device != Device::Cpu;
    let batch: u64 = largest_batches(cfg).iter().map(|&b| b as u64).sum();
    let mut v = vec![Use::new(
        "read arena",
        staging_place(gpu),
        arena_size(cfg) as u64,
        true,
        "io.read_arena_mb",
    )];
    v.push(if gpu {
        Use::new(
            "output batches",
            Place::Gpu,
            batch * cfg.max_batches_out as u64,
            false,
            "loader.max_batches_out",
        )
    } else {
        Use::new(
            "output batches",
            Place::Host,
            batch * host_outputs(cfg) as u64,
            true,
            "loader.max_batches_out",
        )
    });
    if gpu && let Some(bytes) = cfg.tuning.gpu_pool.filter(|&b| b > 0) {
        v.push(Use::new(
            "decoded pool",
            Place::Gpu,
            bytes as u64,
            false,
            "pools.gpu_pool_mb",
        ));
    }
    v
}

pub struct TensorPlanner {
    window: Option<Arc<forebay_plan::WindowPlan>>,
    cfg: TensorConfig,
    /// The steps' layouts (see [`Keyed`]).
    layouts: Vec<Layout>,
    locs: Locs,
    labels: Option<forebay_manifest::IntColumn>,
    plan: Arc<Plan<PerSample>>,
    /// Each step's rows: the groups the lane's IO task takes.
    groups: RowGroups,
    /// The coalescing gap of the lane's reads.
    gap: u64,
}

impl TensorPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: this lane makes its batches its own way (window plans).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.window.is_some() {
            return None;
        }
        forebay_runtime::row_positions(&self.plan, row, epochs)
    }

    /// What the lane holds while it runs (see forebay_runtime::footprint).
    pub fn footprint(&self) -> Vec<forebay_runtime::footprint::Use> {
        footprint(&self.cfg)
    }

    /// The window plan the planner composes batches from (none: a classic plan).
    pub fn window_plan(&self) -> Option<&Arc<forebay_plan::WindowPlan>> {
        self.window.as_ref()
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        forebay_runtime::epoch_first_step(
            self.window.as_deref(),
            |e| self.plan.epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        forebay_runtime::epoch_samples(self.window.as_deref(), |e| self.plan.epoch_samples(e), e)
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        forebay_runtime::valid_items(
            self.window.as_deref(),
            |s, d, r| self.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see forebay_runtime::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.plan;
        forebay_runtime::epochs_of(
            self.window.as_deref(),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    pub fn new(cfg: TensorConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (ds, _, locs, labels) = open_tensors(&cfg, &rt)?;
        let gap = cfg.tuning.gap(&*ds.transport);
        if locs.is_empty() {
            return Err(Error::Other("empty dataset".into()));
        }
        repeats_of(&cfg, locs.len() as u64)?;
        check_keyed(&cfg, locs.len() as u64)?;
        let plan = tensor_plan(&cfg, cfg.shuffle, locs.len() as u64);
        let window = tensor_window(&cfg, &locs)?;
        let groups = row_groups(&cfg, &plan, window.as_ref());
        Ok(TensorPlanner {
            layouts: layouts(&cfg),
            groups,
            gap,
            window,
            cfg,
            locs,
            labels,
            plan,
        })
    }

    pub fn len(&self) -> u64 {
        self.locs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.locs.is_empty()
    }

    pub fn batch(&self) -> usize {
        self.cfg.batch
    }

    /// Whether every tensor of row `r` (its locations `row`) can be read into its slot of the row's layout.
    fn stored_ok(&self, r: u64, row: &[(u32, u64, u32)]) -> bool {
        let lay = &self.layouts[layout_of(self.cfg.keyed.as_ref(), &[r]) as usize];
        lay.specs
            .iter()
            .zip(row)
            .all(|(s, l)| s.stored_ok(l.2 as usize))
    }

    /// tables() for a window plan; a window's block reads count at its first viewed step.
    fn window_tables(
        &self,
        wp: &forebay_plan::WindowPlan,
        start: Option<u64>,
        steps: u64,
    ) -> (TensorSampleTable, TensorStepTable) {
        let cfg = &self.cfg;
        let io = IoConfig::default();
        let s0 = start.unwrap_or(cfg.start_step);
        let (mut st, mut tt) = (TensorSampleTable::default(), TensorStepTable::default());
        let mut seen: std::collections::BTreeSet<(u32, u32)> = Default::default();
        for s in s0..s0 + steps {
            let grp = self.groups.group(s);
            let b = grp
                .selection
                .window
                .as_ref()
                .expect("a window plan's groups keep its batch");
            let mut bytes = 0u64;
            for (i, x) in grp.selection.uses.iter().enumerate() {
                let row = &self.locs.row(x.row);
                let item: u64 = row.iter().map(|l| l.2 as u64).sum();
                let ok = self.stored_ok(x.row, row);
                st.step.push(s);
                st.slot.push(i as u32);
                st.position.push(x.position);
                st.epoch.push(x.epoch);
                st.row.push(x.row);
                st.label
                    .push(self.labels.as_ref().map_or(-1, |l| l.get(x.row)));
                st.bytes.push(item);
                st.ok.push(ok);
                bytes += item;
            }
            let (mut gets, mut fetched) = (0f64, 0f64);
            if seen.insert((b.epoch, b.window)) {
                // Each block's tensors, merged as read_many merges them (no objects kept here:
                // offsets within one object merge, so count by object index).
                let mut reqs = Vec::new();
                for (blk, _) in wp.window_reads(b.epoch, b.window) {
                    for u in wp.read_units(blk as usize) {
                        for &(o, off, len) in &self.locs.row(u) {
                            reqs.push(Read::new(format!("{o}"), off..off + len as u64));
                        }
                    }
                }
                for (gr, _) in forebay_io::coalesce(&reqs, self.gap, io.max_coalesced) {
                    gets += 1.0;
                    fetched += (gr.range.end - gr.range.start) as f64;
                }
            }
            tt.step.push(s);
            tt.samples.push(grp.selection.uses.len() as u32);
            tt.reads
                .push((grp.selection.uses.len() * cfg.tensors.len()) as u32);
            tt.bytes.push(bytes);
            tt.gets.push(gets);
            tt.fetched.push(fetched);
        }
        (st, tt)
    }

    /// Steps [start, start + steps) (`start`: the configured start step if None), with `shuffle`
    /// (default: the configured one).
    pub fn tables(
        &self,
        start: Option<u64>,
        steps: u64,
        shuffle: Option<Shuffle>,
    ) -> (TensorSampleTable, TensorStepTable) {
        let cfg = &self.cfg;
        if let (Some(wp), None) = (&self.window, shuffle) {
            return self.window_tables(wp, start, steps);
        }
        let groups = match shuffle {
            Some(sh) => row_groups(cfg, &tensor_plan(cfg, sh, self.len()), None),
            None => self.groups.clone(),
        };
        let part = cfg.tuning.io(IoConfig::default()).part_size as u64;
        let b = cfg.batch as u64;
        let s0 = start.unwrap_or(cfg.start_step);
        let (mut st, mut tt) = (TensorSampleTable::default(), TensorStepTable::default());
        for step in s0..s0 + steps {
            let (mut reads, mut bytes, mut gets) = (0u32, 0u64, 0f64);
            for (slot, it) in groups.group(step).selection.uses.iter().enumerate() {
                let row = &self.locs.row(it.row);
                let ok = self.stored_ok(it.row, row);
                let item_bytes: u64 = row.iter().map(|l| l.2 as u64).sum();
                if ok {
                    reads += row.len() as u32;
                    bytes += item_bytes;
                    gets += row
                        .iter()
                        .map(|l| (l.2 as u64).div_ceil(part).max(1))
                        .sum::<u64>() as f64;
                }
                st.step.push(step);
                st.slot.push(slot as u32);
                st.position.push(it.position);
                st.epoch.push(it.epoch);
                st.row.push(it.row);
                st.label
                    .push(self.labels.as_ref().map_or(-1, |l| l.get(it.row)));
                st.bytes.push(item_bytes);
                st.ok.push(ok);
            }
            tt.step.push(step);
            tt.samples.push(b as u32);
            tt.reads.push(reads);
            tt.bytes.push(bytes);
            tt.gets.push(gets);
            tt.fetched.push(bytes as f64);
        }
        (st, tt)
    }
}

/// A chunk for the copier: which step / slot / tensor, the byte offset inside that tensor.
enum Msg {
    Chunk {
        step: u64,
        slot: usize,
        col: usize,
        at: usize,
        buf: Buf,
    },
    /// Host batches: `n` bytes of the item's tensor `col` already copied into place by the IO thread that read
    /// them (see `HostDsts`); the copier only counts them.
    Copied {
        step: u64,
        slot: usize,
        col: usize,
        n: usize,
    },
    /// A compressed item decoded: `data` holds its `n` bytes (in the slot already, or to copy there); the rest of
    /// the slot is zeroed and `n` is its length.
    Decoded {
        step: u64,
        slot: usize,
        col: usize,
        data: Decoded,
    },
    /// A compressed item for GPU decompression: its stored bytes (a pinned arena buffer). The copier
    /// queues it, and decompresses the queue with one nvCOMP call (see `GpuDecode`).
    Compressed {
        step: u64,
        slot: usize,
        col: usize,
        buf: Buf,
    },
    /// The item's tensor `col` failed (or had the wrong size): zero its slot.
    Fail {
        step: u64,
        slot: usize,
        col: usize,
        why: Why,
    },
    /// A ragged item of `len` bytes (< the slot): zero the slot's rest; its chunks follow.
    Short {
        step: u64,
        slot: usize,
        col: usize,
        len: usize,
    },
    /// Output buffers of `step` (one per tensor), sent before any of its chunks. Taken by the IO
    /// stage in step order, so the copier never blocks on the pool (a straggler item cannot leave
    /// the copier waiting for a buffer while older steps still need it).
    Begin {
        step: u64,
        outs: Vec<Out>,
        delivered: Delivered,
    },
}

/// What a step's batch reports besides its tensors, from the step's group: its rows, their stream positions and
/// epochs, and its real items (a prefix).
pub(crate) struct Delivered {
    pub(crate) rows: Vec<u64>,
    positions: Vec<u64>,
    epochs: Vec<u32>,
    valid: u64,
}

impl Delivered {
    pub(crate) fn of(
        g: &Group<RowSelection>,
        window: Option<&forebay_plan::WindowPlan>,
        plan: &Plan<PerSample>,
        global_batch: u64,
    ) -> Self {
        let positions = g.selection.positions();
        Delivered {
            rows: g.selection.rows(),
            // (a set's rows have positions of their own, not the plan's)
            epochs: match g.selection.size {
                Some(_) => g.selection.epochs(),
                None => forebay_runtime::epochs_of(
                    window,
                    |p| plan.epoch_of(p),
                    global_batch,
                    &positions,
                ),
            },
            positions,
            valid: g.valid_prefix as u64,
        }
    }
}

/// A decoded compressed item.
enum Decoded {
    /// Decoded straight into its slot (host batches): this many bytes.
    InSlot(usize),
    /// Decoded into memory of its own (on a GPU, the lane's pinned staging while it has room), to copy into the
    /// slot.
    Own(Values),
}

thread_local! {
    /// A decoding thread's scratch for filtered blobs (grown, never shrunk).
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Decode a compressed item (`blob`, the stored bytes) of `spec`: into `slot` (the item's slot, a host batch) when
/// given, else into memory of its own from `values`. None: the blob is corrupt or its decoded size does not fit the
/// spec.
fn decode_item(
    spec: &TensorSpec,
    blob: &[u8],
    slot: Option<forebay_core::BufMut>,
    values: &impl Buffers,
) -> std::result::Result<Decoded, Why> {
    if blob.is_empty() {
        // (an absent value: no rows)
        return match spec.fits(0) {
            true => Ok(Decoded::Own(Values::U8(Vec::new()))),
            false => Err(misfit(spec, 0)),
        };
    }
    let total = forebay_codec::parse(blob).map_err(Why::decode)?.total;
    if !spec.fits(total) {
        return Err(misfit(spec, total));
    }
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        match slot {
            Some(mut dst) => {
                let mut part = dst.split_to(total);
                forebay_codec::decode_into(blob, &mut part, &mut sc).map_err(Why::decode)?;
                Ok(Decoded::InSlot(total))
            }
            None => {
                let mut v = values.zeros(SourceDType::U8, total);
                forebay_codec::decode_into(blob, v.as_mut::<u8>().expect("uint8 values"), &mut sc)
                    .map_err(Why::decode)?;
                Ok(Decoded::Own(v))
            }
        }
    })
}

/// CPU threads decoding compressed items at once: `cfg.threads`, else this machine's cores.
fn decode_threads(cfg: &TensorConfig) -> usize {
    match cfg.threads {
        0 => std::thread::available_parallelism().map_or(4, |n| n.get()),
        n => n,
    }
}

/// Decode `blob` on a blocking thread, with at most `slots` decodes running at once.
async fn decode_blocking(
    slots: Arc<tokio::sync::Semaphore>,
    spec: TensorSpec,
    blob: Option<Buf>,
    slot: Option<forebay_core::BufMut>,
    values: Arc<ValuePool>,
) -> std::result::Result<Decoded, Why> {
    let _permit = slots.acquire_owned().await.map_err(Why::decode)?;
    tokio::task::spawn_blocking(move || {
        let bytes: &[u8] = blob.as_deref().unwrap_or(&[]);
        decode_item(&spec, bytes, slot, &*values)
    })
    .await
    .map_err(Why::decode)?
}

/// Why an item of `len` decoded bytes is not one of `spec`'s.
pub(crate) fn misfit(spec: &TensorSpec, len: usize) -> Why {
    let row = spec.row_bytes();
    if spec.ragged && len > spec.bytes() && row > 0 && len.is_multiple_of(row) {
        // (a crowded sample is not a damaged one: replacing it would quietly leave it out of training)
        return Why::option(format!(
            "it has {} rows, more than pad={}: pad to at least the longest sample's (forebay.Tensor(pad=))",
            len / row,
            spec.shape[0],
        ));
    }
    Why::decode(format!(
        "{len} bytes, and shape {:?} of {:?} takes {}{}",
        spec.shape,
        spec.dtype,
        if spec.ragged {
            "whole rows, at most "
        } else {
            ""
        },
        spec.bytes()
    ))
}

/// The message for a compressed item read as `blob` (None: the read failed): to the copier for GPU
/// decompression when the column has it on, else decoded here on the CPU.
async fn compressed_msg(
    slots: Arc<tokio::sync::Semaphore>,
    spec: TensorSpec,
    at: (u64, usize, usize),
    blob: std::result::Result<Option<Buf>, Why>,
    slot_buf: Option<forebay_core::BufMut>,
    values: Arc<ValuePool>,
) -> Msg {
    let (step, slot, col) = at;
    let blob = match blob {
        Ok(Some(buf)) if spec.gpu_decompress && !buf.is_empty() => {
            return Msg::Compressed {
                step,
                slot,
                col,
                buf,
            };
        }
        Ok(b) => b,
        Err(why) => {
            return Msg::Fail {
                step,
                slot,
                col,
                why,
            };
        }
    };
    match decode_blocking(slots, spec, blob, slot_buf, values).await {
        Ok(data) => Msg::Decoded {
            step,
            slot,
            col,
            data,
        },
        Err(why) => Msg::Fail {
            step,
            slot,
            col,
            why,
        },
    }
}

/// Host batches (Device::Cpu): each pending step's slots, per tensor then per slot, made by the IO task before the
/// step's reads start. Each item reads straight into its slot (`Scheduler::read_into`), so the bytes land in the
/// batch with no staging copy, and the copier only counts them. The copier removes a step once it is complete.
type HostDsts =
    Arc<std::sync::Mutex<std::collections::HashMap<u64, Vec<Vec<Option<forebay_core::BufMut>>>>>>;

/// A host batch region lent to a one-step arena, which splits it into the step's slots.
struct BatchRegion(Arc<PinnedRegion>);

// SAFETY: a PinnedRegion is GRANULE-aligned, never moves, and is valid while the Arc lives. During the step the
// region is written only through the arena's slot pieces, or by the copier in ranges no live piece covers (the
// unread rest of a short item; a failed item's slot after its read returned). The consumer reads it only after
// the copier counted every slot, when no piece is left.
unsafe impl Region for BatchRegion {
    fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// The slots of a host batch of `layout`, per tensor then per slot (None for device batches).
fn host_slots(outs: &[Out], layout: &Layout) -> Option<Vec<Vec<Option<forebay_core::BufMut>>>> {
    let batch = layout.slots;
    outs.iter()
        .zip(&layout.bytes)
        .map(|(o, &tb)| {
            let Out::Host(r) = o else { return None };
            let arena = forebay_core::Arena::new(BatchRegion(r.clone()));
            let mut whole = arena.alloc_blocking(tb * batch).ok()?;
            assert_eq!(
                whole.as_ptr(),
                r.as_ptr() as *const u8,
                "slot 0 at the region's start"
            );
            Some((0..batch).map(|_| Some(whole.split_to(tb))).collect())
        })
        .collect()
}

/// One tensor's batch buffer: pooled device memory, or a host region (Device::Cpu).
pub(crate) enum Out {
    Cuda(CudaSlice<u8>),
    Host(Arc<PinnedRegion>),
}

/// Where the lane's batch buffers come from: the device pools (one per tensor), or per tensor a
/// channel of host regions the consumer's HostTensors send back.
#[derive(Clone)]
pub(crate) enum Outs {
    Cuda {
        pools: Vec<BufferPool>,
        stream: Arc<CudaStream>,
        ctx: Arc<CudaContext>,
    },
    Host(Vec<HostFree>),
}

impl Outs {
    /// One batch buffer per tensor (blocks until the consumer released one).
    pub(crate) fn get(&self) -> Result<Vec<Out>> {
        match self {
            Outs::Cuda { pools, stream, ctx } => {
                let _ = ctx.bind_to_thread();
                pools
                    .iter()
                    .map(|p| Ok(Out::Cuda(p.get(stream)?)))
                    .collect()
            }
            Outs::Host(free) => free.iter().map(|f| Ok(Out::Host(f.take()?))).collect(),
        }
    }

    fn close(&self) {
        match self {
            Outs::Cuda { pools, .. } => pools.iter().for_each(BufferPool::close),
            Outs::Host(free) => free.iter().for_each(HostFree::close),
        }
    }
}

pub(crate) struct Pending {
    outs: Vec<Out>,
    ptrs: Vec<u64>,
    /// The step's layout, its slots and each tensor's slot bytes.
    layout: u32,
    slots: usize,
    tb: Vec<usize>,
    /// Bytes still to arrive for the whole batch.
    left: usize,
    /// Bytes delivered per (slot, tensor), and whether that tensor failed (later chunks ignored).
    got: Vec<usize>,
    failed: Vec<bool>,
    fails: usize,
    /// Decoded bytes per (slot, tensor) of the compressed columns (0 for the others and for failures).
    lens: Vec<usize>,
    delivered: Delivered,
    /// Failed examples of the valid prefix and their substitutes, (slot, source slot) (see `Copier::settle`).
    replaced: Vec<(usize, usize)>,
    /// Failed examples zeroed (slots; see `Copier::settle`).
    zeroed: Vec<usize>,
    /// The error of a step that lost every example (`OnFailure::Replace`), raised when the consumer reaches it.
    lost: Option<Error>,
}

/// Finished steps, on their way to the consumer.
pub(crate) type Finished = SyncSender<(u64, Pending, Option<CudaEvent>)>;

pub(crate) struct Copier {
    /// The lane's context and stream (None: host batches, chunks copied on this thread).
    /// (One Arc: a chunk's copy clones it once, as it cloned the stream.)
    cuda: Option<Arc<(Arc<CudaContext>, Arc<CudaStream>)>>,
    specs: Vec<TensorSpec>,
    /// The steps' layouts (see [`Keyed`]), and each row's.
    layouts: Arc<Vec<Layout>>,
    keyed: Option<Keyed>,
    sets: Option<Arc<forebay_plan::sets::SetPlan>>,
    /// What a failed example becomes.
    policy: forebay_source::example::Policy,
    log: forebay_runtime::failures::FailureLog,
    /// Copies in flight and the host memory each copies from.
    inflight: VecDeque<(CudaEvent, Held)>,
    /// Retired copies' events, recorded again for later chunks (creating and destroying an event per chunk takes
    /// a driver lock).
    spare: Vec<CudaEvent>,
    steps: BTreeMap<u64, Pending>,
    host_dsts: HostDsts,
    /// GPU decompression of the columns that have it (None: no column does).
    gpu: Option<GpuDecode>,
    /// Where compressed items decoded on the CPU go before their copy into a device batch.
    values: Arc<ValuePool>,
    /// Compressed items waiting for the next decompression call.
    queued: Vec<Queued>,
    /// Why the copier stopped (a group that lost every example, a failed copy): the consumer's error.
    fault: Fault,
}

/// Host memory a copy in flight reads.
enum Held {
    /// A streamed chunk (pinned arena memory).
    Chunk { _buf: Buf },
    /// A compressed item decoded into pinned staging (given back when dropped).
    Decoded { _values: Values },
}

/// The copier's error, for the consumer that finds it stopped.
type Fault = Arc<Mutex<Option<String>>>;

/// A compressed item queued for GPU decompression: its blob and parsed header.
struct Queued {
    step: u64,
    slot: usize,
    col: usize,
    buf: Buf,
    header: forebay_codec::Header,
}

/// GPU decompression of FBZC tensor items: nvCOMP's batched zstd (every chunk of the queued items
/// in one call), then the byte unshuffle kernel the image lane uses for FBZC extras. Items that
/// need no unshuffle decompress straight into their slot.
struct GpuDecode {
    nvcomp: Arc<forebay_gpu::nvcomp::Nvcomp>,
    zstd: Option<forebay_gpu::nvcomp::ZstdBatch>,
    unshuffle: forebay_gpu::triton::Kernel,
    /// Host copy of a call's device bytes: [nvCOMP tables | statuses | compressed chunks].
    host: Vec<u8>,
    /// Device copy of `host`.
    stage: CudaSlice<u8>,
    /// Decompressed items that still need the unshuffle.
    region: CudaSlice<u8>,
}

/// Alignment of the compressed chunks (nvCOMP's input alignment is at most this) and of the
/// decompressed items in the region.
const CHUNK_ALIGN: usize = 16;
const REGION_ALIGN: usize = 256;

/// How the copier takes a compressed item.
enum Admit {
    /// Decompress it on the GPU.
    Gpu(forebay_codec::Header),
    /// Decode it on the CPU (a filter, chunk size or frame the GPU path does not take).
    Cpu,
    /// Corrupt, or its decoded size does not fit the column.
    Fail(Why),
}

impl Copier {
    /// Where item `buf` of column `col` goes, for a slot of `bytes`. The decoded size is checked here, before
    /// anything is written: nothing a blob says can make the GPU write outside its slot.
    fn admit(&self, spec: &TensorSpec, buf: &[u8]) -> Admit {
        let Some(g) = &self.gpu else {
            return Admit::Cpu;
        };
        let h = match forebay_codec::parse(buf) {
            Ok(h) => h,
            Err(e) => return Admit::Fail(Why::decode(e)),
        };
        if !spec.fits(h.total) {
            return Admit::Fail(misfit(spec, h.total));
        }
        // (nvCOMP can fault on a malformed frame: the CPU decodes, or fails, any that is not well formed)
        if !h
            .frames
            .iter()
            .enumerate()
            .all(|(i, f)| forebay_codec::zstd_frame_ok(&buf[f.clone()], h.chunk_len(i)))
        {
            return Admit::Cpu;
        }
        let out_align = g.nvcomp.alignments.1.max(1);
        let elem_ok = matches!(
            h.filter,
            forebay_codec::Filter::None | forebay_codec::Filter::Shuffle { .. }
        );
        if elem_ok && (h.frames.len() <= 1 || h.chunk.is_multiple_of(out_align)) {
            Admit::Gpu(h)
        } else {
            Admit::Cpu
        }
    }

    /// Decompress the queued items on the GPU and finish them: the steps that complete.
    fn flush(&mut self) -> Result<Vec<(u64, Pending)>> {
        let items = std::mem::take(&mut self.queued);
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let _span = forebay_core::trace::span(c"tensor.gpu_decode");
        let sizes = self.decode_gpu(&items)?;
        let mut done = Vec::new();
        for (q, n) in items.iter().zip(sizes) {
            let (step, slot, col) = (q.step, q.slot, q.col);
            let m = match n {
                Some(n) => Msg::Decoded {
                    step,
                    slot,
                    col,
                    data: Decoded::InSlot(n),
                },
                None => Msg::Fail {
                    step,
                    slot,
                    col,
                    why: Why::decode("nvCOMP could not decompress it"),
                },
            };
            done.extend(self.handle(m)?);
        }
        Ok(done)
    }

    /// Decompress `items` into their slots: per item its decoded bytes, None when a chunk failed.
    fn decode_gpu(&mut self, items: &[Queued]) -> Result<Vec<Option<usize>>> {
        use forebay_gpu::triton::Arg::{I32, I64, Ptr};
        let Some(cuda) = self.cuda.clone() else {
            return Err(Error::Other(
                "GPU decompression without a CUDA engine".into(),
            ));
        };
        let stream = &cuda.1;
        // Items by (step, column, slot): the runs of neighbouring slots below are one launch each.
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by_key(|&i| (items[i].step, items[i].col, items[i].slot));
        let g = self.gpu.as_mut().expect("queued without GPU decompression");
        let out_align = g.nvcomp.alignments.1.max(1) as u64;
        let in_align = g.nvcomp.alignments.0.max(CHUNK_ALIGN);

        // Where each item decompresses: straight into its slot (no unshuffle), or into the region.
        struct Place {
            dst: u64,
            tb: usize,
            region: Option<usize>,
            stride: usize,
            elem: usize,
            first_chunk: usize,
        }
        let mut places: Vec<Option<Place>> = items.iter().map(|_| None).collect();
        let (mut chunks, mut region_bytes, mut max_chunk) = (0usize, REGION_ALIGN, 1usize);
        let mut at = 0;
        while at < order.len() {
            let (step, col) = (items[order[at]].step, items[order[at]].col);
            let n = order[at..]
                .iter()
                .take_while(|&&i| (items[i].step, items[i].col) == (step, col))
                .count();
            let group = &order[at..at + n];
            at += n;
            let (tb, ptr0) = self
                .steps
                .get(&step)
                .map(|p| (p.tb[col], p.ptrs[col]))
                .ok_or_else(|| {
                    Error::Other(format!(
                        "tensor engine: item for step {step} before its buffers"
                    ))
                })?;
            // (Items that unshuffle sit one stride apart: a run of neighbouring slots is one launch.)
            let stride = group
                .iter()
                .map(|&i| items[i].header.total)
                .max()
                .unwrap_or(0)
                .next_multiple_of(REGION_ALIGN);
            let mut shuffled = 0;
            for &i in group {
                let q = &items[i];
                let elem = match q.header.filter {
                    forebay_codec::Filter::Shuffle { elem } => elem,
                    _ => 1,
                };
                let dst = ptr0 + (q.slot * tb) as u64;
                let region = if q.header.total == 0 || (elem == 1 && dst.is_multiple_of(out_align))
                {
                    None
                } else {
                    shuffled += 1;
                    Some(region_bytes + (shuffled - 1) * stride)
                };
                places[i] = Some(Place {
                    dst,
                    tb,
                    region,
                    stride,
                    elem,
                    first_chunk: chunks,
                });
                chunks += q.header.frames.len();
                if q.header.total > 0 {
                    max_chunk = max_chunk.max(q.header.chunk_len(0));
                }
            }
            region_bytes += shuffled * stride;
        }
        let mut sizes: Vec<Option<usize>> = items.iter().map(|q| Some(q.header.total)).collect();
        if chunks == 0 {
            return Ok(sizes);
        }

        // Host copy of the call's device bytes: tables, statuses, then every chunk aligned.
        let words = 5 * chunks;
        let data_at = (words * 8 + 4 * chunks).next_multiple_of(in_align);
        let mut stage_bytes = data_at;
        for q in items {
            for f in &q.header.frames {
                stage_bytes += f.len().next_multiple_of(in_align);
            }
        }
        if g.stage.len() < stage_bytes {
            // SAFETY: written by the H2D below before anything reads it.
            g.stage = unsafe { stream.alloc::<u8>(stage_bytes + stage_bytes / 4) }?;
        }
        if g.region.len() < region_bytes {
            // SAFETY: every byte nvCOMP reads or the kernel unshuffles is decompressed first.
            g.region = unsafe { stream.alloc::<u8>(region_bytes + region_bytes / 4) }?;
        }
        let stage_dev = g.stage.device_ptr(stream).0;
        let region_dev = g.region.device_ptr(stream).0;
        g.host.clear();
        g.host.resize(stage_bytes, 0);
        let mut table = Vec::with_capacity(chunks);
        let mut put = data_at;
        for &i in &order {
            let q = &items[i];
            let pl = places[i].as_ref().expect("every item has a place");
            for (k, f) in q.header.frames.iter().enumerate() {
                g.host[put..put + f.len()].copy_from_slice(&q.buf[f.clone()]);
                let out = match pl.region {
                    None => pl.dst,
                    Some(r) => region_dev + r as u64,
                } + (k * q.header.chunk) as u64;
                table.push((stage_dev + put as u64, f.len(), out, q.header.chunk_len(k)));
                put += f.len().next_multiple_of(in_align);
            }
        }
        for (k, w) in forebay_gpu::nvcomp::table_words(&table).iter().enumerate() {
            g.host[8 * k..8 * k + 8].copy_from_slice(&w.to_le_bytes());
        }
        if g.zstd.as_ref().is_none_or(|z| z.max_chunks() < chunks) {
            g.zstd = Some(
                forebay_gpu::nvcomp::ZstdBatch::new(
                    g.nvcomp.clone(),
                    stream,
                    chunks + chunks / 4,
                    max_chunk,
                )
                .map_err(Error::Other)?,
            );
        }
        // SAFETY: the pageable copy is staged before the call returns; `stage` holds host.len() bytes.
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                stage_dev,
                g.host.as_ptr().cast(),
                g.host.len(),
                stream.cu_stream(),
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("H2D: {r:?}")));
        }
        g.zstd
            .as_mut()
            .expect("sized above")
            .decompress(stream, chunks, stage_dev, stage_dev + (8 * words) as u64)
            .map_err(Error::Other)?;
        // The chunks' decoded sizes (the table's fourth array) and statuses, to check before the
        // unshuffle and before a slot counts as decoded.
        let mut got = vec![0u64; chunks];
        let mut status = vec![0i32; chunks];
        // SAFETY: the destinations hold `chunks` entries; the stream is synchronised before they are read.
        unsafe {
            let r1 = sys::cuMemcpyDtoHAsync_v2(
                got.as_mut_ptr().cast(),
                stage_dev + (8 * 3 * chunks) as u64,
                8 * chunks,
                stream.cu_stream(),
            );
            let r2 = sys::cuMemcpyDtoHAsync_v2(
                status.as_mut_ptr().cast(),
                stage_dev + (8 * words) as u64,
                4 * chunks,
                stream.cu_stream(),
            );
            if r1 != sys::CUresult::CUDA_SUCCESS || r2 != sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("D2H: {r1:?} {r2:?}")));
            }
        }
        stream.synchronize()?;
        let mut ok = vec![true; items.len()];
        for (i, q) in items.iter().enumerate() {
            let first = places[i].as_ref().map_or(0, |p| p.first_chunk);
            ok[i] = (0..q.header.frames.len())
                .all(|k| status[first + k] == 0 && got[first + k] == q.header.chunk_len(k) as u64);
            if !ok[i] {
                sizes[i] = None;
            }
        }
        // Unshuffle the region's items, a launch per run of neighbouring slots of equal size.
        let mut at = 0;
        while at < order.len() {
            let i = order[at];
            let (Some(pl), true) = (places[i].as_ref(), ok[i]) else {
                at += 1;
                continue;
            };
            let Some(r0) = pl.region else {
                at += 1;
                continue;
            };
            let q = &items[i];
            let mut run = 1;
            while let Some(&j) = order.get(at + run) {
                let (pj, qj) = (places[j].as_ref().expect("placed"), &items[j]);
                if ok[j]
                    && (qj.step, qj.col, qj.slot) == (q.step, q.col, q.slot + run)
                    && qj.header.total == q.header.total
                    && pj.elem == pl.elem
                    && pj.region == Some(r0 + run * pl.stride)
                {
                    run += 1;
                } else {
                    break;
                }
            }
            at += run;
            let stride = pl.stride;
            let n = (q.header.total / pl.elem) as u64;
            let mut done_rows = 0;
            while done_rows < run {
                let rows = (run - done_rows).min(65535);
                let grid = (
                    (n as u32).div_ceil(g.unshuffle.meta.block.max(1)),
                    rows as u32,
                    1,
                );
                // SAFETY: blob_unshuffle(in, out, n, elem, in_stride, out_stride): `rows` items of
                // `total` decompressed bytes one `stride` apart in the region, to `rows` neighbouring
                // slots of the batch tensor (the size check bounds total by the slot).
                unsafe {
                    g.unshuffle.launch_raw(
                        stream.cu_stream(),
                        grid,
                        &[
                            Ptr(region_dev + (r0 + done_rows * stride) as u64),
                            Ptr(pl.dst + (done_rows * pl.tb) as u64),
                            I64(n as i64),
                            I32(pl.elem as i32),
                            I64(stride as i64),
                            I64(pl.tb as i64),
                        ],
                    )
                }
                .map_err(Error::Other)?;
                done_rows += rows;
            }
        }
        Ok(sizes)
    }
}

impl Copier {
    /// Record why the copier stops (the first reason wins).
    pub(crate) fn stop(&self, e: Error) {
        self.fault.lock().unwrap().get_or_insert(e.to_string());
    }

    /// The lane's context and stream.
    pub(crate) fn device(&self) -> (Arc<CudaContext>, Arc<CudaStream>) {
        let c = self.cuda.as_deref().expect("a CUDA lane");
        (c.0.clone(), c.1.clone())
    }

    /// Finish a step whose every slot was written at once, zeros for the items in `failed` (slot, column, reason), and
    /// hand it to the consumer. False: the lane is closing.
    pub(crate) fn finish_packed(
        &mut self,
        step: u64,
        failed: Vec<(usize, usize, Why)>,
        done: &Finished,
    ) -> Result<bool> {
        let ncol = self.specs.len();
        let log = self.log.clone();
        let p = self.pending(step)?;
        p.left = 0;
        for (slot, col, why) in failed {
            p.failed[slot * ncol + col] = true;
            p.fails += 1;
            if (slot as u64) < p.delivered.valid {
                log.record(step, p.delivered.rows[slot], why);
            }
        }
        let mut p = self.steps.remove(&step).expect("the step just begun");
        self.settle(step, &mut p)?;
        Ok(emit(self, done, vec![(step, p)]))
    }

    /// Start step `step` and return its columns' addresses. Err: its items are not its layout's slots (it would never complete): the lane stops.
    pub(crate) fn begin(
        &mut self,
        step: u64,
        outs: Vec<Out>,
        delivered: Delivered,
    ) -> Result<Vec<u64>> {
        // (every row of a step has the step's layout)
        let layout = layout_of(self.keyed.as_ref(), &delivered.rows);
        let ptrs: Vec<u64> = outs
            .iter()
            .map(|o| match (o, self.cuda.as_deref()) {
                (Out::Cuda(o), Some((_, stream))) => {
                    let (ptr, _sync) = o.device_ptr(stream);
                    ptr
                }
                (Out::Host(r), _) => r.as_ptr() as u64,
                (Out::Cuda(_), None) => unreachable!("device buffers imply a CUDA engine"),
            })
            .collect();
        let lay = &self.layouts[layout as usize];
        if delivered.rows.len() != lay.slots {
            return Err(Error::Other(format!(
                "tensor engine: step {step} holds {} items, its layout {} slots",
                delivered.rows.len(),
                lay.slots
            )));
        }
        let total = lay.bytes.iter().sum::<usize>() * lay.slots;
        let k = lay.slots * self.specs.len();
        self.steps.insert(
            step,
            Pending {
                outs,
                ptrs: ptrs.clone(),
                layout,
                slots: lay.slots,
                tb: lay.bytes.clone(),
                left: total,
                got: vec![0; k],
                failed: vec![false; k],
                fails: 0,
                lens: vec![0; k],
                delivered,
                replaced: Vec::new(),
                zeroed: Vec::new(),
                lost: None,
            },
        );
        Ok(ptrs)
    }

    fn pending(&mut self, step: u64) -> Result<&mut Pending> {
        self.steps.get_mut(&step).ok_or_else(|| {
            Error::Other(format!(
                "tensor engine: chunk for step {step} before its buffers"
            ))
        })
    }

    fn retire(&mut self, block: bool) {
        while let Some((ev, _)) = self.inflight.front() {
            if !ev.is_complete() {
                if block {
                    let _ = ev.synchronize();
                } else {
                    break;
                }
            }
            if let Some((ev, _)) = self.inflight.pop_front() {
                self.spare.push(ev);
            }
        }
    }

    /// Returns the step if it is complete.
    fn handle(&mut self, m: Msg) -> Result<Option<(u64, Pending)>> {
        let _span = forebay_core::trace::span(c"tensor.h2d");
        let (step, done) = match m {
            Msg::Begin {
                step,
                outs,
                delivered,
            } => {
                self.begin(step, outs, delivered)?;
                return Ok(None);
            }
            Msg::Chunk {
                step,
                slot,
                col,
                at,
                buf,
            } => {
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let tb = p.tb[col];
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                let n = buf.len().min(tb.saturating_sub(at));
                p.got[k] += n;
                let dst = p.ptrs[col] + (slot * tb + at) as u64;
                p.left -= n;
                let done = p.left == 0;
                match cuda.as_deref() {
                    Some((ctx, stream)) => {
                        // SAFETY: `buf` (pinned arena memory) stays alive in `inflight` until the
                        // event recorded after this copy completes; the destination lies inside
                        // the batch tensor.
                        let r = unsafe {
                            sys::cuMemcpyHtoDAsync_v2(
                                dst,
                                buf.as_ptr().cast(),
                                n,
                                stream.cu_stream(),
                            )
                        };
                        if r != sys::CUresult::CUDA_SUCCESS {
                            return Err(Error::Other(format!("H2D: {r:?}")));
                        }
                        // Blocking sync: the copier waits on these; a default (spinning) event kept
                        // a core busy polling (half the lane's CPU at 12 GB/s).
                        let ev = match self.spare.pop() {
                            Some(ev) => ev,
                            None => ctx.new_event(Some(
                                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                            ))?,
                        };
                        ev.record(stream)?;
                        self.inflight.push_back((ev, Held::Chunk { _buf: buf }));
                    }
                    // SAFETY: host batch: [dst, dst + n) lies inside the tensor's region (slot
                    // `slot`, offset `at` < tb), which only this copier writes until hand-out.
                    None => unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr(), dst as *mut u8, n)
                    },
                }
                (step, done)
            }
            Msg::Copied { step, slot, col, n } => {
                let ncol = self.specs.len();
                let p = self.pending(step)?;
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                p.got[k] += n;
                p.left -= n;
                (step, p.left == 0)
            }
            Msg::Short {
                step,
                slot,
                col,
                len,
            } => {
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let tb = p.tb[col];
                let dst = p.ptrs[col] + (slot * tb + len) as u64;
                zero(cuda.as_deref(), dst, tb - len);
                p.left -= tb - len;
                p.got[slot * ncol + col] += tb - len;
                (step, p.left == 0)
            }
            Msg::Decoded {
                step,
                slot,
                col,
                data,
            } => {
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let tb = p.tb[col];
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                let dst = p.ptrs[col] + (slot * tb) as u64;
                let n = match &data {
                    Decoded::InSlot(n) => *n,
                    Decoded::Own(v) => v.len(),
                };
                if n < tb {
                    zero(cuda.as_deref(), dst + n as u64, tb - n);
                }
                if let Decoded::Own(v) = data
                    && n > 0
                {
                    let bytes = v.as_bytes();
                    match cuda.as_deref() {
                        Some((ctx, stream)) => {
                            // SAFETY: [dst, dst + n) is this item's slot (n <= tb, checked by the decode) in the
                            // batch tensor. From pageable memory the copy is staged before the call returns; pinned
                            // values stay in `inflight` until the event recorded after the copy completes.
                            let r = unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    dst,
                                    bytes.as_ptr().cast(),
                                    n,
                                    stream.cu_stream(),
                                )
                            };
                            if r != sys::CUresult::CUDA_SUCCESS {
                                return Err(Error::Other(format!("H2D: {r:?}")));
                            }
                            if v.is_pinned() {
                                let ev = match self.spare.pop() {
                                    Some(ev) => ev,
                                    None => ctx.new_event(Some(
                                        cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                                    ))?,
                                };
                                ev.record(stream)?;
                                self.inflight.push_back((ev, Held::Decoded { _values: v }));
                            }
                        }
                        // SAFETY: host batch: this item's slot, which only this copier writes until hand-out.
                        None => unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, n)
                        },
                    }
                }
                let p = self.pending(step)?;
                p.lens[k] = n;
                p.got[k] = tb;
                p.left -= tb;
                (step, p.left == 0)
            }
            Msg::Compressed {
                step,
                slot,
                col,
                buf,
            } => {
                let layout = self.pending(step)?.layout as usize;
                let spec = self.layouts[layout].specs.clone();
                let m = match self.admit(&spec[col], &buf) {
                    Admit::Gpu(header) => {
                        self.queued.push(Queued {
                            step,
                            slot,
                            col,
                            buf,
                            header,
                        });
                        return Ok(None);
                    }
                    Admit::Cpu => match decode_item(&spec[col], &buf, None, &*self.values) {
                        Ok(data) => Msg::Decoded {
                            step,
                            slot,
                            col,
                            data,
                        },
                        Err(why) => Msg::Fail {
                            step,
                            slot,
                            col,
                            why,
                        },
                    },
                    Admit::Fail(why) => Msg::Fail {
                        step,
                        slot,
                        col,
                        why,
                    },
                };
                return self.handle(m);
            }
            Msg::Fail {
                step,
                slot,
                col,
                why,
            } => {
                let log = self.log.clone();
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let tb = p.tb[col];
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                p.failed[k] = true;
                if (slot as u64) < p.delivered.valid {
                    log.record(step, p.delivered.rows[slot], why);
                }
                let dst = p.ptrs[col] + (slot * tb) as u64;
                zero(cuda.as_deref(), dst, tb);
                // A failed tensor may have delivered some chunks before failing: count the rest.
                p.left -= tb - p.got[k];
                p.fails += 1;
                (step, p.left == 0)
            }
        };
        if self.inflight.len() > 64 {
            self.retire(false);
        }
        Ok(if done {
            self.host_dsts.lock().unwrap().remove(&step);
            match self.steps.remove(&step) {
                Some(mut p) => {
                    self.settle(step, &mut p)?;
                    Some((step, p))
                }
                None => None,
            }
        } else {
            None
        })
    }

    /// A complete step whose examples failed: each failed example (a row any of whose tensors failed) is
    /// replaced, whole, by its substitute ([`forebay_source::example::settle`]): every tensor's slot, its decoded
    /// length and its row, position and epoch; or, zeroed, every tensor's slot is zeros and its length 0. The copies
    /// run on the lane stream after the substitute's own writes (or on this thread for host batches); a failed example
    /// counts once.
    fn settle(&mut self, step: u64, p: &mut Pending) -> Result<()> {
        use forebay_source::example::{Resolution, failed_examples, gather, settle_sets};
        if p.fails == 0 {
            return Ok(());
        }
        let ncol = self.specs.len();
        let failed: Vec<bool> = (0..p.slots)
            .map(|i| p.failed[i * ncol..(i + 1) * ncol].iter().any(|&f| f))
            .collect();
        let valid = p.delivered.valid as usize;
        p.fails = failed_examples(&failed, valid);
        let cuda = self.cuda.clone();
        let settled = match settle_sets(
            &failed,
            valid,
            self.sets
                .as_ref()
                .map_or(1, |s| s.step(step).count as usize),
            self.policy,
            "tensor engine",
            step,
        ) {
            Ok(r) => r,
            Err(e) => {
                // (raised at the consumer's step: earlier steps still in flight are delivered first)
                p.lost = Some(e.into());
                return Ok(());
            }
        };
        let src = match settled {
            Resolution::Intact | Resolution::Lost => return Ok(()),
            Resolution::Zeroed => {
                // (a failed tensor's slot is zero already: its row's other tensors are zeroed too)
                for s in (0..p.slots).filter(|&s| failed[s]) {
                    for col in 0..ncol {
                        let tb = p.tb[col];
                        if !p.failed[s * ncol + col] {
                            zero(cuda.as_deref(), p.ptrs[col] + (s * tb) as u64, tb);
                        }
                        p.lens[s * ncol + col] = 0;
                    }
                    p.zeroed.push(s);
                }
                return Ok(());
            }
            Resolution::Substituted(src) => src,
        };
        for (s, &j) in src.iter().enumerate().filter(|&(s, &j)| s != j) {
            for col in 0..ncol {
                let tb = p.tb[col];
                let (to, from) = (p.ptrs[col] + (s * tb) as u64, p.ptrs[col] + (j * tb) as u64);
                match cuda.as_deref() {
                    // SAFETY: two distinct slots of the batch tensor, on the lane stream after every write to them.
                    Some((_, stream)) => unsafe {
                        let r = sys::cuMemcpyDtoDAsync_v2(to, from, tb, stream.cu_stream());
                        if r != sys::CUresult::CUDA_SUCCESS {
                            return Err(Error::Other(format!("D2D: {r:?}")));
                        }
                    },
                    // SAFETY: two distinct slots of the host batch, which only this copier writes until hand-out.
                    None => unsafe {
                        std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, tb)
                    },
                }
                p.lens[s * ncol + col] = p.lens[j * ncol + col];
            }
        }
        p.replaced = src
            .iter()
            .enumerate()
            .filter(|&(s, &j)| s != j && s < valid)
            .map(|(s, &j)| (s, j))
            .collect();
        let d = &mut p.delivered;
        d.rows = gather(&d.rows, Some(&src));
        d.positions = gather(&d.positions, Some(&src));
        d.epochs = gather(&d.epochs, Some(&src));
        Ok(())
    }
}

/// Zero `n` bytes of a batch buffer at `dst` (a device address on the lane stream, or host).
fn zero(cuda: Option<&(Arc<CudaContext>, Arc<CudaStream>)>, dst: u64, n: usize) {
    match cuda {
        // SAFETY: the caller's range lies inside the batch tensor (on the lane's stream).
        Some((_, stream)) => unsafe {
            sys::cuMemsetD8Async(dst, 0, n, stream.cu_stream());
        },
        // SAFETY: as above, in the host region only the copier writes until hand-out.
        None => unsafe { std::ptr::write_bytes(dst as *mut u8, 0, n) },
    }
}

/// Device scratch for reads from a cache in GPU-direct files: cuFile reads whole 4 KiB units into
/// a 4 KiB-aligned buffer, which is then copied into the item's slot of the batch on the device.
struct DeviceScratch {
    stream: Arc<CudaStream>,
    /// Free buffers (each `bytes` + one unit, so an aligned start fits).
    free: std::sync::Mutex<Vec<CudaSlice<u8>>>,
    bytes: usize,
}

impl DeviceScratch {
    fn new(ctx: &Arc<CudaContext>, largest: usize) -> Result<Self> {
        let unit = forebay_io::plan_cache::DEVICE_ALIGN as usize;
        Ok(DeviceScratch {
            stream: ctx.new_stream()?,
            free: Default::default(),
            bytes: largest.next_multiple_of(unit) + unit,
        })
    }

    /// Read cached `object[range]` into `dst` (device memory of `range`'s length): through an
    /// aligned scratch buffer, then a device copy. False: not read (read it another way).
    fn read(&self, dc: &forebay_runtime::plan_cache::LaneCache, r: &Read, dst: u64) -> bool {
        let unit = forebay_io::plan_cache::DEVICE_ALIGN;
        let n = (r.range.end - r.range.start) as usize;
        if n.next_multiple_of(unit as usize) + unit as usize > self.bytes {
            return false;
        }
        let buf = match self.free.lock().unwrap().pop() {
            Some(b) => b,
            // SAFETY: written by the read before the copy reads it.
            None => match unsafe { self.stream.alloc::<u8>(self.bytes) } {
                Ok(b) => b,
                Err(_) => return false,
            },
        };
        let (base, _sync) = buf.device_ptr(&self.stream);
        let at = base.next_multiple_of(unit);
        // SAFETY: [at, at + n rounded up to the unit) lies inside `buf`, which only this read uses;
        // `dst` holds n bytes of the item's slot, which only this read writes.
        let ok = unsafe { dc.read_device(&r.object, r.range.clone(), at) }
            && unsafe {
                sys::cuMemcpyDtoDAsync_v2(dst, at, n, self.stream.cu_stream())
                    == sys::CUresult::CUDA_SUCCESS
            }
            && self.stream.synchronize().is_ok();
        drop(_sync);
        self.free.lock().unwrap().push(buf);
        ok
    }
}

/// Reads into the batch buffers on blocking threads (GPUDirect Storage), which a runtime shut down
/// in the background does not stop: the lane closes the gate and waits for the reads in progress
/// before its buffers go; a read that starts after that does nothing.
#[derive(Default)]
struct DeviceReads {
    closed: std::sync::atomic::AtomicBool,
    running: std::sync::RwLock<()>,
}

impl DeviceReads {
    /// Run `read` unless the lane is closing (false then, as a read that did not happen).
    fn run(&self, read: impl FnOnce() -> bool) -> bool {
        let _g = self.running.read().unwrap_or_else(|e| e.into_inner());
        !self.closed.load(std::sync::atomic::Ordering::SeqCst) && read()
    }

    fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(self.running.write().unwrap_or_else(|e| e.into_inner()));
    }
}

pub struct TensorLane {
    /// Device reads in flight into the batch buffers (see DeviceReads).
    device_reads: Arc<DeviceReads>,
    cfg: TensorConfig,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    /// The batch buffers (device pools with the lane's context and stream, or host regions on
    /// Device::Cpu: no CUDA context is ever created).
    outs: Outs,
    /// The consumer in next_batch (the batch buffers grow when it holds them all).
    waiting: Waiting,
    /// Window plan (cfg.plan_window): delivered steps release its batches.
    window: Option<Arc<forebay_plan::WindowPlan>>,
    done_rx: Receiver<(u64, Pending, Option<CudaEvent>)>,
    /// Why the copier stopped, if it did.
    fault: Fault,
    /// The H2D copier thread (joined on drop: it owns copies in flight from the pinned arena).
    copier: Option<std::thread::JoinHandle<()>>,
    /// The copier thread also reads ([`crate::packed`]): it ends before the runtime does.
    packed: bool,
    pending: BTreeMap<u64, (Pending, Option<CudaEvent>)>,
    next: u64,
    n: u64,
    /// The batches' fields on the GPU.
    uploads: forebay_runtime::device::Uploads,
    /// Each row's tensor locations: ragged columns' lengths.
    locs: Arc<Locs>,
    /// Shared with whoever may close the lane (see [`Stop`]).
    stop: Stop,
    /// `finish` has run.
    finished: bool,
    /// The run of the feed it started with ([`forebay_source::Feed::generation`]): its joined parts' keys.
    generation: u64,
    /// The steps' layouts (see [`Keyed`]): each batch's shapes.
    layouts: Arc<Vec<Layout>>,
}

/// A tensor source ready to start: options checked, the dataset opened, the plan made.
pub struct PreparedTensor {
    cfg: TensorConfig,
    rt: tokio::runtime::Runtime,
    ds: Dataset,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<Locs>,
    plan: Arc<Plan<PerSample>>,
    window: Option<Arc<forebay_plan::WindowPlan>>,
    groups: RowGroups,
}

impl PreparedTensor {
    pub fn new(cfg: TensorConfig) -> Result<Self> {
        if let Some(w) = &cfg.plan_window {
            forebay_runtime::window_io::check_arena(w, cfg.tuning.read_arena)?;
        }
        let rt = cfg.tuning.runtime(4)?;
        let (ds, objects, locs, _) = open_tensors(&cfg, &rt)?;
        let n = locs.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty dataset".into()));
        }
        repeats_of(&cfg, n)?;
        check_keyed(&cfg, n)?;
        let plan = tensor_plan(&cfg, cfg.shuffle, n);
        let window = tensor_window(&cfg, &locs)?;
        let groups = row_groups(&cfg, &plan, window.as_ref());
        Ok(PreparedTensor {
            cfg,
            rt,
            ds,
            objects: Arc::new(objects),
            locs: Arc::new(locs),
            plan,
            window,
            groups,
        })
    }

    /// Rows in the dataset.
    pub fn len(&self) -> u64 {
        self.locs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.locs.len() == 0
    }

    /// The source's groups from its start step.
    pub fn feed(&self) -> PlanFeed<RowGroups> {
        PlanFeed::new(self.groups.clone(), self.cfg.start_step)
    }
}

/// The fixed-row reader claims each step's batch buffers (host slots, GPUDirect destinations) before it takes the
/// step's group and starts its reads; the window reader makes the step's window resident first. Both take their
/// groups on the IO task, so the feed must be ready (it never waits).
impl<F> Start<F> for PreparedTensor
where
    F: ReadyFeed<Selection = RowSelection> + Send + 'static,
    F::Handle: Send,
    F::Error: std::fmt::Display,
{
    type Running = TensorLane;

    fn start(self, mut feed: F) -> Result<TensorLane> {
        let PreparedTensor {
            cfg,
            rt,
            ds,
            objects,
            locs,
            plan,
            window,
            groups: _,
        } = self;
        let generation = feed.generation();
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let n = locs.len() as u64;
        let lane_locs = locs.clone();
        let arena_bytes = arena_size(&cfg);
        let arena = match &ctx {
            Some(c) => forebay_gpu::pinned::local_pinned_arena(c, arena_bytes)?,
            None => forebay_core::Arena::heap(arena_bytes),
        };
        // (packed steps are read on one task each, and a page-cache read is shorter than a task of its own)
        let small = ctx.is_some() && crate::packed::packs(&cfg.tensors, cfg.batch);
        let io_cfg = cfg.tuning.io(IoConfig {
            inline_first: small,
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sched = Scheduler::new(ds.transport.clone(), arena, io_cfg);
        let stream = ctx.as_ref().map(|c| c.new_stream()).transpose()?;
        let waiting = Waiting::default();
        let lays = Arc::new(layouts(&cfg));
        let outs = match (&ctx, &stream) {
            (Some(ctx), Some(stream)) => Outs::Cuda {
                pools: largest_batches(&cfg)
                    .into_iter()
                    .map(|bytes| BufferPool::new(ctx.clone(), bytes, cfg.max_batches_out, &waiting))
                    .collect(),
                stream: stream.clone(),
                ctx: ctx.clone(),
            },
            _ => {
                let n = host_outputs(&cfg);
                let free = largest_batches(&cfg)
                    .into_iter()
                    .map(|bytes| HostFree::new(n, bytes, &waiting))
                    .collect();
                Outs::Host(free)
            }
        };

        // Chunks -> copier thread.
        let gpu_decode = match (&ctx, &stream) {
            (Some(ctx), Some(stream)) if cfg.tensors.iter().any(|s| s.gpu_decompress) => {
                Some(GpuDecode {
                    nvcomp: forebay_gpu::nvcomp::Nvcomp::load(cfg.nvcomp_lib.as_deref())
                        .map_err(Error::Other)?,
                    zstd: None,
                    unshuffle: forebay_gpu::triton::load(ctx, "blob_unshuffle")?,
                    host: Vec::new(),
                    stage: stream.alloc_zeros::<u8>(1)?,
                    region: stream.alloc_zeros::<u8>(1)?,
                })
            }
            _ if cfg.tensors.iter().any(|s| s.gpu_decompress) => {
                return Err(Error::Other(
                    "GPU decompression (nvCOMP) needs a CUDA device: the CPU tensor engine decodes on the CPU"
                        .into(),
                ));
            }
            _ => None,
        };
        // Compressed items decoded on the CPU for a device batch: into pinned staging, which the copier's copies
        // read directly (host batches decode into their slots).
        let values = Arc::new(match &ctx {
            Some(c) => ValuePool::pinned(
                0,
                Staging::new(
                    Some(c.clone()),
                    Some(cfg.tuning.tensor_pinned.unwrap_or(256 << 20)),
                ),
            ),
            None => ValuePool::new(0),
        });
        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<Msg>(256);
        let host_dsts: HostDsts = Arc::default();
        let (done_tx, done_rx) =
            sync_channel::<(u64, Pending, Option<CudaEvent>)>(cfg.max_batches_out.max(1));
        let fault = Fault::default();
        let c = Copier {
            cuda: ctx.clone().zip(stream.clone()).map(Arc::new),
            specs: cfg.tensors.clone(),
            layouts: lays.clone(),
            keyed: cfg.keyed.clone(),
            sets: cfg.sets.clone(),
            policy: cfg.failures,
            log: cfg.failure_log.clone(),
            inflight: VecDeque::new(),
            spare: Vec::new(),
            steps: BTreeMap::new(),
            host_dsts: host_dsts.clone(),
            gpu: gpu_decode,
            values: values.clone(),
            queued: Vec::new(),
            fault: fault.clone(),
        };
        // The streamed steps' copier.
        let packed_done = done_tx.clone();
        let stream_copier = move |mut c: Copier| {
            std::thread::Builder::new()
                .name("forebay-h2d".into())
                .spawn(move || copier(&mut c, chunk_rx, done_tx))
        };
        let copier_thread;

        let (b, start) = (cfg.batch as u64, cfg.start_step);
        let specs = Arc::new(cfg.tensors.clone());
        let decode_slots = Arc::new(tokio::sync::Semaphore::new(decode_threads(&cfg)));
        let (par, window_chunks) = inflight(&cfg);
        let opts = StreamOpts {
            chunk: cfg.tuning.chunk.unwrap_or(cfg.chunk),
            window: window_chunks,
            ordered: false,
        };
        let sched2 = sched.clone();
        let (outs2, chunk_tx2) = (outs.clone(), chunk_tx.clone());
        let global_batch = b * cfg.rank.size;
        let host_dsts2 = host_dsts.clone();
        let rank = cfg.rank;
        let device_reads = Arc::new(DeviceReads::default());
        let device_reads2 = device_reads.clone();
        let stopped = Arc::new(tokio::sync::Notify::new());
        let mut packed = false;
        let io = if let Some(wp) = window.clone() {
            copier_thread = Some(stream_copier(c)?);
            let (locs3, objects3) = (locs.clone(), objects.clone());
            let (outs3, tx3, sched3) = (outs.clone(), chunk_tx.clone(), sched.clone());
            let (slots3, values3) = (decode_slots.clone(), values.clone());
            let (plan3, fault3) = (plan.clone(), fault.clone());
            let (keyed3, lays3) = (cfg.keyed.clone(), lays.clone());
            let disk = forebay_runtime::plan_cache::for_dataset(
                &cfg.tuning,
                &ds,
                sched.arena().clone(),
                rt.handle(),
            );
            rt.spawn(async move {
                let reads: forebay_runtime::window_io::UnitReads = Arc::new(move |u| {
                    locs3
                        .row(u)
                        .iter()
                        .map(|&(o, off, len)| {
                            Read::new(objects3[o as usize].clone(), off..off + len as u64)
                        })
                        .collect()
                });
                let mut reader =
                    forebay_runtime::window_io::WindowReader::new(sched3, wp.clone(), reads, disk);
                loop {
                    // (a group the feed cannot make ends the lane with its error, after the steps before it)
                    let h = match feed.take_group() {
                        Ok(h) => h,
                        Err(e) => {
                            fault3.lock().unwrap().get_or_insert(e.to_string());
                            return;
                        }
                    };
                    let g: &Group<RowSelection> = h.borrow();
                    let s = g.step;
                    let bt = g
                        .selection
                        .window
                        .as_ref()
                        .expect("a window plan's groups keep its batch");
                    let Some(parts) = reader.batch(bt).await else {
                        return;
                    };
                    let delivered = Delivered::of(g, Some(&wp), &plan3, global_batch);
                    let layout = layout_of(keyed3.as_ref(), &g.selection.rows());
                    let step_specs = lays3[layout as usize].specs.clone();
                    let o = outs3.clone();
                    let outs = tokio::task::spawn_blocking(move || o.get()).await;
                    let Ok(Ok(outs)) = outs else {
                        return;
                    };
                    let begin = Msg::Begin {
                        step: s,
                        outs,
                        delivered,
                    };
                    if tx3.send(begin).await.is_err() {
                        return;
                    }
                    // The step's compressed items decode concurrently (at most `threads` at once),
                    // while the rest are sent as they are.
                    let mut decodes = futures::stream::FuturesUnordered::new();
                    for (slot, p) in parts.into_iter().enumerate() {
                        for (col, buf) in p.into_iter().enumerate() {
                            let sp = &step_specs[col];
                            if sp.codec == TensorCodec::Fbzc {
                                decodes.push(compressed_msg(
                                    slots3.clone(),
                                    sp.clone(),
                                    (s, slot, col),
                                    buf.map(Some).map_err(Why::from),
                                    None,
                                    values3.clone(),
                                ));
                                continue;
                            }
                            let buf = buf.map_err(Why::from).and_then(|b| match sp.fits(b.len()) {
                                true => Ok(b),
                                false => Err(misfit(sp, b.len())),
                            });
                            let m = match buf {
                                Ok(buf) => {
                                    if buf.len() < sp.bytes()
                                        && tx3
                                            .send(Msg::Short {
                                                step: s,
                                                slot,
                                                col,
                                                len: buf.len(),
                                            })
                                            .await
                                            .is_err()
                                    {
                                        return;
                                    }
                                    if buf.is_empty() {
                                        // All of it was the Short: no chunk (the step may be done).
                                        continue;
                                    }
                                    Msg::Chunk {
                                        step: s,
                                        slot,
                                        col,
                                        at: 0,
                                        buf,
                                    }
                                }
                                Err(why) => Msg::Fail {
                                    step: s,
                                    slot,
                                    col,
                                    why,
                                },
                            };
                            if tx3.send(m).await.is_err() {
                                return;
                            }
                        }
                    }
                    while let Some(m) = decodes.next().await {
                        if tx3.send(m).await.is_err() {
                            return;
                        }
                    }
                }
            })
        } else {
            // A remote dataset's disk cache, evicted by this plan's next uses (rank-local positions). Keyed steps
            // come from a feed whose positions are not this plan's: they read without one.
            let disk = match cfg.keyed {
                Some(_) => None,
                None => forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    &ds,
                    sched.arena().clone(),
                    rt.handle(),
                ),
            };
            if let Some(dc) = &disk {
                let (p, lc, ob, sp) = (plan.clone(), locs.clone(), objects.clone(), specs.clone());
                let at: forebay_runtime::plan_cache::ReadsAt = Arc::new(move |q| {
                    let row = lc.row(p.item(rank.position(b, q)).unit);
                    sp.iter()
                        .zip(row.iter())
                        .filter(|(s, x)| x.2 > 0 && s.stored_ok(x.2 as usize))
                        .map(|(_, &(o, off, len))| {
                            Read::new(ob[o as usize].clone(), off..off + len as u64)
                        })
                        .collect()
                });
                let per_epoch = plan.epoch_len(0) / rank.size.max(1);
                // (fetched ahead from past the positions the lane reads at once)
                let plan = forebay_runtime::plan_cache::PlanNextUse::new(at, per_epoch);
                let lead = (par as u64).max(b);
                forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, per_epoch);
            }
            // A cache that reads straight into device memory (GPUDirect Storage): a cached item is
            // read into its slot of the batch on the GPU, with no host copy. Per step: each
            // tensor's buffer address, and an event after the stream's wait for the consumer to
            // release the buffer (the reads into it wait for that event on the host).
            let gds = match (&outs2, &disk) {
                (Outs::Cuda { ctx, stream, .. }, Some(dc)) if dc.reads_device() => {
                    let largest = largest_items(&cfg).into_iter().max().unwrap_or(0);
                    DeviceScratch::new(ctx, largest)
                        .ok()
                        .map(|s| (ctx.clone(), stream.clone(), Arc::new(s)))
                }
                _ => None,
            };
            let slots = cfg.batch;
            // (raw columns of one layout, with no cache that reads into device memory)
            let plain = ctx.is_some()
                && gds.is_none()
                && cfg.keyed.is_none()
                && specs.iter().all(|s| s.codec == TensorCodec::Raw);
            let pool = plain && pooled(&cfg, n);
            packed = pool || (plain && crate::packed::packs(&specs, slots));
            if packed {
                let p = crate::packed::Packed {
                    rows: Arc::new(crate::packed::Rows {
                        specs: cfg.tensors.clone(),
                        locs: locs.clone(),
                        objects: objects.clone(),
                        sched: sched.clone(),
                    }),
                    feed,
                    plan: plan.clone(),
                    global_batch,
                    start,
                    slots,
                    ahead: crate::packed::steps_ahead(par, slots),
                    pool,
                    outs: outs.clone(),
                    disk,
                };
                let (handle, stopped, mut c) = (rt.handle().clone(), stopped.clone(), c);
                copier_thread = Some(
                    std::thread::Builder::new()
                        .name("forebay-tensor".into())
                        .spawn(move || {
                            handle.block_on(async {
                                tokio::select! {
                                    _ = crate::packed::run(p, &mut c, packed_done) => {}
                                    _ = stopped.notified() => {}
                                }
                            })
                        })?,
                );
                rt.spawn(async {})
            } else {
                copier_thread = Some(stream_copier(c)?);
                type DevDst = Arc<(Vec<u64>, CudaEvent)>;
                let dev_dsts: Arc<std::sync::Mutex<std::collections::HashMap<u64, DevDst>>> =
                    Default::default();
                let (gds2, dev_dsts2) = (gds.clone(), dev_dsts.clone());
                let device_reads = device_reads2.clone();
                let (plan2, fault2) = (plan.clone(), fault.clone());
                let (keyed2, lays2) = (cfg.keyed.clone(), lays.clone());
                // Per layout, the specs with its shapes: each item reads its step's (a plain plan has one), so the
                // per-item reads take each slot's bytes from their spec as a plain plan's do.
                let lay_specs: Vec<Arc<Vec<TensorSpec>>> =
                    lays.iter().map(|l| l.specs.clone()).collect();
                let keyed4 = cfg.keyed.clone();
                rt.spawn(async move {
                    // Step by step, in order: the step's buffers, then its group from the feed, then the step's slots
                    // in those buffers by its layout.
                    let msgs = futures::stream::unfold((feed, start), move |(mut feed, step)| {
                        // A step's buffers before its first item (in step order; waits for the consumer
                        // to release one, which never needs the copier).
                        let (o, tx, dsts) = (outs2.clone(), chunk_tx2.clone(), host_dsts2.clone());
                        let (gds, dev_dsts) = (gds2.clone(), dev_dsts2.clone());
                        let (plan, fault) = (plan2.clone(), fault2.clone());
                        let (keyed, lays) = (keyed2.clone(), lays2.clone());
                        async move {
                            // On a blocking thread, awaited: the IO task keeps polling the
                            // reads already in flight (older steps) while this waits.
                            let outs = tokio::task::spawn_blocking(move || o.get())
                                .await
                                .map_err(|e| Error::Other(e.to_string()))
                                .and_then(|r| r)
                                .ok()?;
                            // (a group the feed cannot make ends the lane with its error, after the steps
                            // before it)
                            let h = match feed.take_group() {
                                Ok(h) => h,
                                Err(e) => {
                                    fault.lock().unwrap().get_or_insert(e.to_string());
                                    return None;
                                }
                            };
                            let g: &Group<RowSelection> = h.borrow();
                            debug_assert_eq!(
                                g.step, step,
                                "the feed's groups are the engine's steps"
                            );
                            let layout = layout_of(keyed.as_ref(), &g.selection.rows());
                            let lay = &lays[layout as usize];
                            // Host batches: this step's slots, before any item is read.
                            if let Some(slots) = host_slots(&outs, lay) {
                                dsts.lock().unwrap().insert(step, slots);
                            }
                            if let Some((ctx, stream, _)) = &gds {
                                let _ = ctx.bind_to_thread();
                                let ptrs = outs
                                    .iter()
                                    .map(|o| match o {
                                        Out::Cuda(o) => o.device_ptr(stream).0,
                                        Out::Host(r) => r.as_ptr() as u64,
                                    })
                                    .collect();
                                if let Ok(ev) = ctx.new_event(Some(
                                    cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                                )) && ev.record(stream).is_ok()
                                {
                                    let mut d = dev_dsts.lock().unwrap();
                                    // (earlier steps' items took theirs when they were planned)
                                    d.retain(|&s, _| s + 1 >= step);
                                    d.insert(step, Arc::new((ptrs, ev)));
                                }
                            }
                            let delivered = Delivered::of(g, None, &plan, global_batch);
                            let _ = tx
                                .send(Msg::Begin {
                                    step,
                                    outs,
                                    delivered,
                                })
                                .await;
                            Some((h, (feed, step + 1)))
                        }
                    })
                    .flat_map(move |h| {
                        // (each slot's row, read from the group the handle keeps, with its step's specs)
                        let (step, n, specs) = {
                            let g: &Group<RowSelection> = h.borrow();
                            let layout = layout_of(keyed4.as_ref(), &g.selection.rows());
                            (
                                g.step,
                                g.selection.uses.len(),
                                lay_specs[layout as usize].clone(),
                            )
                        };
                        futures::stream::iter((0..n).map(move |slot| {
                            let g: &Group<RowSelection> = h.borrow();
                            (step, slot, g.selection.uses[slot].row, specs.clone())
                        }))
                    })
                    .map(move |(step, slot, unit, specs)| {
                        // (past the planned positions: a read's next use is one after them)
                        if let Some(dc) = &disk {
                            dc.advance(step * b + slot as u64 + 1);
                        }
                        let (sched, locs, objects, opts) =
                            (sched2.clone(), locs.clone(), objects.clone(), opts.clone());
                        let row = &locs.row(unit);
                        let dev = dev_dsts.lock().unwrap().get(&step).cloned();
                        let (gds, disk) = (gds.clone(), disk.clone());
                        let device_reads = device_reads.clone();
                        let streams: Vec<_> = specs
                            .iter()
                            .enumerate()
                            .map(|(col, s)| {
                                let (o, off, len) = row[col];
                                if !s.stored_ok(len as usize) {
                                    return futures::stream::iter(vec![Msg::Fail {
                                        step,
                                        slot,
                                        col,
                                        why: misfit(s, len as usize),
                                    }])
                                    .boxed();
                                }
                                // A compressed item: read whole, decoded on a blocking thread (into its slot
                                // of a host batch).
                                if s.codec == TensorCodec::Fbzc {
                                    let slot_buf = host_dsts
                                        .lock()
                                        .unwrap()
                                        .get_mut(&step)
                                        .and_then(|t| t[col][slot].take());
                                    let read = Read::new(
                                        objects[o as usize].clone(),
                                        off..off + len as u64,
                                    );
                                    let (sched, spec, slots, values) = (
                                        sched.clone(),
                                        s.clone(),
                                        decode_slots.clone(),
                                        values.clone(),
                                    );
                                    return futures::stream::once(async move {
                                        let blob = if len == 0 {
                                            Ok(None)
                                        } else {
                                            sched.read(read).await.map(Some).map_err(Why::from)
                                        };
                                        compressed_msg(
                                            slots,
                                            spec,
                                            (step, slot, col),
                                            blob,
                                            slot_buf,
                                            values,
                                        )
                                        .await
                                    })
                                    .boxed();
                                }
                                // A short ragged item: zero the slot's rest first (empty: no reads).
                                let short = (len as usize) < s.bytes();
                                let head = futures::stream::iter(
                                    short
                                        .then_some(Msg::Short {
                                            step,
                                            slot,
                                            col,
                                            len: len as usize,
                                        })
                                        .into_iter()
                                        .collect::<Vec<_>>(),
                                );
                                if len == 0 {
                                    return head.boxed();
                                }
                                let read =
                                    Read::new(objects[o as usize].clone(), off..off + len as u64);
                                let slot_buf = host_dsts
                                    .lock()
                                    .unwrap()
                                    .get_mut(&step)
                                    .and_then(|t| t[col][slot].take());
                                // Cached, with a store that reads into device memory: straight into
                                // the slot on the GPU, once the consumer has released the buffer
                                // (a failed read is read as usual).
                                let direct = match (&gds, &dev, &disk) {
                                    (Some((ctx, _, scratch)), Some(dev), Some(dc))
                                        if dc.holds(&read.object, read.range.clone()) =>
                                    {
                                        let dst = dev.0[col] + (slot * s.bytes()) as u64;
                                        Some((
                                            ctx.clone(),
                                            scratch.clone(),
                                            dev.clone(),
                                            dc.clone(),
                                            dst,
                                        ))
                                    }
                                    _ => None,
                                };
                                if let Some((ctx, scratch, dev, dc, dst)) = direct {
                                    let (read2, sched, opts, n) =
                                        (read.clone(), sched.clone(), opts.clone(), len as usize);
                                    let r = read2.clone();
                                    let gate = device_reads.clone();
                                    let body = futures::stream::once(async move {
                                        tokio::task::spawn_blocking(move || {
                                            gate.run(|| {
                                                ctx.bind_to_thread().is_ok()
                                                    && dev.1.synchronize().is_ok()
                                                    // ([dst, dst + n) is this item's part of its
                                                    // slot in the step's buffer, which the
                                                    // consumer has released (the event), nothing
                                                    // else writes, and the lane keeps alive until
                                                    // this read returns: DeviceReads)
                                                    && scratch.read(&dc, &r, dst)
                                            })
                                        })
                                        .await
                                        .unwrap_or(false)
                                    })
                                    .flat_map(move |hit| {
                                        if hit {
                                            sched.count_cache_hit();
                                            futures::stream::iter(vec![Msg::Copied {
                                                step,
                                                slot,
                                                col,
                                                n,
                                            }])
                                            .boxed()
                                        } else {
                                            sched
                                                .read_stream(read2.clone(), opts.clone())
                                                .map(move |c| match c {
                                                    Ok(c) => Msg::Chunk {
                                                        step,
                                                        slot,
                                                        col,
                                                        at: (c.offset - off) as usize,
                                                        buf: c.buf,
                                                    },
                                                    Err(e) => Msg::Fail {
                                                        step,
                                                        slot,
                                                        col,
                                                        why: e.into(),
                                                    },
                                                })
                                                .boxed()
                                        }
                                    });
                                    return head.chain(body).boxed();
                                }
                                let body = match slot_buf {
                                    // Host batch: read straight into the slot.
                                    Some(mut dst) => {
                                        let n = len as usize;
                                        let dst = dst.split_to(n);
                                        let sched = sched.clone();
                                        futures::stream::once(async move {
                                            match sched.read_into(read, dst).await {
                                                Ok(_) => Msg::Copied { step, slot, col, n },
                                                Err(e) => Msg::Fail {
                                                    step,
                                                    slot,
                                                    col,
                                                    why: e.into(),
                                                },
                                            }
                                        })
                                        .boxed()
                                    }
                                    None => sched
                                        .read_stream(read, opts.clone())
                                        .map(move |c| match c {
                                            Ok(c) => Msg::Chunk {
                                                step,
                                                slot,
                                                col,
                                                at: (c.offset - off) as usize,
                                                buf: c.buf,
                                            },
                                            Err(e) => Msg::Fail {
                                                step,
                                                slot,
                                                col,
                                                why: e.into(),
                                            },
                                        })
                                        .boxed(),
                                };
                                head.chain(body).boxed()
                            })
                            .collect();
                        futures::stream::select_all(streams)
                    })
                    .flatten_unordered(par);
                    futures::pin_mut!(msgs);
                    while let Some(m) = msgs.next().await {
                        if chunk_tx.send(m).await.is_err() {
                            return;
                        }
                    }
                })
            }
        };
        // A closer wakes the IO task's wait for a batch buffer (the consumer's wait polls the flag).
        let stop = Stop::new();
        let outs_closed = outs.clone();
        stop.on_stop(move || {
            outs_closed.close();
            stopped.notify_one();
        });
        log::debug!(
            "tensor engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(TensorLane {
            stop,
            finished: false,
            generation,
            layouts: lays,
            device_reads,
            locs: lane_locs,
            uploads: Default::default(),
            window,
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            outs,
            waiting,
            done_rx,
            fault,
            copier: copier_thread,
            packed,
            pending: BTreeMap::new(),
            n,
        })
    }
}

impl forebay_source::Batch for TensorBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid as usize
    }
}

impl Engine for TensorLane {
    type Batch = TensorBatch;
    type Error = Error;

    fn next_batch(&mut self) -> Result<TensorBatch> {
        if self.finished {
            return Err(Error::Other("tensor engine finished".into()));
        }
        self.deliver()
    }

    fn finish(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.finished, true) {
            return Ok(());
        }
        self.stop.stop();
        // Device reads (blocking threads, which the runtime's shutdown does not stop) write into
        // the copier's batch buffers, and the copier drops them as soon as the IO task's channel
        // closes: wait for the reads in flight, and stop new ones, before anything else goes.
        self.device_reads.close();
        self.io.abort();
        let mut late = None;
        if self.packed {
            drop(std::mem::replace(&mut self.done_rx, sync_channel(1).1));
            late = self.join_copier();
        }
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread().build()?,
        );
        // Teardown order: stop the IO tasks (their chunk senders go with them), drop the results
        // channel (the copier stops handing out batches), join the copier (it retires every copy
        // in flight), then drain the stream; only then do the arena and buffers go.
        rt.shutdown_background();
        drop(std::mem::replace(&mut self.done_rx, sync_channel(1).1));
        late = late.or(self.join_copier());
        // (the delivered batches' copies: a failure surfaces here, after the last batch)
        if let Outs::Cuda { stream, .. } = &self.outs
            && let Err(e) = stream.synchronize()
        {
            late.get_or_insert(e.into());
        }
        late.map_or(Ok(()), Err)
    }

    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

/// A batch of a tensor lane started beside other sources ([`forebay_source::example::Policy::Report`]): each failed
/// example keeps its slot, zeroed, and is reported to the join, which resolves it in every source at once.
pub struct ReportedTensor {
    key: GroupKey,
    batch: TensorBatch,
}

impl ReportedTensor {
    /// The batch as the lane delivered it (failed slots zeroed, nothing replaced).
    pub fn batch(&self) -> &TensorBatch {
        &self.batch
    }
}

impl forebay_source::Batch for ReportedTensor {
    fn step(&self) -> u64 {
        self.batch.step
    }

    fn valid(&self) -> usize {
        self.batch.valid as usize
    }
}

impl JoinPart for ReportedTensor {
    type Delivered = TensorBatch;
    type Error = Error;

    fn key(&self) -> GroupKey {
        self.key
    }

    fn slots(&self) -> usize {
        self.batch.positions.len()
    }

    fn positions(&self) -> &[u64] {
        &self.batch.positions
    }

    fn failed_slots(&self) -> &[usize] {
        &self.batch.zeroed
    }

    /// `Gather` copies each failed slot of every tensor and field from its donor (in place, on the lane's stream:
    /// a donor never failed) with its ragged lengths and identity; `Zero` zeroes its slots' tensors and
    /// lengths.
    fn resolve(self, d: Decision<'_>, _cx: &mut Recovery) -> Result<TensorBatch> {
        use forebay_source::example::gather;
        let mut b = self.batch;
        let valid = b.valid as usize;
        b.failures = 0;
        b.zeroed.clear();
        b.replaced.clear();
        match d {
            Decision::Keep => {}
            Decision::Gather(src) => {
                let moves: Vec<(usize, usize)> = (0..src.len())
                    .filter(|&i| src[i] != i)
                    .map(|i| (i, src[i]))
                    .collect();
                for (_, t) in b.tensors.iter_mut().chain(b.fields.iter_mut()) {
                    t.copy_slots(&moves)?;
                }
                for l in &mut b.ragged_lens {
                    *l = gather(l, Some(src));
                }
                b.rows = gather(&b.rows, Some(src));
                b.positions = gather(&b.positions, Some(src));
                b.epochs = gather(&b.epochs, Some(src));
                b.replaced = moves.into_iter().filter(|&(i, _)| i < valid).collect();
            }
            Decision::Zero(slots) => {
                for (_, t) in &mut b.tensors {
                    t.zero_slots(slots)?;
                }
                // (a column of a fixed shape has no lengths)
                for l in b.ragged_lens.iter_mut().filter(|l| !l.is_empty()) {
                    slots.iter().for_each(|&s| l[s] = 0);
                }
                b.zeroed = slots.to_vec();
            }
        }
        Ok(b)
    }
}

impl Reports for TensorLane {
    type Part = ReportedTensor;

    /// The next batch as a join's part: only for a lane opened with [`forebay_source::example::Policy::Report`].
    fn next_part(&mut self) -> Result<ReportedTensor> {
        if self.cfg.failures != forebay_source::example::Policy::Report {
            return Err(Error::Other(
                "tensor engine: a join takes an engine that reports its failures".into(),
            ));
        }
        let batch = self.next_batch()?;
        Ok(ReportedTensor {
            key: GroupKey {
                generation: self.generation,
                rank: self.cfg.rank.rank,
                step: batch.step,
                attempt: 0,
            },
            batch,
        })
    }
}

impl TensorLane {
    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// Wait for the copier to end, and return its panic.
    fn join_copier(&mut self) -> Option<Error> {
        let t = self.copier.take()?;
        t.join()
            .is_err()
            .then(|| Error::Other("tensor engine: the copy thread panicked".into()))
    }

    fn deliver(&mut self) -> Result<TensorBatch> {
        let _waiting = self.waiting.enter();
        if let Outs::Cuda { ctx, .. } = &self.outs {
            ctx.bind_to_thread()?;
        }
        let mut stalled = Wait::default();
        let wait = forebay_core::trace::span(c"tensor.wait");
        let (p, ready) = loop {
            if let Some(x) = self.pending.remove(&self.next) {
                break x;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok((s, p, e)) => {
                    self.pending.insert(s, (p, e));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if self.stop.is_stopped() {
                        return Err(Error::Other("tensor engine stopped".into()));
                    }
                    stalled.check(|| format!("tensor step {}", self.next));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(match self.fault.lock().unwrap().clone() {
                        Some(e) => Error::Other(e),
                        None => Error::Other("engine stopped".into()),
                    });
                }
            }
        };
        drop(wait);
        if let Some(e) = p.lost {
            return Err(e);
        }
        let step = self.next;
        self.next += 1;
        let ready = ready.map(Arc::new);
        let lens = p.lens.clone();
        let lay = &self.layouts[p.layout as usize];
        let tensors = self
            .cfg
            .tensors
            .iter()
            .zip(p.outs)
            .enumerate()
            .map(|(i, (s, out))| {
                let mut shape = vec![lay.slots as i64];
                shape.extend(&lay.shapes[i]);
                let t = match (out, &self.outs, &ready) {
                    (Out::Cuda(out), Outs::Cuda { pools, stream, ctx }, Some(ready)) => {
                        BatchTensor::Cuda(DeviceTensor::new(
                            out,
                            pools[i].clone(),
                            stream.clone(),
                            shape,
                            s.dtype,
                            ready.clone(),
                            ctx.ordinal() as i32,
                        ))
                    }
                    (Out::Host(r), Outs::Host(free), _) => {
                        BatchTensor::Host(HostTensor::lane(r, 0, &free[i], shape, s.dtype)?)
                    }
                    _ => {
                        return Err(Error::Other(
                            "tensor batch: buffers and engine differ".into(),
                        ));
                    }
                };
                Ok((s.name.clone(), t))
            })
            .collect::<Result<Vec<_>>>()?;
        // (the rows the IO task read for the step: its group's)
        let Delivered {
            rows,
            positions,
            epochs,
            valid,
        } = p.delivered;
        let mut ragged_lens: Vec<Vec<i64>> = self
            .cfg
            .tensors
            .iter()
            .enumerate()
            .map(|(k, s)| match s.ragged {
                true => {
                    let row =
                        (s.shape[1..].iter().product::<i64>() as usize * s.dtype.size()).max(1);
                    match s.codec {
                        TensorCodec::Raw => rows
                            .iter()
                            .map(|&r| (self.locs.at(r, k).2 as usize / row) as i64)
                            .collect(),
                        // (the decoded sizes: the stored ones are compressed)
                        TensorCodec::Fbzc => (0..rows.len())
                            .map(|i| (lens[i * self.cfg.tensors.len() + k] / row) as i64)
                            .collect(),
                    }
                }
                false => Vec::new(),
            })
            .collect();
        for l in ragged_lens.iter_mut().filter(|l| !l.is_empty()) {
            for &s in &p.zeroed {
                l[s] = 0; // (a zeroed example's rows are empty)
            }
        }
        let fields = match &self.outs {
            Outs::Cuda { stream, ctx, .. } if !self.cfg.fields.is_empty() => {
                let f = forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    &rows,
                    valid as usize,
                    &[rows.len() as i64],
                    Some((ctx, stream, &mut self.uploads)),
                )?;
                let ready = Arc::new(ctx.new_event(None)?);
                ready.record(stream)?;
                forebay_runtime::device::field_batch(f, Some((ctx, stream, &ready)))?
            }
            _ => forebay_runtime::device::field_batch(
                forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    &rows,
                    valid as usize,
                    &[rows.len() as i64],
                    None,
                )?,
                None,
            )?,
        };
        forebay_runtime::release_delivered(self.window.as_deref(), step);
        Ok(TensorBatch {
            step,
            tensors,
            fields,
            ragged_lens,
            rows,
            positions,
            epochs,
            valid,
            failures: p.fails,
            replaced: p.replaced,
            zeroed: p.zeroed,
        })
    }
}

fn copier(c: &mut Copier, mut rx: tokio::sync::mpsc::Receiver<Msg>, done: Finished) {
    if c.cuda
        .as_ref()
        .is_some_and(|c| c.0.bind_to_thread().is_err())
    {
        return;
    }
    // A batch's worth of compressed items is decompressed together (and whatever has arrived when
    // nothing more is waiting).
    let slots = c.layouts.iter().map(|l| l.slots).max().unwrap_or(1);
    let flush_at = (slots * c.specs.len()).max(1);
    // (Every exit goes through the retire below: chunks return to the arena only after their
    // copies completed, or a dropped lane could free arena memory a copy still reads.)
    loop {
        // Chunks go back to the arena only when their copies are retired. With nothing to receive,
        // retire before blocking: the reads that would send the next message may be waiting for
        // exactly that memory (a full arena of copied-but-unretired chunks deadlocked: 8 items x 2
        // tensors x window 8 x 4 MiB chunks in 256 MiB). The same holds for queued compressed
        // items: they are decompressed, and their memory released, before blocking.
        let m = match rx.try_recv() {
            Ok(m) => m,
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                if !c.queued.is_empty() {
                    match c.flush() {
                        Ok(steps) => {
                            if !emit(c, &done, steps) {
                                break;
                            }
                        }
                        Err(e) => {
                            c.stop(e);
                            break;
                        }
                    }
                    continue;
                }
                c.retire(false);
                if !c.inflight.is_empty() {
                    // Wait for the oldest copy (an H2D chunk: microseconds), then look again.
                    if let Some((ev, _)) = c.inflight.front() {
                        let _ = ev.synchronize();
                    }
                    continue;
                }
                match rx.blocking_recv() {
                    Some(m) => m,
                    None => break,
                }
            }
        };
        let mut finished: Vec<(u64, Pending)> = Vec::new();
        match c.handle(m) {
            Ok(x) => finished.extend(x),
            Err(e) => {
                c.stop(e);
                break;
            }
        }
        if c.queued.len() >= flush_at {
            match c.flush() {
                Ok(steps) => finished.extend(steps),
                Err(e) => {
                    c.stop(e);
                    break;
                }
            }
        }
        if !emit(c, &done, finished) {
            break;
        }
    }
    c.retire(true);
}

/// Hand finished steps to the consumer, each with an event after its work on the lane's stream.
/// False: the lane is closing.
fn emit(c: &Copier, done: &Finished, steps: Vec<(u64, Pending)>) -> bool {
    for (step, p) in steps {
        let ev = match c.cuda.as_deref() {
            Some((ctx, stream)) => {
                let Ok(ev) = ctx.new_event(None) else {
                    return false;
                };
                if ev.record(stream).is_err() {
                    return false;
                }
                Some(ev)
            }
            None => None,
        };
        if done.send((step, p, ev)).is_err() {
            return false;
        }
    }
    true
}

impl Drop for TensorLane {
    fn drop(&mut self) {
        log::debug!("tensor engine stopped before step {}", self.next);
        let _ = self.finish();
    }
}

#[cfg(test)]
mod codec_tests {
    use super::*;
    use forebay_codec::Filter;
    use forebay_source::decoder::Fresh;

    fn spec(shape: Vec<i64>, ragged: bool) -> TensorSpec {
        TensorSpec {
            name: "t".into(),
            dtype: DType::F32,
            codec: TensorCodec::Fbzc,
            gpu_decompress: false,
            shape,
            ragged,
        }
    }

    /// Decode for a slot of the spec's own shape.
    fn decode(
        spec: &TensorSpec,
        blob: &[u8],
        slot: Option<forebay_core::BufMut>,
        values: &impl Buffers,
    ) -> Option<Decoded> {
        decode_item(spec, blob, slot, values).ok()
    }

    fn blob(vals: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        forebay_codec::encode(&bytes, Filter::Shuffle { elem: 4 }, 64, 3).unwrap()
    }

    fn heap(d: Option<Decoded>) -> Option<Vec<u8>> {
        match d? {
            Decoded::Own(v) => Some(v.as_bytes().to_vec()),
            Decoded::InSlot(_) => None,
        }
    }

    #[test]
    fn stored_items_of_any_size_are_readable_for_fbzc_only() {
        let s = spec(vec![8], false);
        assert!(s.stored_ok(3));
        let raw = TensorSpec {
            codec: TensorCodec::Raw,
            gpu_decompress: false,
            ..s
        };
        assert!(!raw.stored_ok(3) && raw.stored_ok(32));
    }

    #[test]
    fn a_fixed_item_decodes_to_its_bytes() {
        let vals: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        let want: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = heap(decode(&spec(vec![8], false), &blob(&vals), None, &Fresh)).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn a_wrong_decoded_size_is_refused() {
        let b = blob(&[1.0; 7]);
        assert!(decode(&spec(vec![8], false), &b, None, &Fresh).is_none());
        // (ragged: 3 rows of 2 floats fit up to 4 rows, 7 floats are not whole rows)
        assert!(decode(&spec(vec![4, 2], true), &b, None, &Fresh).is_none());
        assert!(decode(&spec(vec![4, 2], true), &blob(&[1.0; 10]), None, &Fresh).is_none());
        let ok = heap(decode(
            &spec(vec![4, 2], true),
            &blob(&[1.0; 6]),
            None,
            &Fresh,
        ))
        .unwrap();
        assert_eq!(ok.len(), 24);
    }

    #[test]
    fn an_empty_item_is_no_rows_for_a_ragged_column_only() {
        assert_eq!(
            heap(decode(&spec(vec![4, 2], true), &[], None, &Fresh)),
            Some(vec![])
        );
        assert!(decode(&spec(vec![8], false), &[], None, &Fresh).is_none());
    }

    #[test]
    fn a_corrupt_blob_is_refused() {
        let mut b = blob(&[2.0; 8]);
        assert!(
            decode(
                &spec(vec![8], false),
                b"not a blob at all, really",
                None,
                &Fresh
            )
            .is_none()
        );
        let n = b.len();
        for x in &mut b[n - 8..] {
            *x ^= 0xff;
        }
        assert!(decode(&spec(vec![8], false), &b, None, &Fresh).is_none());
        b.truncate(n / 2);
        assert!(decode(&spec(vec![8], false), &b, None, &Fresh).is_none());
    }

    #[test]
    fn an_item_decodes_into_staging_while_it_has_room() {
        let vals: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
        let want: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        for cap in [0, 1 << 20] {
            let pool = ValuePool::pinned(0, Staging::new(None, Some(cap)));
            let d = decode(&spec(vec![8], false), &blob(&vals), None, &pool);
            let Some(Decoded::Own(v)) = d else {
                panic!("decoded into memory of its own")
            };
            assert_eq!(matches!(v, Values::Lent(_)), cap > 0);
            assert_eq!(v.as_bytes(), &want[..]);
        }
    }

    #[test]
    fn a_host_slot_is_decoded_in_place() {
        let arena = forebay_core::Arena::heap(1 << 12);
        let slot = arena.alloc_blocking(64).unwrap();
        let vals: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let d = decode(&spec(vec![4, 2], true), &blob(&vals), Some(slot), &Fresh);
        assert!(matches!(d, Some(Decoded::InSlot(24))));
    }
}
