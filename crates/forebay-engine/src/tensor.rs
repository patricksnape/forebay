//! Tensor lane: precomputed tensors (latents, embeddings, features) as device batches.
//!
//! Each item's tensors are Lance blob columns of raw bytes with a fixed dtype and shape. IO streams
//! every tensor in ~1 MiB chunks (`read_stream`) into a pinned arena, `items_in_flight` items at
//! once; a copier thread copies each chunk straight into its place in the device batch tensor as it
//! lands and releases the chunk when the copy completes, so a whole tensor is never staged in host
//! memory and the staged bytes stay cache-resident (D1). Batches carry a ready event. How many
//! bytes are in flight is the main knob: see [`inflight`].
//!
//! On [`Device::Cpu`] no CUDA context exists: the arena is plain host memory, the copier copies
//! each chunk into a host batch buffer (handed out as a [`HostTensor`] that returns to the lane
//! when the consumer drops it).
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::Buf;
use forebay_io::{Config as IoConfig, Read, Scheduler, StreamOpts, Transport};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::device::{BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor};
use crate::{Error, Result};
use forebay_core::arena::Region;
use forebay_cuda::pinned::PinnedRegion;

/// How a tensor column's items are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TensorCodec {
    /// The item's bytes, read straight into place.
    #[default]
    Raw,
    /// An FBZC blob (`forebay_codec`): read compressed, decoded on the lane's CPU threads.
    Fbzc,
}

/// One tensor column: blob column name, element type and per-item shape.
#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    /// How the column's items are stored (the manifest's lengths are the stored bytes).
    pub codec: TensorCodec,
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
    pub rank: crate::Rank,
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
    pub plan_window: Option<crate::window_io::WindowSpec>,
    /// Expected uses per epoch of each row (0 = excluded); None: every row once.
    pub weights: Option<Vec<f64>>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// Runtime IO knobs (machine-dependent; see forebay_engine::tuning).
    pub tuning: crate::Tuning,
    /// Dataset columns delivered with every batch (`Pipeline.fields`), gathered by the batch's rows.
    pub fields: Vec<crate::FieldColumn>,
}

impl TensorConfig {
    pub fn new(uri: impl Into<String>, batch: usize, tensors: Vec<TensorSpec>) -> Self {
        TensorConfig {
            draws: Default::default(),
            fields: Vec::new(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            tensors,
            batch,
            seed: 0,
            start_step: 0,
            rank: crate::Rank::default(),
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
            last: forebay_plan::Last::Wrap,
            order: None,
            tuning: Default::default(),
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
use crate::rows::Locs;

/// The objects and each row's locations of the blob columns `names` (the tensor and token lanes).
pub(crate) fn manifest_locs(
    dir: &std::path::Path,
    names: &[String],
    uri: &str,
) -> Result<(Vec<Arc<str>>, Locs)> {
    let m = forebay_manifest::Manifest::open(dir)
        .map_err(|e| Error::Other(format!("manifest {}: {e}", dir.display())))?;
    let cols: Vec<usize> = names
        .iter()
        .map(|n| {
            m.blob(n)
                .ok_or_else(|| Error::Other(format!("manifest has no blob column `{n}`")))
        })
        .collect::<Result<_>>()?;
    let objects: Vec<Arc<str>> = m.objects_at(uri);
    Ok((objects, Locs::of(Arc::new(m), cols)))
}

/// Open the tensor source: transport, object names, per-row tensor locations, and the rows'
/// `label` column if the manifest has one.
#[allow(clippy::type_complexity)]
fn open_tensors(
    cfg: &TensorConfig,
    rt: &tokio::runtime::Runtime,
) -> Result<(
    Arc<dyn Transport>,
    Vec<Arc<str>>,
    Locs,
    Option<forebay_manifest::IntColumn>,
)> {
    let (transport, manifest): (Arc<dyn Transport>, PathBuf) = crate::rows::open_store(
        &cfg.uri,
        cfg.endpoint.as_deref(),
        &cfg.region,
        cfg.manifest.as_ref(),
        rt,
    )?;
    let (objects, locs) = manifest_locs(
        &manifest,
        &cfg.tensors
            .iter()
            .map(|t| t.name.clone())
            .collect::<Vec<_>>(),
        &cfg.uri,
    )?;
    let labels = forebay_manifest::Manifest::open(&manifest)
        .ok()
        .and_then(|m| m.int_column("label"));
    Ok((transport, objects, locs, labels))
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
    // (window plans size their windows by every row's bytes: one pass over the rows)
    let lens: Vec<u64> = (0..n)
        .map(|r| locs.row(r).iter().map(|l| l.2 as u64).sum())
        .collect();
    Ok(Some(Arc::new(
        crate::window_io::build_plan(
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
            let per_item: usize = cfg
                .tensors
                .iter()
                .map(|s| s.bytes().clamp(1, window * chunk))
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

fn tensor_plan(cfg: &TensorConfig, shuffle: Shuffle, n: u64) -> Arc<Plan<PerSample>> {
    Arc::new(
        Plan::new(
            PerSample(n),
            repeats_of(cfg, n).expect("weights checked when the lane was built"),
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
        .with_order(cfg.order.clone()),
    )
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
        (None, Some(w)) => crate::window_io::arena_bytes(w, cfg.arena_bytes),
        (None, None) => cfg.arena_bytes,
    }
}

/// Host batches per tensor on the CPU: the device pool's count, plus the max_batches_out batches
/// the consumer may hold as its HostTensors (as the image lane's staging).
fn host_outputs(cfg: &TensorConfig) -> usize {
    2 * cfg.max_batches_out.max(1)
}

/// What the tensor lane holds while it runs (see crate::footprint).
pub fn footprint(cfg: &TensorConfig) -> Vec<crate::footprint::Use> {
    use crate::footprint::{Place, Use, staging_place};
    let gpu = cfg.device != Device::Cpu;
    let batch: u64 = cfg
        .tensors
        .iter()
        .map(|s| (s.bytes() * cfg.batch) as u64)
        .sum();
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
    v
}

pub struct TensorPlanner {
    window: Option<Arc<forebay_plan::WindowPlan>>,
    cfg: TensorConfig,
    locs: Locs,
    labels: Option<forebay_manifest::IntColumn>,
    plan: Arc<Plan<PerSample>>,
}

impl TensorPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// crate::row_positions). None: this lane makes its batches its own way (window plans).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.window.is_some() {
            return None;
        }
        crate::row_positions(&self.plan, row, epochs)
    }

    /// What the lane holds while it runs (see crate::footprint).
    pub fn footprint(&self) -> Vec<crate::footprint::Use> {
        footprint(&self.cfg)
    }

    /// First global step of epoch `e` (see crate::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        crate::epoch_first_step(self.window.as_deref(), |e| self.plan.epoch_first_step(e), e)
    }

    /// This rank's real items in step `s` (see crate::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        crate::valid_items(
            self.window.as_deref(),
            |s, d, r| self.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see crate::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.plan;
        crate::epochs_of(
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
        let (_, _, locs, labels) = open_tensors(&cfg, &rt)?;
        if locs.is_empty() {
            return Err(Error::Other("empty dataset".into()));
        }
        repeats_of(&cfg, locs.len() as u64)?;
        let plan = tensor_plan(&cfg, cfg.shuffle, locs.len() as u64);
        let window = tensor_window(&cfg, &locs)?;
        Ok(TensorPlanner {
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
        let g = cfg.batch as u64 * cfg.rank.size;
        let (mut st, mut tt) = (TensorSampleTable::default(), TensorStepTable::default());
        let mut seen: std::collections::BTreeSet<(u32, u32)> = Default::default();
        for s in s0..s0 + steps {
            let b = wp.rank_batch(s, cfg.rank.size, cfg.rank.rank);
            let pos0 = s * g + cfg.rank.rank * cfg.batch as u64;
            let mut bytes = 0u64;
            for (i, x) in b.uses.iter().enumerate() {
                let row = &self.locs.row(x.unit);
                let item: u64 = row.iter().map(|l| l.2 as u64).sum();
                let ok = cfg
                    .tensors
                    .iter()
                    .zip(row)
                    .all(|(sp, l)| sp.stored_ok(l.2 as usize));
                st.step.push(s);
                st.slot.push(i as u32);
                st.position.push(pos0 + i as u64);
                st.epoch.push(b.epoch);
                st.row.push(x.unit);
                st.label
                    .push(self.labels.as_ref().map_or(-1, |l| l.get(x.unit)));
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
                for (gr, _) in forebay_io::coalesce(&reqs, io.coalesce_gap, io.max_coalesced) {
                    gets += 1.0;
                    fetched += (gr.range.end - gr.range.start) as f64;
                }
            }
            tt.step.push(s);
            tt.samples.push(b.uses.len() as u32);
            tt.reads.push((b.uses.len() * cfg.tensors.len()) as u32);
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
        let plan = match shuffle {
            Some(sh) => tensor_plan(cfg, sh, self.len()),
            None => self.plan.clone(),
        };
        let part = cfg.tuning.io(IoConfig::default()).part_size as u64;
        let b = cfg.batch as u64;
        let s0 = start.unwrap_or(cfg.start_step);
        let (mut st, mut tt) = (TensorSampleTable::default(), TensorStepTable::default());
        for step in s0..s0 + steps {
            let (mut reads, mut bytes, mut gets) = (0u32, 0u64, 0f64);
            for slot in 0..b {
                let it = plan.item(cfg.rank.position(b, step * b + slot));
                let row = &self.locs.row(it.unit);
                let ok = cfg
                    .tensors
                    .iter()
                    .zip(row)
                    .all(|(s, l)| s.stored_ok(l.2 as usize));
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
                st.row.push(it.unit);
                st.label
                    .push(self.labels.as_ref().map_or(-1, |l| l.get(it.unit)));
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
    /// The item's tensor `col` failed (or had the wrong size): zero its slot.
    Fail { step: u64, slot: usize, col: usize },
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
    Begin { step: u64, outs: Vec<Out> },
}

/// A decoded compressed item.
enum Decoded {
    /// Decoded straight into its slot (host batches): this many bytes.
    InSlot(usize),
    /// Decoded into memory of its own, to copy into the slot.
    Heap(Vec<u8>),
}

thread_local! {
    /// A decoding thread's scratch for filtered blobs (grown, never shrunk).
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Decode a compressed item (`blob`, the stored bytes) of `spec`: into `slot` (the item's slot, a host batch) when
/// given, else into memory of its own. None: the blob is corrupt or its decoded size does not fit the spec.
fn decode_item(
    spec: &TensorSpec,
    blob: &[u8],
    slot: Option<forebay_core::BufMut>,
) -> Option<Decoded> {
    if blob.is_empty() {
        // (an absent value: no rows)
        return spec.fits(0).then(|| Decoded::Heap(Vec::new()));
    }
    let total = forebay_codec::parse(blob).ok()?.total;
    if !spec.fits(total) {
        return None;
    }
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        match slot {
            Some(mut dst) => {
                let mut part = dst.split_to(total);
                forebay_codec::decode_into(blob, &mut part, &mut sc).ok()?;
                Some(Decoded::InSlot(total))
            }
            None => {
                let mut v = vec![0u8; total];
                forebay_codec::decode_into(blob, &mut v, &mut sc).ok()?;
                Some(Decoded::Heap(v))
            }
        }
    })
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

/// The slots of a host batch, per tensor then per slot (None for device batches).
fn host_slots(
    outs: &[Out],
    specs: &[TensorSpec],
    batch: usize,
) -> Option<Vec<Vec<Option<forebay_core::BufMut>>>> {
    outs.iter()
        .zip(specs)
        .map(|(o, s)| {
            let Out::Host(r) = o else { return None };
            let tb = s.bytes();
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
enum Out {
    Cuda(CudaSlice<u8>),
    Host(Arc<PinnedRegion>),
}

/// Where the lane's batch buffers come from: the device pools (one per tensor), or per tensor a
/// channel of host regions the consumer's HostTensors send back.
#[derive(Clone)]
enum Outs {
    Cuda {
        pools: Vec<BufferPool>,
        stream: Arc<CudaStream>,
        ctx: Arc<CudaContext>,
    },
    Host(Vec<HostFree>),
}

impl Outs {
    /// One batch buffer per tensor (blocks until the consumer released one).
    fn get(&self) -> Result<Vec<Out>> {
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

struct Pending {
    outs: Vec<Out>,
    ptrs: Vec<u64>,
    /// Bytes still to arrive for the whole batch.
    left: usize,
    /// Bytes delivered per (slot, tensor), and whether that tensor failed (later chunks ignored).
    got: Vec<usize>,
    failed: Vec<bool>,
    fails: usize,
    /// Decoded bytes per (slot, tensor) of the compressed columns (0 for the others and for failures).
    lens: Vec<usize>,
}

struct Copier {
    /// The lane's context and stream (None: host batches, chunks copied on this thread).
    /// (One Arc: a chunk's copy clones it once, as it cloned the stream.)
    cuda: Option<Arc<(Arc<CudaContext>, Arc<CudaStream>)>>,
    specs: Vec<TensorSpec>,
    batch: usize,
    inflight: VecDeque<(CudaEvent, Buf)>,
    /// Retired copies' events, recorded again for later chunks (creating and destroying an event per chunk takes
    /// a driver lock).
    spare: Vec<CudaEvent>,
    steps: BTreeMap<u64, Pending>,
    host_dsts: HostDsts,
}

impl Copier {
    fn begin(&mut self, step: u64, outs: Vec<Out>) {
        let ptrs = outs
            .iter()
            .map(|o| match (o, self.cuda.as_deref()) {
                (Out::Cuda(o), Some((_, stream))) => {
                    let (ptr, _sync) = o.device_ptr(stream);
                    ptr
                }
                (Out::Host(r), _) => r.as_ptr() as u64,
                (Out::Cuda(_), None) => unreachable!("device buffers imply a CUDA lane"),
            })
            .collect();
        let total = self.specs.iter().map(|s| s.bytes()).sum::<usize>() * self.batch;
        let k = self.batch * self.specs.len();
        self.steps.insert(
            step,
            Pending {
                outs,
                ptrs,
                left: total,
                got: vec![0; k],
                failed: vec![false; k],
                fails: 0,
                lens: vec![0; k],
            },
        );
    }

    fn pending(&mut self, step: u64) -> Result<&mut Pending> {
        self.steps.get_mut(&step).ok_or_else(|| {
            Error::Other(format!(
                "tensor lane: chunk for step {step} before its buffers"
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
        let _span = crate::trace::span(c"tensor.h2d");
        let (step, done) = match m {
            Msg::Begin { step, outs } => {
                self.begin(step, outs);
                return Ok(None);
            }
            Msg::Chunk {
                step,
                slot,
                col,
                at,
                buf,
            } => {
                let tb = self.specs[col].bytes();
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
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
                        self.inflight.push_back((ev, buf));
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
                let (tb, ncol) = (self.specs[col].bytes(), self.specs.len());
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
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
                let (tb, ncol) = (self.specs[col].bytes(), self.specs.len());
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                let dst = p.ptrs[col] + (slot * tb) as u64;
                let n = match &data {
                    Decoded::InSlot(n) => *n,
                    Decoded::Heap(v) => v.len(),
                };
                if let Decoded::Heap(v) = &data
                    && n > 0
                {
                    match cuda.as_deref() {
                        Some((_, stream)) => {
                            // SAFETY: the copy from pageable memory is staged before the call returns, so `v`
                            // may be dropped after; [dst, dst + n) is this item's slot (n <= tb, checked by
                            // the decode) in the batch tensor.
                            let r = unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    dst,
                                    v.as_ptr().cast(),
                                    n,
                                    stream.cu_stream(),
                                )
                            };
                            if r != sys::CUresult::CUDA_SUCCESS {
                                return Err(Error::Other(format!("H2D: {r:?}")));
                            }
                        }
                        // SAFETY: host batch: this item's slot, which only this copier writes until hand-out.
                        None => unsafe {
                            std::ptr::copy_nonoverlapping(v.as_ptr(), dst as *mut u8, n)
                        },
                    }
                }
                if n < tb {
                    zero(cuda.as_deref(), dst + n as u64, tb - n);
                }
                p.lens[k] = n;
                p.got[k] = tb;
                p.left -= tb;
                (step, p.left == 0)
            }
            Msg::Fail { step, slot, col } => {
                let tb = self.specs[col].bytes();
                let ncol = self.specs.len();
                let cuda = self.cuda.clone();
                let p = self.pending(step)?;
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                p.failed[k] = true;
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
            self.steps.remove(&step).map(|p| (step, p))
        } else {
            None
        })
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
    fn read(&self, dc: &crate::plan_cache::LaneCache, r: &Read, dst: u64) -> bool {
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
    plan: Arc<Plan<PerSample>>,
    /// Window plan (cfg.plan_window): batches' rows come from it.
    window: Option<Arc<forebay_plan::WindowPlan>>,
    done_rx: Receiver<(u64, Pending, Option<CudaEvent>)>,
    /// The H2D copier thread (joined on drop: it owns copies in flight from the pinned arena).
    copier: Option<std::thread::JoinHandle<()>>,
    pending: BTreeMap<u64, (Pending, Option<CudaEvent>)>,
    next: u64,
    n: u64,
    /// The batches' fields on the GPU.
    uploads: crate::device::SmallUploads,
    /// Each row's tensor locations: ragged columns' lengths.
    locs: Arc<Locs>,
}

impl TensorLane {
    pub fn new(cfg: TensorConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(4)?;
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let (transport, objects, locs, _) = open_tensors(&cfg, &rt)?;
        let n = locs.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty dataset".into()));
        }
        let (objects, locs) = (Arc::new(objects), Arc::new(locs));
        let lane_locs = locs.clone();
        repeats_of(&cfg, n)?;
        let plan = tensor_plan(&cfg, cfg.shuffle, n);
        let window = tensor_window(&cfg, &locs)?;
        let arena_bytes = arena_size(&cfg);
        let arena = match &ctx {
            Some(c) => forebay_cuda::pinned::local_pinned_arena(c, arena_bytes)?,
            None => forebay_core::Arena::heap(arena_bytes),
        };
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sched = Scheduler::new(transport, arena, io_cfg);
        let stream = ctx.as_ref().map(|c| c.new_stream()).transpose()?;
        let outs = match (&ctx, &stream) {
            (Some(ctx), Some(stream)) => Outs::Cuda {
                pools: cfg
                    .tensors
                    .iter()
                    .map(|s| {
                        BufferPool::new(ctx.clone(), s.bytes() * cfg.batch, cfg.max_batches_out)
                    })
                    .collect(),
                stream: stream.clone(),
                ctx: ctx.clone(),
            },
            _ => {
                let n = host_outputs(&cfg);
                let free = cfg
                    .tensors
                    .iter()
                    .map(|s| HostFree::new(n, s.bytes() * cfg.batch))
                    .collect::<Result<Vec<_>>>()?;
                Outs::Host(free)
            }
        };

        // Chunks -> copier thread.
        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<Msg>(256);
        let host_dsts: HostDsts = Arc::default();
        let (done_tx, done_rx) =
            sync_channel::<(u64, Pending, Option<CudaEvent>)>(cfg.max_batches_out.max(1));
        let copier_thread;
        {
            let mut c = Copier {
                cuda: ctx.clone().zip(stream.clone()).map(Arc::new),
                specs: cfg.tensors.clone(),
                batch: cfg.batch,
                inflight: VecDeque::new(),
                spare: Vec::new(),
                steps: BTreeMap::new(),
                host_dsts: host_dsts.clone(),
            };
            copier_thread = Some(
                std::thread::Builder::new()
                    .name("forebay-h2d".into())
                    .spawn(move || copier(&mut c, chunk_rx, done_tx))?,
            );
        }

        let (b, start) = (cfg.batch as u64, cfg.start_step);
        let specs = Arc::new(cfg.tensors.clone());
        let (par, window_chunks) = inflight(&cfg);
        let opts = StreamOpts {
            chunk: cfg.tuning.chunk.unwrap_or(cfg.chunk),
            window: window_chunks,
            ordered: false,
        };
        let (sched2, plan2) = (sched.clone(), plan.clone());
        let (outs2, chunk_tx2) = (outs.clone(), chunk_tx.clone());
        let (host_dsts2, specs2) = (host_dsts.clone(), specs.clone());
        let rank = cfg.rank;
        let device_reads = Arc::new(DeviceReads::default());
        let device_reads2 = device_reads.clone();
        let io = if let Some(wp) = window.clone() {
            let (locs3, objects3, specs3) = (locs.clone(), objects.clone(), specs.clone());
            let (outs3, tx3, sched3) = (outs.clone(), chunk_tx.clone(), sched.clone());
            let disk = crate::plan_cache::for_dataset(
                &cfg.tuning,
                &cfg.uri,
                sched.arena().clone(),
                rt.handle(),
            );
            rt.spawn(async move {
                let reads: crate::window_io::UnitReads = Arc::new(move |u| {
                    locs3
                        .row(u)
                        .iter()
                        .map(|&(o, off, len)| {
                            Read::new(objects3[o as usize].clone(), off..off + len as u64)
                        })
                        .collect()
                });
                let mut reader =
                    crate::window_io::WindowReader::new(sched3, wp.clone(), reads, disk);
                for s in start.. {
                    let bt = wp.rank_batch(s, rank.size, rank.rank);
                    let Some(parts) = reader.batch(&bt).await else {
                        return;
                    };
                    let o = outs3.clone();
                    let outs = tokio::task::spawn_blocking(move || o.get()).await;
                    let Ok(Ok(outs)) = outs else {
                        return;
                    };
                    if tx3.send(Msg::Begin { step: s, outs }).await.is_err() {
                        return;
                    }
                    for (slot, p) in parts.into_iter().enumerate() {
                        for (col, buf) in p.into_iter().enumerate() {
                            let sp = &specs3[col];
                            if sp.codec == TensorCodec::Fbzc {
                                let sp2 = sp.clone();
                                let decoded = match buf {
                                    Some(b) => tokio::task::spawn_blocking(move || {
                                        decode_item(&sp2, &b, None)
                                    })
                                    .await
                                    .ok()
                                    .flatten(),
                                    None => None,
                                };
                                let m = match decoded {
                                    Some(data) => Msg::Decoded {
                                        step: s,
                                        slot,
                                        col,
                                        data,
                                    },
                                    None => Msg::Fail { step: s, slot, col },
                                };
                                if tx3.send(m).await.is_err() {
                                    return;
                                }
                                continue;
                            }
                            let m = match buf.filter(|b| sp.fits(b.len())) {
                                Some(buf) => {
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
                                None => Msg::Fail { step: s, slot, col },
                            };
                            if tx3.send(m).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            })
        } else {
            // A remote dataset's disk cache, evicted by this plan's next uses (rank-local positions).
            let disk = crate::plan_cache::for_dataset(
                &cfg.tuning,
                &cfg.uri,
                sched.arena().clone(),
                rt.handle(),
            );
            if let Some(dc) = &disk {
                let (p, lc, ob, sp) = (plan.clone(), locs.clone(), objects.clone(), specs.clone());
                let at: crate::plan_cache::ReadsAt = Arc::new(move |q| {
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
                let plan = crate::plan_cache::PlanNextUse::new(at, per_epoch);
                let lead = (par as u64).max(b);
                crate::plan_cache::attach(&sched, dc, plan, lead, per_epoch);
            }
            // A cache that reads straight into device memory (GPUDirect Storage): a cached item is
            // read into its slot of the batch on the GPU, with no host copy. Per step: each
            // tensor's buffer address, and an event after the stream's wait for the consumer to
            // release the buffer (the reads into it wait for that event on the host).
            let gds = match (&outs2, &disk) {
                (Outs::Cuda { ctx, stream, .. }, Some(dc)) if dc.reads_device() => {
                    let largest = specs.iter().map(|s| s.bytes()).max().unwrap_or(0);
                    DeviceScratch::new(ctx, largest)
                        .ok()
                        .map(|s| (ctx.clone(), stream.clone(), Arc::new(s)))
                }
                _ => None,
            };
            type DevDst = Arc<(Vec<u64>, CudaEvent)>;
            let dev_dsts: Arc<std::sync::Mutex<std::collections::HashMap<u64, DevDst>>> =
                Default::default();
            let (gds2, dev_dsts2) = (gds.clone(), dev_dsts.clone());
            let device_reads = device_reads2.clone();
            rt.spawn(async move {
                let msgs = futures::stream::iter(start * b..)
                    .then(move |q| {
                        // A step's buffers before its first item (in step order; waits for the consumer
                        // to release one, which never needs the copier).
                        let (o, tx, dsts, specs0) = (
                            outs2.clone(),
                            chunk_tx2.clone(),
                            host_dsts2.clone(),
                            specs2.clone(),
                        );
                        let (gds, dev_dsts) = (gds2.clone(), dev_dsts2.clone());
                        async move {
                            if q % b == 0 {
                                // On a blocking thread, awaited: the IO task keeps polling the
                                // reads already in flight (older steps) while this waits.
                                let outs = tokio::task::spawn_blocking(move || o.get())
                                    .await
                                    .map_err(|e| Error::Other(e.to_string()))
                                    .and_then(|r| r);
                                match outs {
                                    Ok(outs) => {
                                        // Host batches: this step's slots, before any item is read.
                                        if let Some(slots) = host_slots(&outs, &specs0, b as usize)
                                        {
                                            dsts.lock().unwrap().insert(q / b, slots);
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
                                                d.retain(|&s, _| s + 1 >= q / b);
                                                d.insert(q / b, Arc::new((ptrs, ev)));
                                            }
                                        }
                                        let _ = tx.send(Msg::Begin { step: q / b, outs }).await;
                                    }
                                    Err(_) => return None,
                                }
                            }
                            Some(q)
                        }
                    })
                    .take_while(|q| futures::future::ready(q.is_some()))
                    .map(move |q| {
                        let q = q.unwrap();
                        // (past the planned positions: a read's next use is one after them)
                        if let Some(dc) = &disk {
                            dc.advance(q + 1);
                        }
                        let p = rank.position(b, q);
                        let (sched, plan, locs, objects, specs, opts) = (
                            sched2.clone(),
                            plan2.clone(),
                            locs.clone(),
                            objects.clone(),
                            specs.clone(),
                            opts.clone(),
                        );
                        let it = plan.item(p);
                        let (step, slot) = (q / b, (q % b) as usize);
                        let row = &locs.row(it.unit);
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
                                    let (sched, spec) = (sched.clone(), s.clone());
                                    return futures::stream::once(async move {
                                        let blob = if len == 0 {
                                            Ok(None)
                                        } else {
                                            sched.read(read).await.map(Some)
                                        };
                                        let decoded = match blob {
                                            Ok(b) => tokio::task::spawn_blocking(move || {
                                                let bytes: &[u8] = b.as_deref().unwrap_or(&[]);
                                                decode_item(&spec, bytes, slot_buf)
                                            })
                                            .await
                                            .ok()
                                            .flatten(),
                                            Err(_) => None,
                                        };
                                        match decoded {
                                            Some(data) => Msg::Decoded {
                                                step,
                                                slot,
                                                col,
                                                data,
                                            },
                                            None => Msg::Fail { step, slot, col },
                                        }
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
                                        Some((ctx.clone(), scratch.clone(), dev.clone(), dc.clone(), dst))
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
                                                    Err(_) => Msg::Fail { step, slot, col },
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
                                                Err(_) => Msg::Fail { step, slot, col },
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
                                            Err(_) => Msg::Fail { step, slot, col },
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
        };
        Ok(TensorLane {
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
            plan,
            done_rx,
            copier: copier_thread,
            pending: BTreeMap::new(),
            n,
        })
    }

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

    pub fn next_batch(&mut self) -> Result<TensorBatch> {
        if let Outs::Cuda { ctx, .. } = &self.outs {
            ctx.bind_to_thread()?;
        }
        let wait = crate::trace::span(c"tensor.wait");
        let (p, ready) = loop {
            if let Some(x) = self.pending.remove(&self.next) {
                break x;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok((s, p, e)) => {
                    self.pending.insert(s, (p, e));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("lane stopped".into()));
                }
            }
        };
        drop(wait);
        let step = self.next;
        self.next += 1;
        let ready = ready.map(Arc::new);
        let lens = p.lens.clone();
        let tensors = self
            .cfg
            .tensors
            .iter()
            .zip(p.outs)
            .enumerate()
            .map(|(i, (s, out))| {
                let mut shape = vec![self.cfg.batch as i64];
                shape.extend(&s.shape);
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
                    (Out::Host(r), Outs::Host(free), _) => BatchTensor::Host(HostTensor::new(
                        r,
                        0,
                        Some(free[i].tx.clone()),
                        shape,
                        s.dtype,
                    )?),
                    _ => return Err(Error::Other("tensor batch: buffers and lane differ".into())),
                };
                Ok((s.name.clone(), t))
            })
            .collect::<Result<Vec<_>>>()?;
        let (rows, positions): (Vec<u64>, Vec<u64>) = match &self.window {
            Some(wp) => {
                let b = wp.rank_batch(step, self.cfg.rank.size, self.cfg.rank.rank);
                let g = self.cfg.batch as u64 * self.cfg.rank.size;
                let pos0 = step * g + self.cfg.rank.rank * self.cfg.batch as u64;
                (
                    b.uses.iter().map(|x| x.unit).collect(),
                    (pos0..pos0 + b.uses.len() as u64).collect(),
                )
            }
            None => {
                let items: Vec<_> = (0..self.cfg.batch as u64)
                    .map(|i| {
                        let local = self.cfg.batch as u64;
                        self.plan
                            .item(self.cfg.rank.position(local, step * local + i))
                    })
                    .collect();
                (
                    items.iter().map(|i| i.unit).collect(),
                    items.iter().map(|i| i.position).collect(),
                )
            }
        };
        let ragged_lens = self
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
        let fields = match &self.outs {
            Outs::Cuda { stream, ctx, .. } if !self.cfg.fields.is_empty() => {
                let f = crate::device::field_tensors(
                    &self.cfg.fields,
                    &rows,
                    Some((ctx, stream, &mut self.uploads)),
                )?;
                let ready = Arc::new(ctx.new_event(None)?);
                ready.record(stream)?;
                f.into_iter()
                    .map(|(n, x)| {
                        Ok((
                            n,
                            x.tensor(vec![rows.len() as i64], Some((ctx, stream, &ready)))?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            _ => crate::device::field_tensors(&self.cfg.fields, &rows, None)?
                .into_iter()
                .map(|(n, x)| Ok((n, x.tensor(vec![rows.len() as i64], None)?)))
                .collect::<Result<Vec<_>>>()?,
        };
        let epochs = crate::epochs_of(
            self.window.as_deref(),
            |p| self.plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            &positions,
        );
        let valid = crate::valid_items(
            self.window.as_deref(),
            |s, d, r| self.plan.valid(s, d, r),
            self.cfg.rank,
            step,
        );
        crate::release_delivered(self.window.as_deref(), step);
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
        })
    }
}

fn copier(
    c: &mut Copier,
    mut rx: tokio::sync::mpsc::Receiver<Msg>,
    done: SyncSender<(u64, Pending, Option<CudaEvent>)>,
) {
    if c.cuda
        .as_ref()
        .is_some_and(|c| c.0.bind_to_thread().is_err())
    {
        return;
    }
    // (Every exit goes through the retire below: chunks return to the arena only after their
    // copies completed, or a dropped lane could free arena memory a copy still reads.)
    loop {
        // Chunks go back to the arena only when their copies are retired. With nothing to receive,
        // retire before blocking: the reads that would send the next message may be waiting for
        // exactly that memory (a full arena of copied-but-unretired chunks deadlocked: 8 items x 2
        // tensors x window 8 x 4 MiB chunks in 256 MiB).
        let m = match rx.try_recv() {
            Ok(m) => m,
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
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
        match c.handle(m) {
            Ok(Some((step, p))) => {
                let ev = match c.cuda.as_deref() {
                    Some((ctx, stream)) => {
                        let Ok(ev) = ctx.new_event(None) else {
                            break;
                        };
                        if ev.record(stream).is_err() {
                            break;
                        }
                        Some(ev)
                    }
                    None => None,
                };
                if done.send((step, p, ev)).is_err() {
                    break;
                }
            }
            Ok(None) => {}
            Err(_) => break,
        }
    }
    c.retire(true);
}

impl Drop for TensorLane {
    fn drop(&mut self) {
        // Device reads (blocking threads, which the runtime's shutdown does not stop) write into
        // the copier's batch buffers, and the copier drops them as soon as the IO task's channel
        // closes: wait for the reads in flight, and stop new ones, before anything else goes.
        self.device_reads.close();
        self.outs.close();
        self.io.abort();
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        );
        // Teardown order: stop the IO tasks (their chunk senders go with them), drop the results
        // channel (the copier stops handing out batches), join the copier (it retires every copy
        // in flight), then drain the stream; only then do the arena and buffers go.
        rt.shutdown_background();
        drop(std::mem::replace(&mut self.done_rx, sync_channel(1).1));
        if let Some(t) = self.copier.take() {
            let _ = t.join();
        }
        if let Outs::Cuda { stream, .. } = &self.outs {
            let _ = stream.synchronize();
        }
    }
}

#[cfg(test)]
mod codec_tests {
    use super::*;
    use forebay_codec::Filter;

    fn spec(shape: Vec<i64>, ragged: bool) -> TensorSpec {
        TensorSpec {
            name: "t".into(),
            dtype: DType::F32,
            codec: TensorCodec::Fbzc,
            shape,
            ragged,
        }
    }

    fn blob(vals: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        forebay_codec::encode(&bytes, Filter::Shuffle { elem: 4 }, 64, 3).unwrap()
    }

    fn heap(d: Option<Decoded>) -> Option<Vec<u8>> {
        match d? {
            Decoded::Heap(v) => Some(v),
            Decoded::InSlot(_) => None,
        }
    }

    #[test]
    fn stored_items_of_any_size_are_readable_for_fbzc_only() {
        let s = spec(vec![8], false);
        assert!(s.stored_ok(3));
        let raw = TensorSpec {
            codec: TensorCodec::Raw,
            ..s
        };
        assert!(!raw.stored_ok(3) && raw.stored_ok(32));
    }

    #[test]
    fn a_fixed_item_decodes_to_its_bytes() {
        let vals: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        let want: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = heap(decode_item(&spec(vec![8], false), &blob(&vals), None)).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn a_wrong_decoded_size_is_refused() {
        let b = blob(&[1.0; 7]);
        assert!(decode_item(&spec(vec![8], false), &b, None).is_none());
        // (ragged: 3 rows of 2 floats fit up to 4 rows, 7 floats are not whole rows)
        assert!(decode_item(&spec(vec![4, 2], true), &b, None).is_none());
        assert!(decode_item(&spec(vec![4, 2], true), &blob(&[1.0; 10]), None).is_none());
        let ok = heap(decode_item(&spec(vec![4, 2], true), &blob(&[1.0; 6]), None)).unwrap();
        assert_eq!(ok.len(), 24);
    }

    #[test]
    fn an_empty_item_is_no_rows_for_a_ragged_column_only() {
        assert_eq!(
            heap(decode_item(&spec(vec![4, 2], true), &[], None)),
            Some(vec![])
        );
        assert!(decode_item(&spec(vec![8], false), &[], None).is_none());
    }

    #[test]
    fn a_corrupt_blob_is_refused() {
        let mut b = blob(&[2.0; 8]);
        assert!(decode_item(&spec(vec![8], false), b"not a blob at all, really", None).is_none());
        let n = b.len();
        for x in &mut b[n - 8..] {
            *x ^= 0xff;
        }
        assert!(decode_item(&spec(vec![8], false), &b, None).is_none());
        b.truncate(n / 2);
        assert!(decode_item(&spec(vec![8], false), &b, None).is_none());
    }

    #[test]
    fn a_host_slot_is_decoded_in_place() {
        let arena = forebay_core::Arena::heap(1 << 12);
        let slot = arena.alloc_blocking(64).unwrap();
        let vals: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let d = decode_item(&spec(vec![4, 2], true), &blob(&vals), Some(slot));
        assert!(matches!(d, Some(Decoded::InSlot(24))));
    }
}
