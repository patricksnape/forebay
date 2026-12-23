//! A box source's configuration and its plan: the store opened, the dataset's rows planned (a plan over the rows,
//! or a window plan), and each step's boxes and chunks, computed from the plan and the store's index alone. The
//! engine reads what [`BoxModel::plan_step`] says; [`BoxPlanner`] shows the same without reading a chunk.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use forebay_io::{Config as IoConfig, Read};
use forebay_plan::{Config as PlanConfig, ItemKeys, PerSample, Plan, Repeats, Sampler, Shuffle};
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::{DType, Device, FieldColumn};
use forebay_runtime::group::{PlanFeed, RowGroups, RowSelection};
use forebay_runtime::rows::RowUse;
use forebay_source::Group;
use forebay_source::example::Policy;

use crate::store::{ChunkKey, ChunkStore, MAX_AXES, Out};
use crate::unit::{BoxUnit, Placed};
use crate::volumes::{Centres, VolumeIndex, VolumeOut, Volumes};
use crate::zarr::{ArraySpec, WindowSpec, Zarr};
use crate::{Error, Result};

/// nvCOMP input alignment for staged frames.
pub(crate) const GPU_ALIGN: usize = 16;

/// Where the chunks are.
#[derive(Debug, Clone)]
pub enum StoreSpec {
    /// The dataset's volumes (`forebay.tools.ingest_volumes`).
    Volumes(VolumeOut),
    /// One Zarr array, indexed by `forebay.index.zarr`.
    Zarr(ArraySpec),
}

/// Where each sample's box is.
#[derive(Debug, Clone)]
pub enum UnitSpec {
    /// Each row is a window of the array.
    Grid(WindowSpec),
    /// A box of `size` per use of a row, centred by the label classes' odds.
    Boxes { size: [u32; 3], centres: Centres },
}

/// What a box engine runs.
#[derive(Debug, Clone)]
pub struct BoxConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    /// The dataset (its forebay manifest), local or s3://.
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    pub batch: usize,
    pub seed: u64,
    pub start_step: u64,
    pub rank: forebay_runtime::Rank,
    pub shuffle: Shuffle,
    /// Expected uses per epoch of each row; None: 1 each.
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    pub plan_window: Option<forebay_runtime::window_io::WindowSpec>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// Worker threads (chunk decoding and box cutting, or staging for the GPU).
    pub threads: usize,
    /// Steps read ahead.
    pub lookahead: usize,
    /// Where batches are made: a CUDA device, or the CPU (host batches; CPU decompression only).
    pub device: Device,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Bytes of stored chunks in flight (heap).
    pub arena_bytes: usize,
    /// What a failed box does: replaced, whole, by another box of its batch (and a step that lost every box
    /// raises or is delivered), or reported to a join ([`forebay_source::example`]).
    pub failures: Policy,
    /// Where failed samples are recorded.
    pub failure_log: forebay_runtime::failures::FailureLog,
    /// Decompress the chunks on the GPU (nvCOMP zstd, a store of FBZC chunks) and cut the boxes there (a gather
    /// kernel); the workers only stage the stored chunks.
    pub gpu_decompress: bool,
    /// libnvcomp to load for GPU decompression (None: the loader's search path).
    pub nvcomp_lib: Option<PathBuf>,
    /// Host decoded pool (bytes; 0: off; CPU decompression only): decoded chunks kept for later steps' boxes. Its
    /// hits are a pure function of the plan, and the boxes never depend on them.
    pub decoded_pool_bytes: usize,
    /// The dataset fields delivered with every batch, by each box's row.
    pub fields: Vec<FieldColumn>,
    pub store: StoreSpec,
    pub unit: UnitSpec,
}

impl BoxConfig {
    pub fn new(uri: impl Into<String>, batch: usize, store: StoreSpec, unit: UnitSpec) -> Self {
        BoxConfig {
            draws: Default::default(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            batch,
            seed: 0,
            start_step: 0,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            plan_window: None,
            tuning: Default::default(),
            threads: 6,
            lookahead: 4,
            device: Device::Cuda(0),
            max_batches_out: 4,
            io_limit: 32,
            arena_bytes: 512 << 20,
            failures: Policy::Settle(Default::default()),
            failure_log: Default::default(),
            gpu_decompress: false,
            nvcomp_lib: None,
            decoded_pool_bytes: 0,
            fields: Vec::new(),
            store,
            unit,
        }
    }

    /// Whether the engine keeps decoded chunks for later steps.
    pub fn pools_chunks(&self) -> bool {
        self.decoded_pool_bytes > 0
    }
}

/// One slot of a step: its use, its box, and the box's chunks as `(chunk of its row's grid, index into the step's
/// chunks)` (none for a padding slot: it is never read).
pub struct SlotPlan {
    pub u: RowUse,
    pub at: Placed,
    pub chunks: Vec<(u64, u32)>,
}

/// A step: its slots, and the distinct chunks its real boxes overlap, in first-use order, with each one's uses.
pub struct StepPlan {
    pub step: u64,
    pub valid: usize,
    pub window: Option<(u32, u32)>,
    pub slots: Vec<SlotPlan>,
    pub chunks: Vec<ChunkKey>,
    pub uses: Vec<u32>,
}

/// A box source opened: its store, unit and plan.
pub struct BoxModel {
    pub ds: Dataset,
    pub store: Arc<dyn ChunkStore>,
    pub unit: BoxUnit,
    pub size: Vec<u64>,
    pub plan: Arc<Plan<PerSample>>,
    pub window: Option<Arc<forebay_plan::WindowPlan>>,
    pub groups: RowGroups,
    rows: u64,
    seed: u64,
    draws: forebay_plan::Draws,
}

fn repeats_of(cfg: &BoxConfig, n: u64) -> Result<Repeats> {
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(w)),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} rows",
            w.len()
        ))),
        None => Ok(Repeats::once(n)),
    }
}

impl BoxModel {
    /// Open the store and plan the rows.
    pub fn open(cfg: &BoxConfig, rt: &tokio::runtime::Runtime) -> Result<BoxModel> {
        let ds = Dataset::open(
            &cfg.uri,
            cfg.endpoint.as_deref(),
            &cfg.region,
            cfg.manifest.as_ref(),
            rt,
        )?;
        let (store, unit, rows): (Arc<dyn ChunkStore>, BoxUnit, u64) = match (&cfg.store, &cfg.unit)
        {
            (StoreSpec::Volumes(out), UnitSpec::Boxes { size, centres }) => {
                let v = Volumes::open(&ds, &cfg.tuning, cfg.io_limit, out, rt)?;
                let (index, n) = (v.index().clone(), v.len());
                let unit = BoxUnit::Boxes {
                    size: *size,
                    centres: centres.clone(),
                    index,
                };
                (Arc::new(v), unit, n)
            }
            (StoreSpec::Zarr(spec), UnitSpec::Grid(w)) => {
                let z = Zarr::new(spec.clone(), w)?;
                let n = forebay_runtime::rows::open_manifest(&ds.manifest)?.len();
                if n == 0 {
                    return Err(Error::Other(format!("no rows in {}", cfg.uri)));
                }
                if n != w.len() {
                    return Err(Error::Other(format!(
                        "zarr: the dataset has {n} rows, the windows are {}",
                        w.len()
                    )));
                }
                (Arc::new(z), BoxUnit::Grid(w.clone()), n)
            }
            (StoreSpec::Volumes(_), UnitSpec::Grid(_)) => {
                return Err(Error::Other(
                    "a grid of windows reads one array (forebay.index.zarr), not volumes".into(),
                ));
            }
            (StoreSpec::Zarr(_), UnitSpec::Boxes { .. }) => {
                return Err(Error::Other(
                    "boxes centred by label classes read volumes (forebay.tools.ingest_volumes)"
                        .into(),
                ));
            }
        };
        let plan = Arc::new(
            Plan::new(
                PerSample(rows),
                repeats_of(cfg, rows)?,
                PlanConfig {
                    seed: cfg.seed,
                    global_batch: cfg.batch as u64 * cfg.rank.size,
                    shuffle: cfg.shuffle,
                    sampler: Sampler::Whole,
                    aug_epoch_offset: 0,
                    draws: cfg.draws,
                },
            )
            .with_last(cfg.last)
            .with_order(cfg.order.clone())
            .with_groups(cfg.mixture.clone()),
        );
        let window = match &cfg.plan_window {
            None => None,
            Some(spec) => match forebay_runtime::window_io::shared_plan(spec, rows)? {
                Some(p) => Some(p),
                None => {
                    let lens: Vec<u64> = (0..rows).map(|r| store.row_bytes(r)).collect();
                    Some(Arc::new(
                        forebay_runtime::window_io::build_plan(
                            cfg.seed,
                            cfg.batch as u64 * cfg.rank.size,
                            spec,
                            &lens,
                            repeats_of(cfg, rows)?,
                            || Arc::new(vec![0; rows as usize]),
                        )?
                        .with_last(cfg.last),
                    ))
                }
            },
        };
        let groups = RowGroups::new(
            plan.clone(),
            window.clone(),
            cfg.batch as u64,
            cfg.rank,
            cfg.seed,
            cfg.draws,
        );
        Ok(BoxModel {
            ds,
            size: unit.size(),
            store,
            unit,
            plan,
            window,
            groups,
            rows,
            seed: cfg.seed,
            draws: cfg.draws,
        })
    }

    /// Rows in the dataset.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The groups of this rank from step `start`.
    pub fn feed(&self, start: u64) -> PlanFeed<RowGroups> {
        PlanFeed::new(self.groups.clone(), start)
    }

    /// The draw keys of a use: the plan's item keys, or a window plan's (keyed on the use's epoch).
    pub fn keys(&self, u: &RowUse) -> ItemKeys {
        if self.window.is_some() {
            ItemKeys {
                seed: self.seed,
                unit: u.row,
                copy: u.copy,
                epoch: u.epoch,
                aug_epoch: u.epoch,
            }
        } else {
            self.draws
                .keys(self.seed, u.row, u.copy, u.epoch, 0, u.position)
                .0
        }
    }

    /// Whether a box at `origin` lies wholly inside its row's array.
    pub fn inside(&self, row: u64, origin: &[i64; MAX_AXES]) -> bool {
        let g = self.store.grid(row);
        (0..g.axes()).all(|d| origin[d] >= 0 && origin[d] as u64 + self.size[d] <= g.shape[d])
    }

    /// A group's boxes and chunks.
    pub fn plan_step(&self, g: &Group<RowSelection>) -> StepPlan {
        let n = self.size.len();
        let mut index: HashMap<ChunkKey, u32> = HashMap::new();
        let (mut chunks, mut uses) = (Vec::new(), Vec::new());
        let mut grid_chunks = Vec::new();
        let slots = g
            .selection
            .uses
            .iter()
            .enumerate()
            .map(|(i, u)| {
                let at = self.unit.place(u.row, &self.keys(u));
                let mut mine = Vec::new();
                if i < g.valid_prefix {
                    grid_chunks.clear();
                    self.store
                        .grid(u.row)
                        .chunks_of(&at.origin[..n], &self.size, &mut grid_chunks);
                    for &c in &grid_chunks {
                        let key = self.store.key(u.row, c);
                        let k = *index.entry(key).or_insert_with(|| {
                            chunks.push(key);
                            uses.push(0);
                            chunks.len() as u32 - 1
                        });
                        uses[k as usize] += 1;
                        mine.push((c, k));
                    }
                }
                SlotPlan {
                    u: *u,
                    at,
                    chunks: mine,
                }
            })
            .collect();
        StepPlan {
            step: g.step,
            valid: g.valid_prefix,
            window: g.selection.window.as_ref().map(|b| (b.epoch, b.window)),
            slots,
            chunks,
            uses,
        }
    }

    /// The reads of a step's stored chunks (what a remote dataset's disk cache fetches ahead).
    pub fn step_reads(&self, s: u64) -> Vec<Read> {
        let p = self.plan_step(&self.groups.group(s));
        let mut out = Vec::new();
        for &k in &p.chunks {
            if self.store.stored(k) {
                self.store.reads(k, &mut out);
            }
        }
        out
    }

    /// The decoded pool's view of the steps from `start`: each step's stored distinct chunks with their decoded
    /// bytes, in the order the engine places them.
    pub fn pool_uses(
        self: &Arc<Self>,
        start: u64,
    ) -> forebay_runtime::decoded_pool::UseStream<ChunkKey> {
        let m = self.clone();
        Box::new((start..).map(move |s| {
            let p = m.plan_step(&m.groups.group(s));
            p.chunks
                .iter()
                .filter(|&&k| m.store.stored(k))
                .map(|&k| (k, m.store.decoded_bytes(k)))
                .collect()
        }))
    }
}

/// A box engine's host and device sizes.
pub(crate) struct Sizes {
    /// Per array: one box's stored bytes, and its delivered bytes (float32 with intensity).
    pub slot: Vec<usize>,
    pub out: Vec<usize>,
    /// Window plans: the window reader's arena.
    pub window_arena: Option<usize>,
    /// Staging regions and their size.
    pub nstage: usize,
    pub stage_bytes: usize,
    /// GPU decompression: the stored bytes a step can stage (0 without).
    pub gpu_cap: usize,
}

impl Sizes {
    pub fn of(cfg: &BoxConfig, m: &BoxModel) -> Sizes {
        let vox: usize = m.size.iter().product::<u64>() as usize;
        let arrays = m.store.arrays();
        let slot: Vec<usize> = arrays.iter().map(|a| a.box_bytes(vox)).collect();
        let out = arrays
            .iter()
            .map(|a| match a.intensity {
                Some(_) => a.lead * vox * DType::F32.size(),
                None => a.box_bytes(vox),
            })
            .collect();
        let b = cfg.batch;
        // (On the CPU the consumer holds up to max_batches_out of them as its host tensors.)
        let nstage = cfg.lookahead.max(1)
            + 2
            + if cfg.device == Device::Cpu {
                cfg.max_batches_out
            } else {
                0
            };
        // GPU mode stages stored chunks plus their tables: bound by the chunks a box can touch (a box spans size /
        // chunk + 2 chunks per axis), each at most its raw size (+ zstd framing).
        let gpu_cap = if cfg.gpu_decompress {
            let per_elem: usize = arrays.iter().map(|a| a.lead * a.elem).sum();
            let mut cap = 0usize;
            let mut seen = std::collections::HashSet::new();
            for r in 0..m.rows() {
                let g = m.store.grid(r);
                if !seen.insert((g.chunk.clone(), g.axes())) {
                    continue;
                }
                let raw = g.chunk.iter().map(|&c| c as usize).product::<usize>() * per_elem;
                let per: usize = (0..g.axes())
                    .map(|k| m.size[k] as usize / g.chunk[k] as usize + 2)
                    .product();
                cap = cap.max(b * per * (raw + raw / 16 + 4 * GPU_ALIGN + 4096));
            }
            cap
        } else {
            0
        };
        let gpu_tail = if cfg.gpu_decompress {
            gpu_cap / 64 + (1 << 20)
        } else {
            0
        };
        Sizes {
            window_arena: cfg
                .plan_window
                .as_ref()
                .map(|w| forebay_runtime::window_io::arena_bytes(w, 256 << 20)),
            nstage,
            stage_bytes: (slot.iter().sum::<usize>() * b).max(gpu_cap + gpu_tail),
            slot,
            out,
            gpu_cap,
        }
    }

    pub fn footprint(&self, cfg: &BoxConfig) -> Vec<forebay_runtime::footprint::Use> {
        use forebay_runtime::footprint::{Place, Use, staging_place};
        let gpu = cfg.device != Device::Cpu;
        let (b, mbo) = (cfg.batch as u64, cfg.max_batches_out as u64);
        let mut v = vec![Use::new(
            "read arena",
            Place::Host,
            cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes) as u64,
            true,
            "io.read_arena_mb",
        )];
        if let Some(a) = self.window_arena {
            v.push(Use::new(
                "window arena",
                Place::Host,
                a as u64,
                true,
                "Window(pool_mb=, block_mb=)",
            ));
        }
        v.push(Use::new(
            "staging regions",
            staging_place(gpu),
            (self.nstage * self.stage_bytes) as u64,
            true,
            "loader.lookahead",
        ));
        if gpu {
            v.push(Use::new(
                "output batches",
                Place::Gpu,
                self.out.iter().sum::<usize>() as u64 * b * mbo,
                false,
                "loader.max_batches_out",
            ));
            let scratch: usize = self
                .slot
                .iter()
                .zip(&self.out)
                .filter(|(s, o)| s != o)
                .map(|(s, _)| s)
                .sum();
            if scratch > 0 {
                v.push(Use::new(
                    "intensity scratch",
                    Place::Gpu,
                    scratch as u64 * b,
                    true,
                    "batch",
                ));
            }
            if cfg.gpu_decompress {
                v.push(Use::new(
                    "device staging",
                    Place::Gpu,
                    self.stage_bytes as u64,
                    true,
                    "loader.lookahead",
                ));
            }
        }
        if cfg.pools_chunks() {
            v.push(Use::new(
                "decoded pool",
                if cfg.gpu_decompress {
                    Place::Gpu
                } else {
                    Place::Host
                },
                cfg.decoded_pool_bytes as u64,
                false,
                if cfg.gpu_decompress {
                    "pools.gpu_pool_mb"
                } else {
                    "pools.decoded_pool_mb"
                },
            ));
        }
        v
    }
}

/// The per-sample plan view of a box source.
#[derive(Debug, Clone, Default)]
pub struct BoxSampleTable {
    pub step: Vec<u64>,
    pub slot: Vec<u32>,
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub row: Vec<u64>,
    pub copy: Vec<u32>,
    pub class: Vec<i32>,
    pub centre: Vec<[u32; 3]>,
    pub start: Vec<Vec<i64>>,
    pub chunks: Vec<u32>,
    pub bytes: Vec<u64>,
}

/// The per-step plan view of a box source.
#[derive(Debug, Clone, Default)]
pub struct BoxStepTable {
    pub step: Vec<u64>,
    pub samples: Vec<u32>,
    pub bytes: Vec<u64>,
    pub gets: Vec<f64>,
    pub fetched: Vec<f64>,
    /// Chunks the step's boxes overlap (per box), and how many of its distinct chunks come from the decoded pool.
    pub chunks: Vec<u32>,
    pub pool_hits: Vec<u32>,
}

/// What a box engine will read, without reading a chunk or a GPU.
pub struct BoxPlanner {
    cfg: BoxConfig,
    model: Arc<BoxModel>,
}

impl BoxPlanner {
    pub fn new(cfg: BoxConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(2)?;
        let model = BoxModel::open(&cfg, &rt)?;
        Ok(BoxPlanner {
            cfg,
            model: Arc::new(model),
        })
    }

    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: a window plan makes the batches its own way.
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.model.window.is_some() {
            return None;
        }
        forebay_runtime::row_positions(&self.model.plan, row, epochs)
    }

    /// What the engine holds while it runs (see forebay_runtime::footprint).
    pub fn footprint(&self) -> Vec<forebay_runtime::footprint::Use> {
        Sizes::of(&self.cfg, &self.model).footprint(&self.cfg)
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        forebay_runtime::epoch_first_step(
            self.model.window.as_deref(),
            |e| self.model.plan.epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        forebay_runtime::epoch_samples(
            self.model.window.as_deref(),
            |e| self.model.plan.epoch_samples(e),
            e,
        )
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        forebay_runtime::valid_items(
            self.model.window.as_deref(),
            |s, d, r| self.model.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see forebay_runtime::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.model.plan;
        forebay_runtime::epochs_of(
            self.model.window.as_deref(),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    /// Rows in the dataset.
    pub fn len(&self) -> u64 {
        self.model.rows()
    }

    pub fn is_empty(&self) -> bool {
        self.model.rows() == 0
    }

    /// The window plan the engine reads (None: a plan over the rows).
    pub fn window_plan(&self) -> Option<&Arc<forebay_plan::WindowPlan>> {
        self.model.window.as_ref()
    }

    /// Samples per epoch (epoch 0).
    pub fn epoch_boxes(&self) -> u64 {
        match &self.model.window {
            Some(wp) => wp.epoch_steps(0) * self.cfg.batch as u64 * self.cfg.rank.size,
            None => self.model.plan.epoch_len(0),
        }
    }

    /// Volume `r`'s index (a source of volumes).
    pub fn volume(&self, r: usize) -> Option<&VolumeIndex> {
        match &self.model.unit {
            BoxUnit::Boxes { index, .. } => index.get(r),
            BoxUnit::Grid(_) => None,
        }
    }

    /// The tables of steps `[start, start + steps)`: per sample its box and chunks, per step what is read.
    pub fn tables(&self, start: u64, steps: u64) -> (BoxSampleTable, BoxStepTable) {
        let (cfg, m) = (&self.cfg, &self.model);
        let io = IoConfig::default();
        let gap = cfg.tuning.gap(&*m.ds.transport);
        let n = m.size.len();
        let (mut st, mut tt) = (BoxSampleTable::default(), BoxStepTable::default());
        let mut seen = std::collections::HashSet::new();
        let mut pl = forebay_runtime::decoded_pool::HostPlacement::<ChunkKey, ()>::new(
            if cfg.pools_chunks() {
                cfg.decoded_pool_bytes as u64
            } else {
                0
            },
            cfg.pools_chunks().then(|| m.pool_uses(start)),
        );
        let mut reads = Vec::new();
        for step in start..start + steps {
            let p = m.plan_step(&m.groups.group(step));
            let mut sample_reads = Vec::new();
            for (i, s) in p.slots.iter().enumerate() {
                sample_reads.clear();
                for &(_, k) in &s.chunks {
                    let key = p.chunks[k as usize];
                    if m.store.stored(key) {
                        m.store.reads(key, &mut sample_reads);
                    }
                }
                st.step.push(step);
                st.slot.push(i as u32);
                st.position.push(s.u.position);
                st.epoch.push(s.u.epoch);
                st.row.push(s.u.row);
                st.copy.push(s.u.copy);
                st.class.push(s.at.class);
                st.centre.push(s.at.centre);
                st.start.push(s.at.origin[..n].to_vec());
                st.chunks.push(s.chunks.len() as u32);
                st.bytes.push(
                    sample_reads
                        .iter()
                        .map(|r| r.range.end - r.range.start)
                        .sum(),
                );
            }
            // (the step reads its distinct stored chunks once, but those the pool holds)
            reads.clear();
            let mut hits = 0u32;
            for &key in &p.chunks {
                if !m.store.stored(key) {
                    pl.skip(&key);
                    continue;
                }
                if pl.place_planned(key, m.store.decoded_bytes(key)) {
                    hits += 1;
                } else {
                    m.store.reads(key, &mut reads);
                }
            }
            tt.step.push(step);
            tt.samples.push(p.slots.len() as u32);
            tt.bytes
                .push(reads.iter().map(|r| r.range.end - r.range.start).sum());
            let (mut gets, mut fetched) = (0.0, 0.0);
            match (p.window, &m.window) {
                (Some((e, w)), Some(wp)) => {
                    // A window's rows are read whole once, when its first step comes.
                    if seen.insert((e, w)) {
                        let mut wr = Vec::new();
                        for (blk, _) in wp.window_reads(e, w) {
                            for u in wp.read_units(blk as usize) {
                                wr.extend(m.store.row_reads(u));
                            }
                        }
                        for (g, _) in forebay_io::coalesce(&wr, gap, io.max_coalesced) {
                            gets += 1.0;
                            fetched += (g.range.end - g.range.start) as f64;
                        }
                    }
                }
                _ => {
                    for (g, _) in forebay_io::coalesce(&reads, gap, io.max_coalesced) {
                        gets += 1.0;
                        fetched += (g.range.end - g.range.start) as f64;
                    }
                }
            }
            tt.gets.push(gets);
            tt.fetched.push(fetched);
            tt.chunks
                .push(p.slots.iter().map(|s| s.chunks.len() as u32).sum());
            tt.pool_hits.push(hits);
        }
        (st, tt)
    }

    /// The delivered dtype and shape of each array of a batch.
    pub fn outputs(&self) -> Vec<(DType, Vec<i64>)> {
        outputs(&*self.model.store, &self.model.size, self.cfg.batch)
    }
}

/// The delivered dtype and shape of each array of a batch of `batch` boxes of `size`.
pub(crate) fn outputs(
    store: &dyn ChunkStore,
    size: &[u64],
    batch: usize,
) -> Vec<(DType, Vec<i64>)> {
    let vox: usize = size.iter().product::<u64>() as usize;
    store
        .arrays()
        .iter()
        .map(|a| match &a.out {
            Out::Typed { dtype, lead } => {
                let mut shape = vec![batch as i64];
                shape.extend(lead);
                shape.extend(size.iter().map(|&s| s as i64));
                (
                    if a.intensity.is_some() {
                        DType::F32
                    } else {
                        *dtype
                    },
                    shape,
                )
            }
            Out::Bytes => (DType::U8, vec![(batch * a.box_bytes(vox)) as i64]),
        })
        .collect()
}
