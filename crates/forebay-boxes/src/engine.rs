//! The box engine: steps planned from the feed's groups, their chunks read once, decoded and cut on worker threads
//! (or staged for the GPU), and delivered in order.
//!
//! - The IO task takes each step's group from the feed (in step order), plans its boxes and the distinct chunks
//!   they overlap ([`BoxModel::plan_step`]), places those chunks in the decoded pool (a chunk the pool holds is
//!   neither read nor decoded again; placement runs in step order, so the pool's hits are a function of the plan
//!   and the pool's size) and reads the rest, `lookahead` steps at once (coalesced by the IO scheduler; on a
//!   window plan the step's window is made resident first).
//! - Worker threads cut each real box into the step's staging, laid out as the batch's arrays (`[B, *lead,
//!   *box]` each, one after another). A chunk that several boxes of the step overlap is decoded once, by the first
//!   worker that needs it; a chunk one box overlaps decodes into the worker's scratch. With GPU decompression the
//!   workers stage each stored chunk once instead, and the consumer's thread uploads the step, decompresses it with
//!   nvCOMP and gathers the boxes on the device.
//! - The consumer settles the step's failures (a failed box is replaced, whole, by another box of its batch, or
//!   reported to a join), uploads the staging (one copy per array) or hands it out as host tensors, and adds the
//!   dataset fields of each box's row.
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::arena::Arena;
use forebay_core::logger::Wait;
use forebay_core::{Buf, Region};
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{Config as IoConfig, Read, Scheduler};
use forebay_plan::PerSample;
use forebay_runtime::decoded_pool::{Filler, HostCell, HostPlacement, HostUse};
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};
use forebay_runtime::failures::{FailureLog, Why};
use forebay_runtime::group::{PlanFeed, RowGroups, RowSelection};
use forebay_source::example::Policy;
use forebay_source::{
    Decision, Engine, GroupKey, JoinPart, ReadyFeed, Recovery, Reports, Start, Stop,
};
use futures::StreamExt;

use crate::gpu::{
    BoxGpu, DeviceChunk, GatherChunk, GatherSlot, SlotGpu, StagedChunk, slot_table, stage_chunk,
};
use crate::model::{BoxConfig, BoxModel, Sizes, SlotPlan, StepPlan, outputs};
use crate::store::{ChunkKey, Decoded, MAX_AXES, Out, cut, pad};
use crate::unit::BoxUnit;
use crate::{Error, Result};

/// A step's batch.
pub struct BoxBatch {
    pub step: u64,
    /// One per store array, in its order: `[B, *lead, *box]` (float32 with intensity), or the batch's bytes.
    pub arrays: Vec<BatchTensor>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub epochs: Vec<u32>,
    pub draws: Vec<u64>,
    /// Each box's first element, along each box axis (`B x axes`, row-major).
    pub origins: Vec<i64>,
    /// Drawn boxes: the class and voxel each is centred on (0 for windows).
    pub classes: Vec<i32>,
    pub centres: Vec<[u32; 3]>,
    /// Real boxes whose chunks could not be read or decoded: each replaced, whole, by another box of the batch (or,
    /// in a step that lost every real box under `OnFailure::ReplaceOrZero`, delivered as padding).
    pub failures: usize,
    /// Failed boxes replaced, as (slot, source slot) pairs.
    pub replaced: Vec<(usize, usize)>,
    /// Failed boxes delivered padded with their planned identity (a lane that reports to a join, or a step that
    /// lost every real box under `OnFailure::ReplaceOrZero`).
    pub zeroed: Vec<usize>,
    /// This rank's real items in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
    /// The batch's dataset fields: one tensor of its boxes' rows' values per column.
    pub fields: Vec<(String, BatchTensor)>,
}

/// A chunk in the decoded pool.
pub(crate) enum Kept {
    Host(Arc<Decoded>),
    /// Of a lane that decompresses on the GPU.
    Device(DeviceChunk),
}

/// How a step gets one of its chunks.
enum Get {
    /// Not stored: its fill value.
    Fill,
    /// From the decoded pool (its fill by an earlier step).
    Hit(Arc<HostCell<Kept>>),
    /// Read: its stored blobs (one per array), and the pool's filler when the pool keeps it.
    Load {
        bufs: std::result::Result<Vec<Buf>, Why>,
        fill: Mutex<Option<Filler<Kept>>>,
    },
}

/// A distinct chunk of a step.
struct StepChunk {
    key: ChunkKey,
    get: Get,
    /// Set when several boxes of the step overlap the chunk: its decode, made once by the first worker to need it.
    once: Option<OnceLock<std::result::Result<Arc<Decoded>, String>>>,
    /// GPU decompression: the chunk staged, once.
    staged: OnceLock<StagedChunk>,
}

/// A step being cut into its staging.
struct Staged {
    step: u64,
    valid: usize,
    staging: Arc<PinnedRegion>,
    left: AtomicUsize,
    failed: Mutex<Vec<bool>>,
    log: FailureLog,
    slots: Vec<SlotPlan>,
    chunks: Vec<StepChunk>,
    /// GPU decompression: staging bytes taken by stored chunks (bump-allocated by the workers) and each real
    /// slot's chunk table (None: failed).
    gpu_used: AtomicUsize,
    gpu_slots: Mutex<Vec<Option<SlotGpu>>>,
    /// The step's IO: box chunks, step chunks, chunks read, bytes read, pool hits, chunks not stored.
    tally: [u64; 6],
}

/// What a box engine did (explain()).
#[derive(Default)]
pub struct Counters {
    /// Real boxes delivered and their bytes.
    boxes: AtomicU64,
    box_bytes: AtomicU64,
    /// Chunks the boxes overlap, counted per box (what reading each box alone would read).
    box_chunks: AtomicU64,
    /// Distinct chunks per step, summed over steps (what reading each step's chunks once reads).
    step_chunks: AtomicU64,
    /// Chunks read from the store, and their stored bytes.
    chunk_reads: AtomicU64,
    read_bytes: AtomicU64,
    /// Chunks decoded.
    decoded: AtomicU64,
    /// Chunks taken from the decoded pool (no read, no decode).
    pool_hits: AtomicU64,
    /// Chunks the store does not hold (the fill value).
    missing: AtomicU64,
    /// The workers' busy time and the consumer's wait for steps.
    worker_ns: AtomicU64,
    wait_ns: AtomicU64,
}

/// The engine's CUDA state: context, stream, one output pool per array, and per array with intensity its stored
/// values' scratch.
#[derive(Clone)]
struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pools: Vec<BufferPool>,
    intensity: Vec<Option<Arc<IntensityKernel>>>,
}

/// An array's stored batch on the device, which the intensity kernel maps into its float32 batch.
type IntensityKernel = (CudaSlice<u8>, forebay_gpu::triton::Kernel);

/// A step's staging whose upload is in flight, with GPU decompression's statuses (staging offset, frames).
type Uploading = (CudaEvent, Arc<PinnedRegion>, Option<(usize, usize)>);

/// A box source ready to start: options checked, the store opened, the plan made.
pub struct PreparedBoxes {
    cfg: BoxConfig,
    rt: tokio::runtime::Runtime,
    model: BoxModel,
}

impl PreparedBoxes {
    pub fn new(cfg: BoxConfig) -> Result<Self> {
        if cfg.device == Device::Cpu && cfg.gpu_decompress {
            return Err(Error::Other(
                "GPU decompression (nvCOMP) needs a CUDA device: the CPU box engine decompresses on its CPU workers"
                    .into(),
            ));
        }
        if let Some(w) = &cfg.plan_window {
            forebay_runtime::window_io::check_arena(w, cfg.tuning.read_arena)?;
        }
        let rt = cfg.tuning.runtime(2)?;
        let model = BoxModel::open(&cfg, &rt)?;
        if cfg.gpu_decompress
            && (!model.store.fbzc() || !matches!(model.unit, BoxUnit::Boxes { .. }))
        {
            return Err(Error::Other(
                "GPU decompression reads volumes of FBZC chunks".into(),
            ));
        }
        Ok(PreparedBoxes { cfg, rt, model })
    }

    /// The source's groups from its start step.
    pub fn feed(&self) -> PlanFeed<RowGroups> {
        self.model.feed(self.cfg.start_step)
    }

    /// Rows in the dataset.
    pub fn len(&self) -> u64 {
        self.model.rows()
    }

    pub fn is_empty(&self) -> bool {
        self.model.rows() == 0
    }
}

/// A box engine: steps planned, read and cut ahead on its own threads, delivered in order.
pub struct BoxLane {
    cfg: BoxConfig,
    model: Arc<BoxModel>,
    counters: Arc<Counters>,
    /// Taken on finish or drop (shut down without waiting for the IO task's blocking waits).
    rt: Option<tokio::runtime::Runtime>,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    window_sched: Option<Scheduler>,
    /// None on the CPU: no context is ever created, the staging regions are the batches.
    cuda: Option<Cuda>,
    done_rx: Receiver<Arc<Staged>>,
    pending: BTreeMap<u64, Arc<Staged>>,
    /// Staging whose upload is in flight, back to the IO task once its event completes, with GPU decompression's
    /// statuses (staging offset, frames), checked then.
    uploading: Vec<Uploading>,
    /// The staging regions (on the CPU the batches themselves, back when the consumer drops them).
    free: HostFree,
    /// The consumer in next_batch (the output buffers grow when it holds them all).
    waiting: Waiting,
    fatal: Arc<Mutex<Option<String>>>,
    next: u64,
    gpu: Option<BoxGpu>,
    /// Each array's batch in the staging: (offset, one box's bytes).
    layout: Vec<(usize, usize)>,
    /// Each batch's epochs and real items.
    epochs: forebay_runtime::BatchEpochs<PerSample>,
    /// The batches' fields on the GPU.
    uploads: forebay_runtime::device::Uploads,
    stop: Stop,
    finished: bool,
    /// The run of the feed it started with ([`forebay_source::Feed::generation`]): its joined parts' keys.
    generation: u64,
}

impl<F> Start<F> for PreparedBoxes
where
    F: ReadyFeed<Selection = RowSelection> + Send + 'static,
    F::Handle: Send,
    F::Error: std::fmt::Display,
{
    type Running = BoxLane;

    fn start(self, mut feed: F) -> Result<BoxLane> {
        let PreparedBoxes { cfg, rt, model } = self;
        let generation = feed.generation();
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let epochs = forebay_runtime::BatchEpochs {
            plan: model.plan.clone(),
            window: model.window.clone(),
            global_batch: cfg.batch as u64 * cfg.rank.size,
            rank: cfg.rank,
        };
        let sizes = Sizes::of(&cfg, &model);
        let b = cfg.batch;
        let mut layout = Vec::new();
        let mut at = 0usize;
        for &s in &sizes.slot {
            layout.push((at, s));
            at += s * b;
        }
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sched = Scheduler::new(
            model.ds.transport.clone(),
            Arena::heap(cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes)),
            io_cfg.clone(),
        );
        let rc = match (&model.window, &cfg.plan_window) {
            (Some(wp), Some(spec)) => {
                let store = model.store.clone();
                let reads: forebay_runtime::window_io::UnitReads =
                    Arc::new(move |u| store.row_reads(u));
                let wsched = Scheduler::new(
                    model.ds.transport.clone(),
                    Arena::heap(
                        sizes
                            .window_arena
                            .unwrap_or(forebay_runtime::window_io::arena_bytes(spec, 256 << 20)),
                    ),
                    io_cfg,
                );
                let disk = forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    &model.ds,
                    wsched.arena().clone(),
                    rt.handle(),
                );
                let rc =
                    forebay_runtime::window_io::RangeCache::new(wsched, wp.clone(), reads, disk);
                sched.set_cache(rc.clone());
                Some(rc)
            }
            _ => None,
        };
        let window_sched = rc.as_ref().map(|r| r.scheduler().clone());
        let waiting = Waiting::default();
        let arrays = model.store.arrays().to_vec();
        let cuda = match ctx {
            Some(ctx) => {
                let stream = ctx.new_stream()?;
                let mbo = cfg.max_batches_out;
                let pools = sizes
                    .out
                    .iter()
                    .map(|&o| BufferPool::new(ctx.clone(), o * b, mbo, &waiting))
                    .collect();
                let intensity = arrays
                    .iter()
                    .zip(&sizes.slot)
                    .map(|(a, &s)| match (&a.intensity, &a.out) {
                        (Some(_), Out::Typed { dtype, .. }) => {
                            let k = forebay_gpu::triton::load(
                                &ctx,
                                &format!("patch_intensity_{}", dtype.short()),
                            )?;
                            // SAFETY: written by each step's upload (or gather) before the kernel reads it.
                            let scratch = unsafe { stream.alloc::<u8>(s * b) }?;
                            Ok(Some(Arc::new((scratch, k))))
                        }
                        _ => Ok(None),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(Cuda {
                    ctx,
                    stream,
                    pools,
                    intensity,
                })
            }
            None => None,
        };
        let ctx = cuda.as_ref().map(|c| c.ctx.clone());
        let (nstage, stage_bytes, gpu_cap) = (sizes.nstage, sizes.stage_bytes, sizes.gpu_cap);
        let regions = (0..nstage)
            .map(|_| PinnedRegion::new(ctx.as_ref(), stage_bytes))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let free = HostFree::of(regions, stage_bytes, ctx.as_ref(), &waiting);
        let gpu = match (cfg.gpu_decompress, &cuda) {
            (true, Some(c)) => Some(BoxGpu::new(
                &c.ctx,
                &c.stream,
                cfg.nvcomp_lib.as_deref(),
                stage_bytes,
            )?),
            _ => None,
        };
        let fatal: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let stop = Stop::new();
        {
            let free = free.clone();
            stop.on_stop(move || free.close());
        }
        let model = Arc::new(model);
        let counters = Arc::new(Counters::default());

        // Workers: cut (or stage) one real box each; the last box of a step sends it on.
        let (job_tx, job_rx) = sync_channel::<(Arc<Staged>, usize)>(b * 4);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Staged>>(nstage);
        for _ in 0..cfg.threads.max(1) {
            let (rx, tx, m, ctr) = (
                job_rx.clone(),
                done_tx.clone(),
                model.clone(),
                counters.clone(),
            );
            let (gpu_mode, layout) = (cfg.gpu_decompress, layout.clone());
            std::thread::Builder::new()
                .name("forebay-boxes".into())
                .spawn(move || {
                    let mut scratch = (Vec::new(), Vec::new());
                    loop {
                        let Ok((bt, i)) = rx.lock().unwrap().recv() else {
                            return;
                        };
                        let t0 = std::time::Instant::now();
                        // (Both CPU work on this worker: the trace shows how busy the workers are.)
                        let _span = forebay_core::trace::span(if gpu_mode {
                            c"boxes.stage"
                        } else {
                            c"boxes.cut"
                        })
                        .arg("chunks", bt.slots[i].chunks.len() as u64);
                        let ok = if gpu_mode {
                            stage_slot(&m, &bt, i, gpu_cap)
                        } else {
                            cut_slot(&m, &bt, i, &layout, &mut scratch, &ctr)
                        };
                        if let Err(why) = ok {
                            bt.log.record(bt.step, bt.slots[i].u.row, why);
                            bt.failed.lock().unwrap()[i] = true;
                        }
                        ctr.worker_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                        let last = bt.left.fetch_sub(1, Relaxed) == 1;
                        if last && tx.send(bt).is_err() {
                            return;
                        }
                    }
                })?;
        }

        // IO: steps in order, `lookahead` reading at once; each step's boxes go to the workers.
        let mut placement = cfg.pools_chunks().then(|| {
            HostPlacement::<ChunkKey, Kept>::new(
                cfg.decoded_pool_bytes as u64,
                Some(model.pool_uses(cfg.start_step)),
            )
        });
        // A remote dataset's disk cache (not with window plans), evicted by this plan's next uses (steps).
        let disk = model
            .window
            .is_none()
            .then(|| {
                forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    &model.ds,
                    sched.arena().clone(),
                    rt.handle(),
                )
            })
            .flatten();
        if let Some(dc) = &disk {
            let m = model.clone();
            let at: forebay_runtime::plan_cache::ReadsAt = Arc::new(move |step| m.step_reads(step));
            let steps = model.plan.epoch_len(0) / (cfg.batch as u64 * cfg.rank.size).max(1);
            // (fetched ahead from past the steps the engine reads at once)
            let plan = forebay_runtime::plan_cache::PlanNextUse::new(at, steps);
            let lead = cfg.lookahead.max(1) as u64 + 1;
            forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, steps);
        }
        let (m2, sched2, fatal2, stop2, free_io) = (
            model.clone(),
            sched.clone(),
            fatal.clone(),
            stop.clone(),
            free.clone(),
        );
        let (lookahead, start) = (cfg.lookahead.max(1), cfg.start_step);
        let log = cfg.failure_log.clone();
        let io = rt.spawn(async move {
            let m3 = m2.clone();
            let steps = futures::stream::iter(start..).map(move |step| {
                // (past the planned steps: a read's next use is one after them)
                if let Some(dc) = &disk {
                    dc.advance(step + 1);
                }
                let planned = feed.take_group().map_err(|e| e.to_string()).and_then(|h| {
                    let g = h.borrow();
                    if g.step != step {
                        return Err(format!(
                            "the feed's group is step {}, the engine's {step}",
                            g.step
                        ));
                    }
                    Ok(m3.plan_step(g))
                });
                let (sched, rc) = (sched2.clone(), rc.clone());
                let placed = planned.map(|p| place(&m3, p, placement.as_mut()));
                async move {
                    let (p, gets, reqs, want) = placed?;
                    if let (Some((e, w)), Some(rc)) = (p.window, &rc) {
                        let t = forebay_core::trace::stamp();
                        rc.wait(e, w).await;
                        t.end("boxes.window.wait");
                    }
                    let got = if reqs.is_empty() {
                        Vec::new()
                    } else {
                        let t = forebay_core::trace::stamp();
                        let got = sched.read_many(reqs).await;
                        t.end("boxes.read.wait");
                        got
                    };
                    Ok::<_, String>((p, gets, want, got))
                }
            });
            let mut steps = steps.buffered(lookahead);
            while let Some(r) = steps.next().await {
                let (p, gets, want, got) = match r {
                    Ok(x) => x,
                    Err(e) => {
                        fatal2.lock().unwrap().get_or_insert(e);
                        return;
                    }
                };
                let staging = {
                    let fr = free_io.clone();
                    // (Regions come back when their upload + GPU work retires: a long wait here means the GPU side,
                    // not IO or the workers, holds the pipeline.)
                    let _span = forebay_core::trace::span(c"boxes.staging.wait");
                    match tokio::task::block_in_place(move || fr.take()) {
                        Ok(s) => s,
                        Err(_) => return,
                    }
                };
                let bt = Arc::new(staged(p, gets, want, got, staging, log.clone()));
                if bt.slots.is_empty() {
                    fatal2
                        .lock()
                        .unwrap()
                        .get_or_insert(format!("step {} has no boxes", bt.step));
                    return;
                }
                if bt.valid == 0 {
                    if done_tx.send(bt).is_err() {
                        return;
                    }
                    continue;
                }
                for i in 0..bt.valid {
                    let (tx, stop) = (job_tx.clone(), stop2.clone());
                    let job = (bt.clone(), i);
                    let sent = tokio::task::block_in_place(move || {
                        let mut job = job;
                        loop {
                            match tx.try_send(job) {
                                Ok(()) => return true,
                                Err(TrySendError::Full(j)) => {
                                    if stop.is_stopped() {
                                        return false;
                                    }
                                    job = j;
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                                Err(TrySendError::Disconnected(_)) => return false,
                            }
                        }
                    });
                    if !sent {
                        return;
                    }
                }
            }
        });
        log::debug!(
            "box engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(BoxLane {
            next: cfg.start_step,
            epochs,
            cfg,
            model,
            counters,
            rt: Some(rt),
            io,
            sched,
            window_sched,
            cuda,
            done_rx,
            pending: BTreeMap::new(),
            uploading: Vec::new(),
            free,
            waiting,
            fatal,
            gpu,
            layout,
            uploads: Default::default(),
            stop,
            finished: false,
            generation,
        })
    }
}

/// A step's chunks as the IO task places them: each one's `Get` but its stored blobs, the reads of those it loads,
/// and for each loaded chunk (its index, its reads).
type Placed = (StepPlan, Vec<Pre>, Vec<Read>, Vec<(usize, usize)>);

/// How the IO task places a chunk before its reads complete.
enum Pre {
    Fill,
    Hit(Arc<HostCell<Kept>>),
    Load(Option<Filler<Kept>>),
}

/// Place a step's distinct chunks in the decoded pool (in step order) and list the reads of those it loads.
fn place(
    m: &BoxModel,
    p: StepPlan,
    mut pool: Option<&mut HostPlacement<ChunkKey, Kept>>,
) -> Placed {
    let store = &m.store;
    let mut pre = Vec::with_capacity(p.chunks.len());
    let (mut reqs, mut want) = (Vec::new(), Vec::new());
    for (i, &k) in p.chunks.iter().enumerate() {
        if !store.stored(k) {
            if let Some(pl) = pool.as_deref_mut() {
                pl.skip(&k);
            }
            pre.push(Pre::Fill);
            continue;
        }
        let g = match pool.as_deref_mut() {
            Some(pl) => match pl.place(k, store.decoded_bytes(k)) {
                HostUse::Hit(cell) => Pre::Hit(cell),
                HostUse::Fill(f) => Pre::Load(Some(f)),
                HostUse::Miss => Pre::Load(None),
            },
            None => Pre::Load(None),
        };
        if let Pre::Load(_) = g {
            let before = reqs.len();
            store.reads(k, &mut reqs);
            want.push((i, reqs.len() - before));
        }
        pre.push(g);
    }
    (p, pre, reqs, want)
}

/// A step read: its chunks with their stored blobs, ready for the workers in `staging`.
fn staged(
    p: StepPlan,
    pre: Vec<Pre>,
    want: Vec<(usize, usize)>,
    got: Vec<std::result::Result<Buf, forebay_io::Error>>,
    staging: Arc<PinnedRegion>,
    log: FailureLog,
) -> Staged {
    let mut got = got.into_iter();
    let mut bufs: Vec<Option<std::result::Result<Vec<Buf>, Why>>> =
        (0..pre.len()).map(|_| None).collect();
    let mut read_bytes = 0u64;
    for (i, n) in want {
        let v: std::result::Result<Vec<Buf>, Why> =
            got.by_ref().take(n).map(|r| r.map_err(Why::from)).collect();
        if let Ok(v) = &v {
            read_bytes += v.iter().map(|b| b.len() as u64).sum::<u64>();
        }
        bufs[i] = Some(v);
    }
    let (mut loads, mut hits, mut fills) = (0u64, 0u64, 0u64);
    let chunks = pre
        .into_iter()
        .zip(bufs)
        .zip(p.chunks.iter().zip(&p.uses))
        .map(|((g, b), (&key, &uses))| {
            let get = match g {
                Pre::Fill => {
                    fills += 1;
                    Get::Fill
                }
                Pre::Hit(c) => {
                    hits += 1;
                    Get::Hit(c)
                }
                Pre::Load(f) => {
                    loads += 1;
                    Get::Load {
                        bufs: b.unwrap_or_else(|| Err(Why::read("not read"))),
                        fill: Mutex::new(f),
                    }
                }
            };
            StepChunk {
                key,
                get,
                once: (uses > 1).then(OnceLock::new),
                staged: OnceLock::new(),
            }
        })
        .collect::<Vec<_>>();
    let box_chunks: u64 = p.slots.iter().map(|s| s.chunks.len() as u64).sum();
    let n = p.slots.len();
    Staged {
        step: p.step,
        valid: p.valid,
        staging,
        left: AtomicUsize::new(p.valid),
        failed: Mutex::new(vec![false; n]),
        log,
        tally: [
            box_chunks,
            chunks.len() as u64,
            loads,
            read_bytes,
            hits,
            fills,
        ],
        chunks,
        slots: p.slots,
        gpu_used: AtomicUsize::new(0),
        gpu_slots: Mutex::new(vec![None; n]),
    }
}

/// A worker's buffers: one decoded chunk (each array's) and the codec's scratch.
type Scratch = (Decoded, Vec<u8>);

/// Decode a loaded chunk into `out`.
fn decode(
    m: &BoxModel,
    key: ChunkKey,
    bufs: &std::result::Result<Vec<Buf>, Why>,
    out: &mut Decoded,
    scratch: &mut Vec<u8>,
    ctr: &Counters,
) -> std::result::Result<(), String> {
    let bufs = bufs.as_ref().map_err(|e| e.reason.clone())?;
    out.resize_with(m.store.arrays().len(), Vec::new);
    ctr.decoded.fetch_add(1, Relaxed);
    forebay_core::caught(|| m.store.decode(key, bufs, out, scratch))?
}

/// Cut slot `i` of a step into its staging; false when one of its chunks failed (or a test fault), its boxes then
/// padded.
fn cut_slot(
    m: &BoxModel,
    bt: &Staged,
    i: usize,
    layout: &[(usize, usize)],
    scratch: &mut Scratch,
    ctr: &Counters,
) -> std::result::Result<(), Why> {
    let s = &bt.slots[i];
    let row = s.u.row;
    let arrays = m.store.arrays();
    let base = bt.staging.as_ptr();
    // SAFETY: slot `i` owns bytes [off + i * n, + n) of each array's batch in the staging region, which outlives
    // the step; no other job writes them.
    let mut outs: Vec<&mut [u8]> = layout
        .iter()
        .map(|&(off, n)| unsafe { std::slice::from_raw_parts_mut(base.add(off + i * n), n) })
        .collect();
    let pad_all = |outs: &mut Vec<&mut [u8]>| {
        for (a, o) in arrays.iter().zip(outs.iter_mut()) {
            pad(a, o);
        }
    };
    // (test hook: forebay._forebay.inject_failures(decode_rows=) fails the row's boxes)
    if forebay_runtime::debug::injected(forebay_runtime::debug::Fault::Decode, row) {
        pad_all(&mut outs);
        return Err(Why::decode("injected decode failure"));
    }
    if !m.inside(row, &s.at.origin) {
        pad_all(&mut outs);
    }
    let grid = m.store.grid(row);
    let n = m.size.len();
    let origin = &s.at.origin[..n];
    let cut_all = |outs: &mut Vec<&mut [u8]>, c: u64, d: Option<&Decoded>| {
        for (a, (l, o)) in arrays.iter().zip(outs.iter_mut()).enumerate() {
            cut(grid, c, l, d.map(|d| &d[a][..]), origin, &m.size, o);
        }
    };
    for &(c, k) in &s.chunks {
        let ch = &bt.chunks[k as usize];
        let r: std::result::Result<(), String> = match &ch.get {
            Get::Fill => {
                cut_all(&mut outs, c, None);
                Ok(())
            }
            Get::Hit(cell) => match cell.wait().as_deref() {
                Some(Kept::Host(d)) => {
                    cut_all(&mut outs, c, Some(d));
                    Ok(())
                }
                _ => Err("its pooled decode failed".into()),
            },
            Get::Load { bufs, fill } => match &ch.once {
                Some(once) => {
                    let d = once.get_or_init(|| {
                        let mut d = Vec::new();
                        decode(m, ch.key, bufs, &mut d, &mut scratch.1, ctr)?;
                        let d = Arc::new(d);
                        if let Some(f) = fill.lock().unwrap().take() {
                            f.put(Arc::new(Kept::Host(d.clone())));
                        }
                        Ok(d)
                    });
                    d.as_ref()
                        .map(|d| cut_all(&mut outs, c, Some(d)))
                        .map_err(|e| e.clone())
                }
                None => match fill.lock().unwrap().take() {
                    Some(f) => {
                        let mut d = Vec::new();
                        decode(m, ch.key, bufs, &mut d, &mut scratch.1, ctr).map(|()| {
                            let d = Arc::new(d);
                            f.put(Arc::new(Kept::Host(d.clone())));
                            cut_all(&mut outs, c, Some(&d));
                        })
                    }
                    None => decode(m, ch.key, bufs, &mut scratch.0, &mut scratch.1, ctr)
                        .map(|()| cut_all(&mut outs, c, Some(&scratch.0))),
                },
            },
        };
        if let Err(e) = r {
            pad_all(&mut outs);
            return Err(match &ch.get {
                Get::Load { bufs: Err(why), .. } => why.clone(),
                _ => Why::decode(e),
            });
        }
    }
    Ok(())
}

/// GPU decompression: stage slot `i`'s chunks (each chunk of the step once) and record its chunk table; false for
/// a test fault.
fn stage_slot(m: &BoxModel, bt: &Staged, i: usize, cap: usize) -> std::result::Result<(), Why> {
    let s = &bt.slots[i];
    if forebay_runtime::debug::injected(forebay_runtime::debug::Fault::Decode, s.u.row) {
        return Err(Why::decode("injected decode failure"));
    }
    let grid = m.store.grid(s.u.row);
    for &(c, k) in &s.chunks {
        let ch = &bt.chunks[k as usize];
        if let Get::Hit(_) = &ch.get {
            continue;
        }
        ch.staged.get_or_init(|| {
            let bufs = match &ch.get {
                Get::Load { bufs: Ok(b), .. } => Some(&b[..]),
                _ => None,
            };
            stage_chunk(grid, c, bufs, &bt.staging, &bt.gpu_used, cap)
        });
    }
    bt.gpu_slots.lock().unwrap()[i] = Some(slot_table(grid, &s.at.origin[..3], &m.size));
    Ok(())
}

/// Copy each replaced slot `i` (`src[i] != i`) of every array's batch from its source slot: `(base, slot bytes)` of
/// each, device pointers ordered on `stream` after the batch's writes, or host addresses (no stream) of a batch only
/// this thread writes.
fn copy_slots(stream: Option<&CudaStream>, arrays: &[(u64, usize)], src: &[usize]) -> Result<()> {
    for (i, &j) in src.iter().enumerate().filter(|&(i, &j)| i != j) {
        for &(base, n) in arrays {
            let (to, from) = (base + (i * n) as u64, base + (j * n) as u64);
            match stream {
                // SAFETY: two distinct slots of the batch buffer, on the engine's stream after every write to them.
                Some(st) => unsafe {
                    let r = sys::cuMemcpyDtoDAsync_v2(to, from, n, st.cu_stream());
                    if r != sys::CUresult::CUDA_SUCCESS {
                        return Err(Error::Other(format!("box replace copy: {r:?}")));
                    }
                },
                // SAFETY: two distinct slots of the host staging, cut and not yet handed out.
                None => unsafe {
                    std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n)
                },
            }
        }
    }
    Ok(())
}

impl BoxLane {
    /// (plural, singular) of the engine's samples, as its counters name them.
    pub fn noun(&self) -> (&'static str, &'static str) {
        self.model.unit.noun()
    }

    /// What was read, decoded and cut so far, named for the engine's samples (`patches` / `windows`).
    pub fn counters(&self) -> Vec<(String, u64)> {
        let c = &self.counters;
        let (many, one) = self.noun();
        vec![
            (many.into(), c.boxes.load(Relaxed)),
            (format!("{one}_bytes"), c.box_bytes.load(Relaxed)),
            (format!("{one}_chunks"), c.box_chunks.load(Relaxed)),
            ("step_chunks".into(), c.step_chunks.load(Relaxed)),
            ("chunk_reads".into(), c.chunk_reads.load(Relaxed)),
            ("read_bytes".into(), c.read_bytes.load(Relaxed)),
            ("chunks_decoded".into(), c.decoded.load(Relaxed)),
            ("pool_hits".into(), c.pool_hits.load(Relaxed)),
            ("chunks_missing".into(), c.missing.load(Relaxed)),
            ("worker_ns".into(), c.worker_ns.load(Relaxed)),
            ("wait_ns".into(), c.wait_ns.load(Relaxed)),
            ("workers".into(), self.cfg.threads.max(1) as u64),
        ]
    }

    pub fn step(&self) -> u64 {
        self.next
    }

    /// Rows in the dataset.
    pub fn len(&self) -> u64 {
        self.model.rows()
    }

    pub fn is_empty(&self) -> bool {
        self.model.rows() == 0
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    pub fn window_scheduler(&self) -> Option<&Scheduler> {
        self.window_sched.as_ref()
    }

    fn retire(&mut self) {
        let mut i = 0;
        while i < self.uploading.len() {
            if self.uploading[i].0.is_complete() {
                let (_, s, st) = self.uploading.swap_remove(i);
                if let Some((off, n)) = st {
                    // SAFETY: the completed work copied n i32 statuses to [off, off + 4n) of this staging region,
                    // which nothing writes until it is handed back below.
                    let v =
                        unsafe { std::slice::from_raw_parts(s.as_ptr().add(off) as *const i32, n) };
                    if let Some((k, x)) = v.iter().enumerate().find(|(_, x)| **x != 0) {
                        self.fatal.lock().unwrap().get_or_insert(format!(
                            "nvCOMP zstd: frame {k} of {n} failed (status {x}): corrupt volume chunk?"
                        ));
                    }
                }
                self.free.put(s);
            } else {
                i += 1;
            }
        }
    }

    /// The next step's staged batch, in order.
    fn take(&mut self) -> Result<Arc<Staged>> {
        let wait = forebay_core::trace::span(c"boxes.wait");
        let t_wait = std::time::Instant::now();
        let mut stalled = Wait::default();
        let bt = loop {
            self.retire();
            if let Some(x) = self.pending.remove(&self.next) {
                break x;
            }
            if let Some(f) = self.fatal.lock().unwrap().clone() {
                return Err(Error::Other(f));
            }
            if self.stop.is_stopped() {
                return Err(Error::Other("box engine stopped".into()));
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {
                    stalled.check(|| format!("box step {}", self.next));
                    if self.io.is_finished() && self.pending.is_empty() {
                        return Err(Error::Other(
                            self.fatal
                                .lock()
                                .unwrap()
                                .clone()
                                .unwrap_or_else(|| "box engine stopped".into()),
                        ));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let e = self.fatal.lock().unwrap().clone();
                    return Err(Error::Other(
                        e.unwrap_or_else(|| "box engine stopped".into()),
                    ));
                }
            }
        };
        drop(wait);
        self.counters
            .wait_ns
            .fetch_add(t_wait.elapsed().as_nanos() as u64, Relaxed);
        Ok(bt)
    }

    /// The next step's batch: its failures replaced (or, `report`, padded and listed).
    fn deliver(&mut self, report: bool) -> Result<BoxBatch> {
        let _waiting = self.waiting.enter();
        if let Some(Cuda { ctx, .. }) = &self.cuda {
            ctx.bind_to_thread()?;
        }
        let bt = self.take()?;
        let b = self.cfg.batch;
        let step = self.next;
        let valid = bt.valid;
        let arrays = self.model.store.arrays().to_vec();
        let outs = outputs(&*self.model.store, &self.model.size, b);
        let policy = match (report, self.cfg.failures) {
            (true, _) | (false, Policy::Report) => None,
            (false, p) => Some(p),
        };
        // A failed box is replaced, whole, by another box of the batch (forebay_source::example): its arrays are
        // copied from the substitute's slot once the batch is cut, and its identity is the substitute's.
        let settled: Result<Option<Vec<usize>>>;
        let tensors = match self.cuda.clone() {
            Some(Cuda {
                ctx,
                stream,
                pools,
                intensity,
            }) => {
                let bufs = pools
                    .iter()
                    .map(|p| p.get(&stream))
                    .collect::<forebay_runtime::Result<Vec<_>>>()?;
                // (With intensity the stored values land in the scratch buffer, and the kernel below maps them into
                // the float32 batch.)
                let dst: Vec<u64> = bufs
                    .iter()
                    .zip(&intensity)
                    .map(|(buf, sk)| match sk {
                        Some(sk) => sk.0.device_ptr(&stream).0,
                        None => buf.device_ptr(&stream).0,
                    })
                    .collect();
                let k = bt.slots.len().min(b);
                let gpu_status = match &mut self.gpu {
                    Some(g) => Some(gpu_step(g, &self.model, &stream, &bt, (dst[0], dst[1]))?),
                    None => {
                        let base = bt.staging.as_ptr();
                        for (&d, &(off, n)) in dst.iter().zip(&self.layout) {
                            // SAFETY: the staging region holds the step's arrays at their offsets and outlives the
                            // copy (kept in `uploading` until the event after it completes); the destinations are
                            // the pooled batch buffers.
                            let r = unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    d,
                                    base.add(off).cast(),
                                    k * n,
                                    stream.cu_stream(),
                                )
                            };
                            if r != sys::CUresult::CUDA_SUCCESS {
                                return Err(Error::Other(format!("H2D: {r:?}")));
                            }
                        }
                        None
                    }
                };
                // (the stored values: the intensity kernel below maps the substitutes' too)
                settled = self.settle(&bt, policy);
                if let Ok(Some(src)) = &settled {
                    let a: Vec<(u64, usize)> = dst
                        .iter()
                        .zip(&self.layout)
                        .map(|(&d, &(_, n))| (d, n))
                        .collect();
                    copy_slots(Some(&stream), &a, src)?;
                }
                for ((sk, (l, buf)), (_, out)) in
                    intensity.iter().zip(arrays.iter().zip(&bufs)).zip(&outs)
                {
                    let (Some(sk), Some(it)) = (sk, &l.intensity) else {
                        continue;
                    };
                    let n = out.iter().product::<i64>();
                    let (a0, scale, b0, lo, hi) = it.coefficients();
                    use forebay_gpu::triton::Arg::{F32, I32, I64, Ptr};
                    let kern = &sk.1;
                    // SAFETY: forebay.kernels.patch.patch_intensity; the scratch holds the batch's n stored values
                    // (written above on this stream) and `buf` n float32 values.
                    unsafe {
                        kern.launch_raw(
                            stream.cu_stream(),
                            (
                                (n as u64).div_ceil(kern.meta.block.max(1) as u64) as u32,
                                1,
                                1,
                            ),
                            &[
                                Ptr(sk.0.device_ptr(&stream).0),
                                Ptr(buf.device_ptr(&stream).0),
                                I64(n),
                                F32(a0),
                                F32(scale),
                                F32(b0),
                                F32(lo),
                                F32(hi),
                                I32(it.clip as i32),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
                let ordinal = ctx.ordinal() as i32;
                let parts = (bufs, pools, outs);
                let src = settled.as_ref().ok().and_then(|s| s.as_deref());
                let rows = forebay_source::example::gather(
                    &bt.slots.iter().map(|s| s.u.row).collect::<Vec<_>>(),
                    src,
                );
                let fields = forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    &rows,
                    valid,
                    &[b as i64],
                    Some((&ctx, &stream, &mut self.uploads)),
                )?;
                let ready = Arc::new(ctx.new_event(None)?);
                ready.record(&stream)?;
                let done = ctx.new_event(None)?;
                done.record(&stream)?;
                self.uploading.push((done, bt.staging.clone(), gpu_status));
                let (bufs, pools, outs) = parts;
                let arrays_out = bufs
                    .into_iter()
                    .zip(pools)
                    .zip(outs)
                    .map(|((buf, pool), (dtype, shape))| {
                        BatchTensor::Cuda(DeviceTensor::new(
                            buf,
                            pool,
                            stream.clone(),
                            shape,
                            dtype,
                            ready.clone(),
                            ordinal,
                        ))
                    })
                    .collect::<Vec<_>>();
                let fields =
                    forebay_runtime::device::field_batch(fields, Some((&ctx, &stream, &ready)))?;
                (arrays_out, fields)
            }
            None => {
                settled = self.settle(&bt, policy);
                let base = bt.staging.as_ptr() as u64;
                if let Ok(Some(src)) = &settled {
                    let a: Vec<(u64, usize)> = self
                        .layout
                        .iter()
                        .map(|&(off, n)| (base + off as u64, n))
                        .collect();
                    copy_slots(None, &a, src)?;
                }
                // The staging itself: each array a view of it; it goes back to the IO task once every view is
                // dropped.
                let stored = |a: usize| -> (DType, Vec<i64>) {
                    match &arrays[a].out {
                        Out::Typed { dtype, .. } => (*dtype, outs[a].1.clone()),
                        Out::Bytes => (DType::U8, outs[a].1.clone()),
                    }
                };
                let (d0, s0) = stored(0);
                let lane = HostTensor::lane(bt.staging.clone(), 0, &self.free, s0, d0)?;
                let mut views = Vec::with_capacity(arrays.len());
                for (a, (l, &(off, _))) in arrays.iter().zip(&self.layout).enumerate() {
                    let (dtype, shape) = stored(a);
                    let view = lane.view(off, shape.clone(), dtype)?;
                    views.push(match &l.intensity {
                        None => view,
                        Some(it) => {
                            // The float32 batch in memory of its own.
                            let n = shape.iter().product::<i64>() as usize;
                            let region = PinnedRegion::host(n * 4);
                            // SAFETY: the view holds the batch's n stored values; the new region holds n float32
                            // values and is ours alone.
                            let (src, dst) = unsafe {
                                (
                                    std::slice::from_raw_parts(view.ptr(), n * dtype.size()),
                                    std::slice::from_raw_parts_mut(region.as_ptr() as *mut f32, n),
                                )
                            };
                            it.apply(src, dtype, dst);
                            HostTensor::new(Arc::new(region), 0, None, shape, DType::F32)?
                        }
                    });
                }
                drop(lane);
                let src = settled.as_ref().ok().and_then(|s| s.as_deref());
                let rows = forebay_source::example::gather(
                    &bt.slots.iter().map(|s| s.u.row).collect::<Vec<_>>(),
                    src,
                );
                let fields = forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    &rows,
                    valid,
                    &[b as i64],
                    None,
                )?;
                (
                    views.into_iter().map(BatchTensor::Host).collect(),
                    forebay_runtime::device::field_batch(fields, None)?,
                )
            }
        };
        self.next += 1;
        self.epochs.delivered(step);
        let src = settled?;
        let src = src.as_deref();
        let failed = bt.failed.lock().unwrap().clone();
        let failures = forebay_source::example::failed_examples(&failed, valid);
        use forebay_source::example::gather;
        let positions = gather(
            &bt.slots.iter().map(|s| s.u.position).collect::<Vec<_>>(),
            src,
        );
        let replaced = src.map_or_else(Vec::new, |s| {
            s.iter()
                .enumerate()
                .filter(|&(i, &j)| i != j && i < valid)
                .map(|(i, &j)| (i, j))
                .collect()
        });
        let n = self.model.size.len();
        let origins: Vec<[i64; MAX_AXES]> = gather(
            &bt.slots.iter().map(|s| s.at.origin).collect::<Vec<_>>(),
            src,
        );
        let c = &self.counters;
        for (counter, v) in [
            (&c.box_chunks, bt.tally[0]),
            (&c.step_chunks, bt.tally[1]),
            (&c.chunk_reads, bt.tally[2]),
            (&c.read_bytes, bt.tally[3]),
            (&c.pool_hits, bt.tally[4]),
            (&c.missing, bt.tally[5]),
            (&c.boxes, valid as u64),
            (
                &c.box_bytes,
                (valid * self.layout.iter().map(|l| l.1).sum::<usize>()) as u64,
            ),
        ] {
            counter.fetch_add(v, Relaxed);
        }
        let (arrays_out, fields) = tensors;
        Ok(BoxBatch {
            step,
            arrays: arrays_out,
            rows: gather(&bt.slots.iter().map(|s| s.u.row).collect::<Vec<_>>(), src),
            epochs: self.epochs.epochs(&positions),
            positions,
            draws: gather(&bt.slots.iter().map(|s| s.u.draw).collect::<Vec<_>>(), src),
            origins: origins
                .iter()
                .flat_map(|o| o[..n].iter().copied())
                .collect(),
            classes: gather(
                &bt.slots.iter().map(|s| s.at.class).collect::<Vec<_>>(),
                src,
            ),
            centres: gather(
                &bt.slots.iter().map(|s| s.at.centre).collect::<Vec<_>>(),
                src,
            ),
            failures,
            replaced,
            // (a failed box that was not replaced stays padding, and is reported)
            zeroed: if src.is_none() {
                (0..failed.len()).filter(|&i| failed[i]).collect()
            } else {
                Vec::new()
            },
            valid: valid as u64,
            fields,
        })
    }

    /// The step's failures under the engine's policy ([`forebay_source::example::settle`]): each slot's source slot
    /// when a box is replaced, None when the batch is delivered as cut (no failure, failed boxes that
    /// stay padding under `OnFailure::Zero` or `ReplaceOrZero`, or a policy of None: reported to a join).
    fn settle(&self, bt: &Staged, policy: Option<Policy>) -> Result<Option<Vec<usize>>> {
        use forebay_source::example::{Resolution, settle};
        let Some(policy) = policy else {
            return Ok(None);
        };
        let failed = bt.failed.lock().unwrap();
        Ok(
            match settle(&failed, bt.valid, policy, self.what(), bt.step)? {
                Resolution::Substituted(src) => Some(src),
                _ => None,
            },
        )
    }

    /// What error messages call the engine.
    fn what(&self) -> &'static str {
        match self.model.unit {
            BoxUnit::Grid(_) => "zarr",
            BoxUnit::Boxes { .. } => "patch engine",
        }
    }

    fn teardown(&mut self) -> Option<Error> {
        self.stop.stop();
        self.free.close();
        let mut late = None;
        if let Some(Cuda { stream, pools, .. }) = &self.cuda {
            for p in pools {
                p.close();
            }
            self.io.abort();
            if let Err(e) = stream.synchronize() {
                late = Some(e.into());
            }
        } else {
            self.io.abort();
        }
        // The IO task may sit in a blocking wait (it gives up within ~20 ms of the stop): do not block the
        // consumer on it.
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
        late
    }
}

/// GPU decompression of a step: its staged chunks and every real, intact slot's table, gathered into `out`.
fn gpu_step(
    g: &mut BoxGpu,
    m: &BoxModel,
    stream: &Arc<CudaStream>,
    bt: &Staged,
    out: (u64, u64),
) -> Result<(usize, usize)> {
    let _s = forebay_core::trace::span(c"boxes.gpu").arg("step", bt.step);
    let BoxUnit::Boxes { size, .. } = &m.unit else {
        return Err(Error::Other(
            "GPU decompression gathers boxes of volumes".into(),
        ));
    };
    // (steps come here in the order the pool placed them, so a hit's fill is done)
    let chunks: Vec<GatherChunk<'_>> = bt
        .chunks
        .iter()
        .map(|c| match &c.get {
            Get::Hit(cell) => GatherChunk::Pooled(cell.wait()),
            Get::Load { fill, .. } => {
                GatherChunk::Staged(c.staged.get(), fill.lock().unwrap().take())
            }
            Get::Fill => GatherChunk::Staged(None, None),
        })
        .collect();
    let tables = bt.gpu_slots.lock().unwrap().clone();
    let mut failed = bt.failed.lock().unwrap();
    let slots: Vec<Option<GatherSlot<'_>>> = bt
        .slots
        .iter()
        .zip(&tables)
        .enumerate()
        .map(|(i, (s, t))| {
            let t = (*t)?;
            (!failed[i]).then(|| GatherSlot {
                start: [s.at.origin[0], s.at.origin[1], s.at.origin[2]],
                grid: m.store.grid(s.u.row),
                table: t,
                chunks: s.chunks.iter().map(|&(_, k)| k as usize).collect(),
            })
        })
        .collect();
    let a = &m.store.arrays()[0];
    let before = failed.clone();
    let r = g.batch(
        stream,
        &bt.staging,
        bt.gpu_used.load(Relaxed),
        chunks,
        &slots,
        &mut failed,
        *size,
        a.lead as u32,
        a.elem,
        &a.pad,
        out,
    );
    for i in (0..bt.valid).filter(|&i| failed[i] && !before[i]) {
        let unread =
            bt.slots[i]
                .chunks
                .iter()
                .find_map(|&(_, k)| match &bt.chunks[k as usize].get {
                    Get::Load { bufs: Err(why), .. } => Some(why.clone()),
                    _ => None,
                });
        let why =
            unread.unwrap_or_else(|| Why::decode("one of its chunks is not a whole FBZC blob"));
        bt.log.record(bt.step, bt.slots[i].u.row, why);
    }
    r
}

impl forebay_source::Batch for BoxBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid as usize
    }
}

impl Engine for BoxLane {
    type Batch = BoxBatch;
    type Error = Error;

    fn next_batch(&mut self) -> Result<BoxBatch> {
        if self.finished {
            return Err(Error::Other("box engine finished".into()));
        }
        self.deliver(false)
    }

    fn finish(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.finished, true) {
            return Ok(());
        }
        self.teardown().map_or(Ok(()), Err)
    }

    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

impl Drop for BoxLane {
    fn drop(&mut self) {
        log::debug!("box engine stopped before step {}", self.next);
        if !self.finished {
            self.finished = true;
            let _ = self.teardown();
        }
    }
}

/// A batch of a box engine started beside other sources ([`Policy::Report`]): each failed box keeps its slot,
/// padded, and is reported to the join, which resolves it in every source at once.
pub struct ReportedBoxes {
    key: GroupKey,
    batch: BoxBatch,
    /// Box axes (the origins' stride).
    axes: usize,
}

impl ReportedBoxes {
    /// The batch as the engine delivered it (failed slots padded, nothing replaced).
    pub fn batch(&self) -> &BoxBatch {
        &self.batch
    }
}

impl forebay_source::Batch for ReportedBoxes {
    fn step(&self) -> u64 {
        self.batch.step
    }

    fn valid(&self) -> usize {
        self.batch.valid as usize
    }
}

impl JoinPart for ReportedBoxes {
    type Delivered = BoxBatch;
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

    /// `Gather` copies each failed slot of every array and field from its donor (in place, on the engine's stream:
    /// a donor never failed) with its identity; `Zero` zeroes its slots' arrays.
    fn resolve(self, d: Decision<'_>, _cx: &mut Recovery) -> Result<BoxBatch> {
        use forebay_source::example::gather;
        let axes = self.axes;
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
                for t in b
                    .arrays
                    .iter_mut()
                    .chain(b.fields.iter_mut().map(|(_, t)| t))
                {
                    t.copy_slots(&moves)?;
                }
                b.rows = gather(&b.rows, Some(src));
                b.positions = gather(&b.positions, Some(src));
                b.epochs = gather(&b.epochs, Some(src));
                b.draws = gather(&b.draws, Some(src));
                b.classes = gather(&b.classes, Some(src));
                b.centres = gather(&b.centres, Some(src));
                let o: Vec<Vec<i64>> = b.origins.chunks(axes.max(1)).map(<[i64]>::to_vec).collect();
                b.origins = gather(&o, Some(src)).concat();
                b.replaced = moves.into_iter().filter(|&(i, _)| i < valid).collect();
            }
            Decision::Zero(slots) => {
                for t in &mut b.arrays {
                    t.zero_slots(slots)?;
                }
                b.zeroed = slots.to_vec();
            }
        }
        Ok(b)
    }
}

impl Reports for BoxLane {
    type Part = ReportedBoxes;

    /// The next batch as a join's part: only for an engine opened with [`Policy::Report`].
    fn next_part(&mut self) -> Result<ReportedBoxes> {
        if self.cfg.failures != Policy::Report {
            return Err(Error::Other(
                "box engine: a join takes an engine that reports its failures".into(),
            ));
        }
        if self.finished {
            return Err(Error::Other("box engine finished".into()));
        }
        let batch = self.deliver(true)?;
        Ok(ReportedBoxes {
            key: GroupKey {
                generation: self.generation,
                rank: self.cfg.rank.rank,
                step: batch.step,
                attempt: 0,
            },
            batch,
            axes: self.model.size.len(),
        })
    }
}
