//! Tensor lane: precomputed tensors (latents, embeddings, features) as device batches.
//!
//! Each item's tensors are Lance blob columns of raw bytes with a fixed dtype and shape. IO streams
//! every tensor in ~1 MiB chunks (`read_stream`) into a pinned arena, `items_in_flight` items at
//! once; a copier thread copies each chunk straight into its place in the device batch tensor as it
//! lands and releases the chunk when the copy completes, so a whole tensor is never staged in host
//! memory and the staged bytes stay cache-resident (D1). Batches carry a ready event.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::Buf;
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, StreamOpts,
    Transport, s3_store,
};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::device::{BufferPool, DType, DeviceTensor};
use crate::{Error, Result};

/// One tensor column: blob column name, element type and per-item shape.
#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<i64>,
}

impl TensorSpec {
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * self.dtype.size()
    }
}

#[derive(Debug, Clone)]
pub struct TensorConfig {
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
    /// Items streaming at once.
    pub items_in_flight: usize,
    pub chunk: usize,
    /// Chunks in flight per tensor stream.
    pub window: usize,
    pub arena_bytes: usize,
    pub device: usize,
    pub max_batches_out: usize,
    pub io_limit: usize,
}

impl TensorConfig {
    pub fn new(uri: impl Into<String>, batch: usize, tensors: Vec<TensorSpec>) -> Self {
        TensorConfig {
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
            items_in_flight: 4,
            chunk: 1 << 20,
            window: 4,
            arena_bytes: 256 << 20,
            device: 0,
            max_batches_out: 3,
            io_limit: 32,
        }
    }
}

pub struct TensorBatch {
    pub step: u64,
    /// One per [`TensorSpec`], shape [B, *spec.shape].
    pub tensors: Vec<(String, DeviceTensor)>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub failures: usize,
}

/// (object, offset, len) per tensor column, per row.
type Locs = Vec<Vec<(u32, u64, u32)>>;

fn manifest_locs(
    dir: &std::path::Path,
    specs: &[TensorSpec],
    uri: &str,
) -> Result<(Vec<Arc<str>>, Locs)> {
    let m = forebay_manifest::Manifest::open(dir)
        .map_err(|e| Error::Other(format!("manifest {}: {e}", dir.display())))?;
    let cols: Vec<usize> = specs
        .iter()
        .map(|s| {
            m.blob(&s.name)
                .ok_or_else(|| Error::Other(format!("manifest has no blob column `{}`", s.name)))
        })
        .collect::<Result<_>>()?;
    let objects: Vec<Arc<str>> = m
        .objects_at(uri)
        .iter()
        .map(|o| Arc::from(o.as_str()))
        .collect();
    let pos: HashMap<&str, u32> = m
        .objects()
        .iter()
        .enumerate()
        .map(|(i, o)| (o.as_str(), i as u32))
        .collect();
    let locs = (0..m.len())
        .map(|r| {
            cols.iter()
                .map(|&c| {
                    let l = m.location(r, c);
                    (pos[l.object], l.offset, l.len)
                })
                .collect()
        })
        .collect();
    Ok((objects, locs))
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
    /// The item's tensor `col` failed (or had the wrong size): zero its slot.
    Fail { step: u64, slot: usize, col: usize },
    /// Output buffers of `step` (one per tensor), sent before any of its chunks. Taken by the IO
    /// stage in step order, so the copier never blocks on the pool (a straggler item cannot leave
    /// the copier waiting for a buffer while older steps still need it).
    Begin { step: u64, outs: Vec<CudaSlice<u8>> },
}

struct Pending {
    outs: Vec<CudaSlice<u8>>,
    ptrs: Vec<u64>,
    /// Bytes still to arrive for the whole batch.
    left: usize,
    /// Bytes delivered per (slot, tensor), and whether that tensor failed (later chunks ignored).
    got: Vec<usize>,
    failed: Vec<bool>,
    fails: usize,
}

struct Copier {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    specs: Vec<TensorSpec>,
    batch: usize,
    inflight: VecDeque<(CudaEvent, Buf)>,
    steps: BTreeMap<u64, Pending>,
}

impl Copier {
    fn begin(&mut self, step: u64, outs: Vec<CudaSlice<u8>>) {
        let ptrs = outs
            .iter()
            .map(|o| {
                let (ptr, _sync) = o.device_ptr(&self.stream);
                ptr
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
            self.inflight.pop_front();
        }
    }

    /// Returns the step if it is complete.
    fn handle(&mut self, m: Msg) -> Result<Option<(u64, Pending)>> {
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
                let stream = self.stream.clone();
                let p = self.pending(step)?;
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                let n = buf.len().min(tb.saturating_sub(at));
                p.got[k] += n;
                let dst = p.ptrs[col] + (slot * tb + at) as u64;
                // SAFETY: `buf` (pinned arena memory) stays alive in `inflight` until the event
                // recorded after this copy completes; the destination lies inside the batch tensor.
                let r = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(dst, buf.as_ptr().cast(), n, stream.cu_stream())
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("H2D: {r:?}")));
                }
                p.left -= n;
                let done = p.left == 0;
                let ev = self.ctx.new_event(None)?;
                ev.record(&stream)?;
                self.inflight.push_back((ev, buf));
                (step, done)
            }
            Msg::Fail { step, slot, col } => {
                let tb = self.specs[col].bytes();
                let ncol = self.specs.len();
                let stream = self.stream.clone();
                let p = self.pending(step)?;
                let k = slot * ncol + col;
                if p.failed[k] {
                    return Ok(None);
                }
                p.failed[k] = true;
                let dst = p.ptrs[col] + (slot * tb) as u64;
                // SAFETY: the slot's tb bytes lie inside the batch tensor.
                unsafe { sys::cuMemsetD8Async(dst, 0, tb, stream.cu_stream()) };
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
            self.steps.remove(&step).map(|p| (step, p))
        } else {
            None
        })
    }
}

pub struct TensorLane {
    cfg: TensorConfig,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    pools: Vec<BufferPool>,
    plan: Arc<Plan<PerSample>>,
    done_rx: Receiver<(u64, Pending, CudaEvent)>,
    pending: BTreeMap<u64, (Pending, CudaEvent)>,
    next: u64,
    n: u64,
}

impl TensorLane {
    pub fn new(cfg: TensorConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let ctx = CudaContext::new(cfg.device)?;
        ctx.bind_to_thread()?;
        let (transport, manifest): (Arc<dyn Transport>, PathBuf) =
            match cfg.uri.strip_prefix("s3://") {
                Some(rest) => {
                    let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
                    let store = s3_store(cfg.endpoint.as_deref(), bucket, &cfg.region)
                        .map_err(|e| Error::Read(e.to_string()))?;
                    let dir = match &cfg.manifest {
                        Some(d) => d.clone(),
                        None => crate::video::fetch_manifest(
                            &rt,
                            &store,
                            bucket,
                            prefix.trim_end_matches('/'),
                        )?,
                    };
                    (Arc::new(ObjectStoreTransport::new(store)), dir)
                }
                None => (
                    Arc::new(FileTransport::new("/")),
                    cfg.manifest
                        .clone()
                        .unwrap_or_else(|| PathBuf::from(&cfg.uri).join("_forebay")),
                ),
            };
        let (objects, locs) = manifest_locs(&manifest, &cfg.tensors, &cfg.uri)?;
        let n = locs.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty dataset".into()));
        }
        let (objects, locs) = (Arc::new(objects), Arc::new(locs));
        let plan = Arc::new(Plan::new(
            PerSample(n),
            Repeats::once(n),
            PlanConfig {
                seed: cfg.seed,
                global_batch: cfg.batch as u64 * cfg.rank.size,
                shuffle: cfg.shuffle,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
            },
        ));
        let arena = forebay_cuda::pinned::local_pinned_arena(&ctx, cfg.arena_bytes)?;
        let io_cfg = IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        };
        let sched = Scheduler::new(transport, arena, io_cfg);
        let stream = ctx.new_stream()?;
        let pools: Vec<BufferPool> = cfg
            .tensors
            .iter()
            .map(|s| BufferPool::new(ctx.clone(), s.bytes() * cfg.batch, cfg.max_batches_out))
            .collect();

        // Chunks -> copier thread.
        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<Msg>(256);
        let (done_tx, done_rx) =
            sync_channel::<(u64, Pending, CudaEvent)>(cfg.max_batches_out.max(1));
        {
            let mut c = Copier {
                ctx: ctx.clone(),
                stream: stream.clone(),
                specs: cfg.tensors.clone(),
                batch: cfg.batch,
                inflight: VecDeque::new(),
                steps: BTreeMap::new(),
            };
            std::thread::Builder::new()
                .name("forebay-h2d".into())
                .spawn(move || copier(&mut c, chunk_rx, done_tx))?;
        }

        let (b, start) = (cfg.batch as u64, cfg.start_step);
        let specs = Arc::new(cfg.tensors.clone());
        let opts = StreamOpts {
            chunk: cfg.chunk,
            window: cfg.window,
            ordered: false,
        };
        let (sched2, plan2) = (sched.clone(), plan.clone());
        let (pools2, stream2, ctx2, chunk_tx2) =
            (pools.clone(), stream.clone(), ctx.clone(), chunk_tx.clone());
        let par = cfg.items_in_flight.max(1);
        let rank = cfg.rank;
        let io = rt.spawn(async move {
            let msgs = futures::stream::iter(start * b..)
                .then(move |q| {
                    // A step's buffers before its first item (in step order; waits for the consumer
                    // to release one, which never needs the copier).
                    let (pools, stream, ctx, tx) = (
                        pools2.clone(),
                        stream2.clone(),
                        ctx2.clone(),
                        chunk_tx2.clone(),
                    );
                    async move {
                        if q % b == 0 {
                            // On a blocking thread, awaited: the IO task keeps polling the
                            // reads already in flight (older steps) while this waits.
                            let outs = tokio::task::spawn_blocking(move || {
                                let _ = ctx.bind_to_thread();
                                pools
                                    .iter()
                                    .map(|p| p.get(&stream))
                                    .collect::<Result<Vec<_>>>()
                            })
                            .await
                            .map_err(|e| Error::Other(e.to_string()))
                            .and_then(|r| r);
                            match outs {
                                Ok(outs) => {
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
                    let row = &locs[it.unit as usize];
                    let streams: Vec<_> = specs
                        .iter()
                        .enumerate()
                        .map(|(col, s)| {
                            let (o, off, len) = row[col];
                            if len as usize != s.bytes() {
                                return futures::stream::iter(vec![Msg::Fail { step, slot, col }])
                                    .boxed();
                            }
                            sched
                                .read_stream(
                                    Read::new(objects[o as usize].clone(), off..off + len as u64),
                                    opts.clone(),
                                )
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
        });
        Ok(TensorLane {
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            stream,
            ctx,
            pools,
            plan,
            done_rx,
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
        self.ctx.bind_to_thread()?;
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
        let ready = Arc::new(ready);
        let tensors = self
            .cfg
            .tensors
            .iter()
            .zip(p.outs)
            .zip(&self.pools)
            .map(|((s, out), pool)| {
                let mut shape = vec![self.cfg.batch as i64];
                shape.extend(&s.shape);
                (
                    s.name.clone(),
                    DeviceTensor::new(
                        out,
                        pool.clone(),
                        self.stream.clone(),
                        shape,
                        s.dtype,
                        ready.clone(),
                        self.cfg.device as i32,
                    ),
                )
            })
            .collect();
        let items: Vec<_> = (0..self.cfg.batch as u64)
            .map(|i| {
                let local = self.cfg.batch as u64;
                self.plan
                    .item(self.cfg.rank.position(local, step * local + i))
            })
            .collect();
        Ok(TensorBatch {
            step,
            tensors,
            rows: items.iter().map(|i| i.unit).collect(),
            positions: items.iter().map(|i| i.position).collect(),
            failures: p.fails,
        })
    }
}

fn copier(
    c: &mut Copier,
    mut rx: tokio::sync::mpsc::Receiver<Msg>,
    done: SyncSender<(u64, Pending, CudaEvent)>,
) {
    if c.ctx.bind_to_thread().is_err() {
        return;
    }
    while let Some(m) = rx.blocking_recv() {
        match c.handle(m) {
            Ok(Some((step, p))) => {
                let Ok(ev) = c.ctx.new_event(None) else {
                    return;
                };
                if ev.record(&c.stream).is_err() || done.send((step, p, ev)).is_err() {
                    return;
                }
            }
            Ok(None) => {}
            Err(_) => return,
        }
    }
    c.retire(true);
}

impl Drop for TensorLane {
    fn drop(&mut self) {
        self.io.abort();
        let _ = self.stream.synchronize();
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        );
        rt.shutdown_background();
    }
}
