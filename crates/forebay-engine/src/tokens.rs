//! Token lane: fixed-length windows of token shards as `int32 [B, seq + 1]` batches (LLM pretraining).
//!
//! A row of the dataset is a token shard (a blob of `token_bytes`-wide ids) and its source; the plan
//! ([`forebay_plan::tokens`]) picks each sample's window, with chunks of windows read once and windows shuffled within
//! pools of chunks. A worker thread reads the chunks the next steps need (each chunk once, its shard spans in
//! parallel), keeps a chunk until its source's stream has passed its pool, and copies each window's tokens into the
//! batch. On the GPU the batch is staged in pinned memory and uploaded on the lane's stream, with a ready event.
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DevicePtr, sys};
use forebay_core::arena::Region;
use forebay_cuda::pinned::PinnedRegion;
use forebay_io::{Read, Scheduler};
use forebay_plan::tokens::{Source, TokenConfig, TokenPlan};

use crate::device::{BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor};
use crate::rows::Locs;
use crate::{Error, Result};

/// A token lane's settings.
#[derive(Debug, Clone)]
pub struct TokenLaneConfig {
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    /// The blob column of token ids.
    pub column: String,
    /// Each row's source (0 .. sources), the rows of a source in stream order.
    pub sources: Vec<u32>,
    /// Each source's weight.
    pub weights: Vec<f64>,
    /// Bytes per token id (2: uint16, 4: uint32 / int32).
    pub token_bytes: usize,
    pub seq: u64,
    pub chunk: u64,
    pub pool: u64,
    pub block: u64,
    pub seed: u64,
    /// Storage order instead of the shuffle.
    pub ordered: bool,
    /// This rank's samples per step.
    pub batch: usize,
    pub rank: crate::Rank,
    pub start_step: u64,
    pub device: Device,
    /// Steps read ahead of the one being assembled.
    pub lookahead: usize,
    pub max_batches_out: usize,
    pub io_limit: usize,
    pub tuning: crate::Tuning,
}

impl TokenLaneConfig {
    pub fn new(uri: impl Into<String>, batch: usize, seq: u64, sources: Vec<u32>) -> Self {
        let n = sources.iter().max().map_or(1, |&m| m as usize + 1);
        TokenLaneConfig {
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            column: "tokens".into(),
            sources,
            weights: vec![1.0; n],
            token_bytes: 4,
            seq,
            chunk: 0,
            pool: 64,
            block: 4096,
            seed: 0,
            ordered: false,
            batch,
            rank: Default::default(),
            start_step: 0,
            device: Device::Cpu,
            lookahead: 4,
            max_batches_out: 4,
            io_limit: 32,
            tuning: Default::default(),
        }
    }

    /// Windows per chunk: `chunk`, else about 1 MiB of tokens.
    fn chunk_windows(&self) -> u64 {
        if self.chunk > 0 {
            return self.chunk;
        }
        ((1u64 << 20) / (self.seq * self.token_bytes as u64)).max(1)
    }
}

/// One step's batch.
pub struct TokenBatch {
    pub step: u64,
    /// `int32 [B, seq + 1]`: inputs are `[:, :-1]`, next-token targets `[:, 1:]`.
    pub tokens: BatchTensor,
    /// Each sample's global position, source, window in the source (its first token is `window * seq`), and the
    /// source's epoch.
    pub positions: Vec<u64>,
    pub sources: Vec<u32>,
    pub windows: Vec<u64>,
    pub epochs: Vec<u64>,
    /// Each sample's dataset row: the shard holding its first token.
    pub rows: Vec<u64>,
}

/// A chunk's tokens in its source's stream: `[first, first + bytes.len() / token_bytes)`.
struct Chunk {
    first: u64,
    bytes: Vec<u8>,
}

/// An assembled step, staged on the host.
struct Staged {
    step: u64,
    region: Arc<PinnedRegion>,
    positions: Vec<u64>,
    sources: Vec<u32>,
    windows: Vec<u64>,
    epochs: Vec<u64>,
    rows: Vec<u64>,
}

struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pool: BufferPool,
    /// Staging regions whose upload is queued: returned to the worker once their event completes.
    inflight: VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
}

/// A token dataset opened for planning: its plan, and where each source's shards are.
pub struct Opened {
    pub plan: Arc<TokenPlan>,
    pub transport: Arc<dyn forebay_io::Transport>,
    pub objects: Vec<Arc<str>>,
    pub(crate) locs: Locs,
    /// Each source's rows (shards), in stream order.
    pub rows_of: Vec<Vec<u64>>,
}

impl Opened {
    /// The dataset row holding token `token` of source `s`'s stream.
    pub fn row_of(&self, s: u32, token: u64) -> u64 {
        let (shard, _, _) = self.plan.spans(s, token, token + 1)[0];
        self.rows_of[s as usize][shard as usize]
    }
}

/// Open `cfg`'s dataset: its manifest, each source's shards and the plan (no token is read).
pub fn open(cfg: &TokenLaneConfig, rt: &tokio::runtime::Runtime) -> Result<Opened> {
    if !matches!(cfg.token_bytes, 2 | 4) {
        return Err(Error::Other(format!(
            "token ids of {} bytes: 2 or 4",
            cfg.token_bytes
        )));
    }
    let (transport, manifest) = crate::rows::open_store(
        &cfg.uri,
        cfg.endpoint.as_deref(),
        &cfg.region,
        cfg.manifest.as_ref(),
        rt,
    )?;
    let (objects, locs) =
        crate::tensor::manifest_locs(&manifest, std::slice::from_ref(&cfg.column), &cfg.uri)?;
    if locs.len() != cfg.sources.len() {
        return Err(Error::Other(format!(
            "{} rows, {} sources given",
            locs.len(),
            cfg.sources.len()
        )));
    }
    let n_src = cfg.weights.len();
    let mut rows_of: Vec<Vec<u64>> = vec![Vec::new(); n_src];
    for (r, &s) in cfg.sources.iter().enumerate() {
        let s = s as usize;
        if s >= n_src {
            return Err(Error::Other(format!("row {r}: source {s} of {n_src}")));
        }
        rows_of[s].push(r as u64);
    }
    let tb = cfg.token_bytes as u64;
    for (s, rows) in rows_of.iter().enumerate() {
        let tokens: u64 = rows.iter().map(|&r| locs.at(r, 0).2 as u64 / tb).sum();
        if tokens <= cfg.seq {
            return Err(Error::Other(format!(
                "source {s} holds {tokens} tokens: fewer than one window of {} (seq_len + 1)",
                cfg.seq + 1
            )));
        }
    }
    let plan = Arc::new(TokenPlan::new(TokenConfig {
        sources: rows_of
            .iter()
            .map(|rows| Source {
                shards: rows.iter().map(|&r| locs.at(r, 0).2 as u64 / tb).collect(),
            })
            .collect(),
        weights: cfg.weights.clone(),
        seq: cfg.seq,
        chunk: cfg.chunk_windows(),
        pool: cfg.pool.max(1),
        block: cfg.block.max(n_src as u64),
        seed: cfg.seed,
        ordered: cfg.ordered,
    }));
    Ok(Opened {
        plan,
        transport,
        objects,
        locs,
        rows_of,
    })
}

/// What a token lane will deliver, without reading tokens: its epochs and each position's window.
pub struct TokenPlanner {
    pub opened: Opened,
    pub batch: u64,
    pub rank: crate::Rank,
    pub token_bytes: u64,
}

impl TokenPlanner {
    pub fn new(cfg: &TokenLaneConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(1)?;
        Ok(TokenPlanner {
            opened: open(cfg, &rt)?,
            batch: cfg.batch as u64,
            rank: cfg.rank,
            token_bytes: cfg.token_bytes as u64,
        })
    }

    /// Windows of one natural epoch: every source's windows once.
    pub fn len(&self) -> u64 {
        self.opened.plan.windows().iter().sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn global_batch(&self) -> u64 {
        self.batch * self.rank.size
    }

    /// The first step of epoch `e`: the step holding its first position (an epoch's last step carries on into the
    /// next).
    pub fn epoch_first_step(&self, e: u64) -> u64 {
        ((e as u128 * self.len() as u128).div_ceil(self.global_batch() as u128)) as u64
    }

    /// This rank's positions of step `t`.
    pub fn positions(&self, t: u64) -> std::ops::Range<u64> {
        let first = t * self.global_batch() + self.rank.rank * self.batch;
        first..first + self.batch
    }
}

pub struct TokenLane {
    cfg: TokenLaneConfig,
    rx: Receiver<Result<Staged>>,
    /// Staging regions back to the worker.
    free_tx: SyncSender<Arc<PinnedRegion>>,
    host: Option<HostFree>,
    cuda: Option<Cuda>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    plan: Arc<TokenPlan>,
    sched: Scheduler,
}

impl TokenLane {
    pub fn new(cfg: TokenLaneConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(4)?;
        let Opened {
            plan,
            transport,
            objects,
            locs,
            rows_of,
        } = open(&cfg, &rt)?;
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let batch_bytes = cfg.batch * (cfg.seq as usize + 1) * 4;
        let arena = match &ctx {
            Some(c) => forebay_cuda::pinned::local_pinned_arena(c, 256 << 20)?,
            None => forebay_core::Arena::heap(256 << 20),
        };
        let io_cfg = cfg.tuning.io(forebay_io::Config {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sched = Scheduler::new(transport, arena, io_cfg);
        // Staging regions: the steps assembled ahead, plus the ones uploading.
        let regions = cfg.lookahead.max(1) + 2;
        let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(regions);
        for _ in 0..regions {
            free_tx
                .send(Arc::new(PinnedRegion::new(ctx.as_ref(), batch_bytes)?))
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let cuda = match &ctx {
            Some(ctx) => Some(Cuda {
                ctx: ctx.clone(),
                stream: ctx.new_stream()?,
                pool: BufferPool::new(ctx.clone(), batch_bytes, cfg.max_batches_out),
                inflight: VecDeque::new(),
            }),
            None => None,
        };
        let host = match cuda {
            None => Some(HostFree::new(cfg.max_batches_out + 2, batch_bytes)?),
            Some(_) => None,
        };
        let (tx, rx) = sync_channel::<Result<Staged>>(cfg.lookahead.max(1));
        let stop = Arc::new(AtomicBool::new(false));
        let w = Worker {
            cfg: cfg.clone(),
            plan: plan.clone(),
            sched: sched.clone(),
            objects: Arc::new(objects),
            locs: Arc::new(locs),
            rows_of: Arc::new(rows_of),
            free_rx,
            tx,
            stop: stop.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("forebay-tokens".into())
            .spawn(move || rt.block_on(w.run()))?;
        Ok(TokenLane {
            cfg,
            rx,
            free_tx,
            host,
            cuda,
            stop,
            worker: Some(worker),
            plan,
            sched,
        })
    }

    pub fn plan(&self) -> &TokenPlan {
        &self.plan
    }

    /// The IO scheduler's summary.
    pub fn io_stats(&self) -> String {
        self.sched.stats().to_string()
    }

    /// The next step's batch.
    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let st = loop {
            match self.rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(r) => break r?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if self.stop.load(Ordering::Relaxed) {
                        return Err(Error::Other("token lane stopped".into()));
                    }
                }
                Err(_) => return Err(Error::Other("token lane stopped".into())),
            }
        };
        let (b, t) = (self.cfg.batch, self.cfg.seq as usize + 1);
        let shape = vec![b as i64, t as i64];
        let tokens = match (&mut self.cuda, &self.host) {
            (Some(cu), _) => {
                // Staging regions whose uploads have finished go back to the worker.
                while cu.inflight.front().is_some_and(|(e, _)| e.is_complete()) {
                    let (_, r) = cu.inflight.pop_front().unwrap();
                    let _ = self.free_tx.send(r);
                }
                cu.ctx.bind_to_thread()?;
                let out = cu.pool.get(&cu.stream)?;
                let dst = out.device_ptr(&cu.stream).0;
                // SAFETY: the staging region holds b * t int32 (assembled by the worker, which is done with it); it
                // stays alive (inflight) until the copy's event completes, and the pooled buffer holds b * t * 4 bytes.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst,
                        st.region.as_ptr() as *const std::ffi::c_void,
                        b * t * 4,
                        cu.stream.cu_stream(),
                    )
                };
                let ready = Arc::new(cu.ctx.new_event(None)?);
                ready.record(&cu.stream)?;
                let done = cu.ctx.new_event(None)?;
                done.record(&cu.stream)?;
                cu.inflight.push_back((done, st.region.clone()));
                BatchTensor::Cuda(DeviceTensor::new(
                    out,
                    cu.pool.clone(),
                    cu.stream.clone(),
                    shape,
                    DType::I32,
                    ready,
                    cu.ctx.ordinal() as i32,
                ))
            }
            (None, Some(free)) => {
                let out = free.take()?;
                // SAFETY: both regions hold b * t int32; the output is ours alone until handed out.
                unsafe {
                    std::ptr::copy_nonoverlapping(st.region.as_ptr(), out.as_ptr(), b * t * 4);
                }
                let _ = self.free_tx.send(st.region.clone());
                BatchTensor::Host(HostTensor::new(
                    out,
                    0,
                    Some(free.tx.clone()),
                    shape,
                    DType::I32,
                )?)
            }
            (None, None) => unreachable!("an output on the host or the GPU"),
        };
        Ok(TokenBatch {
            step: st.step,
            tokens,
            positions: st.positions,
            sources: st.sources,
            windows: st.windows,
            epochs: st.epochs,
            rows: st.rows,
        })
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = &self.host {
            h.close();
        }
        // (unblock a worker waiting for a staging region or a send)
        while self.rx.try_recv().is_ok() {}
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl Drop for TokenLane {
    fn drop(&mut self) {
        self.close();
    }
}

struct Worker {
    cfg: TokenLaneConfig,
    plan: Arc<TokenPlan>,
    sched: Scheduler,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<Locs>,
    rows_of: Arc<Vec<Vec<u64>>>,
    free_rx: Receiver<Arc<PinnedRegion>>,
    tx: SyncSender<Result<Staged>>,
    stop: Arc<AtomicBool>,
}

type ChunkTask = tokio::task::JoinHandle<Result<Arc<Chunk>>>;

/// The most steps a worker plans ahead of the one it assembles.
const MAX_AHEAD: usize = 4096;

impl Worker {
    /// Step `t`'s windows for this rank: `(position, window)`.
    fn step_windows(&self, t: u64) -> Vec<(u64, forebay_plan::tokens::Window)> {
        let b = self.cfg.batch as u64;
        let first = t * b * self.cfg.rank.size + self.cfg.rank.rank * b;
        (first..first + b)
            .map(|p| (p, self.plan.window(p)))
            .collect()
    }

    /// Read source `s`'s chunk `c`: its token range, span by span across shards.
    fn read_chunk(&self, s: u32, c: u64) -> ChunkTask {
        let (first, end) = self.plan.chunk_tokens(s, c);
        let spans = self.plan.spans(s, first, end);
        let tb = self.cfg.token_bytes as u64;
        let reads: Vec<Read> = spans
            .iter()
            .map(|&(shard, at, n)| {
                let row = self.rows_of[s as usize][shard as usize];
                let (o, off, _) = self.locs.at(row, 0);
                let start = off + at * tb;
                Read::new(self.objects[o as usize].clone(), start..start + n * tb)
            })
            .collect();
        let sched = self.sched.clone();
        tokio::spawn(async move {
            let parts = futures::future::join_all(reads.into_iter().map(|r| sched.read(r))).await;
            let mut bytes = Vec::with_capacity(((end - first) * tb) as usize);
            for p in parts {
                bytes.extend_from_slice(&p.map_err(|e| Error::Read(e.to_string()))?);
            }
            Ok(Arc::new(Chunk { first, bytes }))
        })
    }

    async fn run(self) {
        let mut tasks: HashMap<(u32, u64, u64), ChunkTask> = HashMap::new();
        let mut chunks: HashMap<(u32, u64, u64), (Arc<Chunk>, u64)> = HashMap::new();
        let mut ahead: VecDeque<(u64, Vec<(u64, forebay_plan::tokens::Window)>)> = VecDeque::new();
        let (tb, t1) = (self.cfg.token_bytes, self.cfg.seq as usize + 1);
        let mut next_plan = self.cfg.start_step;
        let mut step = self.cfg.start_step;
        while !self.stop.load(Ordering::Relaxed) {
            // Plan the steps ahead and start their chunks' reads: at least `lookahead` steps, and further while the
            // chunks read or held stay within a pool per source and two rounds of reads (the scheduler runs
            // `io_limit` at once), so a new pool's chunks are read before its first step needs them.
            let budget = self.cfg.pool as usize * self.rows_of.len() + 2 * self.cfg.io_limit;
            loop {
                let more = ahead.len() <= self.cfg.lookahead
                    || (tasks.len() + chunks.len() < budget && ahead.len() < MAX_AHEAD);
                if !more {
                    break;
                }
                let ws = self.step_windows(next_plan);
                for (_, w) in &ws {
                    let k = (w.source, w.epoch, w.chunk);
                    if !tasks.contains_key(&k) && !chunks.contains_key(&k) {
                        tasks.insert(k, self.read_chunk(w.source, w.chunk));
                    }
                }
                ahead.push_back((next_plan, ws));
                next_plan += 1;
            }
            let (t, ws) = ahead.pop_front().unwrap();
            // This step's chunks, waited for.
            for (_, w) in &ws {
                let k = (w.source, w.epoch, w.chunk);
                if chunks.contains_key(&k) {
                    continue;
                }
                let task = tasks.remove(&k).expect("planned");
                match task.await {
                    Ok(Ok(c)) => {
                        chunks.insert(k, (c, w.pool_end));
                    }
                    Ok(Err(e)) => {
                        let _ = self.tx.send(Err(e));
                        return;
                    }
                    Err(e) => {
                        let _ = self.tx.send(Err(Error::Other(e.to_string())));
                        return;
                    }
                }
            }
            let region = loop {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                match self
                    .free_rx
                    .recv_timeout(std::time::Duration::from_millis(20))
                {
                    Ok(r) => break r,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(_) => return,
                }
            };
            let dst = region.as_ptr() as *mut i32;
            for (slot, (_, w)) in ws.iter().enumerate() {
                let (c, _) = &chunks[&(w.source, w.epoch, w.chunk)];
                let at = ((w.token - c.first) as usize) * tb;
                let src = &c.bytes[at..at + t1 * tb];
                // SAFETY: the region holds batch * t1 int32, ours until sent; slot < batch.
                let row = unsafe { std::slice::from_raw_parts_mut(dst.add(slot * t1), t1) };
                if tb == 4 {
                    for (o, b) in row.iter_mut().zip(src.as_chunks::<4>().0) {
                        *o = i32::from_le_bytes(*b);
                    }
                } else {
                    for (o, b) in row.iter_mut().zip(src.as_chunks::<2>().0) {
                        *o = u16::from_le_bytes(*b) as i32;
                    }
                }
            }
            // Chunks whose pool every later window has passed.
            let reached: HashMap<u32, u64> = ws.iter().fold(HashMap::new(), |mut m, (_, w)| {
                let e = m.entry(w.source).or_insert(0);
                *e = (*e).max(w.index);
                m
            });
            chunks.retain(|(s, _, _), (_, end)| reached.get(s).is_none_or(|&i| i + 1 < *end));
            let staged = Staged {
                step: t,
                region,
                positions: ws.iter().map(|(p, _)| *p).collect(),
                sources: ws.iter().map(|(_, w)| w.source).collect(),
                windows: ws.iter().map(|(_, w)| w.token / self.cfg.seq).collect(),
                epochs: ws.iter().map(|(_, w)| w.epoch).collect(),
                rows: ws
                    .iter()
                    .map(|(_, w)| {
                        let (shard, _, _) = self.plan.spans(w.source, w.token, w.token + 1)[0];
                        self.rows_of[w.source as usize][shard as usize]
                    })
                    .collect(),
            };
            if self.tx.send(Ok(staged)).is_err() {
                return;
            }
            step = t + 1;
        }
        let _ = step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
    use arrow::datatypes::Schema;
    use forebay_manifest::{ManifestWriter, Meta, location_fields};

    /// A dataset of token shards (`u32` ids, token `t` of the whole stream has id `base + t`) under a fresh directory.
    fn dataset(name: &str, shards: &[(u32, u64)]) -> (PathBuf, Vec<u32>) {
        let dir =
            std::env::temp_dir().join(format!("forebay-tokens-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = forebay_manifest::store_root(dir.to_str().unwrap());
        let mut objects = Vec::new();
        let mut next = [0u32; 2];
        for (i, &(s, n)) in shards.iter().enumerate() {
            let ids: Vec<u8> = (0..n as u32)
                .flat_map(|t| (s * 1_000_000 + next[s as usize] + t).to_le_bytes())
                .collect();
            next[s as usize] += n as u32;
            std::fs::write(dir.join(format!("{i}.bin")), ids).unwrap();
            objects.push(format!("{root}/{i}.bin"));
        }
        let schema = Arc::new(Schema::new(location_fields("tokens").to_vec()));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(0..shards.len() as u32)),
            Arc::new(UInt64Array::from(vec![0u64; shards.len()])),
            Arc::new(UInt32Array::from_iter_values(
                shards.iter().map(|&(_, n)| n as u32 * 4),
            )),
        ];
        let mut w = ManifestWriter::create(dir.join("_forebay"), schema.clone()).unwrap();
        w.write(&RecordBatch::try_new(schema, cols).unwrap())
            .unwrap();
        let meta = Meta {
            format_version: 0,
            dataset_uri: dir.to_str().unwrap().into(),
            dataset_version: 1,
            blob_columns: vec!["tokens".into()],
            scalar_columns: vec![],
            rows: 0,
            builder: "test".into(),
        };
        w.finish(&objects, &[(0, 0, shards.len() as u64)], meta)
            .unwrap();
        (dir, shards.iter().map(|&(s, _)| s).collect())
    }

    #[test]
    fn batches_hold_the_planned_windows_across_shards_sources_and_epochs() {
        // Source 0: 3 shards, 1500 tokens; source 1: one of 400 (several epochs over the run).
        let (dir, sources) = dataset("plan", &[(0, 700), (1, 400), (0, 300), (0, 500)]);
        let mut cfg = TokenLaneConfig::new(dir.to_str().unwrap(), 8, 16, sources);
        cfg.weights = vec![3.0, 1.0];
        cfg.chunk = 4;
        cfg.pool = 3;
        cfg.block = 8;
        let mut lane = TokenLane::new(cfg).unwrap();
        let mut seen = std::collections::HashSet::new();
        for step in 0..60u64 {
            let b = lane.next_batch().unwrap();
            assert_eq!(b.step, step);
            let BatchTensor::Host(t) = &b.tokens else {
                panic!("a host batch")
            };
            assert_eq!(t.shape, vec![8, 17]);
            // SAFETY: a host int32 [8, 17] batch.
            let v = unsafe { std::slice::from_raw_parts(t.ptr() as *const i32, 8 * 17) };
            for slot in 0..8 {
                let w = lane.plan().window(b.positions[slot]);
                assert_eq!(
                    (w.source, w.token / 16, w.epoch),
                    (b.sources[slot], b.windows[slot], b.epochs[slot])
                );
                let want: Vec<i32> = (0..17)
                    .map(|t| (w.source as u64 * 1_000_000 + w.token + t) as i32)
                    .collect();
                assert_eq!(
                    &v[slot * 17..slot * 17 + 17],
                    &want[..],
                    "step {step} slot {slot}"
                );
                seen.insert((w.source, w.epoch));
            }
        }
        assert!(
            seen.contains(&(1, 2)),
            "the small source cycled its epochs: {seen:?}"
        );
        drop(lane);
        let _ = std::fs::remove_dir_all(dir);
    }
}
