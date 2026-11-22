//! Image lane: ImageNet-style training batches (RandomResizedCrop + flip) on one GPU.
//!
//! IO (tokio, 2 workers) reads each step's JPEGs from a [`pack`](crate::pack) in planner order,
//! `lookahead` steps ahead, through the forebay-io scheduler (local file or S3). Decode threads draw
//! each item's crop from its header, reserve the crop's decoded size in a pinned staging buffer and
//! decode only the crop into it (forebay-image). [`ImageLane::next_batch`] (the consumer's thread)
//! uploads the staging buffer with one H2D, runs `crop_resize` into a pooled device buffer and
//! returns the batch with a ready event: no host synchronisation anywhere on the path.
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use forebay_core::arena::Region;
use forebay_core::{Arena, Buf};
use forebay_cuda::kernels::{CropDesc, crop_resize};
use forebay_cuda::pinned::PinnedRegion;
use forebay_image::{CropPlan, Decoder, random_resized_crop};
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store,
};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::device::{BufferPool, DType, DeviceTensor};
use crate::pack::{Entry, parse_index};
use crate::{Error, Result};

/// Where the pack lives: a local directory, or an S3 prefix (`<prefix>/images.pack`, `.idx`).
#[derive(Debug, Clone)]
pub enum Source {
    File(PathBuf),
    S3 {
        endpoint: Option<String>,
        bucket: String,
        prefix: String,
        region: String,
    },
}

#[derive(Debug, Clone)]
pub struct ImageConfig {
    pub source: Source,
    pub batch: usize,
    /// Output (height, width).
    pub size: (u32, u32),
    pub seed: u64,
    pub start_step: u64,
    pub shuffle: Shuffle,
    /// RandomResizedCrop scale and ratio ranges.
    pub scale: (f64, f64),
    pub ratio: (f64, f64),
    pub flip: bool,
    /// Use DCT downscaling when the crop is much larger than the output.
    pub dct_scaling: bool,
    pub threads: usize,
    pub lookahead: usize,
    pub device: usize,
    /// Pinned staging bytes per batch buffer (3 buffers).
    pub staging_bytes: usize,
    /// Device batches the consumer may hold at once before the lane waits.
    pub max_batches_out: usize,
    /// Scheduler concurrency to start from (adaptive above it).
    pub io_limit: usize,
    /// Merge reads of one batch whose gap is at most this (with block shuffle: whole runs).
    pub coalesce_gap: u64,
}

impl ImageConfig {
    pub fn new(source: Source, batch: usize) -> Self {
        ImageConfig {
            source,
            batch,
            size: (224, 224),
            seed: 0,
            start_step: 0,
            shuffle: Shuffle::GLOBAL,
            scale: (0.08, 1.0),
            ratio: (0.75, 4.0 / 3.0),
            flip: true,
            dct_scaling: true,
            threads: 6,
            lookahead: 4,
            device: 0,
            staging_bytes: 0,
            max_batches_out: 4,
            io_limit: 16,
            coalesce_gap: 0,
        }
    }
}

/// One training batch on the GPU.
pub struct ImageBatch {
    pub step: u64,
    /// uint8 [B, 3, H, W].
    pub images: DeviceTensor,
    pub labels: Vec<i64>,
    /// Planner positions of the items (for logging / traces).
    pub positions: Vec<u64>,
    /// Items that failed to read or decode (a zero image in their slot).
    pub failures: usize,
}

struct Batch {
    step: u64,
    staging: Arc<PinnedRegion>,
    used: AtomicUsize,
    descs: Mutex<Vec<CropDesc>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    labels: Vec<i64>,
    positions: Vec<u64>,
}

struct Job {
    batch: Arc<Batch>,
    slot: usize,
    jpeg: Option<Buf>,
    position: u64,
}

#[derive(Clone, Copy)]
struct Aug {
    out: (u32, u32),
    scale: (f64, f64),
    ratio: (f64, f64),
    flip: bool,
    dct: bool,
    seed: u64,
}

/// splitmix64 stream keyed by (seed, position): the item's augmentation draws.
struct Rng(u64);
impl Rng {
    fn new(seed: u64, position: u64) -> Self {
        Rng(seed ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03))
    }
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn decode_one(
    dec: &mut Decoder,
    b: &Batch,
    jpeg: &[u8],
    position: u64,
    aug: Aug,
) -> Option<CropDesc> {
    let mut rng = Rng::new(aug.seed, position);
    let hd = dec.header(jpeg).ok()?;
    let crop = random_resized_crop(hd.width, hd.height, aug.scale, aug.ratio, || rng.f());
    let plan = CropPlan::for_output(hd, crop, (aug.out.1, aug.out.0), aug.dct);
    let off = b.used.fetch_add(plan.bytes(), Relaxed);
    if off + plan.bytes() > b.staging.len() {
        return None;
    }
    // SAFETY: [off, off + bytes) was reserved for this item alone by the fetch_add above and lies
    // inside the staging region, which the batch keeps alive.
    let out = unsafe { std::slice::from_raw_parts_mut(b.staging.as_ptr().add(off), plan.bytes()) };
    let d = dec.decode_into(jpeg, &plan, out).ok()?;
    let flip = aug.flip && rng.f() < 0.5;
    Some(CropDesc {
        offset: off as u64,
        width: d.width as i32,
        height: d.height as i32,
        x: d.crop.x as f32,
        y: d.crop.y as f32,
        w: d.crop.w as f32,
        h: d.crop.h as f32,
        flip: flip as i32,
    })
}

fn decode_worker(jobs: Arc<Mutex<Receiver<Job>>>, done: SyncSender<Arc<Batch>>, aug: Aug) {
    let Ok(mut dec) = Decoder::new() else { return };
    loop {
        let job = match jobs.lock().unwrap().recv() {
            Ok(j) => j,
            Err(_) => return,
        };
        let b = &job.batch;
        let d = job
            .jpeg
            .as_ref()
            .and_then(|j| decode_one(&mut dec, b, j, job.position, aug));
        match d {
            Some(d) => b.descs.lock().unwrap()[job.slot] = d,
            None => {
                b.fails.fetch_add(1, Relaxed);
            }
        }
        drop(job.jpeg);
        if b.left.fetch_sub(1, Relaxed) == 1 && done.send(job.batch.clone()).is_err() {
            return;
        }
    }
}

/// A zero image: a 1x1 crop of the staging buffer's first byte would leak another item's pixels, so
/// failed slots point at a reserved zero pixel at offset 0.
fn zero_desc() -> CropDesc {
    CropDesc {
        offset: 0,
        width: 1,
        height: 1,
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
        flip: 0,
    }
}

pub struct ImageLane {
    cfg: ImageConfig,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    kernel: CudaFunction,
    pool: BufferPool,
    dstage: CudaSlice<u8>,
    ddescs: CudaSlice<CropDesc>,
    done_rx: Receiver<Arc<Batch>>,
    free_tx: SyncSender<Arc<PinnedRegion>>,
    inflight: VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    n: u64,
}

impl ImageLane {
    pub fn new(cfg: ImageConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let (transport, object, idx_bytes): (Arc<dyn Transport>, Arc<str>, Vec<u8>) =
            match &cfg.source {
                Source::File(dir) => {
                    let idx = std::fs::read(dir.join("images.idx"))?;
                    (Arc::new(FileTransport::new(dir)), "images.pack".into(), idx)
                }
                Source::S3 {
                    endpoint,
                    bucket,
                    prefix,
                    region,
                } => {
                    let store = s3_store(endpoint.as_deref(), bucket, region)
                        .map_err(|e| Error::Read(e.to_string()))?;
                    let p = prefix.trim_end_matches('/');
                    let idx = rt.block_on(async {
                        use object_store::ObjectStoreExt;
                        let path = object_store::path::Path::from(format!("{p}/images.idx"));
                        store.get(&path).await?.bytes().await
                    });
                    let idx = idx.map_err(|e| Error::Read(e.to_string()))?.to_vec();
                    (
                        Arc::new(ObjectStoreTransport::new(store)),
                        format!("{p}/images.pack").into(),
                        idx,
                    )
                }
            };
        let idx: Arc<Vec<Entry>> = Arc::new(parse_index(&idx_bytes));
        let n = idx.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty pack".into()));
        }
        let plan = Arc::new(Plan::new(
            PerSample(n),
            Repeats::once(n),
            PlanConfig {
                seed: cfg.seed,
                global_batch: cfg.batch as u64,
                shuffle: cfg.shuffle,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
            },
        ));
        let io_cfg = IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            coalesce_gap: cfg.coalesce_gap,
            max_coalesced: 8 << 20,
            ..Default::default()
        };
        let sched = Scheduler::new(transport, Arena::heap(256 << 20), io_cfg);

        let ctx = CudaContext::new(cfg.device)?;
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        let kernel = crop_resize(&ctx)?;
        // Staging: a scaled crop decode is <= ~(2 x out + iMCU) per side (~0.7 MB at 224); one
        // reserved zero pixel at offset 0 for failed items.
        let staging_bytes = if cfg.staging_bytes > 0 {
            cfg.staging_bytes
        } else {
            let side = 2 * cfg.size.0.max(cfg.size.1) as usize + 64;
            (cfg.batch * side * side * 3 / 2).max(16 << 20)
        };
        let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(3);
        for _ in 0..3 {
            let r = PinnedRegion::alloc(&ctx, staging_bytes)?;
            // SAFETY: the region holds staging_bytes >= 3 bytes; we own it exclusively here.
            unsafe { std::ptr::write_bytes(r.as_ptr(), 0, 3) };
            free_tx
                .send(Arc::new(r))
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let out_bytes = cfg.batch * 3 * (cfg.size.0 * cfg.size.1) as usize;
        let pool = BufferPool::new(ctx.clone(), out_bytes, cfg.max_batches_out);
        // SAFETY: written by H2D before every kernel read.
        let dstage = unsafe { stream.alloc::<u8>(staging_bytes) }?;
        let ddescs = stream.alloc_zeros::<CropDesc>(cfg.batch)?;

        let (job_tx, job_rx) = sync_channel::<Job>(cfg.batch * 2);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(3);
        let aug = Aug {
            out: cfg.size,
            scale: cfg.scale,
            ratio: cfg.ratio,
            flip: cfg.flip,
            dct: cfg.dct_scaling,
            seed: cfg.seed,
        };
        for _ in 0..cfg.threads.max(1) {
            let (j, d) = (job_rx.clone(), done_tx.clone());
            std::thread::Builder::new()
                .name("forebay-decode".into())
                .spawn(move || decode_worker(j, d, aug))?;
        }
        drop(done_tx);

        let (batch, lookahead, start) = (cfg.batch, cfg.lookahead.max(1), cfg.start_step);
        let (sched2, plan2, idx2) = (sched.clone(), plan.clone(), idx.clone());
        let io = rt.spawn(async move {
            let reads = futures::stream::iter(start..)
                .map(|s| {
                    let (sched, plan, idx, object) =
                        (sched2.clone(), plan2.clone(), idx2.clone(), object.clone());
                    async move {
                        let items = plan.global_batch(s);
                        let reqs = items
                            .iter()
                            .map(|it| {
                                let e = idx[it.unit as usize];
                                Read::new(object.clone(), e.offset..e.offset + e.len as u64)
                            })
                            .collect();
                        let bufs = sched.read_many(reqs).await;
                        (s, items, bufs)
                    }
                })
                .buffered(lookahead);
            futures::pin_mut!(reads);
            while let Some((s, items, bufs)) = reads.next().await {
                let Ok(staging) = tokio::task::block_in_place(|| free_rx.recv()) else {
                    return;
                };
                let b = Arc::new(Batch {
                    step: s,
                    staging,
                    used: AtomicUsize::new(3), // [0, 3): the zero pixel for failed items
                    descs: Mutex::new(vec![zero_desc(); batch]),
                    left: AtomicUsize::new(batch),
                    fails: AtomicUsize::new(0),
                    labels: items
                        .iter()
                        .map(|it| idx[it.unit as usize].label as i64)
                        .collect(),
                    positions: items.iter().map(|it| it.position).collect(),
                });
                for (slot, (it, buf)) in items.iter().zip(bufs).enumerate() {
                    let job = Job {
                        batch: b.clone(),
                        slot,
                        jpeg: buf.ok(),
                        position: it.position,
                    };
                    if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                        return;
                    }
                }
            }
        });
        Ok(ImageLane {
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            stream,
            ctx,
            kernel,
            pool,
            dstage,
            ddescs,
            done_rx,
            free_tx,
            inflight: VecDeque::new(),
            pending: BTreeMap::new(),
            n,
        })
    }

    /// Images in the source.
    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The step the next batch will be.
    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// Staging buffers whose upload has completed go back to the decode side.
    fn retire(&mut self) {
        while let Some((ev, _)) = self.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, s) = self.inflight.pop_front().unwrap();
            let _ = self.free_tx.send(s);
        }
    }

    /// The next batch, in step order. Blocks until its items are decoded; GPU work is queued, not
    /// waited for (consumers wait on the tensor's ready event).
    pub fn next_batch(&mut self) -> Result<ImageBatch> {
        self.ctx.bind_to_thread()?;
        let b = loop {
            self.retire();
            if let Some(b) = self.pending.remove(&self.next) {
                break b;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("lane stopped".into()));
                }
            }
        };
        let used = b.used.load(Relaxed).min(b.staging.len());
        let descs = b.descs.lock().unwrap().clone();
        // SAFETY: `used` bytes of the staging region are initialised (decoded crops + zero pixel) and
        // the region stays alive (Arc in `inflight`) until the event below completes.
        let host = unsafe { std::slice::from_raw_parts(b.staging.as_ptr(), used) };
        self.stream
            .memcpy_htod(host, &mut self.dstage.slice_mut(0..used))?;
        self.stream.memcpy_htod(&descs, &mut self.ddescs)?;
        let mut out = self.pool.get(&self.stream)?;
        let (h, w) = (self.cfg.size.0 as i32, self.cfg.size.1 as i32);
        let lc = LaunchConfig {
            grid_dim: (
                (w as u32).div_ceil(32),
                (h as u32).div_ceil(8),
                self.cfg.batch as u32,
            ),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.stream.launch_builder(&self.kernel);
        lb.arg(&self.dstage)
            .arg(&self.ddescs)
            .arg(&mut out)
            .arg(&w)
            .arg(&h);
        // SAFETY: arguments match crop_resize(staging, descs, out, dw, dh); every desc lies inside
        // the uploaded staging bytes; `out` holds batch * 3 * h * w bytes; grid z = batch.
        unsafe { lb.launch(lc) }?;
        let ready = self.ctx.new_event(None)?;
        ready.record(&self.stream)?;
        let upload_done = self.ctx.new_event(None)?;
        upload_done.record(&self.stream)?;
        self.inflight.push_back((upload_done, b.staging.clone()));
        self.next += 1;
        let images = DeviceTensor::new(
            out,
            self.pool.clone(),
            self.stream.clone(),
            vec![self.cfg.batch as i64, 3, h as i64, w as i64],
            DType::U8,
            Arc::new(ready),
            self.cfg.device as i32,
        );
        Ok(ImageBatch {
            step: b.step,
            images,
            labels: b.labels.clone(),
            positions: b.positions.clone(),
            failures: b.fails.load(Relaxed),
        })
    }
}

impl Drop for ImageLane {
    fn drop(&mut self) {
        self.io.abort();
        let _ = self.stream.synchronize();
        // The runtime's worker threads may be blocked in block_in_place; don't wait for them.
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        );
        rt.shutdown_background();
    }
}
