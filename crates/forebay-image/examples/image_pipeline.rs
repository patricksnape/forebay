//! Image path prototype, phase 2: ImageNet-style training batches end to end, one lane.
//!
//!   image_pipeline --pack <dir> [--build <imagefolder>] [--source file|s3] [--evict]
//!                  [--threads 6] [--batch 256] [--steps 200] [--lookahead 4] [--block-kb 0]
//!                  [--no-scale] [--check]
//!
//! JPEGs are packed into one file (`images.pack` + `images.idx`: the layout of a Lance packed blob
//! column), read with the forebay-io scheduler (file, or the local rustfs bucket `bench` for `s3`)
//! in the planner's shuffled order, `--lookahead` batches ahead. Decode threads draw each item's
//! RandomResizedCrop from the header, reserve its space in a pinned batch buffer and decode only the
//! crop (forebay-codec) straight into it; one H2D per batch, then the `crop_resize` kernel writes
//! planar uint8 [B, 3, 224, 224] on the GPU (random horizontal flip included). Reports img/s, CPU
//! ms per image (whole process), batch waits; `--evict` drops the pack from the page cache first
//! (cold local disk). `--block-kb N`: block shuffle with N KiB blocks (fewer, larger reads).
//! `--block-items K`: blocks of K adjacent images, batch / K blocks per window, so a batch is whole
//! runs (one coalesced read each; shuffle quality like shuffled shards). `--window-blocks W`: blocks per mixing window (W x block ~ batch makes each batch whole runs, one
//! read per run). `--build <imagefolder> [--shuffle-pack]`: write the pack (in random order, as the
//! MDS / WebDataset converters do). `--check` compares a batch with the CPU reference (same crops, fast_image_resize).
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg, sys};
use forebay_codec::image::resample::Filter;
use forebay_codec::image::{CropPlan, Decoder, random_resized_crop};
use forebay_core::arena::Region;
use forebay_core::stats::process_cpu_seconds;
use forebay_core::{Arena, Buf};
use forebay_gpu::kernels::{CropDesc, crop_resize};
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{
    Config, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store,
};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

type R<T> = Result<T, Box<dyn std::error::Error>>;
const OUT: u32 = 224;

fn ck(r: sys::CUresult) -> R<()> {
    r.result().map_err(|e| e.into())
}

/// Pack an ImageFolder tree: images.pack (JPEG bytes back to back), images.idx (u64 offset, u32 len,
/// u32 label per image, little endian).
fn build(root: &std::path::Path, dir: &std::path::Path, shuffle: bool) -> R<()> {
    use std::io::Write;
    let mut classes: Vec<_> = std::fs::read_dir(root)?
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| e.path())
        .collect();
    classes.sort();
    std::fs::create_dir_all(dir)?;
    let mut pack = std::io::BufWriter::new(std::fs::File::create(dir.join("images.pack"))?);
    let mut idx = Vec::new();
    let mut off = 0u64;
    let mut all = Vec::new();
    for (label, c) in classes.iter().enumerate() {
        let mut files: Vec<_> = std::fs::read_dir(c)?.flatten().map(|e| e.path()).collect();
        files.sort();
        all.extend(files.into_iter().map(|f| (label, f)));
    }
    if shuffle {
        let mut r = Rng(1);
        for i in (1..all.len()).rev() {
            all.swap(i, (r.f() * (i + 1) as f64) as usize);
        }
    }
    {
        for (label, f) in all {
            let b = std::fs::read(&f)?;
            pack.write_all(&b)?;
            idx.extend_from_slice(&off.to_le_bytes());
            idx.extend_from_slice(&(b.len() as u32).to_le_bytes());
            idx.extend_from_slice(&(label as u32).to_le_bytes());
            off += b.len() as u64;
        }
    }
    pack.flush()?;
    std::fs::write(dir.join("images.idx"), idx)?;
    println!(
        "packed {} images, {:.2} GB",
        std::fs::read(dir.join("images.idx"))?.len() / 16,
        off as f64 / 1e9
    );
    Ok(())
}

fn load_idx(dir: &std::path::Path) -> R<Vec<(u64, u32, u32)>> {
    let b = std::fs::read(dir.join("images.idx"))?;
    Ok(b.as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            (
                u64::from_le_bytes(c[..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
                u32::from_le_bytes(c[12..].try_into().unwrap()),
            )
        })
        .collect())
}

/// Drop a file's pages from the page cache (Linux).
#[cfg(not(target_os = "linux"))]
fn evict(_: &std::path::Path) -> R<()> {
    Err("evicting the page cache: Linux only".into())
}

/// Drop a file's pages from the page cache (clean pages: no root needed).
#[cfg(target_os = "linux")]
fn evict(path: &std::path::Path) -> R<()> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path)?;
    // SAFETY: valid fd; advice only.
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(format!("posix_fadvise: {rc}").into());
    }
    Ok(())
}

/// splitmix64 of (seed, position): the item's augmentation randomness (reproducible).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One batch being decoded into a pinned staging buffer.
struct Batch {
    step: u64,
    staging: Arc<PinnedRegion>,
    used: AtomicUsize,
    descs: Mutex<Vec<CropDesc>>,
    left: AtomicUsize,
    fails: AtomicUsize,
}

struct Job {
    batch: Arc<Batch>,
    slot: usize,
    jpeg: Buf,
    position: u64,
}

fn decode_worker(
    jobs: Arc<Mutex<Receiver<Job>>>,
    done: SyncSender<Arc<Batch>>,
    seed: u64,
    scale: bool,
) {
    let mut dec = Decoder::new().unwrap();
    loop {
        let job = match jobs.lock().unwrap().recv() {
            Ok(j) => j,
            Err(_) => return,
        };
        let b = &job.batch;
        let mut rng = Rng(seed ^ job.position.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let ok = (|| {
            let hd = dec.header(&job.jpeg).ok()?;
            let crop =
                random_resized_crop(hd.width, hd.height, (0.08, 1.0), (0.75, 4.0 / 3.0), || {
                    rng.f()
                });
            let plan = CropPlan::for_output(
                hd,
                crop,
                (crop.w, crop.h),
                (OUT, OUT),
                scale,
                Filter::Bilinear,
            );
            let off = b.used.fetch_add(plan.bytes(), Relaxed);
            if off + plan.bytes() > b.staging.len() {
                return None; // staging full (sized for the worst case: shouldn't happen)
            }
            // SAFETY: [off, off + bytes) is reserved for this item alone by the fetch_add above and
            // lies inside the staging region, which outlives the batch.
            let out = unsafe {
                std::slice::from_raw_parts_mut(b.staging.as_ptr().add(off), plan.bytes())
            };
            let d = dec.decode_into(&job.jpeg, &plan, out).ok()?;
            Some(CropDesc {
                offset: off as u64,
                width: d.width as i32,
                height: d.height as i32,
                x: d.crop.x as f32,
                y: d.crop.y as f32,
                w: d.crop.w as f32,
                h: d.crop.h as f32,
                flip: (rng.f() < 0.5) as i32,
            })
        })();
        match ok {
            Some(d) => b.descs.lock().unwrap()[job.slot] = d,
            None => {
                // Failure policy for the prototype: a black 1x1 image (counted).
                b.fails.fetch_add(1, Relaxed);
            }
        }
        drop(job.jpeg);
        if b.left.fetch_sub(1, Relaxed) == 1 {
            let _ = done.send(job.batch.clone());
        }
    }
}

struct Args {
    pack: std::path::PathBuf,
    source: String,
    threads: usize,
    batch: usize,
    steps: u64,
    lookahead: usize,
    block_kb: u64,
    scale: bool,
    check: bool,
    evict: bool,
    s3_limit: usize,
    window_blocks: u64,
    coalesce_kb: u64,
    block_items: u64,
    step_ms: f64,
    staging_mb: usize,
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let flag = |k: &str| a.iter().any(|x| x == k);
    let num = |k: &str, d: u64| opt(k).map_or(d, |v| v.parse().unwrap());
    let args = Args {
        pack: opt("--pack").expect("--pack <dir>").into(),
        source: opt("--source").unwrap_or("file".into()),
        threads: num("--threads", 6) as usize,
        batch: num("--batch", 256) as usize,
        steps: num("--steps", 200),
        lookahead: num("--lookahead", 4) as usize,
        block_kb: num("--block-kb", 0),
        scale: !flag("--no-scale"),
        check: flag("--check"),
        evict: flag("--evict"),
        s3_limit: num("--s3-limit", 64) as usize,
        window_blocks: num("--window-blocks", 64),
        coalesce_kb: num("--coalesce-kb", 4),
        block_items: num("--block-items", 0),
        step_ms: opt("--step-ms").map_or(0.0, |v| v.parse().unwrap()),
        staging_mb: num("--staging-mb", 0) as usize,
    };
    if let Some(root) = opt("--build") {
        build(root.as_ref(), &args.pack, flag("--shuffle-pack"))?;
    }
    run(args)
}

fn run(a: Args) -> R<()> {
    let idx = Arc::new(load_idx(&a.pack)?);
    let n = idx.len() as u64;
    let total: u64 = idx.iter().map(|e| e.1 as u64).sum();
    let mean = total / n;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let (transport, object): (Arc<dyn Transport>, Arc<str>) = match a.source.as_str() {
        "file" => {
            if a.evict {
                evict(&a.pack.join("images.pack"))?;
            } else {
                // Warm the page cache through a small buffer (no big allocation in our RSS).
                use std::io::Read as _;
                let mut f = std::fs::File::open(a.pack.join("images.pack"))?;
                let mut buf = vec![0u8; 1 << 20];
                while f.read(&mut buf)? > 0 {}
            }
            (Arc::new(FileTransport::new(&a.pack)), "images.pack".into())
        }
        "s3" => {
            if std::env::var("AWS_ACCESS_KEY_ID").is_err() {
                // SAFETY: single-threaded here (the runtime has no tasks yet).
                unsafe {
                    std::env::set_var("AWS_ACCESS_KEY_ID", "spike");
                    std::env::set_var("AWS_SECRET_ACCESS_KEY", "spikespike");
                }
            }
            let store = s3_store(Some("http://localhost:9000"), "bench", "us-east-1")?;
            let key: Arc<str> = format!(
                "images/{}.pack",
                a.pack.file_name().unwrap().to_string_lossy()
            )
            .into();
            let path = object_store::path::Path::from(key.as_ref());
            rt.block_on(async {
                use object_store::ObjectStoreExt;
                if store.head(&path).await.is_err() {
                    let body = std::fs::read(a.pack.join("images.pack"))?;
                    store.put(&path, body.into()).await?;
                    println!("uploaded {key}");
                }
                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
            (Arc::new(ObjectStoreTransport::new(store)), key)
        }
        s => return Err(format!("unknown --source {s}").into()),
    };
    let shuffle = if a.block_items > 0 {
        // Each batch = batch / block_items whole runs of adjacent images: one read per run.
        Shuffle {
            block: a.block_items,
            window: (a.batch as u64 / a.block_items).max(1),
        }
    } else if a.block_kb > 0 {
        Shuffle::for_reads(a.block_kb << 10, mean, a.window_blocks)
    } else {
        Shuffle::GLOBAL
    };
    let plan = Arc::new(Plan::new(
        PerSample(n),
        Repeats::once(n),
        PlanConfig {
            seed: 0,
            global_batch: a.batch as u64,
            shuffle,
            sampler: Sampler::Whole,
            aug_epoch_offset: 0,
            draws: Default::default(),
        },
    ));
    let cfg = Config {
        hedge: None,
        initial_limit: if a.source == "s3" { a.s3_limit } else { 16 },
        max_limit: 1024,
        coalesce_gap: Some(if a.block_kb > 0 || a.block_items > 0 {
            a.coalesce_kb << 10
        } else {
            0
        }),
        max_coalesced: 8 << 20,
        ..Default::default()
    };
    let sched = Scheduler::new(transport, Arena::heap(256 << 20), cfg);

    let ctx = CudaContext::new(0)?;
    ctx.bind_to_thread()?;
    let stream = ctx.new_stream()?;
    let kernel = crop_resize(&ctx)?;
    // Staging: worst case per image is a decoded crop of <= ~(2 * 224 + iMCU) per side at the chosen
    // scale, or the whole image when scaling is off; size from the data (max image) bounded above.
    // Per image: a scaled crop decode is <= ~(2 x 224 + iMCU) per side (~0.7 MB); unscaled, a crop
    // of a large image can be bigger (overflow is counted as a failure).
    let per_img = if a.scale { 1 << 20 } else { 3 << 20 };
    let staging_bytes = if a.staging_mb > 0 {
        a.staging_mb << 20
    } else {
        (a.batch * per_img).min(1 << 30)
    };
    let nstage = 3;
    let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(nstage);
    for _ in 0..nstage {
        free_tx.send(Arc::new(PinnedRegion::alloc(&ctx, staging_bytes)?))?;
    }
    let out_bytes = a.batch * 3 * (OUT * OUT) as usize;
    let nout = 3;
    let mut outs = Vec::new();
    let mut dstages = Vec::new();
    let mut descs_dev = Vec::new();
    let mut events = Vec::new();
    for _ in 0..nout {
        outs.push(stream.alloc_zeros::<u8>(out_bytes)?);
        dstages.push(stream.alloc_zeros::<u8>(staging_bytes)?);
        descs_dev.push(stream.alloc_zeros::<CropDesc>(a.batch)?);
        let mut e = std::ptr::null_mut();
        // SAFETY: valid out-pointer, context current.
        ck(unsafe {
            sys::cuEventCreate(&mut e, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        })?;
        events.push(e);
    }

    // Decode pool.
    let (job_tx, job_rx) = sync_channel::<Job>(a.batch * 2);
    let job_rx = Arc::new(Mutex::new(job_rx));
    let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(nstage);
    for _ in 0..a.threads {
        let (j, d) = (job_rx.clone(), done_tx.clone());
        let scale = a.scale;
        std::thread::spawn(move || decode_worker(j, d, 0x5EED, scale));
    }
    drop(done_tx);

    // IO + dispatch: read each batch's JPEGs (lookahead batches in flight), then hand items to the
    // decode pool with a free staging buffer.
    let steps = a.steps + 5; // + warm-up
    let (sched2, plan2, idx2, object2) = (sched.clone(), plan.clone(), idx.clone(), object.clone());
    let batch = a.batch;
    let lookahead = a.lookahead;
    let io = rt.spawn(async move {
        let reads = futures::stream::iter(0..steps)
            .map(|s| {
                let (sched, plan, idx, object) =
                    (sched2.clone(), plan2.clone(), idx2.clone(), object2.clone());
                async move {
                    let items = plan.global_batch(s);
                    let reqs: Vec<Read> = items
                        .iter()
                        .map(|it| {
                            let (off, len, _) = idx[it.unit as usize];
                            Read::new(object.clone(), off..off + len as u64)
                        })
                        .collect();
                    let bufs = sched.read_many(reqs).await;
                    (s, items, bufs)
                }
            })
            .buffered(lookahead);
        futures::pin_mut!(reads);
        while let Some((s, items, bufs)) = reads.next().await {
            let staging = tokio::task::block_in_place(|| free_rx.recv()).expect("staging pool");
            let b = Arc::new(Batch {
                step: s,
                staging,
                used: AtomicUsize::new(0),
                descs: Mutex::new(vec![
                    CropDesc {
                        width: 1,
                        height: 1,
                        w: 1.0,
                        h: 1.0,
                        ..Default::default()
                    };
                    batch
                ]),
                left: AtomicUsize::new(batch),
                fails: AtomicUsize::new(0),
            });
            for (slot, (it, buf)) in items.iter().zip(bufs).enumerate() {
                let jpeg = buf.expect("read failed");
                let job = Job {
                    batch: b.clone(),
                    slot,
                    jpeg,
                    position: it.position,
                };
                tokio::task::block_in_place(|| job_tx.send(job)).expect("decode pool");
            }
        }
    });

    // Upload + resize + consume, in step order.
    let mut pending: BTreeMap<u64, Arc<Batch>> = BTreeMap::new();
    let mut next = 0u64;
    let (mut waits, mut fails) = (Vec::new(), 0usize);
    let (mut t0, mut c0) = (Instant::now(), process_cpu_seconds());
    let mut t_wait = Instant::now();
    let mut check_done = false;
    let mut peak_used = 0usize;
    while next < steps {
        let b = match pending.remove(&next) {
            Some(b) => b,
            None => {
                let b = done_rx.recv()?;
                pending.insert(b.step, b);
                continue;
            }
        };
        let k = (next % nout as u64) as usize;
        let used = b.used.load(Relaxed);
        peak_used = peak_used.max(used);
        let descs = b.descs.lock().unwrap().clone();
        fails += b.fails.load(Relaxed);
        // H2D: descriptors + the used part of the staging buffer (pinned) into a device staging copy.
        // SAFETY: the staging region holds `used` initialised bytes and stays alive (Arc) until the
        // event below has completed (we synchronise on it before returning the buffer to the pool).
        let host = unsafe { std::slice::from_raw_parts(b.staging.as_ptr(), used.max(1)) };
        stream.memcpy_htod(host, &mut dstages[k].slice_mut(0..used.max(1)))?;
        stream.memcpy_htod(&descs, &mut descs_dev[k])?;
        let (dw, dh) = (OUT as i32, OUT as i32);
        let cfgl = LaunchConfig {
            grid_dim: (OUT.div_ceil(32), OUT.div_ceil(8), a.batch as u32),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = stream.launch_builder(&kernel);
        lb.arg(&dstages[k])
            .arg(&descs_dev[k])
            .arg(&mut outs[k])
            .arg(&dw)
            .arg(&dh);
        // SAFETY: arguments match crop_resize(staging, descs, out, dw, dh); descs index inside dstage;
        // outs[k] holds batch * 3 * dw * dh bytes; grid z = batch.
        unsafe { lb.launch(cfgl) }?;
        // SAFETY: event created above; recorded on our stream.
        ck(unsafe { sys::cuEventRecord(events[k], stream.cu_stream()) })?;
        // SAFETY: as above.
        ck(unsafe { sys::cuEventSynchronize(events[k]) })?;
        if a.check && !check_done && next == 3 {
            check(&outs[k], &stream, &b, &descs, &idx, &plan, &a)?;
            check_done = true;
        }
        let staging = b.staging.clone();
        drop(b);
        let _ = free_tx.send(staging); // the reader may have finished (its end of the pool closed)
        if a.step_ms > 0.0 {
            // Fixed-pace consumer (a training step of this length): measures the loader's cost at a
            // target rate rather than at its maximum.
            std::thread::sleep(std::time::Duration::from_secs_f64(a.step_ms / 1e3));
        }
        waits.push(t_wait.elapsed().as_secs_f64() * 1e3);
        t_wait = Instant::now();
        next += 1;
        if next == 5 {
            (t0, c0) = (Instant::now(), process_cpu_seconds());
            waits.clear();
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - c0;
    let imgs = (a.steps * a.batch as u64) as f64;
    waits.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let st = sched.stats();
    println!(
        "source={} evict={} threads={} block_kb={} block_items={} window={} scale={}  {:.0} img/s  {:.2} cpu-ms/img  cores {:.1}  batch ms p50 {:.1} p99 {:.1}  fails {}  reads {} ({:.0} KB avg)",
        a.source,
        a.evict,
        a.threads,
        a.block_kb,
        a.block_items,
        a.window_blocks,
        a.scale,
        imgs / wall,
        cpu / imgs * 1e3,
        cpu / wall,
        waits[waits.len() / 2],
        waits[waits.len() * 99 / 100],
        fails,
        st.requests,
        st.bytes as f64 / st.requests.max(1) as f64 / 1e3,
    );
    let status = std::fs::read_to_string("/proc/self/status")?;
    let kb = |k: &str| {
        status
            .lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    println!(
        "memory: peak RSS {:.2} GB (now {:.2} GB); pinned staging {} x {} MB, peak batch use {:.0} MB; IO arena 256 MB",
        kb("VmHWM:") / 1e6,
        kb("VmRSS:") / 1e6,
        nstage,
        staging_bytes >> 20,
        peak_used as f64 / 1e6
    );
    io.abort();
    std::process::exit(0);
}

/// Compare one batch with the CPU reference: same crops (re-derived from the same seeds), full
/// decode + fast_image_resize bilinear convolution; prints the PSNR.
fn check(
    out: &cudarc::driver::CudaSlice<u8>,
    stream: &Arc<cudarc::driver::CudaStream>,
    b: &Batch,
    descs: &[CropDesc],
    idx: &[(u64, u32, u32)],
    plan: &Plan<PerSample>,
    a: &Args,
) -> R<()> {
    use fast_image_resize::{
        FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
        images::{Image, ImageRef},
    };
    let gpu = stream.clone_dtoh(out)?;
    let pack = std::fs::read(a.pack.join("images.pack"))?;
    let mut dec = Decoder::new()?;
    let mut rs = Resizer::new();
    let (mut se, mut cnt) = (0f64, 0usize);
    let plane = (OUT * OUT) as usize;
    for (slot, it) in plan.global_batch(b.step).iter().enumerate().take(64) {
        let (off, len, _) = idx[it.unit as usize];
        let jpeg = &pack[off as usize..off as usize + len as usize];
        let mut rng = Rng(0x5EED ^ it.position.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let hd = dec.header(jpeg)?;
        let crop = random_resized_crop(hd.width, hd.height, (0.08, 1.0), (0.75, 4.0 / 3.0), || {
            rng.f()
        });
        let flip = rng.f() < 0.5;
        assert_eq!(flip as i32, descs[slot].flip);
        let mut full = Vec::new();
        let d = dec.decode_full(jpeg, &mut full)?;
        let src = ImageRef::new(d.width, d.height, &full, PixelType::U8x3)?;
        let mut dst = Image::new(OUT, OUT, PixelType::U8x3);
        rs.resize(
            &src,
            &mut dst,
            &ResizeOptions::new()
                .crop(crop.x, crop.y, crop.w, crop.h)
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
        )?;
        let cpu = dst.buffer();
        let base = slot * 3 * plane;
        let mut s = 0f64;
        for y in 0..OUT as usize {
            for x in 0..OUT as usize {
                let sx = if flip { OUT as usize - 1 - x } else { x };
                for c in 0..3 {
                    let g = gpu[base + c * plane + y * OUT as usize + x] as f64;
                    let r = cpu[(y * OUT as usize + sx) * 3 + c] as f64;
                    s += (g - r).powi(2);
                }
            }
        }
        se += s / (3 * plane) as f64;
        cnt += 1;
    }
    println!(
        "check: GPU batch vs CPU reference (full decode + bilinear convolution), {cnt} images: PSNR {:.1} dB",
        10.0 * (255f64.powi(2) / (se / cnt as f64)).log10()
    );
    Ok(())
}
