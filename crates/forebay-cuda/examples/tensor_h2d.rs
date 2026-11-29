//! PCIe/DRAM-bound workload (M3 acceptance): pre-decoded uint8 tensors from the page cache (or S3)
//! -> read scheduler -> pinned arena -> cuMemcpyHtoDAsync on several streams -> GPU.
//!
//!   tensor_h2d [--dir ~/.cache/claude-scratch/m3] [--tensor-mb 8] [--count 256] [--secs 8]
//!              [--streams 2] [--depth 2] [--inflight 3] [--arena-mb 6] [--chunk-mb 1]
//!
//! Why small: the page-cache path costs one kernel copy (DRAM read + write) and the DMA read, ~3 B of
//! DRAM traffic per byte; this box's DRAM moves ~27 GB/s (memcpy 13.6 GB/s), so whole-tensor staging
//! through a large arena tops out near 6.4 GB/s (48% of PCIe). Reading 1 MiB chunks into a ~6 MiB
//! arena that is reused at once keeps the staged bytes in L3, the DMA reads them from cache, and the
//! path reaches 89-97% of pinned H2D. Each chunk is copied to its slice of the device tensor as it
//! lands.
//!              [--mode calib,pinned,pageable,noh2d,mmap,s3] [--s3-count 64]
//!              [--stream] [--tensor-par 1] [--crt] [--crt-part-mb 8] [--limit N]
//!
//! `--crt` (feature `crt`): `s3` mode through the CRT client (zero-copy, streaming); CRT parts of
//! `--crt-part-mb`. With `--stream`, parts equal to `--chunk-mb` are handed over as chunks without a
//! copy; other sizes are copied into chunks.
//! `--limit`: the scheduler's initial concurrency limit (default `--inflight`, times `--tensor-par`
//! when streaming, so every stream's requests can be admitted).
//! `--stream`: read each whole tensor with `Scheduler::read_stream` (chunk = `--chunk-mb`, window =
//! `--inflight`, `--tensor-par` tensors streaming at once) instead of issuing the chunk reads here.
//! With per-L3 arena hot lists the arena no longer has to be tiny to stay cache-resident: streaming
//! into a 512 MiB pinned arena reaches 97-98% of pinned H2D (notes results-m3/tensor-stream.txt). An
//! arena smaller than what the consumer holds plus the reads in flight (~9 MiB here) serialises
//! the reads (~9 GB/s).
//!
//! Modes: `calib` pinned H2D peak (same process); `pinned` the real path; `pageable` the same with a
//! pageable arena (driver staging copy); `noh2d` host side only; `mmap` the file mapped and
//! registered read-only, H2D straight from the page cache (no host copy at all); `s3` tensors as
//! objects on the local rustfs (server-capped, reported separately).
use cudarc::driver::{CudaContext, sys};
use forebay_core::stats::process_cpu_seconds;
use forebay_core::{Arena, Buf};
use forebay_cuda::pinned::pinned_arena;
use forebay_io::sim::fill_expected;
use forebay_io::{
    Config, FileTransport, ObjectStoreTransport, Read, Scheduler, StreamOpts, Transport, s3_store,
};
use futures::StreamExt;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn ck(r: sys::CUresult) -> R<()> {
    r.result().map_err(|e| e.into())
}

struct Gpu {
    streams: Vec<sys::CUstream>,
    slots: Vec<sys::CUdeviceptr>,
    events: Vec<sys::CUevent>,
    tensor: usize,
}

impl Gpu {
    /// `slots` device tensors of `tensor` bytes; `events` completion events (one per op in flight).
    fn new(
        ctx: &Arc<CudaContext>,
        streams: usize,
        slots: usize,
        events: usize,
        tensor: usize,
    ) -> R<Gpu> {
        ctx.bind_to_thread()?;
        let mut g = Gpu {
            streams: Vec::new(),
            slots: Vec::new(),
            events: Vec::new(),
            tensor,
        };
        for _ in 0..streams {
            let mut s = std::ptr::null_mut();
            // SAFETY: valid out-pointer, context current.
            ck(unsafe {
                sys::cuStreamCreate(&mut s, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32)
            })?;
            g.streams.push(s);
        }
        for _ in 0..slots {
            let mut d = 0;
            // SAFETY: as above.
            ck(unsafe { sys::cuMemAlloc_v2(&mut d, tensor) })?;
            g.slots.push(d);
        }
        for _ in 0..events {
            let mut e = std::ptr::null_mut();
            // SAFETY: as above.
            ck(unsafe {
                sys::cuEventCreate(&mut e, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
            })?;
            g.events.push(e);
        }
        Ok(g)
    }

    /// Op `i`: copy host memory into slot `slot` at byte `off`, on stream `i % streams`, and record
    /// event `i % events`.
    fn h2d(&self, i: usize, slot: usize, off: usize, src: *const u8, len: usize) -> R<()> {
        let s = self.streams[i % self.streams.len()];
        assert!(off + len <= self.tensor);
        // SAFETY: src is valid for len bytes until the event completes (caller keeps it alive);
        // the slot holds `tensor` >= off + len bytes.
        unsafe {
            ck(sys::cuMemcpyHtoDAsync_v2(
                self.slots[slot % self.slots.len()] + off as u64,
                src as *const _,
                len,
                s,
            ))?;
            ck(sys::cuEventRecord(self.events[i % self.events.len()], s))?;
        }
        Ok(())
    }

    fn wait(&self, i: usize) -> R<()> {
        // SAFETY: event created in new().
        ck(unsafe { sys::cuEventSynchronize(self.events[i % self.events.len()]) })
    }

    fn read_slot(&self, i: usize) -> R<Vec<u8>> {
        let mut v = vec![0u8; self.tensor];
        // SAFETY: slot has `tensor` bytes; synchronous copy into a host vec of that size.
        ck(unsafe {
            sys::cuMemcpyDtoH_v2(
                v.as_mut_ptr() as *mut _,
                self.slots[i % self.slots.len()],
                self.tensor,
            )
        })?;
        Ok(v)
    }
}

struct Outcome {
    gbps: f64,
    cpu_cores: f64,
    verified: usize,
    note: String,
}

/// Pinned H2D peak: one 256 MiB pinned buffer, best of 5, on 1 and on `streams` streams.
fn calibrate(ctx: &Arc<CudaContext>, streams: usize) -> R<Vec<(usize, f64)>> {
    let n = 256usize << 20;
    let arena = pinned_arena(ctx, n)?;
    let mut src = arena.alloc_blocking(n)?;
    src.fill(7);
    let g = Gpu::new(ctx, streams.max(1), 1, 1, n)?;
    let mut out = Vec::new();
    for s in [1, streams] {
        let mut best = 0f64;
        for _ in 0..5 {
            let t = Instant::now();
            let chunk = n / s;
            for (k, &st) in g.streams.iter().enumerate().take(s) {
                // SAFETY: inside src; slots[0] is n bytes.
                unsafe {
                    ck(sys::cuMemcpyHtoDAsync_v2(
                        g.slots[0] + (k * chunk) as u64,
                        src.as_ptr().add(k * chunk) as *const _,
                        chunk,
                        st,
                    ))?;
                }
            }
            for &st in g.streams.iter().take(s) {
                // SAFETY: valid stream.
                ck(unsafe { sys::cuStreamSynchronize(st) })?;
            }
            best = best.max(n as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        out.push((s, best));
    }
    Ok(out)
}

/// Reader (scheduler on a tokio runtime) -> channel -> GPU thread issuing H2D copies.
#[allow(clippy::too_many_arguments)]
fn run_sched(
    ctx: &Arc<CudaContext>,
    rt: &tokio::runtime::Runtime,
    transport: Arc<dyn Transport>,
    arena: Arena,
    objects: Vec<(Arc<str>, u64)>,
    tensor: usize,
    a: &Args,
    h2d: bool,
) -> R<Outcome> {
    let cfg = Config {
        hedge: None,
        initial_limit: a.limit,
        ..Default::default()
    };
    let sched = Scheduler::new(transport, arena, cfg);
    // Each tensor is fetched as `chunk`-sized reads, each copied to its slice of the device tensor
    // as soon as it lands (small reads keep the staging bytes cache-resident).
    let chunk = a.chunk.unwrap_or(tensor).min(tensor);
    assert_eq!(tensor % chunk, 0, "--chunk-mb must divide the tensor size");
    let nchunks = tensor / chunk;
    // (tensor seq, tensor id, chunk index, bytes)
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(usize, usize, usize, Buf)>(a.inflight);
    let secs = a.secs;
    let inflight = a.inflight;
    let (stream, tensor_par) = (a.stream, a.tensor_par);
    let reader = {
        let sched = sched.clone();
        let objects = objects.clone();
        rt.spawn(async move {
            let mut seed = 0x9e37_79b9u64;
            let deadline = Instant::now() + Duration::from_secs_f64(secs);
            let nobj = objects.len();
            let tensors = (0usize..).map_while(move |k| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (Instant::now() < deadline).then_some((k, seed as usize % nobj))
            });
            if stream {
                // The library cuts each tensor into chunks and bounds what is in flight.
                let mut s = futures::stream::iter(tensors)
                    .map(|(k, id)| {
                        let off = objects[id].1;
                        let o = StreamOpts {
                            chunk,
                            window: inflight,
                            ordered: false,
                        };
                        sched
                            .read_stream(
                                Read::new(objects[id].0.clone(), off..off + tensor as u64),
                                o,
                            )
                            .map(move |c| {
                                let c = c.expect("read");
                                (k, id, (c.offset - off) as usize / chunk, c.buf)
                            })
                    })
                    .flatten_unordered(tensor_par);
                while let Some(x) = s.next().await {
                    if tx.send(x).await.is_err() {
                        break;
                    }
                }
                return;
            }
            let ops = tensors.flat_map(move |(k, id)| (0..nchunks).map(move |c| (k, id, c)));
            let mut s = futures::stream::iter(ops)
                .map(|(k, id, c)| {
                    let sched = sched.clone();
                    let (o, off) = objects[id].clone();
                    let start = off + (c * chunk) as u64;
                    async move {
                        let b = sched
                            .read(Read::new(o, start..start + chunk as u64))
                            .await
                            .expect("read");
                        (k, id, c, b)
                    }
                })
                .buffer_unordered(inflight);
            while let Some(x) = s.next().await {
                if tx.send(x).await.is_err() {
                    break;
                }
            }
        })
    };
    // Enough device slots that a slot is never reused while its previous tensor is in flight.
    let nslots = a.depth / nchunks + inflight / nchunks + 4 + a.tensor_par;
    let g = Gpu::new(ctx, a.streams, nslots, a.depth + 1, tensor)?;
    let mut pending: VecDeque<(usize, Buf)> = VecDeque::new();
    let mut last_in_slot = vec![usize::MAX; nslots];
    let (mut bytes, mut i) = (0u64, 0usize);
    let mut t0 = None;
    let mut cpu0 = 0.0;
    let warm = 32 * nchunks;
    let mut warm_bytes = 0u64;
    while let Some((k, id, c, buf)) = rx.blocking_recv() {
        if i == warm {
            t0 = Some(Instant::now());
            cpu0 = process_cpu_seconds();
            warm_bytes = bytes;
        }
        if h2d {
            g.h2d(i, k % nslots, c * chunk, buf.as_ptr(), buf.len())?;
            last_in_slot[k % nslots] = id;
            pending.push_back((i, buf));
            while pending.len() > a.depth {
                let (j, b) = pending.pop_front().unwrap();
                g.wait(j)?;
                bytes += b.len() as u64;
            }
        } else {
            bytes += buf.len() as u64;
        }
        i += 1;
    }
    for (j, b) in pending.drain(..) {
        g.wait(j)?;
        bytes += b.len() as u64;
    }
    rt.block_on(reader)?;
    let t0 = t0.ok_or("run too short")?;
    let dt = t0.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu0;
    // Verify what the GPU holds in each slot against the generator.
    let mut verified = 0;
    if h2d {
        for (slot, &id) in last_in_slot.iter().enumerate() {
            if id == usize::MAX {
                continue;
            }
            let got = g.read_slot(slot)?;
            let (o, off) = &objects[id];
            let mut want = vec![0u8; tensor];
            fill_expected(o, *off, &mut want);
            if got != want {
                return Err(format!("slot {slot}: tensor {id} mismatch").into());
            }
            verified += 1;
        }
    }
    let st = sched.stats();
    Ok(Outcome {
        gbps: (bytes - warm_bytes) as f64 / dt / 1e9,
        cpu_cores: cpu / dt,
        verified,
        note: format!(
            "limit {:.0}, read p50 {:.1} ms, arena waits {}",
            st.limit,
            st.latency_p50.as_secs_f64() * 1e3,
            sched.arena().stats().waits
        ),
    })
}

/// File mapped and registered read-only: H2D straight from page-cache pages (Linux).
#[cfg(not(target_os = "linux"))]
fn run_mmap(_: &Arc<CudaContext>, _: &std::path::Path, _: usize, _: usize, _: &Args) -> R<Outcome> {
    Err("--mode mmap: Linux only".into())
}

/// File mapped and registered read-only: H2D straight from page-cache pages.
#[cfg(target_os = "linux")]
fn run_mmap(
    ctx: &Arc<CudaContext>,
    path: &std::path::Path,
    tensor: usize,
    count: usize,
    a: &Args,
) -> R<Outcome> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path)?;
    let len = tensor * count;
    // SAFETY: read-only shared mapping of a file we do not modify while mapped.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED | libc::MAP_POPULATE,
            f.as_raw_fd(),
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err("mmap failed".into());
    }
    ctx.bind_to_thread()?;
    // SAFETY: mapping valid for len bytes until munmap below.
    let reg = unsafe {
        sys::cuMemHostRegister_v2(
            p,
            len,
            sys::CU_MEMHOSTREGISTER_READ_ONLY | sys::CU_MEMHOSTREGISTER_PORTABLE,
        )
    };
    let out = if let Err(e) = reg.result() {
        Err(format!("cuMemHostRegister(READ_ONLY) on file mapping: {e:?}").into())
    } else {
        let g = Gpu::new(ctx, a.streams, a.depth + 1, a.depth + 1, tensor)?;
        let base = p as *const u8;
        let mut seed = 0x9e37_79b9u64;
        let cpu0 = process_cpu_seconds();
        let t0 = Instant::now();
        let (mut i, mut bytes) = (0usize, 0u64);
        let mut last = vec![usize::MAX; g.slots.len()];
        while t0.elapsed().as_secs_f64() < a.secs {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let id = seed as usize % count;
            if i >= a.depth {
                g.wait(i - a.depth)?;
                bytes += tensor as u64;
            }
            // SAFETY: id < count, so the tensor lies inside the registered mapping.
            let src = unsafe { base.add(id * tensor) };
            g.h2d(i, i % g.slots.len(), 0, src, tensor)?;
            last[i % g.slots.len()] = id;
            i += 1;
        }
        for j in i.saturating_sub(a.depth)..i {
            g.wait(j)?;
            bytes += tensor as u64;
        }
        let dt = t0.elapsed().as_secs_f64();
        let cpu = process_cpu_seconds() - cpu0;
        let mut verified = 0;
        for (slot, &id) in last.iter().enumerate() {
            if id == usize::MAX {
                continue;
            }
            let mut want = vec![0u8; tensor];
            fill_expected("tensors.bin", (id * tensor) as u64, &mut want);
            if g.read_slot(slot)? != want {
                return Err(format!("mmap slot {slot} mismatch").into());
            }
            verified += 1;
        }
        // SAFETY: registered above.
        unsafe { sys::cuMemHostUnregister(p) };
        Ok(Outcome {
            gbps: bytes as f64 / dt / 1e9,
            cpu_cores: cpu / dt,
            verified,
            note: "no host copy".into(),
        })
    };
    // SAFETY: mapped above with this length.
    unsafe { libc::munmap(p, len) };
    out
}

type Report = Box<dyn Fn() -> String>;

#[cfg(feature = "crt")]
fn crt(part_mb: f64) -> R<(Arc<dyn Transport>, Report)> {
    use std::sync::atomic::Ordering::Relaxed;
    let part = (part_mb * (1 << 20) as f64) as usize;
    let t =
        forebay_io::CrtTransport::for_endpoint("http://localhost:9000", "us-east-1", "bench", part)
            .map_err(|e| e.to_string())?;
    let st = t.stats();
    let report: Report = Box::new(move || {
        format!(
            "; crt part {part_mb} MiB: {:.0} MB in place, {:.0} MB copied, {} heap reservations, {} unreturned",
            st.zero_copy_bytes.load(Relaxed) as f64 / 1e6,
            st.copied_bytes.load(Relaxed) as f64 / 1e6,
            st.heap_reservations.load(Relaxed),
            st.unreturned.load(Relaxed)
        )
    });
    Ok((Arc::new(t), report))
}

#[cfg(not(feature = "crt"))]
fn crt(_: f64) -> R<(Arc<dyn Transport>, Report)> {
    Err("built without the `crt` feature".into())
}

struct Args {
    chunk: Option<usize>,
    secs: f64,
    streams: usize,
    depth: usize,
    inflight: usize,
    stream: bool,
    tensor_par: usize,
    limit: usize,
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let num = |k: &str, d: f64| opt(k).map_or(d, |v| v.parse().unwrap());
    let home = std::env::var("HOME")?;
    let dir = std::path::PathBuf::from(
        opt("--dir").unwrap_or(format!("{home}/.cache/claude-scratch/m3")),
    );
    let tensor = (num("--tensor-mb", 8.0) * (1 << 20) as f64) as usize;
    let count = num("--count", 256.0) as usize;
    let args = Args {
        // Default 1 MiB chunks: staging stays cache-resident (see module docs).
        chunk: Some((num("--chunk-mb", 1.0) * (1 << 20) as f64) as usize),
        secs: num("--secs", 8.0),
        streams: num("--streams", 2.0) as usize,
        depth: num("--depth", 2.0) as usize,
        inflight: num("--inflight", 3.0) as usize,
        stream: a.iter().any(|x| x == "--stream"),
        tensor_par: num("--tensor-par", 1.0) as usize,
        limit: 0,
    };
    let args = Args {
        limit: opt("--limit").map_or(
            args.inflight * if args.stream { args.tensor_par } else { 1 },
            |v| v.parse().unwrap(),
        ),
        ..args
    };
    let arena_bytes = (num("--arena-mb", 6.0) as usize) << 20;
    let modes = opt("--mode").unwrap_or("calib,pinned,pageable,noh2d,mmap".into());
    let ctx = CudaContext::new(0)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .max_blocking_threads(64)
        .enable_all()
        .build()?;

    // Data file: count x tensor bytes of generator output (verifiable anywhere).
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("tensors.bin");
    if std::fs::metadata(&path).map(|m| m.len()).ok() != Some((tensor * count) as u64) {
        println!(
            "writing {} ({} x {} MiB)...",
            path.display(),
            count,
            tensor >> 20
        );
        use std::io::Write;
        let mut f = std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(&path)?);
        let mut chunk = vec![0u8; 16 << 20];
        let total = (tensor * count) as u64;
        let mut off = 0u64;
        while off < total {
            let n = chunk.len().min((total - off) as usize);
            fill_expected("tensors.bin", off, &mut chunk[..n]);
            f.write_all(&chunk[..n])?;
            off += n as u64;
        }
        f.flush()?;
    }
    // Warm the page cache (and measure a plain sequential read for reference).
    {
        use std::io::Read as _;
        let t = Instant::now();
        let mut f = std::fs::File::open(&path)?;
        let mut v = vec![0u8; 16 << 20];
        let mut n = 0usize;
        loop {
            let k = f.read(&mut v)?;
            if k == 0 {
                break;
            }
            n += k;
        }
        println!(
            "page cache warm read: {:.2} GB/s (1 thread, {} MiB)",
            n as f64 / t.elapsed().as_secs_f64() / 1e9,
            n >> 20
        );
    }
    let file_objects: Vec<(Arc<str>, u64)> = (0..count)
        .map(|i| (Arc::<str>::from("tensors.bin"), (i * tensor) as u64))
        .collect();
    let mut peak = None;
    for mode in modes.split(',') {
        let r = match mode {
            "calib" => {
                for (s, g) in calibrate(&ctx, args.streams)? {
                    println!("calib   pinned H2D, 256 MiB on {s} stream(s): {g:.2} GB/s");
                    peak = Some(peak.unwrap_or(0f64).max(g));
                }
                continue;
            }
            "pinned" | "noh2d" => run_sched(
                &ctx,
                &rt,
                Arc::new(FileTransport::new(&dir)),
                pinned_arena(&ctx, arena_bytes)?,
                file_objects.clone(),
                tensor,
                &args,
                mode == "pinned",
            )?,
            "pageable" => run_sched(
                &ctx,
                &rt,
                Arc::new(FileTransport::new(&dir)),
                Arena::heap(arena_bytes),
                file_objects.clone(),
                tensor,
                &args,
                true,
            )?,
            "mmap" => match run_mmap(&ctx, &path, tensor, count, &args) {
                Ok(o) => o,
                Err(e) => {
                    println!("mmap    unavailable: {e}");
                    continue;
                }
            },
            "s3" => {
                let n = num("--s3-count", 64.0) as usize;
                let store = rt.block_on(async {
                    std::env::var("AWS_ACCESS_KEY_ID").is_err().then(|| {
                        // SAFETY: no other threads read the environment concurrently here.
                        unsafe {
                            std::env::set_var("AWS_ACCESS_KEY_ID", "spike");
                            std::env::set_var("AWS_SECRET_ACCESS_KEY", "spikespike");
                        }
                    });
                    s3_store(Some("http://localhost:9000"), "bench", "us-east-1")
                })?;
                if a.iter().any(|x| x == "--upload") {
                    use object_store::{ObjectStoreExt, PutPayload, path::Path};
                    let mut v = vec![0u8; tensor];
                    for i in 0..n {
                        let name = format!("tensors/{i:04}");
                        fill_expected(&name, 0, &mut v);
                        rt.block_on(store.put(&Path::from(name), PutPayload::from(v.clone())))?;
                    }
                    println!("uploaded {n} tensors");
                }
                let objs = (0..n)
                    .map(|i| (Arc::<str>::from(format!("tensors/{i:04}")), 0u64))
                    .collect();
                let _guard = rt.enter();
                let (transport, report): (Arc<dyn Transport>, Box<dyn Fn() -> String>) =
                    if a.iter().any(|x| x == "--crt") {
                        crt(num("--crt-part-mb", 8.0))?
                    } else {
                        (
                            Arc::new(ObjectStoreTransport::new(store)),
                            Box::new(String::new),
                        )
                    };
                let mut o = run_sched(
                    &ctx,
                    &rt,
                    transport,
                    pinned_arena(&ctx, arena_bytes)?,
                    objs,
                    tensor,
                    &args,
                    true,
                )?;
                o.note += &report();
                o
            }
            m => return Err(format!("unknown mode {m}").into()),
        };
        let vs = peak.map_or(String::new(), |p| {
            format!(" = {:.0}% of pinned peak", 100.0 * r.gbps / p)
        });
        println!(
            "{mode:<8} {:.2} GB/s{vs}; {:.2} CPU cores ({:.2} core-s/GB); verified {} tensors on GPU; {}",
            r.gbps,
            r.cpu_cores,
            r.cpu_cores / r.gbps.max(1e-9),
            r.verified,
            r.note
        );
    }
    Ok(())
}
