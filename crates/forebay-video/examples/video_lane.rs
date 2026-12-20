//! Drive the video lane: clips/s and frames/s for a dataset, plus sanity checks on the batches.
//!
//!   video_lane <dataset uri> [--manifest dir] [--endpoint http://localhost:9000] [--batch 8]
//!              [--frames 16] [--stride 2 | --fps 8] [--size 224] [--steps 30] [--sessions 1]
//!              [--folder] [--align keyframe] [--segments LEN] [--short skip] [--buckets F:H:W,F:H:W]
//!              [--no-index-cache] [--cpu N (libavcodec workers; --sessions 0 = CPU only)] [--dump FILE]
use forebay_plan::Align;
use forebay_video::video::{Crops, Short, SourceKind, Spacing, VideoConfig, VideoLane, VideoUnits};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let num = |k: &str, d: f64| opt(k).map_or(d, |v| v.parse().unwrap());
    let mut cfg = VideoConfig::new(
        &a[1],
        num("--batch", 8.0) as usize,
        num("--frames", 16.0) as u32,
    );
    cfg.manifest = opt("--manifest").map(Into::into);
    cfg.endpoint = opt("--endpoint");
    cfg.spacing = match opt("--fps") {
        Some(f) => Spacing::Fps(f.parse()?),
        None => Spacing::Stride(num("--stride", 1.0) as u32),
    };
    let s = num("--size", 224.0) as u32;
    cfg.size = (s, s);
    cfg.sessions = num("--sessions", 3.0) as usize;
    cfg.cpu_decoders = num("--cpu", 0.0) as usize;
    if let Some(b) = opt("--crop") {
        // Same box [x0, y0, x1, y1] for every video (test hook).
        let v: Vec<f32> = b.split(',').map(|x| x.parse().unwrap()).collect();
        cfg.crops = Some(Crops::PerVideo(vec![[v[0], v[1], v[2], v[3]]; 100_000]));
    }
    cfg.lookahead = num("--lookahead", 32.0) as usize;
    if a.iter().any(|x| x == "--folder") {
        cfg.source = SourceKind::Folder;
    }
    cfg.index_cache = !a.iter().any(|x| x == "--no-index-cache");
    if opt("--align").as_deref() == Some("keyframe") {
        cfg.align = Align::Keyframe;
    }
    if opt("--short").as_deref() == Some("skip") {
        cfg.short = Short::Skip;
    }
    if let Some(l) = opt("--segments") {
        let len: f64 = l.parse()?;
        cfg.units = VideoUnits::Segments {
            len,
            stride: len,
            min_tail: len / 2.0,
        };
    }
    if let Some(bs) = opt("--buckets") {
        cfg.buckets = bs
            .split(',')
            .map(|t| {
                let v: Vec<u32> = t.split(':').map(|x| x.parse().unwrap()).collect();
                (v[0], v[1], v[2])
            })
            .collect();
    }
    let steps = num("--steps", 30.0) as u64;
    let t = Instant::now();
    let mut lane = VideoLane::new(cfg.clone())?;
    let mut first = None;
    let (mut clips, mut fails, mut frames_out) = (0usize, 0usize, 0usize);
    let mut t0 = Instant::now();
    let c0 = forebay_core::stats::process_cpu_seconds();
    for i in 0..steps + 3 {
        let b = lane.next_batch()?;
        let forebay_runtime::device::BatchTensor::Cuda(frames) = &b.frames else {
            return Err("this example runs the engine on a CUDA device".into());
        };
        frames.ready.synchronize()?;
        if first.is_none() {
            first = Some(t.elapsed());
        }
        if i == 2 {
            println!(
                "batch {} rows {:?} skipped {} replaced {:?} end_position {}",
                b.step, b.rows, b.skipped, b.replaced, b.end_position
            );
            // Sanity: copy the batch back, check frames are non-trivial and change over time.
            let n = frames.bytes();
            let mut host = vec![0u8; n];
            // SAFETY: the tensor holds n bytes and is ready (synchronised above).
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), frames.ptr(), n)
            };
            assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS);
            if let Some(p) = opt("--dump") {
                std::fs::write(p, &host)?;
            }
            let (_, bh, bw) = b.shape;
            let fb = 3 * (bh * bw) as usize;
            let mean = |k: usize| {
                host[k * fb..(k + 1) * fb]
                    .iter()
                    .map(|&v| v as f64)
                    .sum::<f64>()
                    / fb as f64
            };
            let diff = |k: usize| {
                host[k * fb..(k + 1) * fb]
                    .iter()
                    .zip(&host[(k + 1) * fb..(k + 2) * fb])
                    .map(|(x, y)| (*x as f64 - *y as f64).abs())
                    .sum::<f64>()
                    / fb as f64
            };
            println!(
                "batch {} shape {:?}: clip0 frame means {:.1} {:.1} {:.1}; mean |frame diff| {:.2}; starts {:?}; rows {:?}",
                b.step,
                frames.shape,
                mean(0),
                mean(1),
                mean(b.shape.0 as usize - 1),
                diff(0),
                &b.starts[..b.starts.len().min(4)],
                &b.rows[..b.rows.len().min(4)]
            );
        }
        if i == 3 {
            t0 = Instant::now();
        }
        if i >= 3 {
            clips += cfg.batch;
            fails += b.failures;
            frames_out += cfg.batch * b.shape.0 as usize;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let cpu = forebay_core::stats::process_cpu_seconds() - c0;
    println!(
        "{clips} clips: {:.1} clips/s, {:.0} frames/s, {:.1} ms/clip; first batch {:.2}s; failures {fails}; cpu {:.1} cores",
        clips as f64 / dt,
        frames_out as f64 / dt,
        dt * 1e3 / clips as f64,
        first.unwrap().as_secs_f64(),
        cpu / dt
    );
    println!("scheduler: {}", lane.scheduler().stats());
    println!("facts: {:?}", {
        let f = lane.facts();
        (
            f.source,
            f.videos,
            f.units,
            f.objects,
            &f.shapes,
            &f.bucket_videos,
        )
    });
    println!("counters: {:?}", lane.counters());
    Ok(())
}
