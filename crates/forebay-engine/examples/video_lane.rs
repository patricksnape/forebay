//! Drive the video lane: clips/s and frames/s for a dataset, plus sanity checks on the batches.
//!
//!   video_lane <dataset uri> [--manifest dir] [--endpoint http://localhost:9000] [--batch 8]
//!              [--frames 16] [--stride 2 | --fps 8] [--size 224] [--steps 30] [--sessions 1]
use forebay_engine::{Spacing, VideoConfig, VideoLane};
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
    cfg.sessions = num("--sessions", 1.0) as usize;
    cfg.lookahead = num("--lookahead", 32.0) as usize;
    let steps = num("--steps", 30.0) as u64;
    let t = Instant::now();
    let mut lane = VideoLane::new(cfg.clone())?;
    let mut first = None;
    let (mut clips, mut fails) = (0usize, 0usize);
    let mut t0 = Instant::now();
    let c0 = forebay_core::stats::process_cpu_seconds();
    for i in 0..steps + 3 {
        let b = lane.next_batch()?;
        b.frames.ready.synchronize()?;
        if first.is_none() {
            first = Some(t.elapsed());
        }
        if i == 2 {
            println!(
                "batch {} rows {:?} skipped {} replaced {:?} end_position {}",
                b.step, b.rows, b.skipped, b.replaced, b.end_position
            );
            // Sanity: copy the batch back, check frames are non-trivial and change over time.
            let n = b.frames.bytes();
            let mut host = vec![0u8; n];
            // SAFETY: the tensor holds n bytes and is ready (synchronised above).
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), b.frames.ptr(), n)
            };
            assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS);
            let fb = 3 * (s * s) as usize;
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
                b.frames.shape,
                mean(0),
                mean(1),
                mean(cfg.frames as usize - 1),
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
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let cpu = forebay_core::stats::process_cpu_seconds() - c0;
    println!(
        "{clips} clips x {} frames: {:.1} clips/s, {:.0} frames/s, {:.1} ms/clip; first batch {:.2}s; failures {fails}; cpu {:.1} cores",
        cfg.frames,
        clips as f64 / dt,
        (clips * cfg.frames as usize) as f64 / dt,
        dt * 1e3 / clips as f64,
        first.unwrap().as_secs_f64(),
        cpu / dt
    );
    println!("scheduler: {}", lane.scheduler().stats());
    Ok(())
}
