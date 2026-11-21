//! Per-clip decode cost: feed only the bytes a clip needs (keyframe at/before clip start .. last
//! packet of the clip), flush, count frames. One decoder is reused across clips.
//!
//!   decode_clips <file.h264> <pkts.csv: size,pos,flags> --fps 24 --clip-frames 24 --n 500
//!                [--aligned] [--seed 0]
//! Assumes no B-frames (decode order == display order), true for the NVENC test variants.
use forebay_cuda::{Codec, Decoder, DecoderConfig};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let clip: usize = opt("--clip-frames")
        .map(|s| s.parse().unwrap())
        .unwrap_or(24);
    let n: usize = opt("--n").map(|s| s.parse().unwrap()).unwrap_or(500);
    let aligned = a.iter().any(|x| x == "--aligned");
    let mut seed: u64 =
        opt("--seed").map(|s| s.parse().unwrap()).unwrap_or(0) ^ 0x9E37_79B9_7F4A_7C15;
    let data = std::fs::read(&a[1])?;
    let pkts: Vec<(u64, u64, bool)> = std::fs::read_to_string(&a[2])?
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (
                f[1].parse().unwrap(),
                f[0].parse().unwrap(),
                f[2].starts_with('K'),
            )
        })
        .collect();
    let keys: Vec<usize> = (0..pkts.len()).filter(|&i| pkts[i].2).collect();
    let mut rng = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let threads: usize = opt("--threads").map(|s| s.parse().unwrap()).unwrap_or(1);
    let ctx = cudarc::driver::CudaContext::new(0)?;
    let mut plan = Vec::with_capacity(n);
    for _ in 0..n {
        let start = if aligned {
            let eligible: Vec<usize> = keys
                .iter()
                .copied()
                .filter(|&k| k + clip <= pkts.len())
                .collect();
            eligible[rng() as usize % eligible.len()]
        } else {
            rng() as usize % (pkts.len() - clip)
        };
        plan.push(start);
    }
    let barrier = std::sync::Barrier::new(threads + 1);
    let t_all = std::cell::Cell::new(Instant::now());
    let results: Vec<(u64, u64, u64, Vec<f64>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = plan
            .chunks(n.div_ceil(threads))
            .map(|part| {
                let (ctx, data, pkts, keys, barrier) = (ctx.clone(), &data, &pkts, &keys, &barrier);
                sc.spawn(move || worker(ctx, data, pkts, keys, part, clip, barrier).unwrap())
            })
            .collect();
        barrier.wait();
        t_all.set(Instant::now());
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let dt = t_all.get().elapsed().as_secs_f64();
    let (frames_out, bytes, used) = results
        .iter()
        .fold((0, 0, 0), |a, r| (a.0 + r.0, a.1 + r.1, a.2 + r.2));
    let mut lat: Vec<f64> = results.into_iter().flat_map(|r| r.3).collect();
    report(
        &a[1], aligned, threads, n, clip, dt, frames_out, bytes, used, &mut lat,
    );
    Ok(())
}

type Res = Result<(u64, u64, u64, Vec<f64>), Box<dyn std::error::Error + Send + Sync>>;

fn worker(
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    data: &[u8],
    pkts: &[(u64, u64, bool)],
    keys: &[usize],
    plan: &[usize],
    clip: usize,
    barrier: &std::sync::Barrier,
) -> Res {
    let n = plan.len();
    let mut dec = Decoder::new(ctx, Codec::H264, DecoderConfig::default())?;
    // Warm up: decode the first GOP so decoder creation is not timed.
    let warm_end = keys
        .get(1)
        .map(|&k| pkts[k].0 as usize)
        .unwrap_or(data.len());
    dec.feed(&data[..warm_end], None)?;
    dec.finish()?;
    while let Some(f) = dec.next_frame() {
        dec.recycle(f);
    }
    let (mut frames_out, mut bytes, mut used) = (0u64, 0u64, 0u64);
    let mut lat = Vec::with_capacity(n);
    barrier.wait();
    for &start in plan {
        let key = *keys.iter().rev().find(|&&k| k <= start).unwrap();
        let last = start + clip - 1;
        let (lo, hi) = (pkts[key].0 as usize, (pkts[last].0 + pkts[last].1) as usize);
        let t = Instant::now();
        dec.feed(&data[lo..hi], None)?;
        dec.finish()?;
        let mut got = 0;
        while let Some(f) = dec.next_frame() {
            got += 1;
            dec.recycle(f);
        }
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(got, last - key + 1, "frames out != frames fed");
        frames_out += got as u64;
        bytes += (hi - lo) as u64;
        used += clip as u64;
    }
    Ok((frames_out, bytes, used, lat))
}

#[allow(clippy::too_many_arguments)]
fn report(
    path: &str,
    aligned: bool,
    threads: usize,
    n: usize,
    clip: usize,
    dt: f64,
    frames_out: u64,
    bytes: u64,
    used: u64,
    lat: &mut [f64],
) {
    lat.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!(
        "{:14} {:8} T={threads} clips={n} clip={clip}f: {:.2} ms/clip wall (latency p50 {:.2}, p95 {:.2}), {:.0} clips/s, decoded/used {:.2}, {:.0} KiB/clip, {:.3} ms/decoded frame",
        path.rsplit('/').next().unwrap(),
        if aligned { "aligned" } else { "random" },
        dt * 1e3 / n as f64,
        lat[n / 2],
        lat[n * 95 / 100],
        n as f64 / dt,
        frames_out as f64 / used as f64,
        bytes as f64 / n as f64 / 1024.0,
        dt * 1e3 / frames_out as f64
    );
}
