//! Batched nvJPEG throughput (the GPU's hardware JPEG engine where there is one, else GPU-hybrid): is the
//! engine limited per image or per pixel? Decodes every JPEG in DIR (tiles of k x k cells, all the same
//! size) in batches of BATCH on WORKERS threads (each its own BatchDecoder + stream) for SECS seconds.
//!
//!   cargo run --release -p forebay-cuda --example nvjpeg_batch_bench -- LIBNVJPEG|- DIR CELLS BATCH WORKERS SECS
//!
//! CELLS: images per JPEG (k x k), for the cells/s column. One JSON line: ENGINEBENCH {...}.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, DevicePtr};
use forebay_cuda::nvjpeg::{BatchDecoder, Nvjpeg};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        return Err("usage: nvjpeg_batch_bench LIBNVJPEG DIR CELLS BATCH WORKERS SECS".into());
    }
    // LIBNVJPEG "-": the loader's search path (libnvjpeg.so.13 / .12).
    let (lib_path, dir) = (
        (a[1] != "-").then(|| std::path::PathBuf::from(&a[1])),
        &a[2],
    );
    let (cells, batch, workers, secs): (u64, usize, usize, f64) =
        (a[3].parse()?, a[4].parse()?, a[5].parse()?, a[6].parse()?);
    let mut files: Vec<Vec<u8>> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jpg"))
        .map(std::fs::read)
        .collect::<Result<_, _>>()?;
    files.sort_by_key(|f| f.len());
    let lib = Nvjpeg::load_backend(lib_path.as_deref())?;
    let info = lib.info(&files[0])?;
    let (w, h) = (info.width as usize, info.height as usize);
    let (cw, ch) = info.planes[1];
    let (yb, cb) = (w * h, (cw * ch) as usize);
    let files = Arc::new(files);
    let ctx = CudaContext::new(0)?;
    let (done_tiles, stop) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let t0 = Instant::now();
    let mut hs = Vec::new();
    for wi in 0..workers {
        let (ctx, lib, files, done_tiles, stop) = (
            ctx.clone(),
            lib.clone(),
            files.clone(),
            done_tiles.clone(),
            stop.clone(),
        );
        hs.push(std::thread::spawn(move || -> Result<(), String> {
            ctx.bind_to_thread().map_err(|e| e.to_string())?;
            let stream = ctx.new_stream().map_err(|e| e.to_string())?;
            let mut bd = BatchDecoder::new(lib)?;
            // Planes for one batch, reused (the decoder waits for its previous batch before the next).
            // SAFETY: only written by nvJPEG; never read on the host.
            let planes =
                unsafe { stream.alloc::<u8>(batch * (yb + 2 * cb)) }.map_err(|e| e.to_string())?;
            let base = planes.device_ptr(&stream).0;
            let at: Vec<[(u64, usize); 3]> = (0..batch)
                .map(|i| {
                    let o = base + (i * (yb + 2 * cb)) as u64;
                    [
                        (o, w),
                        (o + yb as u64, cw as usize),
                        (o + (yb + cb) as u64, cw as usize),
                    ]
                })
                .collect();
            let mut k = wi * batch;
            while !stop.load(Relaxed) {
                let jp: Vec<&[u8]> = (0..batch)
                    .map(|i| &files[(k + i) % files.len()][..])
                    .collect();
                bd.decode(&jp, &at, &stream)?;
                k += batch * workers;
                done_tiles.fetch_add(batch as u64, Relaxed);
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            Ok(())
        }));
    }
    // warm-up excluded: count from 1 s in
    std::thread::sleep(Duration::from_secs(1));
    let (c0, w0) = (done_tiles.load(Relaxed), Instant::now());
    std::thread::sleep(Duration::from_secs_f64(secs));
    let (c1, dt) = (done_tiles.load(Relaxed), w0.elapsed().as_secs_f64());
    stop.store(true, Relaxed);
    for h in hs {
        h.join().map_err(|_| "worker panicked")??;
    }
    let tiles_s = (c1 - c0) as f64 / dt;
    println!(
        "ENGINEBENCH {{\"backend\": \"{:?}\", \"engines\": \"{:?}\", \"cells\": {cells}, \"tile_px\": [{w}, {h}], \
         \"batch\": {batch}, \"workers\": {workers}, \"tiles_s\": {tiles_s:.1}, \"cells_s\": {:.1}, \"mpix_s\": {:.1}, \
         \"mean_kb\": {:.1}, \"wall_s\": {:.1}}}",
        lib.backend(),
        lib.hardware_engines(),
        tiles_s * cells as f64,
        tiles_s * (w * h) as f64 / 1e6,
        files.iter().map(|f| f.len()).sum::<usize>() as f64 / files.len() as f64 / 1e3,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}
