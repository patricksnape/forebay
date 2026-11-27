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
    // Per-image plane layouts (sizes may differ); each batch slot holds the largest.
    let infos: Vec<(usize, usize, usize, usize)> = files
        .iter()
        .map(|f| {
            lib.info(f).map(|i| {
                let (cw, ch) = if i.components == 1 {
                    (1, 1)
                } else {
                    i.planes[1]
                };
                (
                    i.width as usize,
                    i.height as usize,
                    cw as usize,
                    ch as usize,
                )
            })
        })
        .collect::<Result<_, _>>()?;
    let (w, h) = (infos[0].0, infos[0].1);
    let ymax = infos
        .iter()
        .map(|i| i.0 * i.1)
        .max()
        .unwrap()
        .next_multiple_of(256);
    let cmax = infos
        .iter()
        .map(|i| i.2 * i.3)
        .max()
        .unwrap()
        .next_multiple_of(256);
    let mpix_mean =
        infos.iter().map(|i| (i.0 * i.1) as f64).sum::<f64>() / infos.len() as f64 / 1e6;
    let infos = Arc::new(infos);
    let files = Arc::new(files);
    let ctx = CudaContext::new(0)?;
    let (done_tiles, stop) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let t0 = Instant::now();
    let mut hs = Vec::new();
    for wi in 0..workers {
        let (ctx, lib, files, done_tiles, stop, infos) = (
            ctx.clone(),
            lib.clone(),
            files.clone(),
            done_tiles.clone(),
            stop.clone(),
            infos.clone(),
        );
        hs.push(std::thread::spawn(move || -> Result<(), String> {
            ctx.bind_to_thread().map_err(|e| e.to_string())?;
            let stream = ctx.new_stream().map_err(|e| e.to_string())?;
            let mut bd = BatchDecoder::new(lib)?;
            // Planes for one batch, reused (the decoder waits for its previous batch before the next).
            let slot = ymax + 2 * cmax;
            // SAFETY: only written by nvJPEG; never read on the host.
            let planes = unsafe { stream.alloc::<u8>(batch * slot) }.map_err(|e| e.to_string())?;
            let base = planes.device_ptr(&stream).0;
            let mut k = wi * batch;
            while !stop.load(Relaxed) {
                let idx: Vec<usize> = (0..batch).map(|i| (k + i) % files.len()).collect();
                let jp: Vec<&[u8]> = idx.iter().map(|&f| &files[f][..]).collect();
                let at: Vec<[(u64, usize); 3]> = idx
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| {
                        let (w, _, cw, _) = infos[f];
                        let o = base + (i * slot) as u64;
                        [
                            (o, w),
                            (o + ymax as u64, cw),
                            (o + (ymax + cmax) as u64, cw),
                        ]
                    })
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
        tiles_s * mpix_mean,
        files.iter().map(|f| f.len()).sum::<usize>() as f64 / files.len() as f64 / 1e3,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}
