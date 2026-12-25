//! CPU cost of RandomResizedCrop(224) decoding, per strategy (image path prototype, phase 1).
//!
//!   rrc_bench <dir with JPEGs (recursive)> [--threads 6] [--n 20000] [--modes full,crop,scaled,scaled-noresize]
//!
//! Modes: `full` decode the whole image, then crop + resize on the CPU (what FFCV / torchvision do);
//! `crop` decode only the crop's iMCU columns/rows; `scaled` crop + the smallest DCT scale that covers
//! 224 px; `*-noresize` stop after decoding (the resize moves to the GPU). Images are held in memory
//! (page-cache level, decode only); reports img/s and CPU ms per image (getrusage), plus the PSNR of
//! `scaled` against `full` on the same crops.
use std::time::Instant;

use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use forebay_codec::image::resample::Filter;
use forebay_codec::image::{CropPlan, Decoder, random_resized_crop};

const OUT: u32 = 224;

/// Process CPU seconds (Unix; 0 elsewhere).
fn cpu_s() -> f64 {
    #[cfg(unix)]
    {
        // SAFETY: rusage is plain data; all-zero is a valid value.
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: getrusage writes into the struct we own.
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
        let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
        t(u.ru_utime) + t(u.ru_stime)
    }
    #[cfg(not(unix))]
    0.0
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out)
        } else if matches!(
            p.extension().and_then(|s| s.to_str()),
            Some("JPEG" | "jpg" | "jpeg")
        ) {
            out.push(p)
        }
    }
}

/// Decode `jpeg` per `mode` with crop drawn from `rng`; resize into `dst` unless `*-noresize`.
fn one(
    dec: &mut Decoder,
    rs: &mut Resizer,
    jpeg: &[u8],
    mode: &str,
    rng: &mut Rng,
    buf: &mut Vec<u8>,
    dst: &mut Image,
) -> Option<u32> {
    let hd = dec.header(jpeg).ok()?;
    let crop = random_resized_crop(hd.width, hd.height, (0.08, 1.0), (0.75, 4.0 / 3.0), || {
        rng.f()
    });
    let plan = |scale| {
        CropPlan::for_output(
            hd,
            crop,
            (crop.w, crop.h),
            (OUT, OUT),
            scale,
            Filter::Bilinear,
        )
    };
    let d = match mode {
        "full" | "full-noresize" => dec.decode_full(jpeg, buf),
        "crop" | "crop-noresize" => dec.decode_crop(jpeg, &plan(false), buf),
        _ => dec.decode_crop(jpeg, &plan(true), buf),
    }
    .ok()?;
    let c = if mode.starts_with("full") {
        crop
    } else {
        d.crop
    };
    if !mode.ends_with("noresize") {
        let src = ImageRef::new(
            d.width,
            d.height,
            &buf[..(d.width * d.height * 3) as usize],
            PixelType::U8x3,
        )
        .ok()?;
        let opt = ResizeOptions::new()
            .crop(c.x, c.y, c.w, c.h)
            .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        rs.resize(&src, dst, &opt).ok()?;
    }
    Some(d.eighths)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .map(|i| args[i + 1].clone())
    };
    let dir = std::path::PathBuf::from(&args[1]);
    let threads: usize = opt("--threads").map_or(6, |v| v.parse().unwrap());
    let n: usize = opt("--n").map_or(20000, |v| v.parse().unwrap());
    let modes = opt("--modes").unwrap_or("full,crop,scaled,full-noresize,scaled-noresize".into());
    let mut paths = vec![];
    files(&dir, &mut paths);
    paths.sort();
    let jpegs: Vec<Vec<u8>> = paths.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let mb = jpegs.iter().map(|j| j.len()).sum::<usize>() as f64 / jpegs.len() as f64 / 1e3;
    println!(
        "{} jpegs, mean {mb:.0} KB, {threads} threads, {n} decodes per mode",
        jpegs.len()
    );
    for mode in modes.split(',') {
        let (c0, t0) = (cpu_s(), Instant::now());
        let fails = std::sync::atomic::AtomicUsize::new(0);
        let scales = std::sync::Mutex::new([0usize; 9]);
        std::thread::scope(|s| {
            for t in 0..threads {
                let (jpegs, fails, scales) = (&jpegs, &fails, &scales);
                s.spawn(move || {
                    let mut dec = Decoder::new().unwrap();
                    let mut rs = Resizer::new();
                    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (t as u64 + 1));
                    let (mut buf, mut dst) = (Vec::new(), Image::new(OUT, OUT, PixelType::U8x3));
                    let mut hist = [0usize; 9];
                    for i in (t..n).step_by(threads) {
                        match one(
                            &mut dec,
                            &mut rs,
                            &jpegs[i % jpegs.len()],
                            mode,
                            &mut rng,
                            &mut buf,
                            &mut dst,
                        ) {
                            Some(e) => hist[e as usize] += 1,
                            None => {
                                fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                    let mut g = scales.lock().unwrap();
                    for (a, b) in g.iter_mut().zip(hist) {
                        *a += b;
                    }
                });
            }
        });
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_s() - c0);
        let h = scales.lock().unwrap();
        println!(
            "{mode:16} {:7.0} img/s  {:5.2} cpu-ms/img  cores {:4.1}  fails {}  scale 1/8:{} 2/8:{} 4/8:{} 8/8:{}",
            n as f64 / wall,
            cpu / n as f64 * 1e3,
            cpu / wall,
            fails.into_inner(),
            h[1],
            h[2],
            h[4],
            h[8]
        );
    }
    // Quality: same crop through `scaled` and `full`, PSNR of the 224x224 outputs.
    let (mut dec, mut rs) = (Decoder::new().unwrap(), Resizer::new());
    let (mut buf, mut a, mut b) = (
        Vec::new(),
        Image::new(OUT, OUT, PixelType::U8x3),
        Image::new(OUT, OUT, PixelType::U8x3),
    );
    let (mut se, mut cnt) = (0f64, 0usize);
    for j in jpegs.iter().take(500) {
        let (mut r1, mut r2) = (Rng(7), Rng(7));
        if one(&mut dec, &mut rs, j, "full", &mut r1, &mut buf, &mut a).is_none()
            || one(&mut dec, &mut rs, j, "scaled", &mut r2, &mut buf, &mut b).is_none()
        {
            continue;
        }
        se += a
            .buffer()
            .iter()
            .zip(b.buffer())
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum::<f64>()
            / a.buffer().len() as f64;
        cnt += 1;
    }
    println!(
        "PSNR scaled vs full (same crops, {cnt} imgs): {:.1} dB",
        10.0 * (255f64.powi(2) / (se / cnt as f64)).log10()
    );
}
