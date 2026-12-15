//! lossless_study FILE...: size and single-thread decode rate of PNG vs filter + zstd/lz4 variants.
use std::time::Instant;

fn filt(kind: &str, img: &[u8], w: usize, h: usize) -> Vec<u8> {
    let s = w * 3;
    let mut o = vec![0u8; img.len()];
    if kind == "upg" || kind == "zpng" {
        let mut g = img.to_vec();
        for p in g.as_chunks_mut::<3>().0 {
            p[0] = p[0].wrapping_sub(p[1]);
            p[2] = p[2].wrapping_sub(p[1]);
        }
        if kind == "upg" {
            return filt("up", &g, w, h);
        }
        let px = w * h;
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let v = g[(y * w + x) * 3 + c];
                    let l = if x > 0 { g[(y * w + x - 1) * 3 + c] } else { 0 };
                    o[c * px + y * w + x] = v.wrapping_sub(l);
                }
            }
        }
        return o;
    }
    if kind == "pup" {
        let px = w * h;
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let v = img[(y * w + x) * 3 + c];
                    let p = if y > 0 {
                        img[((y - 1) * w + x) * 3 + c]
                    } else {
                        0
                    };
                    o[c * px + y * w + x] = v.wrapping_sub(p);
                }
            }
        }
        return o;
    }
    for y in 0..h {
        for x in 0..s {
            let i = y * s + x;
            let a = if x >= 3 { img[i - 3] } else { 0 } as i32;
            let b = if y > 0 { img[i - s] } else { 0 } as i32;
            let c = if x >= 3 && y > 0 { img[i - s - 3] } else { 0 } as i32;
            let p = match kind {
                "none" => 0,
                "sub" => a,
                "up" => b,
                "grad" => (a + b - c).clamp(0, 255),
                "med" => {
                    if c >= a.max(b) {
                        a.min(b)
                    } else if c <= a.min(b) {
                        a.max(b)
                    } else {
                        a + b - c
                    }
                }
                _ => unreachable!(),
            };
            o[i] = (img[i] as i32 - p) as u8;
        }
    }
    o
}

fn unfilt(kind: &str, o: &mut [u8], w: usize, h: usize) {
    let s = w * 3;
    match kind {
        "none" => {}
        "upg" => {
            unfilt("up", o, w, h);
            for p in o.as_chunks_mut::<3>().0 {
                p[0] = p[0].wrapping_add(p[1]);
                p[2] = p[2].wrapping_add(p[1]);
            }
        }
        "zpng" => {
            // planar rows: prefix sum per row (serial), then interleave + add green back
            for r in o.chunks_exact_mut(w) {
                for x in 1..w {
                    r[x] = r[x].wrapping_add(r[x - 1]);
                }
            }
            let px = w * h;
            let pl = o.to_vec();
            for i in 0..px {
                let g = pl[px + i];
                o[3 * i] = pl[i].wrapping_add(g);
                o[3 * i + 1] = g;
                o[3 * i + 2] = pl[2 * px + i].wrapping_add(g);
            }
        }
        "pup" => {
            for y in 1..3 * h {
                let (prev, cur) = o.split_at_mut(y * w);
                if y % h == 0 {
                    continue;
                }
                let prev = &prev[(y - 1) * w..];
                for (c, p) in cur[..w].iter_mut().zip(prev) {
                    *c = c.wrapping_add(*p);
                }
            }
        }
        "up" => {
            for y in 1..h {
                let (prev, cur) = o.split_at_mut(y * s);
                let prev = &prev[(y - 1) * s..];
                for (c, p) in cur[..s].iter_mut().zip(prev) {
                    *c = c.wrapping_add(*p);
                }
            }
        }
        "sub" => {
            for y in 0..h {
                let r = &mut o[y * s..(y + 1) * s];
                for x in 3..s {
                    r[x] = r[x].wrapping_add(r[x - 3]);
                }
            }
        }
        _ => {
            for y in 0..h {
                for x in 0..s {
                    let i = y * s + x;
                    let a = if x >= 3 { o[i - 3] } else { 0 } as i32;
                    let b = if y > 0 { o[i - s] } else { 0 } as i32;
                    let c = if x >= 3 && y > 0 { o[i - s - 3] } else { 0 } as i32;
                    let p = if kind == "grad" {
                        (a + b - c).clamp(0, 255)
                    } else if c >= a.max(b) {
                        a.min(b)
                    } else if c <= a.min(b) {
                        a.max(b)
                    } else {
                        a + b - c
                    };
                    o[i] = (o[i] as i32 + p) as u8;
                }
            }
        }
    }
}

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    let pngs: Vec<Vec<u8>> = files.iter().map(|f| std::fs::read(f).unwrap()).collect();
    let (w, h) = forebay_codec::image::png_size(&pngs[0]).unwrap();
    let (w, h) = (w as usize, h as usize);
    let n = w * h * 3;
    let mut scratch = Vec::new();
    let raws: Vec<Vec<u8>> = pngs
        .iter()
        .map(|p| {
            let mut o = vec![0; n];
            forebay_codec::image::png_decode_rgb(p, &mut o, &mut scratch).unwrap();
            o
        })
        .collect();
    let raw_total = (n * raws.len()) as f64;
    let mut out = vec![0u8; n];
    let t = Instant::now();
    for p in &pngs {
        forebay_codec::image::png_decode_rgb(p, &mut out, &mut scratch).unwrap();
    }
    let dt = t.elapsed().as_secs_f64();
    let sz: usize = pngs.iter().map(|p| p.len()).sum();
    println!(
        "{:<16} {:>6.2}x  {:>6.0}/s  {:>6.0} MB/s out",
        "png",
        raw_total / sz as f64,
        pngs.len() as f64 / dt,
        raw_total / dt / 1e6
    );
    for kind in std::env::var("KINDS")
        .unwrap_or("none,sub,up,grad,med".into())
        .split(',')
    {
        let fs: Vec<Vec<u8>> = raws.iter().map(|r| filt(kind, r, w, h)).collect();
        for codec in std::env::var("CODECS")
            .unwrap_or("zstd1,zstd3,zstd9,zstd19,lz4".into())
            .split(',')
        {
            let enc: Vec<Vec<u8>> = fs
                .iter()
                .map(|f| match codec {
                    "lz4" => lz4_flex::compress(f),
                    c => zstd::bulk::compress(f, c[4..].parse().unwrap()).unwrap(),
                })
                .collect();
            let sz: usize = enc.iter().map(|e| e.len()).sum();
            let mut dz = zstd::bulk::Decompressor::new().unwrap();
            let (mut te, mut tu) = (0.0, 0.0);
            for (e, r) in enc.iter().zip(&raws) {
                let t = Instant::now();
                match codec {
                    "lz4" => {
                        lz4_flex::decompress_into(e, &mut out).unwrap();
                    }
                    _ => {
                        dz.decompress_to_buffer(e, &mut out[..]).unwrap();
                    }
                }
                let t1 = Instant::now();
                unfilt(kind, &mut out, w, h);
                tu += t1.elapsed().as_secs_f64();
                te += (t1 - t).as_secs_f64();
                if kind == "pup" {
                    let px = w * h;
                    assert!(
                        (0..px * 3).all(|i| out[(i % 3) * px + i / 3] == r[i]),
                        "pup not exact"
                    );
                } else {
                    assert!(out == *r, "{kind} {codec} not exact");
                }
            }
            if let Ok(nt) = std::env::var("THREADS") {
                for nt in nt.split(',').map(|v| v.parse::<usize>().unwrap()) {
                    let reps = 5;
                    let t = Instant::now();
                    std::thread::scope(|sc| {
                        for _ in 0..nt {
                            sc.spawn(|| {
                                let mut o = vec![0u8; n];
                                let mut dz = zstd::bulk::Decompressor::new().unwrap();
                                for _ in 0..reps {
                                    for e in &enc {
                                        dz.decompress_to_buffer(e, &mut o[..]).unwrap();
                                        unfilt(kind, &mut o, w, h);
                                    }
                                }
                            });
                        }
                    });
                    let fps = (nt * reps * enc.len()) as f64 / t.elapsed().as_secs_f64();
                    println!(
                        "  {kind}+{codec} {nt:>2} threads: {fps:>6.0} frames/s ({:>5.0} MB/s out)",
                        fps * n as f64 / 1e6
                    );
                }
                let t = Instant::now();
                let nt = 12;
                let reps = 3;
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        sc.spawn(|| {
                            let (mut o, mut sc2) = (vec![0u8; n], Vec::new());
                            for _ in 0..reps {
                                for p in &pngs {
                                    forebay_codec::image::png_decode_rgb(p, &mut o, &mut sc2)
                                        .unwrap();
                                }
                            }
                        });
                    }
                });
                println!(
                    "  png 12 threads: {:>6.0} frames/s",
                    (nt * reps * pngs.len()) as f64 / t.elapsed().as_secs_f64()
                );
            }
            let k = enc.len() as f64;
            println!(
                "{:<16} {:>6.2}x  total {:>5.0}/s  entropy-only {:>5.0}/s ({:>5.0} MB/s)  unfilter {:>5.0}/s",
                format!("{kind}+{codec}"),
                raw_total / sz as f64,
                k / (te + tu),
                k / te,
                raw_total / te / 1e6,
                k / tu.max(1e-9)
            );
        }
    }
}
