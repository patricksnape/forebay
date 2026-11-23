//! fbl_bench PNG...: FBL (as encoded by fbl_encode_rgb) vs PNG: size and decode rate, 1 and 12 threads.
use std::time::Instant;

fn main() {
    let pngs: Vec<Vec<u8>> = std::env::args()
        .skip(1)
        .map(|f| std::fs::read(f).unwrap())
        .collect();
    let mut s = Vec::new();
    let raws: Vec<(u32, u32, Vec<u8>)> = pngs
        .iter()
        .map(|p| {
            let (w, h) = forebay_image::png_size(p).unwrap();
            let mut o = vec![0; (w * h * 3) as usize];
            forebay_image::png_decode_rgb(p, &mut o, &mut s).unwrap();
            (w, h, o)
        })
        .collect();
    let fbls: Vec<Vec<u8>> = raws
        .iter()
        .map(|(w, h, r)| forebay_image::fbl_encode_rgb(r, *w, *h, 19).unwrap())
        .collect();
    let raw: usize = raws.iter().map(|r| r.2.len()).sum();
    for (name, set) in [("png", &pngs), ("fbl", &fbls)] {
        let sz: usize = set.iter().map(|b| b.len()).sum();
        for nt in [1usize, 12] {
            let reps = 3;
            let t = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..nt {
                    sc.spawn(|| {
                        let (mut o, mut s) = (vec![0u8; raws[0].2.len()], Vec::new());
                        for _ in 0..reps {
                            for (b, r) in set.iter().zip(&raws) {
                                forebay_image::lossless_decode_rgb(b, &mut o, &mut s).unwrap();
                                assert!(nt > 1 || o == r.2);
                            }
                        }
                    });
                }
            });
            let fps = (nt * reps * set.len()) as f64 / t.elapsed().as_secs_f64();
            println!(
                "{name} {:.2}x  {nt:>2} threads {fps:>6.0} frames/s",
                raw as f64 / sz as f64
            );
        }
    }
}
