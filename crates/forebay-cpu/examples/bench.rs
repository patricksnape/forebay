//! Throughput of the CPU stages on a batch of 64 random images (images/s), on 1 and N threads:
//! `cargo run --release -p forebay-cpu --example bench [STAGE...] [--threads N]`.
use std::time::Instant;

use forebay_cpu::Planes;
use forebay_cpu::augment::AugmentSpec;
use forebay_plan::augment::{AugSpec, GeoOp, Jitter, Normalize};

const B: usize = 64;

fn random(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = forebay_plan::augment::mix(s);
            (s >> 56) as u8
        })
        .collect()
}

/// Images per second of `f` (one call: a batch of B), over at least a second after a warm-up.
fn rate(mut f: impl FnMut()) -> f64 {
    f();
    let t0 = Instant::now();
    let mut k = 0;
    while k < 3 || t0.elapsed().as_secs_f64() < 1.0 {
        f();
        k += 1;
    }
    (B * k) as f64 / t0.elapsed().as_secs_f64()
}

fn report(name: &str, threads: &[usize], mut f: impl FnMut() + Send) {
    let mut line = format!("{name:32}");
    for &t in threads {
        let pool = forebay_cpu::Pool::new(Some(t)).unwrap();
        let r = pool.install(|| rate(&mut f));
        line += &format!("  {t:2} thr {r:8.0}");
    }
    println!("{line} img/s");
}

fn crop224() -> Vec<GeoOp> {
    vec![
        GeoOp::ScaleCrop {
            size: (224, 224),
            scale: (0.0, 1.0),
            stretch: 0.0,
            stretch_p: 0.0,
            p: 1.0,
            margin: 0.0,
        },
        GeoOp::HFlip {
            p: 0.5,
            pairs: vec![],
        },
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = args
        .iter()
        .position(|a| a == "--threads")
        .map_or(12, |i| args[i + 1].parse().unwrap());
    let stages: Vec<&str> = args
        .iter()
        .take_while(|a| *a != "--threads")
        .map(|s| s.as_str())
        .collect();
    let on = |s: &str| stages.is_empty() || stages.contains(&s);
    let threads = [1, n];
    let x256 = random(B * 3 * 256 * 256, 1);
    let pos: Vec<u64> = (0..B as u64).collect();
    if on("augment") {
        let jitter = Jitter {
            brightness: 0.4,
            contrast: 0.4,
            saturation: 0.4,
            hue: 0.1,
            p: 0.8,
            random_order: true,
            asymmetric: 0.0,
        };
        let aug = AugSpec {
            jitter: Some(jitter),
            gray_p: Some(0.2),
            normalize: Some(Normalize {
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
                bgr: false,
            }),
            ..Default::default()
        };
        let sp = AugmentSpec {
            geo: crop224(),
            aug,
            seed: 3,
            ra: None,
        };
        let x = Planes::contiguous(&x256, [B, 3, 256, 256]).unwrap();
        let mut out = vec![0f32; B * 3 * 224 * 224];
        report("augment 256->224 f32", &threads, || {
            sp.run(x, 1, &pos, 0, true, &mut out).unwrap()
        });
    }
}
