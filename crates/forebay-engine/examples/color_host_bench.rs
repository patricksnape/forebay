//! Host colour conversion throughput (one thread): `convert_host` (vectorised) vs
//! `convert_host_reference` (per pixel), 4:2:0 and 4:4:4 sources to 224 x 224 planar RGB.
//!     cargo run --release -p forebay-engine --example color_host_bench [sw sh]
use std::time::Instant;

use forebay_engine::video_color::{HostPlanes, convert_host, convert_host_reference};
use forebay_gpu::{ColorParams, Matrix};

type Convert =
    fn(HostPlanes<'_>, usize, usize, &mut [u8], usize, usize, bool, &ColorParams, Option<[f32; 4]>);

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let (sw, sh) = if a.len() == 2 {
        (a[0], a[1])
    } else {
        (427, 320)
    };
    let (dw, dh) = (224, 224);
    let cp = ColorParams::new(Matrix::Bt709, false);
    for half in [true, false] {
        let (cw, ch) = if half {
            (sw.div_ceil(2), sh.div_ceil(2))
        } else {
            (sw, sh)
        };
        let y: Vec<u8> = (0..sw * sh).map(|i| (i * 31 % 251) as u8).collect();
        let u: Vec<u8> = (0..cw * ch).map(|i| (i * 17 % 241) as u8).collect();
        let v: Vec<u8> = (0..cw * ch).map(|i| (i * 7 % 239) as u8).collect();
        let planes = HostPlanes {
            y: (&y, sw),
            u: (&u, cw),
            v: (&v, cw),
            half,
        };
        let mut out = vec![0u8; 3 * dw * dh];
        let fs: [(&str, Convert); 2] = [
            ("reference", convert_host_reference),
            ("vectorised", convert_host),
        ];
        for (name, f) in fs {
            for _ in 0..20 {
                f(planes, sw, sh, &mut out, dw, dh, true, &cp, None);
            }
            let (t, mut n) = (Instant::now(), 0);
            while t.elapsed().as_secs_f64() < 2.0 {
                f(planes, sw, sh, &mut out, dw, dh, true, &cp, None);
                n += 1;
            }
            let fps = n as f64 / t.elapsed().as_secs_f64();
            println!(
                "{} {sw}x{sh} -> {dw}x{dh} {name}: {fps:.0} frames/s (1 thread)",
                if half { "4:2:0" } else { "4:4:4" }
            );
        }
    }
}
