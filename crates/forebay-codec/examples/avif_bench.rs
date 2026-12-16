//! Time AVIF decode: libdav1d alone vs + YUV -> RGB. cargo run --release -p forebay-codec
//! --features image,libav --example avif_bench FILE.avif
fn main() {
    let path = std::env::args().nth(1).expect("FILE.avif");
    let b = std::fs::read(&path).unwrap();
    let a = forebay_codec::image::avif::parse(&b).unwrap();
    let mut out = vec![0u8; a.width as usize * a.height as usize * 3];
    for _ in 0..3 {
        forebay_codec::libav::decode_avif_rgb(&b, &mut out).unwrap();
    }
    let n = 30;
    let t = std::time::Instant::now();
    for _ in 0..n {
        forebay_codec::libav::decode_avif_rgb(&b, &mut out).unwrap();
    }
    let full = t.elapsed().as_secs_f64() / n as f64;
    let t = std::time::Instant::now();
    for _ in 0..n {
        forebay_codec::libav::decode_avif_planes_only(&b).unwrap();
    }
    let dec = t.elapsed().as_secs_f64() / n as f64;
    println!(
        "{} x {}: decode + convert {:.2} ms, decode only {:.2} ms, convert {:.2} ms",
        a.width,
        a.height,
        full * 1e3,
        dec * 1e3,
        (full - dec) * 1e3
    );
}
