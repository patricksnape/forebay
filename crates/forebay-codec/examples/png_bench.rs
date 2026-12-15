//! png_bench FILE...: single-thread PNG -> RGB decode rate and a byte checksum (sum of all samples).
fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    let data: Vec<Vec<u8>> = files.iter().map(|f| std::fs::read(f).unwrap()).collect();
    let (mut out, mut scratch, mut sum) = (Vec::new(), Vec::new(), 0u64);
    let t = std::time::Instant::now();
    for d in &data {
        let (w, h) = forebay_codec::image::png_size(d).unwrap();
        out.resize((w * h * 3) as usize, 0);
        forebay_codec::image::png_decode_rgb(d, &mut out, &mut scratch).unwrap();
        sum += out.iter().map(|&v| v as u64).sum::<u64>();
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{} files in {dt:.2}s: {:.0} decodes/s; checksum {sum}",
        data.len(),
        data.len() as f64 / dt
    );
}
