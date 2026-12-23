//! One thread's audio decode rate: audio_bench FILES...
use std::time::Instant;

fn main() {
    let files: Vec<Vec<u8>> = std::env::args()
        .skip(1)
        .map(|f| std::fs::read(f).unwrap())
        .collect();
    let mut seconds = 0.0;
    let mut frames = 0;
    let t = Instant::now();
    for f in &files {
        let a = forebay_codec::audio::decode_file(f).unwrap();
        frames += a.frames();
        seconds += a.frames() as f64 / a.sample_rate as f64;
    }
    let s = t.elapsed().as_secs_f64();
    println!(
        "{} files, {frames} frames: {:.0} x real time, {:.2} ms a file",
        files.len(),
        seconds / s,
        1e3 * s / files.len() as f64
    );
}
