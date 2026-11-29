//! Decode the first frames of a video file (forebay_encode::decode_frames): `frames FILE [K] [W H]`.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read");
    let k = a.get(2).map_or(8, |s| s.parse().unwrap());
    let size = (a.len() > 4).then(|| (a[3].parse().unwrap(), a[4].parse().unwrap()));
    let f = forebay_encode::decode_frames(&data, k, size).expect("decode");
    println!("{} frames, {}x{}", f.len(), f[0].width, f[0].height);
}
