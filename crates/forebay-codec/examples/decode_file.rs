//! decode_file IN OUT: decode a whole audio file, write its interleaved f32 samples to OUT (raw),
//! print rate / channels / frames.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let audio = forebay_codec::audio::decode_file(&std::fs::read(&a[1]).unwrap()).unwrap();
    let bytes: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
    println!(
        "{} Hz, {} ch, {} frames",
        audio.sample_rate,
        audio.channels,
        audio.frames()
    );
}
