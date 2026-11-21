//! ingest <media file> [--json out.json]: index a file and print a summary.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let t = std::time::Instant::now();
    let ix = forebay_index::ingest(&a[1])?;
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{} ({}, {:.1}s, {:.1} MB) indexed in {:.2}s",
        a[1],
        ix.format,
        ix.duration_s,
        ix.size as f64 / 1e6,
        dt
    );
    if let Some(v) = &ix.video {
        let keys = v.packets.key.iter().filter(|&&k| k).count();
        println!(
            "  video {:?} {}x{} tb={}/{} packets={} keys={} nal_len={} param_sets={}B",
            v.codec,
            v.width,
            v.height,
            v.time_base.num,
            v.time_base.den,
            v.packets.len(),
            keys,
            v.nal_length_size,
            v.param_sets.len()
        );
    }
    for (i, au) in ix.audio.iter().enumerate() {
        let skip: u32 = au.packets.skip_start.iter().sum();
        println!(
            "  audio[{i}] {} {}Hz {}ch tb={}/{} packets={} initial_padding={} skip_start total={} first pts={}",
            au.codec,
            au.sample_rate,
            au.channels,
            au.time_base.num,
            au.time_base.den,
            au.packets.len(),
            au.initial_padding,
            skip,
            au.packets.pts.first().copied().unwrap_or(0)
        );
    }
    if let Some(i) = a.iter().position(|x| x == "--json") {
        std::fs::write(&a[i + 1], serde_json::to_vec(&ix)?)?;
    }
    Ok(())
}
