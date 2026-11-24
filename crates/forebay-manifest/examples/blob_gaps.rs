//! Gaps between consecutive rows' blobs: `blob_gaps <manifest dir> <blob column> [rows]`.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = forebay_manifest::Manifest::open(&a[1]).unwrap();
    let b = m.blob(&a[2]).expect("blob column");
    let n = a
        .get(3)
        .map_or(m.len(), |s| s.parse().unwrap())
        .min(m.len());
    let (mut same, mut contig, mut gaps) = (0u64, 0u64, Vec::new());
    for r in 1..n {
        let (p, q) = (m.location(r - 1, b), m.location(r, b));
        if p.object == q.object {
            same += 1;
            let g = q.offset as i64 - (p.offset + p.len as u64) as i64;
            if g == 0 {
                contig += 1
            }
            gaps.push(g);
        }
    }
    gaps.sort();
    let pct = |f: f64| {
        gaps.get(((gaps.len() as f64 - 1.0) * f) as usize)
            .copied()
            .unwrap_or(0)
    };
    println!(
        "{n} rows: next row same object {same}, exactly contiguous {contig}; gap p0 {} p50 {} p90 {} p100 {}",
        pct(0.0),
        pct(0.5),
        pct(0.9),
        pct(1.0)
    );
    for r in 0..4 {
        let l = m.location(r, b);
        println!("row {r}: {} @{} len {}", l.object, l.offset, l.len);
    }
}
