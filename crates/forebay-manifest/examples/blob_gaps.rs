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
    // Rows interleave across objects (Lance keeps small blobs inline in the .lance data file, large
    // ones in a .blob file): gaps to the previous row stored in the same object, and object runs.
    let mut last: std::collections::HashMap<&str, u64> = Default::default();
    let (mut og, mut objs, mut runs, mut prev) = (Vec::new(), 0usize, 0u64, "");
    for r in 0..n {
        let l = m.location(r, b);
        if l.object != prev {
            runs += 1;
            prev = l.object;
        }
        match last.get(l.object) {
            Some(&end) => og.push(l.offset as i64 - end as i64),
            None => objs += 1,
        }
        last.insert(l.object, l.offset + l.len as u64);
    }
    og.sort();
    let q = |f: f64| {
        og.get(((og.len().max(1) - 1) as f64 * f) as usize)
            .copied()
            .unwrap_or(0)
    };
    let big = og.iter().filter(|&&g| g > 64 << 10).count();
    println!(
        "{objs} objects, {runs} same-object runs ({:.1} rows each); per-object gaps p50 {} p90 {} p99 {} \
         p100 {}; > 64 KiB: {big} of {}",
        n as f64 / runs as f64,
        q(0.5),
        q(0.9),
        q(0.99),
        q(1.0),
        og.len()
    );
}
