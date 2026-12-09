//! Prime planning (`forebay.priming`): the row order a prime lays out and the table of the blobs it writes, in
//! one pass over compact arrays, with memory in a few words per row.

/// Rows in the order `chunks` first plans them, then the rows `0..n` never planned, in order.
///
/// `chunks` yields the planned rows a chunk of steps at a time (a lane planner's samples); a bit per row records
/// the rows already placed.
///
/// # Errors
/// A planned row is not below `n`.
pub fn first_use_order(
    n: u64,
    chunks: impl IntoIterator<Item = Vec<u64>>,
) -> Result<Vec<u64>, String> {
    let mut seen = vec![0u64; (n as usize).div_ceil(64)];
    let mut out = Vec::with_capacity(n as usize);
    let mut mark = |r: u64, out: &mut Vec<u64>| {
        let (w, b) = ((r / 64) as usize, r % 64);
        if seen[w] >> b & 1 == 0 {
            seen[w] |= 1 << b;
            out.push(r);
        }
    };
    for rows in chunks {
        for r in rows {
            if r >= n {
                return Err(format!("first_use_order: planned row {r} of {n}"));
            }
            mark(r, &mut out);
        }
    }
    for r in 0..n {
        mark(r, &mut out);
    }
    Ok(out)
}

/// One column of a prime's blob table: each source row's blob location, and how its blobs are keyed.
pub struct BlobColumn<'a> {
    /// Per source row: the blob's object, offset and length.
    pub obj: &'a [i64],
    pub off: &'a [i64],
    pub len: &'a [i64],
    /// Columns with one group share blobs of one location (the same transcode): a frame used as `img2` and as the
    /// next pair's `img1` is one blob; a raw and a transcoded copy of the same bytes are two.
    pub group: u32,
    /// A video's media index column: rebuilt from that video column's new encode, so keyed by its blob.
    pub derived_from: Option<usize>,
    /// A video column: its blobs record their first source row.
    pub video: bool,
}

/// A prime's unique blobs in write order, and each primed row's blob per column.
#[derive(Debug, Default, PartialEq)]
pub struct BlobTable {
    /// Per blob: the column of its first use, its location, its video blob (a derived index; -1 otherwise), its
    /// first primed row, and its first source row (a video blob; -1 otherwise).
    pub col: Vec<i64>,
    pub obj: Vec<i64>,
    pub off: Vec<i64>,
    pub len: Vec<i64>,
    pub vu: Vec<i64>,
    pub first: Vec<i64>,
    pub srow: Vec<i64>,
    /// Per column, per primed row: its blob.
    pub refs: Vec<Vec<i64>>,
    /// The source bytes of every (row, column), shared ones counted each time.
    pub src_bytes: u64,
}

/// The unique blobs of the primed rows `perm` (source rows in the new order) over `cols`, numbered by first use:
/// rows in the new order, a row's columns together. A blob is its column group and location; a derived index blob
/// is its video's blob.
///
/// One sort of the plain columns' entries by (group, location, write position); a run's first entry is its first
/// use. Memory: an entry index and a reference per (row, column), and a few words per blob.
pub fn blob_table(perm: &[i64], cols: &[BlobColumn]) -> BlobTable {
    let (n, k) = (perm.len(), cols.len());
    let plain: Vec<usize> = (0..k).filter(|&c| cols[c].derived_from.is_none()).collect();
    let at = |new: usize| -> usize { perm[new] as usize };
    let key = |e: u64| -> (u32, i64, i64, i64, u64) {
        let (new, c) = ((e / k as u64) as usize, (e % k as u64) as usize);
        let (col, r) = (&cols[c], at(new));
        (col.group, col.obj[r], col.off[r], col.len[r], e)
    };
    let mut src_bytes = 0u64;
    for col in cols {
        src_bytes += perm
            .iter()
            .map(|&r| col.len[r as usize] as u64)
            .sum::<u64>();
    }
    // Plain entries, sorted by key then write position: provisional ids in key order, each run's first entry.
    let (entries, starts) = packed_order(perm, cols, &plain).unwrap_or_else(|| {
        let mut entries: Vec<u64> = Vec::with_capacity(n * plain.len());
        for new in 0..n {
            for &c in &plain {
                entries.push((new * k + c) as u64);
            }
        }
        entries.sort_unstable_by_key(|&e| key(e));
        let mut starts = vec![false; entries.len()];
        let mut prev: Option<(u32, i64, i64, i64)> = None;
        for (s, &e) in starts.iter_mut().zip(&entries) {
            let (g, o, off, ln, _) = key(e);
            *s = prev != Some((g, o, off, ln));
            prev = Some((g, o, off, ln));
        }
        (entries, starts)
    });
    let mut refs: Vec<Vec<i64>> = vec![vec![0; n]; k];
    let mut first_e: Vec<u64> = Vec::new();
    for (&e, &start) in entries.iter().zip(&starts) {
        if start {
            first_e.push(e);
        }
        refs[(e % k as u64) as usize][(e / k as u64) as usize] = (first_e.len() - 1) as i64;
    }
    drop(starts);
    drop(entries);
    // Derived index columns: one blob per video blob (whichever index column), after the plain ones.
    let nk = first_e.len();
    let mut dmin = vec![u64::MAX; nk];
    for (c, col) in cols.iter().enumerate() {
        if let Some(v) = col.derived_from {
            for (new, &p) in refs[v].iter().enumerate() {
                let p = p as usize;
                dmin[p] = dmin[p].min((new * k + c) as u64);
            }
        }
    }
    let mut dmap = vec![-1i64; nk];
    for (p, &d) in dmin.iter().enumerate() {
        if d != u64::MAX {
            dmap[p] = first_e.len() as i64;
            first_e.push(d);
        }
    }
    drop(dmin);
    for (c, col) in cols.iter().enumerate() {
        if let Some(v) = col.derived_from {
            for new in 0..n {
                refs[c][new] = dmap[refs[v][new] as usize];
            }
        }
    }
    drop(dmap);
    // Number the blobs by first use.
    // (first entry, id) pairs sorted as they are: contiguous, no lookup per comparison.
    let mut pairs: Vec<(u64, u64)> = first_e
        .iter()
        .enumerate()
        .map(|(i, &e)| (e, i as u64))
        .collect();
    pairs.sort_unstable();
    let order: Vec<u64> = pairs.into_iter().map(|(_, i)| i).collect();
    let mut uid = vec![0i64; order.len()];
    for (u, &i) in order.iter().enumerate() {
        uid[i as usize] = u as i64;
    }
    for r in refs.iter_mut() {
        for x in r.iter_mut() {
            *x = uid[*x as usize];
        }
    }
    drop(uid);
    let m = order.len();
    let mut t = BlobTable {
        col: Vec::with_capacity(m),
        obj: Vec::with_capacity(m),
        off: Vec::with_capacity(m),
        len: Vec::with_capacity(m),
        vu: Vec::with_capacity(m),
        first: Vec::with_capacity(m),
        srow: Vec::with_capacity(m),
        refs: Vec::new(),
        src_bytes,
    };
    for &i in &order {
        let fe = first_e[i as usize];
        let (new, c) = ((fe / k as u64) as usize, (fe % k as u64) as usize);
        let (col, r) = (&cols[c], at(new));
        t.col.push(c as i64);
        t.obj.push(col.obj[r]);
        t.off.push(col.off[r]);
        t.len.push(col.len[r]);
        t.vu.push(col.derived_from.map_or(-1, |v| refs[v][new]));
        t.first.push(new as i64);
        t.srow.push(if col.video { r as i64 } else { -1 });
    }
    t.refs = refs;
    t
}

/// The plain entries `new * k + column` sorted by (group, object, offset, length, entry), from keys packed into one
/// u128 each (group 8 bits, object 32, offset 48, entry 40): a plain sort of contiguous keys, then the rare runs of
/// one location with several lengths split by length. None when a value does not fit the packing.
fn packed_order(
    perm: &[i64],
    cols: &[BlobColumn],
    plain: &[usize],
) -> Option<(Vec<u64>, Vec<bool>)> {
    let (n, k) = (perm.len(), cols.len());
    if (n as u128) * (k as u128) >= 1 << 40 || plain.iter().any(|&c| cols[c].group >= 256) {
        return None;
    }
    let mut keys: Vec<u128> = Vec::with_capacity(n * plain.len());
    for (new, &r) in perm.iter().enumerate() {
        for &c in plain {
            let col = &cols[c];
            let (o, off) = (col.obj[r as usize], col.off[r as usize]);
            if !(0..1 << 32).contains(&o) || !(0..1 << 48).contains(&off) {
                return None;
            }
            let e = (new * k + c) as u128;
            keys.push((col.group as u128) << 120 | (o as u128) << 88 | (off as u128) << 40 | e);
        }
    }
    keys.sort_unstable();
    let len_of = |e: u64| -> i64 {
        let (new, c) = ((e / k as u64) as usize, (e % k as u64) as usize);
        cols[c].len[perm[new] as usize]
    };
    let mask = (1u128 << 40) - 1;
    let mut out: Vec<u64> = Vec::with_capacity(keys.len());
    let mut starts: Vec<bool> = Vec::with_capacity(keys.len());
    let mut i = 0;
    while i < keys.len() {
        let loc = keys[i] >> 40;
        let mut j = i + 1;
        while j < keys.len() && keys[j] >> 40 == loc {
            j += 1;
        }
        let at = out.len();
        out.extend(keys[i..j].iter().map(|&x| (x & mask) as u64));
        starts.push(true);
        starts.extend(std::iter::repeat_n(false, j - i - 1));
        if j - i > 1 {
            // (one location: the same blob unless the lengths differ; then one blob per length, by first use)
            let run = &mut out[at..];
            let l0 = len_of(run[0]);
            if run.iter().any(|&e| len_of(e) != l0) {
                run.sort_by_key(|&e| (len_of(e), e));
                for x in 1..run.len() {
                    starts[at + x] = len_of(run[x]) != len_of(run[x - 1]);
                }
            }
        }
        i = j;
    }
    Some((out, starts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_location_with_two_lengths_and_wide_offsets() {
        let (obj, off, len) = (vec![0, 0, 0], vec![8, 8, 8], vec![4, 2, 4]);
        let cols = [BlobColumn {
            obj: &obj,
            off: &off,
            len: &len,
            group: 0,
            derived_from: None,
            video: false,
        }];
        let t = blob_table(&[0, 1, 2], &cols);
        assert_eq!(t.refs[0], vec![0, 1, 0]);
        let wide = vec![1 << 50, 8, 1 << 50];
        let w = [BlobColumn {
            obj: &obj,
            off: &wide,
            len: &len,
            group: 0,
            derived_from: None,
            video: false,
        }];
        assert_eq!(blob_table(&[0, 1, 2], &w).refs[0], vec![0, 1, 0]); // (the unpacked path)
    }

    #[test]
    fn first_use_then_the_rest() {
        let o = first_use_order(6, [vec![4, 1, 4], vec![1, 0]]).unwrap();
        assert_eq!(o, vec![4, 1, 0, 2, 3, 5]);
        assert!(first_use_order(2, [vec![2]]).is_err());
    }

    #[test]
    fn blobs_are_numbered_by_first_use_and_shared() {
        // Two columns of one group sharing locations; a video column with its index column.
        let (a_obj, a_off, a_len) = (vec![0, 0, 0], vec![0, 10, 20], vec![5, 5, 5]);
        let (b_off, v_off) = (vec![10, 20, 0], vec![100, 100, 200]);
        let cols = [
            BlobColumn {
                obj: &a_obj,
                off: &a_off,
                len: &a_len,
                group: 0,
                derived_from: None,
                video: false,
            },
            BlobColumn {
                obj: &a_obj,
                off: &b_off,
                len: &a_len,
                group: 0,
                derived_from: None,
                video: false,
            },
            BlobColumn {
                obj: &a_obj,
                off: &v_off,
                len: &a_len,
                group: 1,
                derived_from: None,
                video: true,
            },
            BlobColumn {
                obj: &a_obj,
                off: &a_off,
                len: &a_len,
                group: 2,
                derived_from: Some(2),
                video: false,
            },
        ];
        let t = blob_table(&[2, 0, 1], &cols);
        // Row order 2, 0, 1: entries a(off 20), b(off 0), v(200), idx; a(0) is b's blob; b(10) new; v(100) new...
        assert_eq!(t.refs[0], vec![0, 1, 4]);
        assert_eq!(t.refs[1], vec![1, 4, 0]);
        assert_eq!(t.refs[2], vec![2, 5, 5]);
        assert_eq!(t.refs[3], vec![3, 6, 6]);
        assert_eq!(t.vu, vec![-1, -1, -1, 2, -1, -1, 5]);
        assert_eq!(t.srow, vec![-1, -1, 2, -1, -1, 0, -1]);
        assert_eq!(t.first, vec![0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(t.src_bytes, 4 * 3 * 5);
    }
}
