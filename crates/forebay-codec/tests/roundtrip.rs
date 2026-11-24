use forebay_codec::{Filter, decode, encode, parse};

fn data(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((i / 9) as u32 + (x & 7)) as u8
        })
        .collect()
}

#[test]
fn every_filter_roundtrips_exactly_across_chunk_sizes() {
    for &chunk in &[1usize, 7, 4096, 32 << 10, 1 << 20] {
        let rgb = data(37 * 23 * 3, 1);
        let cases = [
            (Filter::None, data(10_001, 2)),
            (Filter::Shuffle { elem: 4 }, data(4 * 2501, 3)),
            (Filter::Shuffle { elem: 2 }, data(2 * 999, 4)),
            (
                Filter::Rgb8 {
                    width: 37,
                    height: 23,
                },
                rgb,
            ),
        ];
        for (f, d) in cases {
            let e = encode(&d, f, chunk, 3).unwrap();
            let h = parse(&e).unwrap();
            assert_eq!(h.filter, f);
            assert_eq!(h.frames.len(), d.len().div_ceil(chunk.max(1)));
            assert_eq!(decode(&e).unwrap(), d, "{f:?} chunk {chunk}");
        }
    }
}

#[test]
fn chunks_are_independent_zstd_frames() {
    let d = data(100_000, 5);
    let e = encode(&d, Filter::Shuffle { elem: 4 }, 32 << 10, 3).unwrap();
    let h = parse(&e).unwrap();
    // Any chunk decompresses alone (what nvCOMP relies on).
    let last = h.frames.len() - 1;
    let c = zstd::bulk::decompress(&e[h.frames[last].clone()], h.chunk).unwrap();
    assert_eq!(c.len(), h.chunk_len(last));
}

#[test]
fn rejects_bad_input() {
    let d = data(4 * 100, 6);
    let e = encode(&d, Filter::Shuffle { elem: 4 }, 64, 3).unwrap();
    assert!(parse(&e[..e.len() - 1]).is_err());
    assert!(parse(&e[..20]).is_err());
    let mut v = e.clone();
    v[4] = 1; // old version
    assert!(parse(&v).is_err());
    assert!(encode(&d[..5], Filter::Shuffle { elem: 4 }, 64, 3).is_err());
    assert!(
        encode(
            &d,
            Filter::Rgb8 {
                width: 7,
                height: 7
            },
            64,
            3
        )
        .is_err()
    );
}
