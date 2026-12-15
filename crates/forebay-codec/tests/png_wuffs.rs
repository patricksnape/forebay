//! Wuffs and zune-png decode the same PNGs to the same bytes, over every row filter and the colour
//! types Wuffs takes; others fall back to zune-png.

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut c = kind.to_vec();
    c.extend_from_slice(data);
    out.extend_from_slice(&c);
    out.extend_from_slice(&crc32(&c).to_be_bytes());
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = (
        (p - a as i16).abs(),
        (p - b as i16).abs(),
        (p - c as i16).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// A PNG of `px` (w x h x ch bytes; ch 1 = grey, 3 = RGB, 4 = RGBA), row r filtered with type r % 5,
/// zlib-stored (uncompressed deflate blocks). `trns` adds a tRNS chunk.
fn png(w: usize, h: usize, ch: usize, px: &[u8], trns: bool) -> Vec<u8> {
    let s = w * ch;
    let mut raw = Vec::new();
    for y in 0..h {
        let f = (y % 5) as u8;
        raw.push(f);
        for x in 0..s {
            let cur = px[y * s + x];
            let a = if x >= ch { px[y * s + x - ch] } else { 0 };
            let b = if y > 0 { px[(y - 1) * s + x] } else { 0 };
            let c = if x >= ch && y > 0 {
                px[(y - 1) * s + x - ch]
            } else {
                0
            };
            let pred = match f {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                _ => paeth(a, b, c),
            };
            raw.push(cur.wrapping_sub(pred));
        }
    }
    let mut z = vec![0x78, 0x01];
    for (i, blk) in raw.chunks(65535).enumerate() {
        let last = (i + 1) * 65535 >= raw.len();
        z.push(last as u8);
        z.extend_from_slice(&(blk.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(blk.len() as u16)).to_le_bytes());
        z.extend_from_slice(blk);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let colour = match ch {
        1 => 0,
        3 => 2,
        _ => 6,
    };
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = (w as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, colour, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    if trns {
        chunk(&mut out, b"tRNS", &[0, 0, 0, 0, 0, 0]);
    }
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

fn pixels(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Smooth plus noise, so every filter predicts something.
            ((i / 7) as u32 + (x & 15)) as u8
        })
        .collect()
}

#[test]
fn wuffs_matches_zune_on_rgb_and_grey() {
    for (w, h) in [(1, 1), (7, 5), (64, 33), (333, 17)] {
        for ch in [1, 3] {
            let px = pixels(w * h * ch, (w * h * ch) as u32);
            let p = png(w, h, ch, &px, false);
            let mut a = vec![0u8; w * h * 3];
            let mut b = vec![0u8; w * h * 3];
            let got = forebay_codec::image::png_decode_rgb_wuffs(&p, &mut a);
            assert_eq!(got, Some((w as u32, h as u32)), "wuffs took {w}x{h}x{ch}");
            forebay_codec::image::png_decode_rgb_zune(&p, &mut b, &mut Vec::new()).unwrap();
            assert_eq!(a, b, "{w}x{h}x{ch}");
            if ch == 3 {
                assert_eq!(a, px, "RGB is exact");
            }
        }
    }
}

#[test]
fn alpha_and_transparency_fall_back_to_zune() {
    let (w, h) = (9, 4);
    let rgba = pixels(w * h * 4, 3);
    let p = png(w, h, 4, &rgba, false);
    let mut out = vec![0u8; w * h * 3];
    assert_eq!(
        forebay_codec::image::png_decode_rgb_wuffs(&p, &mut out),
        None
    );
    forebay_codec::image::png_decode_rgb(&p, &mut out, &mut Vec::new()).unwrap();
    let rgb: Vec<u8> = rgba.chunks(4).flat_map(|c| c[..3].to_vec()).collect();
    assert_eq!(out, rgb, "alpha dropped");
    let t = png(w, h, 3, &pixels(w * h * 3, 5), true);
    assert_eq!(
        forebay_codec::image::png_decode_rgb_wuffs(&t, &mut out),
        None
    );
    // Too-small output: no panic, no write past the end.
    let ok = png(w, h, 3, &pixels(w * h * 3, 6), false);
    assert_eq!(
        forebay_codec::image::png_decode_rgb_wuffs(&ok, &mut out[..10]),
        None
    );
}
