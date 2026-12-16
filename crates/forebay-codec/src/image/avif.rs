//! AVIF still images (HEIF / ISOBMFF with an AV1 image item): the container, parsed in pure Rust.
//! The AV1 payload is decoded with libdav1d (`crate::libav::decode_avif_rgb`, feature `libav`), then converted to
//! RGB here ([`yuv_to_rgb`]). Single coded images only (no grids, no alpha items).

use crate::image::{Error, Result};

/// The primary image of an AVIF file.
#[derive(Debug, Clone, PartialEq)]
pub struct Avif {
    pub width: u32,
    pub height: u32,
    /// The AV1 bitstream (OBUs: the item's extents, concatenated).
    pub data: Vec<u8>,
    /// av1C config OBUs (often empty: the sequence header rides in the bitstream).
    pub config_obus: Vec<u8>,
    /// nclx matrix coefficients (ITU-T H.273; 1 BT.709, 5/6 BT.601, 0 identity / RGB) and range;
    /// `None` without an nclx `colr` box: the AV1 sequence header's then.
    pub matrix: Option<u16>,
    pub full_range: Option<bool>,
}

/// Whether `b` is an AVIF file (ftyp brand avif / avis or a compatible brand).
pub fn is_avif(b: &[u8]) -> bool {
    if b.len() < 16 || &b[4..8] != b"ftyp" {
        return false;
    }
    let n = (be32(b, 0) as usize).min(b.len());
    b[8..n]
        .as_chunks::<4>()
        .0
        .iter()
        .any(|c| c == b"avif" || c == b"avis")
}

fn be16(b: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([b[i], b[i + 1]])
}

fn be32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn bad(what: &str) -> Error {
    Error::Avif(what.into())
}

/// The boxes of `b[start..end]`: (type, body start, body end).
fn boxes(b: &[u8], start: usize, end: usize) -> Result<Vec<([u8; 4], usize, usize)>> {
    let mut out = Vec::new();
    let mut i = start;
    while i + 8 <= end {
        let mut n = be32(b, i) as usize;
        let t: [u8; 4] = b[i + 4..i + 8].try_into().unwrap();
        let mut h = 8;
        if n == 1 {
            if i + 16 > end {
                return Err(bad("truncated box"));
            }
            n = u64::from_be_bytes(b[i + 8..i + 16].try_into().unwrap()) as usize;
            h = 16;
        } else if n == 0 {
            n = end - i;
        }
        if n < h || i + n > end {
            return Err(bad("box past its parent"));
        }
        out.push((t, i + h, i + n));
        i += n;
    }
    Ok(out)
}

fn read_uint(b: &[u8], i: &mut usize, size: usize) -> Result<u64> {
    if *i + size > b.len() {
        return Err(bad("truncated iloc"));
    }
    let mut v = 0u64;
    for k in 0..size {
        v = (v << 8) | b[*i + k] as u64;
    }
    *i += size;
    Ok(v)
}

/// Parse an AVIF file's primary image item.
pub fn parse(b: &[u8]) -> Result<Avif> {
    if !is_avif(b) {
        return Err(bad("not an AVIF file"));
    }
    let top = boxes(b, 0, b.len())?;
    let &(_, ms, me) = top
        .iter()
        .find(|x| &x.0 == b"meta")
        .ok_or_else(|| bad("no meta box"))?;
    let meta = boxes(b, ms + 4, me)?; // full box
    let find = |t: &[u8; 4]| meta.iter().find(|x| &x.0 == t).copied();
    // Primary item.
    let (_, ps, _) = find(b"pitm").ok_or_else(|| bad("no pitm"))?;
    let primary = if b[ps] == 0 {
        be16(b, ps + 4) as u32
    } else {
        be32(b, ps + 4)
    };
    // Item type of the primary item (iinf / infe): av01, not grid.
    if let Some((_, is_, ie)) = find(b"iinf") {
        let v = b[is_];
        let off = if v == 0 { is_ + 6 } else { is_ + 8 };
        for (t, s, _) in boxes(b, off, ie)? {
            if &t == b"infe" && b[s] >= 2 {
                let id = if b[s] == 2 {
                    be16(b, s + 4) as u32
                } else {
                    be32(b, s + 4)
                };
                let ty = if b[s] == 2 {
                    &b[s + 8..s + 12]
                } else {
                    &b[s + 10..s + 14]
                };
                if id == primary && ty != b"av01" {
                    return Err(Error::Unsupported(
                        "AVIF primary item is not a single av01 image",
                    ));
                }
            }
        }
    }
    // Extents of the primary item (iloc).
    let (_, ls, le) = find(b"iloc").ok_or_else(|| bad("no iloc"))?;
    let version = b[ls];
    let mut i = ls + 4;
    let (os, lsz) = ((b[i] >> 4) as usize, (b[i] & 15) as usize);
    let (bos, isz) = (
        (b[i + 1] >> 4) as usize,
        if version > 0 {
            (b[i + 1] & 15) as usize
        } else {
            0
        },
    );
    i += 2;
    let count = if version < 2 {
        read_uint(b, &mut i, 2)?
    } else {
        read_uint(b, &mut i, 4)?
    };
    let mut data = None;
    for _ in 0..count {
        let id = if version < 2 {
            read_uint(b, &mut i, 2)?
        } else {
            read_uint(b, &mut i, 4)?
        } as u32;
        let method = if version > 0 {
            read_uint(b, &mut i, 2)? & 15
        } else {
            0
        };
        let _dref = read_uint(b, &mut i, 2)?;
        let base = read_uint(b, &mut i, bos)?;
        let n = read_uint(b, &mut i, 2)?;
        let mut d = Vec::new();
        for _ in 0..n {
            if isz > 0 {
                read_uint(b, &mut i, isz)?;
            }
            let off = read_uint(b, &mut i, os)?;
            let len = read_uint(b, &mut i, lsz)?;
            if id == primary {
                if method != 0 {
                    return Err(Error::Unsupported(
                        "AVIF item data not in the file (idat / item construction)",
                    ));
                }
                let a = (base + off) as usize;
                let z = if len == 0 { b.len() } else { a + len as usize };
                d.extend_from_slice(
                    b.get(a..z)
                        .ok_or_else(|| bad("item extent past the file"))?,
                );
            }
        }
        if id == primary {
            data = Some(d);
        }
        if i > le {
            return Err(bad("iloc overrun"));
        }
    }
    let data = data.ok_or_else(|| bad("primary item has no location"))?;
    // Properties (first ispe / colr / av1C in ipco: single-image files).
    let (_, ips, ipe) = find(b"iprp").ok_or_else(|| bad("no iprp"))?;
    let (mut width, mut height, mut matrix, mut full_range, mut cfg) =
        (0, 0, None, None, Vec::new());
    for (t, s, e) in boxes(b, ips, ipe)? {
        if &t != b"ipco" {
            continue;
        }
        for (pt, s2, e2) in boxes(b, s, e)? {
            match &pt {
                b"ispe" if width == 0 => {
                    width = be32(b, s2 + 4);
                    height = be32(b, s2 + 8);
                }
                b"colr" if &b[s2..s2 + 4] == b"nclx" => {
                    matrix = Some(be16(b, s2 + 8));
                    full_range = Some(b[s2 + 10] >> 7 == 1);
                }
                b"av1C" if cfg.is_empty() => cfg = b[(s2 + 4).min(e2)..e2].to_vec(),
                _ => {}
            }
        }
    }
    if width == 0 || height == 0 {
        return Err(bad("no ispe (image size)"));
    }
    Ok(Avif {
        width,
        height,
        data,
        config_obus: cfg,
        matrix,
        full_range,
    })
}

/// (width, height) of an AVIF file.
pub fn size(b: &[u8]) -> Result<(u32, u32)> {
    parse(b).map(|a| (a.width, a.height))
}

/// 8-bit Y'CbCr planes to packed RGB (`out` w x h x 3): the matrix (BT.601 / BT.709 / identity),
/// full or limited range; 4:2:0 / 4:2:2 chroma (ss_x, ss_y) upsampled bilinearly (chroma centred:
/// libavif's default through libyuv).
#[allow(clippy::too_many_arguments)]
pub fn yuv_to_rgb(
    y: &[u8],
    ys: usize,
    u: &[u8],
    v: &[u8],
    cs: usize,
    (w, h): (usize, usize),
    (ss_x, ss_y): (bool, bool),
    matrix: u16,
    full_range: bool,
    out: &mut [u8],
) {
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114), // 5, 6, unspecified: BT.601
    };
    let kg = 1.0 - kr - kb;
    let (cr_r, cb_b) = (2.0 * (1.0 - kr), 2.0 * (1.0 - kb));
    let (cb_g, cr_g) = (cb_b * kb / kg, cr_r * kr / kg);
    let (yo, ysc, csc) = if full_range {
        (0.0, 1.0, 1.0)
    } else {
        (16.0, 255.0 / 219.0, 255.0 / 224.0)
    };
    // round(x) clamped to 0..=255 == floor(clamp(x) + 0.5) (the cast truncates): vectorises
    // (f32::round does not), same results.
    let clamp = |x: f32| (x.clamp(0.0, 255.0) + 0.5) as u8;
    let (cw, chh) = (
        if ss_x { w.div_ceil(2) } else { w },
        if ss_y { h.div_ceil(2) } else { h },
    );
    // Bilinear chroma (libavif's default via libyuv): chroma samples centred between their luma
    // pairs, weights 3/4, 1/4, clamped at the edges. Separable: each chroma row upsampled
    // horizontally once (cached: rows advance monotonically), then a vertical blend per output row;
    // the same expression order as a per-pixel 2 x 2 blend, so results are bit-identical.
    let taps = |p: usize, sub: bool, n: usize| -> (usize, usize, f32) {
        if !sub {
            return (p, p, 1.0);
        }
        let k = p / 2;
        if p.is_multiple_of(2) {
            (
                k.saturating_sub(1).min(n - 1),
                k.min(n - 1),
                if k == 0 { 0.0 } else { 0.25 },
            )
        } else {
            (k.min(n - 1), (k + 1).min(n - 1), 0.75)
        }
    };
    let ht: Vec<(usize, usize, f32)> = (0..w).map(|c| taps(c, ss_x, cw)).collect();
    let hup = |pl: &[u8], row: usize, out: &mut Vec<f32>| {
        let r = &pl[row * cs..row * cs + cw];
        out.clear();
        out.extend(
            ht.iter()
                .map(|&(c0, c1, wc)| r[c0] as f32 * wc + r[c1] as f32 * (1.0 - wc)),
        );
    };
    // Cache of horizontally upsampled chroma rows: (row index, U, V) x 2.
    let mut cache: [(usize, Vec<f32>, Vec<f32>); 2] = [
        (usize::MAX, Vec::with_capacity(w), Vec::with_capacity(w)),
        (usize::MAX, Vec::with_capacity(w), Vec::with_capacity(w)),
    ];
    let get = |row: usize, cache: &mut [(usize, Vec<f32>, Vec<f32>); 2]| -> usize {
        for (k, e) in cache.iter().enumerate() {
            if e.0 == row {
                return k;
            }
        }
        // Replace the entry with the smaller row (rows only advance).
        let k = if cache[0].0 == usize::MAX || (cache[1].0 != usize::MAX && cache[0].0 < cache[1].0)
        {
            0
        } else {
            1
        };
        let (_, ub, vb) = &mut cache[k];
        hup(u, row, ub);
        hup(v, row, vb);
        cache[k].0 = row;
        k
    };
    let (mut ur, mut vr) = (vec![0f32; w], vec![0f32; w]);
    let (mut pr, mut pg, mut pb) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
    for r in 0..h {
        let (r0, r1, wr) = taps(r, ss_y, chh);
        let k0 = get(r0, &mut cache);
        let k1 = get(r1, &mut cache);
        {
            let (u0, v0) = (&cache[k0].1, &cache[k0].2);
            let (u1, v1) = (&cache[k1].1, &cache[k1].2);
            for c in 0..w {
                ur[c] = u0[c] * wr + u1[c] * (1.0 - wr);
                vr[c] = v0[c] * wr + v1[c] * (1.0 - wr);
            }
        }
        let yrow = &y[r * ys..r * ys + w];
        let orow = &mut out[r * w * 3..(r + 1) * w * 3];
        if matrix == 0 {
            for c in 0..w {
                orow[c * 3] = clamp(vr[c]);
                orow[c * 3 + 1] = yrow[c];
                orow[c * 3 + 2] = clamp(ur[c]);
            }
            continue;
        }
        // Planar first (vectorises), then interleave.
        for c in 0..w {
            let yy = (yrow[c] as f32 - yo) * ysc;
            let cb = (ur[c] - 128.0) * csc;
            let crv = (vr[c] - 128.0) * csc;
            pr[c] = clamp(yy + cr_r * crv);
            pg[c] = clamp(yy - cb_g * cb - cr_g * crv);
            pb[c] = clamp(yy + cb_b * cb);
        }
        for (c, px) in orow.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            px[0] = pr[c];
            px[1] = pg[c];
            px[2] = pb[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-pixel form (the reference the separable yuv_to_rgb must equal bit for bit).
    #[allow(clippy::too_many_arguments)]
    fn per_pixel(
        y: &[u8],
        ys: usize,
        u: &[u8],
        v: &[u8],
        cs: usize,
        (w, h): (usize, usize),
        (sx, sy): (bool, bool),
        out: &mut [u8],
    ) {
        let (kr, kb) = (0.299f32, 0.114f32);
        let kg = 1.0 - kr - kb;
        let (cr_r, cb_b) = (2.0 * (1.0 - kr), 2.0 * (1.0 - kb));
        let (cb_g, cr_g) = (cb_b * kb / kg, cr_r * kr / kg);
        let clamp = |x: f32| x.round().clamp(0.0, 255.0) as u8;
        let (cw, chh) = (
            if sx { w.div_ceil(2) } else { w },
            if sy { h.div_ceil(2) } else { h },
        );
        let taps = |p: usize, sub: bool, n: usize| -> (usize, usize, f32) {
            if !sub {
                return (p, p, 1.0);
            }
            let k = p / 2;
            if p.is_multiple_of(2) {
                (
                    k.saturating_sub(1).min(n - 1),
                    k.min(n - 1),
                    if k == 0 { 0.0 } else { 0.25 },
                )
            } else {
                (k.min(n - 1), (k + 1).min(n - 1), 0.75)
            }
        };
        let sample = |pl: &[u8], r: usize, c: usize| -> f32 {
            let (r0, r1, wr) = taps(r, sy, chh);
            let (c0, c1, wc) = taps(c, sx, cw);
            let a = |rr: usize, cc: usize| pl[rr * cs + cc] as f32;
            let top = a(r0, c0) * wc + a(r0, c1) * (1.0 - wc);
            let bot = a(r1, c0) * wc + a(r1, c1) * (1.0 - wc);
            top * wr + bot * (1.0 - wr)
        };
        for r in 0..h {
            for c in 0..w {
                let yy = y[r * ys + c] as f32;
                let cb = sample(u, r, c) - 128.0;
                let crv = sample(v, r, c) - 128.0;
                let o = (r * w + c) * 3;
                out[o] = clamp(yy + cr_r * crv);
                out[o + 1] = clamp(yy - cb_g * cb - cr_g * crv);
                out[o + 2] = clamp(yy + cb_b * cb);
            }
        }
    }

    #[test]
    fn separable_conversion_equals_per_pixel() {
        for &(w, h, sx, sy) in &[
            (37usize, 23usize, true, true),
            (40, 20, true, false),
            (17, 9, false, false),
        ] {
            let (cw, ch) = (
                if sx { w.div_ceil(2) } else { w },
                if sy { h.div_ceil(2) } else { h },
            );
            let rnd = |i: usize| ((i * 2654435761) >> 7) as u8;
            let (ys, cs) = (w + 3, cw + 5);
            let y: Vec<u8> = (0..ys * h).map(rnd).collect();
            let u: Vec<u8> = (0..cs * ch).map(|i| rnd(i + 99)).collect();
            let v: Vec<u8> = (0..cs * ch).map(|i| rnd(i + 7777)).collect();
            let (mut a, mut b) = (vec![0u8; w * h * 3], vec![0u8; w * h * 3]);
            yuv_to_rgb(&y, ys, &u, &v, cs, (w, h), (sx, sy), 6, true, &mut a);
            per_pixel(&y, ys, &u, &v, cs, (w, h), (sx, sy), &mut b);
            assert_eq!(a, b, "{w} x {h} ss {sx} {sy}");
        }
    }
}
