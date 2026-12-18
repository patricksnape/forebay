//! YOLO Mosaic + RandomPerspective + RandomHSV + RandomFlip on the CPU
//! (forebay.kernels.mosaic.mosaic_compose) from forebay_plan::augment::mosaic_tables: per output
//! pixel the flipped column's source point on the 2s x 2s canvas (float32, IEEE-rounded steps),
//! grid_sample's bilinear over the 4 patches (else the fill), rounded half to even; then
//! OpenCV's 8-bit RGB -> HSV (fixed-point tables), the image's LUTs and float32 HSV -> RGB
//! (truncation).
use forebay_plan::augment::{MosaicTables, mosaic_hsv_tables};
use rayon::prelude::*;

use crate::Result;
use forebay_core::simd::multiversion;

/// One batch's composition inputs.
struct Compose<'a> {
    img: &'a [u8],
    t: &'a MosaicTables,
    tabs: Vec<i32>,
    s: usize,
    fill: f32,
    hsv: bool,
}

/// Compose the mosaics of `img` (uint8 [B, 3, s, s], contiguous) into `out` (same shape) from the
/// batch's tables; `fill` the canvas fill, `hsv` whether RandomHSV applies. Runs on the calling
/// thread's rayon pool.
pub fn compose(
    img: &[u8],
    t: &MosaicTables,
    s: usize,
    fill: f32,
    hsv: bool,
    out: &mut [u8],
) -> Result<()> {
    let b = t.flip.len();
    let n = 3 * s * s;
    if img.len() != b * n || out.len() != b * n || t.prm.len() != 6 * b || t.rect.len() != 28 * b {
        return Err(format!(
            "mosaic: uint8 [{b}, 3, {s}, {s}] images and tables expected, got {} elements",
            img.len()
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let c = Compose {
        img,
        t,
        tabs: mosaic_hsv_tables(),
        s,
        fill,
        hsv,
    };
    out.par_chunks_mut(n)
        .enumerate()
        .for_each(|(i, o)| compose_image(&c, i, o));
    Ok(())
}

/// Where canvas texel (xi, yi) of image b comes from: (inside the canvas, covered by a patch,
/// the covering patch's offset of channel 0 in the images). The patches do not overlap; the last
/// hit wins, as the reference composes them.
#[inline(always)]
fn texel(rect: &[i32], s: usize, xi: i32, yi: i32) -> (bool, bool, usize) {
    let cw = 2 * s as i32;
    let inside = xi >= 0 && xi < cw && yi >= 0 && yi < cw;
    let (mut hit, mut off) = (false, 0usize);
    for r in rect.as_chunks::<7>().0 {
        let h = inside && xi >= r[0] && xi < r[2] && yi >= r[1] && yi < r[3];
        if h {
            let (src, dx, dy) = (r[4] as usize, r[5], r[6]);
            off = (src * 3 * s + (yi + dy) as usize) * s + (xi + dx) as usize;
            hit = true;
        }
    }
    (inside, hit, off)
}

/// Channel `ch` of a tap located by [`texel`], minus the fill (0 outside the canvas).
#[inline(always)]
fn sample(c: &Compose<'_>, (inside, hit, off): (bool, bool, usize), ch: usize, fill: f32) -> f32 {
    let v = if hit {
        c.img[off + ch * c.s * c.s] as f32
    } else {
        fill
    };
    if inside { v - fill } else { 0.0 }
}

/// The offset of texel (x0, y0)'s channel 0 when one patch covers all of (x0 | x0 + 1, y0 | y0 + 1)
/// (patches lie inside the canvas and do not overlap: that patch is every tap's).
#[inline(always)]
fn cover(rect: &[i32], s: usize, x0: i32, y0: i32) -> Option<usize> {
    for r in rect.as_chunks::<7>().0 {
        if x0 >= r[0] && x0 + 1 < r[2] && y0 >= r[1] && y0 + 1 < r[3] {
            let (src, dx, dy) = (r[4] as usize, r[5], r[6]);
            return Some((src * 3 * s + (y0 + dy) as usize) * s + (x0 + dx) as usize);
        }
    }
    None
}

multiversion!(fn compose_image[](c: &Compose<'_>, b: usize, out: &mut [u8]) => compose_body);

/// mosaic_compose on output image b.
#[inline(always)]
fn compose_body(c: &Compose<'_>, b: usize, out: &mut [u8]) {
    let s = c.s;
    let ss = s * s;
    let p = &c.t.prm[b * 6..b * 6 + 6];
    let a: [f32; 6] = [
        p[0] as f32,
        p[1] as f32,
        p[2] as f32,
        p[3] as f32,
        p[4] as f32,
        p[5] as f32,
    ];
    let rect = &c.t.rect[b * 28..b * 28 + 28];
    let lut = &c.t.lut[b * 768..b * 768 + 768];
    let flip = c.t.flip[b] != 0;
    let cwf = (2 * s) as f32;
    let fill = c.fill;
    let tabs = &c.tabs;
    for yo in 0..s {
        let yf = yo as f32;
        for xo in 0..s {
            let xs = if flip { s - 1 - xo } else { xo };
            let xf = xs as f32;
            let sx = a[0] * xf + a[1] * yf + a[2];
            let sy = a[3] * xf + a[4] * yf + a[5];
            let gx = (2.0 * sx + 1.0) / cwf - 1.0;
            let gy = (2.0 * sy + 1.0) / cwf - 1.0;
            let ix = (gx + 1.0).mul_add(cwf, -1.0) / 2.0;
            let iy = (gy + 1.0).mul_add(cwf, -1.0) / 2.0;
            let (x0f, y0f) = (ix.floor(), iy.floor());
            let (x0, y0) = (x0f as i32, y0f as i32);
            let w_nw = (x0f + 1.0 - ix) * (y0f + 1.0 - iy);
            let w_ne = (ix - x0f) * (y0f + 1.0 - iy);
            let w_sw = (x0f + 1.0 - ix) * (iy - y0f);
            let w_se = (ix - x0f) * (iy - y0f);
            // Channel ch of the 4 taps minus the fill (0 outside the canvas: zero padding). When one
            // patch covers all 4 (most pixels), they are its texels at (x0, y0) + (0 | 1, 0 | s).
            let mut rgb = [0i32; 3];
            if let Some(off) = cover(rect, s, x0, y0) {
                for (ch, q) in rgb.iter_mut().enumerate() {
                    let p = &c.img[off + ch * ss..];
                    let v = (p[0] as f32 - fill) * w_nw;
                    let v = (p[1] as f32 - fill).mul_add(w_ne, v);
                    let v = (p[s] as f32 - fill).mul_add(w_sw, v);
                    let v = (p[s + 1] as f32 - fill).mul_add(w_se, v);
                    *q = (v + fill).round_ties_even().clamp(0.0, 255.0) as i32;
                }
            } else {
                let taps = [
                    texel(rect, s, x0, y0),
                    texel(rect, s, x0 + 1, y0),
                    texel(rect, s, x0, y0 + 1),
                    texel(rect, s, x0 + 1, y0 + 1),
                ];
                for (ch, q) in rgb.iter_mut().enumerate() {
                    let v = sample(c, taps[0], ch, fill) * w_nw;
                    let v = sample(c, taps[1], ch, fill).mul_add(w_ne, v);
                    let v = sample(c, taps[2], ch, fill).mul_add(w_sw, v);
                    let v = sample(c, taps[3], ch, fill).mul_add(w_se, v);
                    *q = (v + fill).round_ties_even().clamp(0.0, 255.0) as i32;
                }
            }
            let o = yo * s + xo;
            if !c.hsv {
                for ch in 0..3 {
                    out[ch * ss + o] = rgb[ch] as u8;
                }
                continue;
            }
            let [r, g, bb] = rgb;
            let v = r.max(g).max(bb);
            let diff = v - r.min(g).min(bb);
            let vr = if v == r { -1 } else { 0 };
            let vg = if v == g { -1 } else { 0 };
            let sat = (diff * tabs[v as usize] + 2048) >> 12;
            let h =
                (vr & (g - bb)) + (!vr & ((vg & (bb - r + 2 * diff)) + (!vg & (r - g + 4 * diff))));
            let h = (h * tabs[256 + diff as usize] + 2048) >> 12;
            let h = h + if h < 0 { 180 } else { 0 };
            let h2 = lut[h as usize] as f32;
            let s2 = lut[256 + sat as usize] as f32;
            let v2 = lut[512 + v as usize] as f32;
            let hh = h2 * (0.033_333_333_333_333_33_f64 as f32);
            let sv = s2 * (0.003_921_568_627_450_98_f64 as f32);
            let vv = v2 * (0.003_921_568_627_450_98_f64 as f32);
            let hh = if hh >= 6.0 { hh - 6.0 } else { hh };
            let sector = hh.floor() as i32;
            let f = hh - sector as f32;
            let sector = if sector >= 6 { 0 } else { sector };
            let t = [
                vv,
                vv * (1.0 - sv),
                vv * (1.0 - sv * f),
                vv * (1.0 - sv * (1.0 - f)),
            ];
            // OpenCV's sector table: the (r, g, b) entries of {v, p, q, t}.
            const SECT: [[usize; 3]; 6] = [
                [0, 3, 1],
                [2, 0, 1],
                [1, 0, 3],
                [1, 2, 0],
                [3, 1, 0],
                [0, 1, 2],
            ];
            let e = SECT[sector.clamp(0, 5) as usize];
            let gray = s2 == 0.0;
            for ch in 0..3 {
                let x = if gray { vv } else { t[e[ch]] };
                out[ch * ss + o] = (x * 255.0).trunc().clamp(0.0, 255.0) as u8;
            }
        }
    }
}
