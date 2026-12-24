//! RandAugment on one uint8 image (forebay.kernels.randaugment: randaugment_hist, _lut, _mean and
//! _apply, one layer at a time): PIL's LUT ops, affine (bilinear, edge-clamped taps, fill outside,
//! truncated) and blends with a degenerate image, all integer or exactly rounded as the kernels
//! (their fused multiply-adds included), so the output equals the GPU's.
use forebay_plan::augment::{LutOp, RaKind, RaOp, ra_geo_matrix};

use crate::sampling::{Map, mapped};

/// PIL's luma of 8-bit RGB (`(r 19595 + g 38470 + b 7471 + 0x8000) >> 16`).
#[inline(always)]
fn gray(r: u8, g: u8, b: u8) -> u8 {
    ((r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16) as u8
}

/// R, G, B and gray histograms of a contiguous [3, H, W] image.
#[inline(always)]
fn histograms(x: &[u8], hw: usize) -> [[u32; 256]; 4] {
    let mut h = [[0u32; 256]; 4];
    let (r, rest) = x.split_at(hw);
    let (g, b) = rest.split_at(hw);
    for i in 0..hw {
        h[0][r[i] as usize] += 1;
        h[1][g[i] as usize] += 1;
        h[2][b[i] as usize] += 1;
        h[3][gray(r[i], g[i], b[i]) as usize] += 1;
    }
    h
}

/// One channel's table of a LUT op (randaugment_lut) from its histogram; `a` the argument.
fn lut(op: LutOp, a: f64, hist: &[u32; 256]) -> [u8; 256] {
    let a = a as i64; // (the args as .long(): truncation)
    let mut t: [i64; 256] = std::array::from_fn(|v| v as i64);
    match op {
        LutOp::Identity => {}
        LutOp::Invert => t.iter_mut().for_each(|v| *v = 255 - *v),
        LutOp::Posterize => {
            let bits = a.min(8);
            let mask = !((1i64 << (8 - bits)) - 1) & 0xFF;
            t.iter_mut().for_each(|v| *v &= mask);
        }
        LutOp::Solarize => t.iter_mut().for_each(|v| {
            if *v >= a {
                *v = 255 - *v
            }
        }),
        LutOp::SolarizeAdd => t.iter_mut().for_each(|v| {
            if *v < 128 {
                *v = (*v + a).min(255)
            }
        }),
        LutOp::AutoContrast => {
            let nz = |v: &usize| hist[*v] > 0;
            let lo = (0..256).find(nz).map_or(256, |v| v as i64);
            let hi = (0..256).rev().find(nz).map_or(-1, |v| v as i64);
            if hi > lo {
                let scale = 255.0 / (hi - lo).max(1) as f64;
                let offset = -(lo as f64) * scale;
                for (v, o) in t.iter_mut().enumerate() {
                    // (two roundings, as torch: v x scale, then + offset; truncated)
                    let r = (v as f64 * scale + offset).trunc();
                    *o = r.clamp(0.0, 255.0) as i64;
                }
            }
        }
        LutOp::Equalize => {
            let last = (0..256).rev().find(|&v| hist[v] > 0);
            let total: i64 = hist.iter().map(|&c| c as i64).sum();
            let at_last = last.map_or(0, |v| hist[v] as i64);
            let step = (total - at_last) / 255;
            let nonzero = hist.iter().filter(|&&c| c > 0).count();
            if step > 0 && nonzero > 1 {
                let mut cum = 0i64;
                for (v, o) in t.iter_mut().enumerate() {
                    *o = ((step / 2 + cum) / step).min(255);
                    cum += hist[v] as i64;
                }
            }
        }
    }
    t.map(|v| v as u8)
}

/// `d + f (v - d)` truncated and clamped to 0..255 (`_blendf(d, v, f)`: PIL's Image.blend in
/// float32; the kernel's fused multiply-add).
#[inline(always)]
fn blend(d: f32, v: f32, f: f32) -> u8 {
    f.mul_add(v - d, d).trunc().clamp(0.0, 255.0) as u8
}

/// Apply one layer's `op` (argument `arg`) to the contiguous [3, h, w] image `x`, into `y`
/// (`y` keeps `x` for a LUT op: it is applied in place and the result is in `x`). Returns whether
/// the result is in `y`.
#[inline(always)]
fn layer(
    x: &mut [u8],
    y: &mut [u8],
    op: RaOp,
    arg: f64,
    fill: [i32; 3],
    h: usize,
    w: usize,
) -> bool {
    let hw = h * w;
    let hist = op.needs_hist().then(|| histograms(x, hw));
    match op.kind() {
        RaKind::Skip => false,
        RaKind::Lut => {
            let hz = [[0u32; 256]; 4];
            let hs = hist.as_ref().unwrap_or(&hz);
            for c in 0..3 {
                let t = lut(op.lut(), arg, &hs[c]);
                x[c * hw..(c + 1) * hw]
                    .iter_mut()
                    .for_each(|v| *v = t[*v as usize]);
            }
            false
        }
        RaKind::Geo => {
            affine(
                x,
                y,
                &ra_geo_matrix(op, arg, w as f64, h as f64).map(|v| v as f32),
                fill,
                h,
                w,
            );
            true
        }
        kind => {
            let f = arg as f32;
            // The gray mean PIL's contrast blends with: floor(sum(v x gray hist) / HW + 0.5).
            let mean = hist.as_ref().map_or(0.0, |hs| {
                let tot: i64 = hs[3]
                    .iter()
                    .enumerate()
                    .map(|(v, &c)| v as i64 * c as i64)
                    .sum();
                (tot as f64 / hw as f64 + 0.5).floor() as i32 as f32
            });
            degenerate_blend(x, y, kind, f, mean, h, w);
            true
        }
    }
}

/// PIL's affine of x into y: output pixel centre -> input through m, bilinear over edge-clamped
/// taps in float32, the fill outside the image, floored (at most one level from PIL's float64).
#[inline(always)]
fn affine(x: &[u8], y: &mut [u8], m: &Map, fill: [i32; 3], h: usize, w: usize) {
    let hw = h * w;
    let (wl, hl) = (w as i32 - 1, h as i32 - 1);
    for oy in 0..h {
        let yy = oy as f32 + 0.5;
        for ox in 0..w {
            let (ux, uy) = mapped(m, ox as f32 + 0.5, yy);
            let inside = ux >= 0.0 && ux < w as f32 && uy >= 0.0 && uy < h as f32;
            let (sx, sy) = (ux - 0.5, uy - 0.5);
            let (x0f, y0f) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0f, sy - y0f);
            let (x0, y0) = (x0f as i32, y0f as i32);
            let xa = x0.clamp(0, wl) as usize;
            let xb = x0.saturating_add(1).clamp(0, wl) as usize;
            let ya = y0.clamp(0, hl) as usize;
            let yb = y0.saturating_add(1).clamp(0, hl) as usize;
            let o = oy * w + ox;
            for c in 0..3 {
                let p = &x[c * hw..(c + 1) * hw];
                let v = if inside {
                    let (t0, t1) = (p[ya * w + xa] as f32, p[ya * w + xb] as f32);
                    let (b0, b1) = (p[yb * w + xa] as f32, p[yb * w + xb] as f32);
                    let top = t0.mul_add(1.0 - fx, t1 * fx);
                    let bot = b0.mul_add(1.0 - fx, b1 * fx);
                    top.mul_add(1.0 - fy, bot * fy)
                } else {
                    fill[c] as f32
                };
                y[c * hw + o] = v.floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Blend x with its degenerate image (Brightness: black, Color: gray, Contrast: the gray mean,
/// Sharpness: PIL's SMOOTH 3 x 3 filter, edges unchanged) by factor f, into y.
#[inline(always)]
fn degenerate_blend(x: &[u8], y: &mut [u8], kind: RaKind, f: f32, mean: f32, h: usize, w: usize) {
    let hw = h * w;
    let (r, g, b) = (&x[..hw], &x[hw..2 * hw], &x[2 * hw..3 * hw]);
    for c in 0..3 {
        let p = &x[c * hw..(c + 1) * hw];
        let out = &mut y[c * hw..(c + 1) * hw];
        match kind {
            RaKind::Brightness => {
                for (o, &v) in out.iter_mut().zip(p) {
                    *o = blend(0.0, v as f32, f);
                }
            }
            RaKind::Color => {
                for i in 0..hw {
                    out[i] = blend(gray(r[i], g[i], b[i]) as f32, p[i] as f32, f);
                }
            }
            RaKind::Contrast => {
                for (o, &v) in out.iter_mut().zip(p) {
                    *o = blend(mean, v as f32, f);
                }
            }
            _ => {
                for yy in 0..h {
                    let (yu, yd) = (yy.saturating_sub(1), (yy + 1).min(h - 1));
                    for xx in 0..w {
                        let v = p[yy * w + xx] as f32;
                        let edge = xx == 0 || yy == 0 || xx == w - 1 || yy == h - 1;
                        let d = if edge {
                            v
                        } else {
                            let (xl, xr) = (xx - 1, xx + 1);
                            let q = |yi: usize, xi: usize| p[yi * w + xi] as f32;
                            // (integers below 2^24: exact in any order)
                            let s = q(yu, xl)
                                + q(yu, xx)
                                + q(yu, xr)
                                + q(yy, xl)
                                + 5.0 * v
                                + q(yy, xr)
                                + q(yd, xl)
                                + q(yd, xx)
                                + q(yd, xr);
                            (s / 13.0 + 0.5).floor().clamp(0.0, 255.0)
                        };
                        out[yy * w + xx] = blend(d, v, f);
                    }
                }
            }
        }
    }
}

/// Apply `layers` (per layer: the op, None when not applied, and its argument) to the contiguous
/// [3, h, w] image in `a`, `b` a scratch of the same size. Returns the buffer holding the result
/// (`a` or `b`).
#[inline(always)]
pub fn apply<'b>(
    a: &'b mut [u8],
    b: &'b mut [u8],
    layers: &[(Option<RaOp>, f64)],
    fill: [i32; 3],
    h: usize,
    w: usize,
) -> &'b [u8] {
    let (mut cur, mut other) = (a, b);
    for &(op, arg) in layers {
        if let Some(op) = op
            && layer(cur, other, op, arg, fill, h, w)
        {
            std::mem::swap(&mut cur, &mut other);
        }
    }
    cur
}
