//! The CPU form of forebay.kernels.image.image_crop_resize_px: one image's crop and resize for any sample layout,
//! with the kernel's arithmetic (f32, the same operations in the same order), so CPU and GPU lanes agree.

use forebay_codec::image::native::{Depth, Pixels};

/// A crop of a whole decoded image: [x, y, w, h] in its pixels, and the kernel's flip flags (1: mirror, 2: pad
/// black past the image).
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    pub rect: [f32; 4],
    pub flags: i32,
}

fn cubic(x: f32) -> f32 {
    let a = -0.5f32;
    let t = x.abs();
    let near = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let far = ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a;
    if t < 1.0 {
        near
    } else if t < 2.0 {
        far
    } else {
        0.0
    }
}

/// Sample `k` of pixel `i` (interleaved `channels`) of `src`, as f32.
#[inline]
fn sample(src: &[u8], px: Pixels, i: usize, k: usize) -> f32 {
    let at = (i * px.channels as usize + k) * px.depth.bytes();
    match px.depth {
        Depth::U8 => src[at] as f32,
        Depth::U16 => u16::from_ne_bytes([src[at], src[at + 1]]) as f32,
        Depth::F32 => f32::from_ne_bytes([src[at], src[at + 1], src[at + 2], src[at + 3]]),
    }
}

#[inline]
fn store(out: &mut [u8], depth: Depth, i: usize, v: f32) {
    let at = i * depth.bytes();
    match depth {
        Depth::U8 => out[at] = v.round_ties_even().clamp(0.0, 255.0) as u8,
        Depth::U16 => out[at..at + 2]
            .copy_from_slice(&(v.round_ties_even().clamp(0.0, 65535.0) as u16).to_ne_bytes()),
        Depth::F32 => out[at..at + 4].copy_from_slice(&v.to_ne_bytes()),
    }
}

/// Crop and resize `src` (`w` x `h`, interleaved `px`) into `out`: planar [C, dh, dw] of `px`'s depth. `mode` is
/// the interpolation's kernel mode (0 bilinear footprint average, 1 antialiased bicubic, 2 area, 3 nearest).
#[allow(clippy::too_many_arguments)]
pub fn crop_resize(
    src: &[u8],
    w: u32,
    h: u32,
    px: Pixels,
    crop: Crop,
    mode: i32,
    (dh, dw): (u32, u32),
    out: &mut [u8],
) {
    let [cx, cy, cw, chh] = crop.rect;
    let (wi, hi) = (w as i32, h as i32);
    let (wf, hf) = (w as f32, h as f32);
    let sx = cw / dw as f32;
    let sy = chh / dh as f32;
    let nx = (sx.ceil() as i32).clamp(1, 4);
    let ny = (sy.ceil() as i32).clamp(1, 4);
    let pad = crop.flags & 2 != 0;
    let plane = dw as usize * dh as usize;
    let c = px.channels as usize;
    let at = |x: i32, y: i32| (y * wi + x) as usize;
    for k in 0..c {
        let out = &mut out[k * plane * px.depth.bytes()..(k + 1) * plane * px.depth.bytes()];
        for dy in 0..dh as i32 {
            for dx in 0..dw as i32 {
                let ox = if crop.flags & 1 != 0 {
                    dw as i32 - 1 - dx
                } else {
                    dx
                };
                let mut acc = 0f32;
                match mode {
                    1 => {
                        let fsx = sx.max(1.0);
                        let fsy = sy.max(1.0);
                        let ntx = ((4.0 * fsx).ceil() as i32).min(24);
                        let nty = ((4.0 * fsy).ceil() as i32).min(24);
                        let ccx = cx + (ox as f32 + 0.5) * sx;
                        let ccy = cy + (dy as f32 + 0.5) * sy;
                        let bx0 = (ccx - 2.0 * fsx + 0.5).floor().max(0.0);
                        let by0 = (ccy - 2.0 * fsy + 0.5).floor().max(0.0);
                        let bx1 = (ccx + 2.0 * fsx + 0.5).floor().min(wf);
                        let by1 = (ccy + 2.0 * fsy + 0.5).floor().min(hf);
                        let inside = !pad || (ccx >= 0.0 && ccy >= 0.0 && ccx <= wf && ccy <= hf);
                        let mut sumx = 0f32;
                        for i in 0..ntx {
                            let xx = bx0 + i as f32;
                            if xx < bx1 {
                                sumx += cubic((xx - ccx + 0.5) / fsx);
                            }
                        }
                        let mut sumy = 0f32;
                        for j in 0..nty {
                            let yy = by0 + j as f32;
                            let wy = if yy < by1 {
                                cubic((yy - ccy + 0.5) / fsy)
                            } else {
                                0.0
                            };
                            sumy += wy;
                            for i in 0..ntx {
                                let xx = bx0 + i as f32;
                                let wx = if xx < bx1 {
                                    cubic((xx - ccx + 0.5) / fsx)
                                } else {
                                    0.0
                                };
                                if inside && xx < bx1 && yy < by1 {
                                    acc += wy * wx * sample(src, px, at(xx as i32, yy as i32), k);
                                }
                            }
                        }
                        acc *= if inside {
                            1.0 / (sumx * sumy).max(1e-12)
                        } else {
                            0.0
                        };
                    }
                    2 => {
                        let fx0 = cx + ox as f32 * sx;
                        let fy0 = cy + dy as f32 * sy;
                        let (ax0, ay0) = (fx0.floor(), fy0.floor());
                        let ntx = sx.ceil() as i32 + 1;
                        let nty = sy.ceil() as i32 + 1;
                        for j in 0..nty {
                            let yy = ay0 + j as f32;
                            let wy = ((yy + 1.0).min(fy0 + sy) - yy.max(fy0)).max(0.0);
                            let yin = yy >= 0.0 && yy < hf;
                            let yi = yy.clamp(0.0, hf - 1.0) as i32;
                            for i in 0..ntx {
                                let xx = ax0 + i as f32;
                                let wx = ((xx + 1.0).min(fx0 + sx) - xx.max(fx0)).max(0.0);
                                let xin = xx >= 0.0 && xx < wf;
                                let xi = xx.clamp(0.0, wf - 1.0) as i32;
                                let take = wx * wy > 0.0 && (!pad || (xin && yin));
                                if take {
                                    acc += wx * wy * sample(src, px, at(xi, yi), k);
                                }
                            }
                        }
                        acc *= 1.0 / (sx * sy);
                    }
                    3 => {
                        let xx = (ox as f32 + 0.5).mul_add(sx, cx).floor();
                        let yy = (dy as f32 + 0.5).mul_add(sy, cy).floor();
                        let take = !pad || (xx >= 0.0 && xx < wf && yy >= 0.0 && yy < hf);
                        let xi = xx.clamp(0.0, wf - 1.0) as i32;
                        let yi = yy.clamp(0.0, hf - 1.0) as i32;
                        if take {
                            acc = sample(src, px, at(xi, yi), k);
                        }
                    }
                    _ => {
                        for j in 0..ny {
                            for i in 0..nx {
                                let x = cx + (ox as f32 + (i as f32 + 0.5) / nx as f32) * sx - 0.5;
                                let y = cy + (dy as f32 + (j as f32 + 0.5) / ny as f32) * sy - 0.5;
                                if pad && (x < -0.5 || y < -0.5 || x > wf - 0.5 || y > hf - 0.5) {
                                    continue;
                                }
                                let xc = x.clamp(0.0, wf - 1.0);
                                let yc = y.clamp(0.0, hf - 1.0);
                                let (x0, y0) = (xc as i32, yc as i32);
                                let (x1, y1) = ((x0 + 1).min(wi - 1), (y0 + 1).min(hi - 1));
                                let (fx, fy) = (xc - x0 as f32, yc - y0 as f32);
                                let a = sample(src, px, at(x0, y0), k);
                                let bb = sample(src, px, at(x1, y0), k);
                                let cc = sample(src, px, at(x0, y1), k);
                                let d = sample(src, px, at(x1, y1), k);
                                acc += (a * (1.0 - fx) + bb * fx) * (1.0 - fy)
                                    + (cc * (1.0 - fx) + d * fx) * fy;
                            }
                        }
                        acc *= 1.0 / (nx * ny) as f32;
                    }
                }
                store(out, px.depth, (dy * dw as i32 + dx) as usize, acc);
            }
        }
    }
}
