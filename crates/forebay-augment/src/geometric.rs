//! The geometric targets on the CPU (forebay.kernels.geometric: geometric_warp, geometric_points,
//! geometric_boxes, geometric_intrinsics) through the batch's draws and per-image tables
//! (forebay_plan::augment: geometric_params, warp_params, point_maps, point_perm,
//! intrinsics_maps), with the kernels' arithmetic: the warp's grid in float64 normalised to
//! float32, grid_sample's unnormalisation, bilinear in PyTorch's corner order or nearest (the pixel
//! under the sample point, as the image decoder's nearest resize), uint8 rounded half to even;
//! points through float32 maps in torch's operation order.
use forebay_plan::augment::{
    BETWEEN_PARAMS, GeoOp, GeoParams, WARP_PARAMS, WarpFlag, geometric_params,
};
use rayon::prelude::*;

use crate::{Planes, Result, WarpElem};
use forebay_core::simd::multiversion;

/// A stage's geometric ops.
#[derive(Clone, Debug)]
pub struct Geometric {
    pub ops: Vec<GeoOp>,
    /// HFlip's point pairs (empty: no swaps).
    pub pairs: Vec<(u32, u32)>,
}

impl Geometric {
    pub fn new(ops: Vec<GeoOp>) -> Self {
        let pairs = ops
            .iter()
            .flat_map(|o| match o {
                GeoOp::HFlip { pairs, .. } => pairs.clone(),
                _ => Vec::new(),
            })
            .collect();
        Geometric { ops, pairs }
    }

    /// The draws of samples with draw keys `draws` for an h x w input.
    pub fn params(&self, draws: &[u64], h: u32, w: u32) -> Result<GeoParams> {
        geometric_params(&self.ops, draws, h, w)
    }

    /// The output size (ch, cw) for an h x w input.
    pub fn out_size(&self, h: u32, w: u32) -> Result<(u32, u32)> {
        let g = self.params(&[0], h, w)?;
        Ok((g.ch, g.cw))
    }
}

/// The images' warp: the source, the flags and the sizes.
struct Warp<'a, T> {
    x: Planes<'a, T>,
    flags: i64,
    ch: usize,
    cw: usize,
    /// Output element strides of C, H, W.
    ost: [usize; 3],
}

/// Resample `x` ([images, C, H, W], any strides) into `out` ([images, C, ch, cw] at element
/// strides `ost`, each image a contiguous block of `ost[0]` elements) through each image's
/// `prm` (float64, as many per image, forebay_plan::augment::warp_params) with WarpFlag
/// `flags`. Runs on the calling thread's rayon pool.
pub fn warp<T: WarpElem>(
    x: Planes<'_, T>,
    prm: &[f64],
    flags: i64,
    (ch, cw): (usize, usize),
    out: &mut [T],
    ost: [usize; 4],
) -> Result<()> {
    let n = x.dims[0];
    let len = prm.len() / n.max(1);
    let sized = len >= WARP_PARAMS && (len - WARP_PARAMS).is_multiple_of(BETWEEN_PARAMS);
    if (n > 0 && !sized) || prm.len() != n * len || out.len() != n * ost[0] {
        return Err(format!(
            "geometric: {} parameters / {} output elements for {n} images",
            prm.len(),
            out.len()
        ));
    }
    if n == 0 || ch * cw == 0 {
        return Ok(());
    }
    let w = Warp {
        x,
        flags,
        ch,
        cw,
        ost: [ost[1], ost[2], ost[3]],
    };
    out.par_chunks_mut(ost[0])
        .zip(prm.par_chunks(len))
        .enumerate()
        .for_each(|(i, (o, p))| warp_image(&w, i, p, o));
    Ok(())
}

multiversion!(fn warp_image[T: WarpElem](w: &Warp<'_, T>, img: usize, p: &[f64], out: &mut [T]) => warp_body[T]);

/// One axis of an output pixel's source taps (geometric_warp's per-axis arithmetic): the
/// nearest index, the two bilinear indices with their weights and in-image flags, and whether the
/// pre-affine coordinate is inside.
#[derive(Clone, Copy, Default)]
struct Axis {
    n: i32,
    n_ok: bool,
    i0: i32,
    i1: i32,
    /// Weights of i0 (i1f - i) and i1 (i - i0f).
    w0: f32,
    w1: f32,
    in0: bool,
    in1: bool,
    inside: bool,
}

impl Axis {
    /// `s` the source coordinate (float64, the map's), `q` the pre-affine one; `len` source
    /// pixels, `lim` the output extent the affine test uses.
    #[inline(always)]
    fn new(s: f64, len: usize, q: f64, lim: f64) -> Axis {
        let (lf, li) = (len as f32, len as i32);
        let g = (s / len as f64).mul_add(2.0, -1.0) as f32;
        let i = (g + 1.0).mul_add(lf, -1.0) / 2.0;
        // (nearest: the pixel under the float64 sample point, `floor(s)`; a point on a pixel boundary takes the
        // pixel it starts, as the image decoder's nearest resize does)
        let n = s.floor() as i32;
        let i0f = i.floor();
        let i0 = i0f as i32;
        let i1 = i0 + 1;
        Axis {
            n,
            n_ok: n >= 0 && n < li,
            i0,
            i1,
            w0: (i0f + 1.0) - i,
            w1: i - i0f,
            in0: i0 >= 0 && i0 < li,
            in1: i1 >= 0 && i1 < li,
            inside: q >= 0.0 && q < lim,
        }
    }
}

/// The x and y taps of output point (ox, oy) through parameters `p`; `src` the source (w, h),
/// `lim` the output (cw, ch) the affine test uses.
#[inline(always)]
fn axes(
    p: &[f64],
    ox: f64,
    oy: f64,
    affine: bool,
    src: (usize, usize),
    lim: (f64, f64),
) -> (Axis, Axis) {
    let (qx, qy) = if affine {
        (
            p[6].mul_add(ox, p[7] * oy) + p[8],
            p[9].mul_add(ox, p[10] * oy) + p[11],
        )
    } else {
        (0.0, 0.0)
    };
    (
        Axis::new(p[0].mul_add(ox, p[1] * oy) + p[2], src.0, qx, lim.0),
        Axis::new(p[3].mul_add(ox, p[4] * oy) + p[5], src.1, qy, lim.1),
    )
}

/// geometric_warp on one image (the kernel's per-pixel arithmetic, its contractions included).
/// An axis-aligned map (x from the column only, y from the row only) takes its taps from per-column
/// and per-row tables, the same values.
#[inline(always)]
fn warp_body<T: WarpElem>(wp: &Warp<'_, T>, img: usize, p: &[f64], out: &mut [T]) {
    let nearest = wp.flags & WarpFlag::Nearest as i64 != 0;
    let vector = wp.flags & WarpFlag::Vector as i64 != 0;
    let affine = wp.flags & WarpFlag::Affine as i64 != 0;
    let [_, nc, h, w] = wp.x.dims;
    let [sn, sc, sh, sw] = wp.x.strides;
    let data = &wp.x.data[img * sn..];
    let (chd, cwd) = (wp.ch as f64, wp.cw as f64);
    let [dc, dh, dw] = wp.ost;
    let fill = [p[16] as f32, p[17] as f32, p[18] as f32];
    let l = [p[12] as f32, p[13] as f32, p[14] as f32, p[15] as f32];
    // (fma(p0, ox, p1 oy) with p1 = 0 is p0 ox: the column's value for every row)
    let between = p[WARP_PARAMS..].as_chunks::<BETWEEN_PARAMS>().0;
    let aligned = p[1] == 0.0 && p[3] == 0.0 && (!affine || (p[7] == 0.0 && p[9] == 0.0));
    let cols: Vec<Axis> = if aligned {
        (0..wp.cw)
            .map(|ox| axes(p, ox as f64 + 0.5, 0.5, affine, (w, h), (cwd, chd)).0)
            .collect()
    } else {
        Vec::new()
    };
    let at = |c: usize, yy: i32, xx: i32| data[c * sc + yy as usize * sh + xx as usize * sw].load();
    for oyi in 0..wp.ch {
        let oy = oyi as f64 + 0.5;
        let row = if aligned {
            axes(p, 0.5, oy, affine, (w, h), (cwd, chd)).1
        } else {
            Axis::default()
        };
        #[allow(clippy::needless_range_loop)] // (cols is empty unless aligned)
        for oxi in 0..wp.cw {
            let (ax, ay) = if aligned {
                (cols[oxi], row)
            } else {
                axes(p, oxi as f64 + 0.5, oy, affine, (w, h), (cwd, chd))
            };
            let inside = (!affine || (ax.inside && ay.inside))
                && between.iter().all(|m| {
                    let (x, y) = (oxi as f64 + 0.5, oy);
                    let qx = m[0].mul_add(x, m[1] * y) + m[2];
                    let qy = m[3].mul_add(x, m[4] * y) + m[5];
                    qx >= 0.0 && qx < cwd && qy >= 0.0 && qy < chd
                });
            let o = oyi * dh + oxi * dw;
            let nok = ax.n_ok && ay.n_ok;
            let (w_nw, w_ne, w_sw, w_se) =
                (ax.w0 * ay.w0, ax.w1 * ay.w0, ax.w0 * ay.w1, ax.w1 * ay.w1);
            let mut v01 = [0f32; 2];
            for c in 0..nc {
                let v = if nearest {
                    if nok { at(c, ay.n, ax.n) } else { 0.0 }
                } else {
                    let a = if ay.in0 && ax.in0 {
                        at(c, ay.i0, ax.i0) * w_nw
                    } else {
                        0.0
                    };
                    let b = if ay.in0 && ax.in1 {
                        at(c, ay.i0, ax.i1) * w_ne
                    } else {
                        0.0
                    };
                    let d = if ay.in1 && ax.in0 {
                        at(c, ay.i1, ax.i0) * w_sw
                    } else {
                        0.0
                    };
                    let e = if ay.in1 && ax.in1 {
                        at(c, ay.i1, ax.i1) * w_se
                    } else {
                        0.0
                    };
                    ((a + b) + d) + e
                };
                if vector && c < 2 {
                    v01[c] = v; // (the vector: kept until both components are sampled)
                } else {
                    let v = if inside { v } else { fill[c.min(2)] };
                    out[c * dc + o] = T::store(v);
                }
            }
            if vector {
                let r0 = l[0].mul_add(v01[0], l[1] * v01[1]);
                let r1 = l[2].mul_add(v01[0], l[3] * v01[1]);
                let (r0, r1) = if inside { (r0, r1) } else { (0.0, 0.0) };
                out[o] = T::store(r0);
                out[dc + o] = T::store(r1);
            }
        }
    }
}

/// The forward map rows of a float32 [3, 3] `f` on (px, py), IEEE-rounded in torch's order.
#[inline(always)]
fn fwd(f: &[f32], px: f32, py: f32) -> (f32, f32) {
    (f[0] * px + f[1] * py + f[2], f[3] * px + f[4] * py + f[5])
}

/// Point targets: `src` rows [n_rows, d] float32 (x, y, then copied extras), `per_sample` rows a
/// sample, `k` points per row group; through each sample's map (`maps`: float32 [3, 3] per
/// sample); a flipped sample's (`flip`) point k is its point perm[k] (HFlip's pairs).
#[allow(clippy::too_many_arguments)]
pub fn points(
    src: &[f32],
    maps: &[f32],
    flip: &[i32],
    perm: &[i32],
    per_sample: usize,
    k: usize,
    d: usize,
    out: &mut [f32],
) {
    out.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
        let b = r / per_sample;
        let kk = r % k;
        let sr = r - kk + if flip[b] != 0 { perm[kk] as usize } else { kk };
        let s = &src[sr * d..(sr + 1) * d];
        (o[0], o[1]) = fwd(&maps[b * 9..b * 9 + 9], s[0], s[1]);
        o[2..].copy_from_slice(&s[2..]);
    });
}

/// Box targets: `src` rows [n_rows, d] float32 (x0, y0, x1, y1, then copied extras), each output
/// the box enclosing its four mapped corners; padding (a box of zeros) stays zeros.
pub fn boxes(src: &[f32], maps: &[f32], per_sample: usize, d: usize, out: &mut [f32]) {
    out.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
        let f = &maps[(r / per_sample) * 9..(r / per_sample) * 9 + 9];
        let s = &src[r * d..(r + 1) * d];
        o[4..].copy_from_slice(&s[4..]);
        if s[..4] == [0.0; 4] {
            o[..4].fill(0.0);
            return;
        }
        let (ax, ay) = fwd(f, s[0], s[1]);
        let (bx, by) = fwd(f, s[2], s[1]);
        let (cx, cy) = fwd(f, s[0], s[3]);
        let (dx, dy) = fwd(f, s[2], s[3]);
        o[0] = ax.min(bx).min(cx.min(dx));
        o[1] = ay.min(by).min(cy.min(dy));
        o[2] = ax.max(bx).max(cx.max(dx));
        o[3] = ay.max(by).max(cy.max(dy));
    });
}

/// A camera matrix element type (float32 / float64).
pub trait Intrinsic: Copy + Send + Sync {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl Intrinsic for f32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl Intrinsic for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// Camera matrices [B, 3, 3]: K' = M K in float64 (`maps`: M per sample, float64 [3, 3]; the
/// kernel's fused accumulation).
pub fn intrinsics<T: Intrinsic>(src: &[T], maps: &[f64], out: &mut [T]) {
    for (b, o) in out.as_chunks_mut::<9>().0.iter_mut().enumerate() {
        for (e, oe) in o.iter_mut().enumerate() {
            let (row, col) = (e / 3, e % 3);
            let mut acc = 0f64;
            for j in 0..3 {
                acc = maps[b * 9 + row * 3 + j].mul_add(src[b * 9 + j * 3 + col].to_f64(), acc);
            }
            *oe = T::from_f64(acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_plan::augment::{Role, warp_flags, warp_params};

    #[test]
    fn identity_maps_copy_every_dtype_layout() {
        let g = Geometric::new(vec![GeoOp::VFlip { p: 0.0 }]);
        let (n, h, w) = (2usize, 7usize, 11usize);
        let p = g.params(&[0, 1], h as u32, w as u32).unwrap();
        let x: Vec<u8> = (0..n * 3 * h * w).map(|i| (i % 256) as u8).collect();
        let prm = warp_params(&p, Role::Image, 3, 1, true);
        let mut out = vec![0u8; x.len()];
        let ost = [3 * h * w, h * w, w, 1];
        warp(
            Planes::contiguous(&x, [n, 3, h, w]).unwrap(),
            &prm,
            warp_flags(&p, Role::Image),
            (h, w),
            &mut out,
            ost,
        )
        .unwrap();
        assert_eq!(out, x);
        let xf: Vec<f32> = x.iter().map(|&v| v as f32 * 0.5).collect();
        let mut of = vec![0f32; x.len()];
        let prm = warp_params(&p, Role::Mask, 3, 1, false);
        warp(
            Planes::contiguous(&xf, [n, 3, h, w]).unwrap(),
            &prm,
            warp_flags(&p, Role::Mask),
            (h, w),
            &mut of,
            ost,
        )
        .unwrap();
        assert_eq!(of, xf);
    }

    #[test]
    fn hflip_maps_points_and_swaps_pairs() {
        let g = Geometric::new(vec![GeoOp::HFlip {
            p: 1.0,
            pairs: vec![(0, 1)],
        }]);
        let p = g.params(&[5], 10, 20).unwrap();
        let maps = forebay_plan::augment::point_maps(&p, Role::Points);
        let (perm, flip) = forebay_plan::augment::point_perm(&g.pairs, 2, &p).unwrap();
        let src = [1.0f32, 2.0, 5.0, 3.0];
        let mut out = [0f32; 4];
        points(&src, &maps, &flip, &perm, 2, 2, 2, &mut out);
        assert_eq!(out, [15.0, 3.0, 19.0, 2.0]);
    }
}
