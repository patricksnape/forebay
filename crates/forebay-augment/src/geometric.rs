//! The geometric targets on the CPU (forebay.kernels.geometric: geometric_warp, geometric_points,
//! geometric_boxes, geometric_intrinsics) through the batch's draws and per-image tables
//! (forebay_plan::augment: geometric_params, warp_params, point_maps, point_perm,
//! intrinsics_maps), with the kernels' arithmetic: bilinear, or nearest (the pixel under the sample
//! point, as the image decoder's nearest resize), through [`crate::sampling`], uint8 rounded half to
//! even; points through float32 maps in torch's operation order.
use forebay_plan::augment::{
    BETWEEN_PARAMS, GeoOp, GeoParams, WARP_PARAMS, WarpFlag, geometric_params,
};
use rayon::prelude::*;

use crate::sampling::{Axis, Map, bilinear, map_at, mapped};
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
/// `prm` (as many per image, forebay_plan::augment::warp_params) with WarpFlag
/// `flags`. Runs on the calling thread's rayon pool.
pub fn warp<T: WarpElem>(
    x: Planes<'_, T>,
    prm: &[f32],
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

multiversion!(fn warp_image[T: WarpElem](w: &Warp<'_, T>, img: usize, p: &[f32], out: &mut [T]) => warp_body[T]);

/// One image's maps. (Functions and not closures: a closure that is not inlined loses the AVX2
/// and FMA of the body around it.)
struct Grid {
    /// From the output to the source, and to the image before the affine.
    inv: Map,
    pre: Map,
    /// The source's (width, height).
    size: (usize, usize),
    /// The output's.
    lim: (f32, f32),
}

impl Grid {
    /// The x and y samples of the output point (`ox`, `oy`).
    #[inline(always)]
    fn axes(&self, ox: f32, oy: f32) -> (Axis, Axis) {
        let ((sx, sy), (qx, qy)) = (mapped(&self.inv, ox, oy), mapped(&self.pre, ox, oy));
        (
            Axis::new(sx, self.size.0, qx, self.lim.0),
            Axis::new(sy, self.size.1, qy, self.lim.1),
        )
    }

    /// Whether the output point lies in every image between RandAugment's layers.
    #[inline(always)]
    fn within(&self, between: &[Map], ox: f32, oy: f32) -> bool {
        for m in between {
            let (x, y) = mapped(m, ox, oy);
            if !(x >= 0.0 && x < self.lim.0 && y >= 0.0 && y < self.lim.1) {
                return false;
            }
        }
        true
    }
}

/// geometric_warp on one image (the kernel's per-pixel arithmetic, its contractions included).
/// An axis-aligned map (x from the column only, y from the row only) takes its taps from per-column
/// and per-row tables, the same values.
#[inline(always)]
fn warp_body<T: WarpElem>(wp: &Warp<'_, T>, img: usize, p: &[f32], out: &mut [T]) {
    let nearest = wp.flags & WarpFlag::Nearest as i64 != 0;
    let vector = wp.flags & WarpFlag::Vector as i64 != 0;
    let affine = wp.flags & WarpFlag::Affine as i64 != 0;
    let [_, nc, h, w] = wp.x.dims;
    let [sn, sc, sh, sw] = wp.x.strides;
    let data = &wp.x.data[img * sn..];
    let (chf, cwf) = (wp.ch as f32, wp.cw as f32);
    let [dc, dh, dw] = wp.ost;
    let fill: [f32; 3] = p[16..19].try_into().unwrap();
    let l: [f32; 4] = p[12..16].try_into().unwrap();
    // (without an affine, `pre` is the identity: always inside)
    let (inv, pre) = (map_at(p, 0), map_at(p, 6));
    let g = Grid {
        inv,
        pre,
        size: (w, h),
        lim: (cwf, chf),
    };
    let between = p[WARP_PARAMS..].as_chunks::<BETWEEN_PARAMS>().0;
    // (a map's x is then its column's value for every row, and its y its row's for every column)
    let aligned = inv[1] == 0.0 && inv[3] == 0.0 && (!affine || (pre[1] == 0.0 && pre[3] == 0.0));
    let cols: Vec<Axis> = if aligned {
        (0..wp.cw)
            .map(|ox| g.axes(ox as f32 + 0.5, 0.5).0)
            .collect()
    } else {
        Vec::new()
    };
    for oyi in 0..wp.ch {
        let oy = oyi as f32 + 0.5;
        let row = if aligned {
            g.axes(0.5, oy).1
        } else {
            Axis::default()
        };
        #[allow(clippy::needless_range_loop)] // (cols is empty unless aligned)
        for oxi in 0..wp.cw {
            let ox = oxi as f32 + 0.5;
            let (x, y) = if aligned {
                (cols[oxi], row)
            } else {
                g.axes(ox, oy)
            };
            let inside = (!affine || (x.inside && y.inside))
                && (between.is_empty() || g.within(between, ox, oy));
            let o = oyi * dh + oxi * dw;
            let mut v01 = [0f32; 2];
            for c in 0..nc {
                let at = |r: usize, k: usize| data[c * sc + r * sh + k * sw].load();
                let v = if nearest {
                    match (y.under, x.under) {
                        (Some(r), Some(k)) => at(r, k),
                        _ => 0.0,
                    }
                } else {
                    bilinear::<true>(&x, &y, at)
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
