//! Landmark heatmaps on the CPU (forebay.kernels.heatmap.heatmap_gaussian): per point a Gaussian
//! exp(-q / 2), q = d^T S^-1 d, on the full-resolution grid inside the point's window, sampled
//! bilinearly at the output size (F.interpolate, align_corners False), with the kernel's float32
//! arithmetic (its IEEE-rounded steps and fused multiply-adds).
use rayon::prelude::*;

use crate::Result;
use forebay_core::simd::multiversion;

/// The heatmap encoder's options (forebay.heatmap.Heatmaps, resolved for a batch's sizes).
#[derive(Clone, Debug)]
pub struct HeatmapSpec {
    /// Per point (previous, next) contour neighbour, -1 none.
    pub nbr: Vec<[i32; 2]>,
    /// Image (H, W) and output (OH, OW).
    pub size: (usize, usize),
    pub out: (usize, usize),
    pub sigma: f32,
    pub radius: f32,
    pub along: f32,
    pub snap: bool,
    /// Subtracted from the points (0.5 for continuous coordinates).
    pub shift: f32,
}

/// The heatmaps of `pts` ([N, K, 2] float32, contiguous) into `out` ([N, K, OH, OW]). Runs on the
/// calling thread's rayon pool.
pub fn run(spec: &HeatmapSpec, pts: &[f32], out: &mut [f32]) -> Result<()> {
    let k = spec.nbr.len();
    let (oh, ow) = spec.out;
    let maps = pts.len() / 2;
    if k == 0 || !pts.len().is_multiple_of(2 * k) || out.len() != maps * oh * ow {
        return Err(format!(
            "heatmaps: points [N, {k}, 2] and maps [N, {k}, {oh}, {ow}] expected, got {} / {} values",
            pts.len(),
            out.len()
        ));
    }
    if oh * ow == 0 {
        return Ok(());
    }
    out.par_chunks_mut(oh * ow)
        .enumerate()
        .for_each(|(bk, o)| map(spec, pts, bk, o));
    Ok(())
}

/// One axis of the full-resolution taps of an output pixel: the two source pixels (x0, x1), the
/// weight of x1 and whether each lies in the window (and the image).
#[derive(Clone, Copy)]
struct Tap {
    v0: f32,
    v1: f32,
    l: f32,
    in0: bool,
    in1: bool,
}

impl Tap {
    /// F.interpolate's bilinear, align_corners False: source = (d + 0.5) scale - 0.5, >= 0.
    #[inline(always)]
    fn new(d: usize, scale: f32, n: f32, lo: f32, hi: f32) -> Tap {
        let s = (d as f32 + 0.5).mul_add(scale, -0.5).max(0.0);
        let v0 = s.floor();
        let v1 = (v0 + 1.0).min(n - 1.0);
        let ok = |v: f32| v >= lo && v < hi && v >= 0.0 && v < n;
        Tap {
            v0,
            v1,
            l: s - v0,
            in0: ok(v0),
            in1: ok(v1),
        }
    }
}

/// The full-resolution map at integer pixel (x, y): the Gaussian inside the window (`ok`), else 0.
#[inline(always)]
fn full_res(ok: bool, x: f32, y: f32, g: (f32, f32), q: (f32, f32, f32)) -> f32 {
    if !ok {
        return 0.0;
    }
    let (dx, dy) = (x - g.0, y - g.1);
    let qq = q.0 * (dx * dx) + (2.0 * q.1) * (dx * dy) + q.2 * (dy * dy);
    (255.0 * (-0.5 * qq).exp()) / 255.0
}

multiversion!(fn map[](spec: &HeatmapSpec, pts: &[f32], bk: usize, out: &mut [f32]) => map_body);

/// Map bk (sample bk / K, point bk % K).
#[inline(always)]
fn map_body(spec: &HeatmapSpec, pts: &[f32], bk: usize, out: &mut [f32]) {
    let kk = spec.nbr.len();
    let k = bk % kk;
    let base = bk - k;
    let (h, w) = spec.size;
    let (oh, ow) = spec.out;
    let (wf, hf) = (w as f32, h as f32);
    let (sigma, radius, along) = (spec.sigma, spec.radius, spec.along);
    let cx = (pts[bk * 2] - spec.shift).max(0.0).min(wf - 1.0);
    let cy = (pts[bk * 2 + 1] - spec.shift).max(0.0).min(hf - 1.0);
    // The tangent through the contour neighbours (one-sided at an open end).
    let [prv, nxt] = spec.nbr[k];
    let pi = if prv >= 0 { prv as usize } else { k };
    let ni = if nxt >= 0 { nxt as usize } else { k };
    let tx = pts[(base + ni) * 2] - pts[(base + pi) * 2];
    let ty = pts[(base + ni) * 2 + 1] - pts[(base + pi) * 2 + 1];
    let seg = (prv >= 0) as i32 as f32 + (nxt >= 0) as i32 as f32;
    let l = tx.mul_add(tx, ty * ty).sqrt();
    let aniso = along > 0.0 && seg > 0.0 && l > 1e-6;
    let ls = if aniso { l } else { 1.0 };
    let ux = if aniso { tx / ls } else { 1.0 };
    let uy = if aniso { ty / ls } else { 0.0 };
    let st = if aniso {
        sigma.max(along * l / seg.max(1.0))
    } else {
        sigma
    };
    let it = 1.0 / (st * st);
    let inn = 1.0 / (sigma * sigma);
    let a = (ux * ux).mul_add(it, uy * uy * inn);
    let b = ux * uy * (it - inn);
    let c = (uy * uy).mul_add(it, ux * ux * inn);
    // The window: the ellipse's bounding box at radius sigmas, or the snapped isotropic one.
    let ex = radius * (st * st * ux).mul_add(ux, sigma * sigma * uy * uy).sqrt();
    let ey = radius * (st * st * uy).mul_add(uy, sigma * sigma * ux * ux).sqrt();
    let sn = spec.snap && !aniso;
    let r = radius * sigma;
    let ulx = (cx - r).trunc();
    let uly = (cy - r).trunc();
    let mid = (2.0f32.mul_add(r, 1.0) / 2.0).floor();
    let g = if sn { (ulx + mid, uly + mid) } else { (cx, cy) };
    let lo = if sn { (ulx, uly) } else { (cx - ex, cy - ey) };
    let hi = if sn {
        ((cx + r + 1.0).trunc(), (cy + r + 1.0).trunc())
    } else {
        (cx + ex + 1e-4, cy + ey + 1e-4)
    };
    let q = (a, b, c);
    let (rx, ry) = (wf / ow as f32, hf / oh as f32);
    // (output pixels whose taps all miss the window are 0: the formula gives +0 there too)
    let cols: Vec<Tap> = (0..ow).map(|ox| Tap::new(ox, rx, wf, lo.0, hi.0)).collect();
    for oy in 0..oh {
        let y = Tap::new(oy, ry, hf, lo.1, hi.1);
        let row = &mut out[oy * ow..(oy + 1) * ow];
        if !(y.in0 || y.in1) {
            row.fill(0.0);
            continue;
        }
        for (o, x) in row.iter_mut().zip(&cols) {
            if !(x.in0 || x.in1) {
                *o = 0.0;
                continue;
            }
            let v00 = full_res(x.in0 && y.in0, x.v0, y.v0, g, q);
            let v01 = full_res(x.in1 && y.in0, x.v1, y.v0, g, q);
            let v10 = full_res(x.in0 && y.in1, x.v0, y.v1, g, q);
            let v11 = full_res(x.in1 && y.in1, x.v1, y.v1, g, q);
            let top = (1.0 - x.l) * v00 + x.l * v01;
            let bot = (1.0 - x.l) * v10 + x.l * v11;
            *o = (1.0 - y.l) * top + y.l * bot;
        }
    }
}
