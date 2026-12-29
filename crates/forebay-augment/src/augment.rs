//! The fused augment pass on the CPU (forebay.kernels.augment: augment_main, augment_blur,
//! augment_post, the contrast means, augment_channel_mean / augment_occlude; RandAugment first
//! when the stage has it), one image per task.
//!
//! Per image, rows go through the ops in the kernels' order: the geometric resample (bilinear over
//! uint8 / 255, zero padding, the affine fill), ColorJitter in the sample's order, RandomGrayscale,
//! RandomGamma, then (after a blur) RandomSolarize, RandomNoise, Grayscale, Normalize, BGR, RandomErasing and the store in
//! the output dtype; Occlude fills its boxes last. A contrast op needs the image's mean grey after
//! the ops before it, and a blur its neighbours: those split the rows' pass into passes over float
//! planes, as the kernels' launches do.
use std::cell::RefCell;

use forebay_plan::augment::{
    AugSpec, EraseMode, GeoOp, NoiseDist, RaOp, RaSpec, augment_params, geometric_params,
    randaugment_draws,
};
use rayon::prelude::*;

use crate::sampling::{Axis, bilinear, map_at, mapped};
use crate::{AugElem, Planes, Result, rand, randaugment};
use forebay_core::simd::multiversion;

/// ColorJitter's op codes (forebay_plan::augment's cj_order; 4: not applied).
const BRIGHTNESS: i32 = 0;
const CONTRAST: i32 = 1;
const SATURATION: i32 = 2;
const HUE: i32 = 3;

/// The augment ops of a stage (normalised by the Python side), as [`crate::augment_exec::AugmentSpec`]
/// minus the device and dtype.
#[derive(Clone, Debug)]
pub struct AugmentSpec {
    pub geo: Vec<GeoOp>,
    pub aug: AugSpec,
    /// RandAugment, run first on the uint8 input.
    pub ra: Option<RaSpec>,
}

impl AugmentSpec {
    /// Output (height, width) for an (h, w) input: the last crop's size, else the input's.
    pub fn out_size(&self, h: u32, w: u32) -> (u32, u32) {
        self.geo
            .iter()
            .rev()
            .find_map(|o| match o {
                GeoOp::ScaleCrop { size, .. } => Some(*size),
                _ => None,
            })
            .unwrap_or((h, w))
    }

    /// Augment `x` (uint8, or float32 in [0, 1], [draws x `frames`, 3, H, W]; a clip's frames share its sample's
    /// draws) for column `column` into `out` (contiguous [images, 3, ch, cw] of `O`, one channel with Grayscale); with
    /// `occlude`, Occlude's boxes are filled last. Every `rows` draws in turn are one sample's. Runs on the calling thread's rayon pool.
    #[allow(clippy::too_many_arguments)]
    pub fn run<I: Pixel, O: AugElem>(
        &self,
        x: Planes<'_, I>,
        frames: usize,
        draws: &[u64],
        column: u32,
        occlude: bool,
        rows: usize,
        out: &mut [O],
    ) -> Result<()> {
        if O::U8 && self.aug.normalize.is_some() {
            return Err("augment: Normalize produces signed floats and cannot output uint8".into());
        }
        let [n_img, c, _, _] = x.dims;
        let t = frames.max(1);
        if c != 3 || n_img != draws.len() * t {
            return Err(format!(
                "augment: [{}, 3, H, W] expected, got {:?}",
                draws.len() * t,
                x.dims
            ));
        }
        if self.ra.is_some() && !I::BYTES {
            return Err("augment: RandAugment works on uint8 images, got float32".into());
        }
        let b = Batch::new(
            self,
            (x.dims[2], x.dims[3]),
            t,
            draws,
            column,
            occlude,
            rows,
        )?;
        let plane = b.ch * b.cw;
        let channels = self.aug.channels();
        if out.len() != n_img * channels * plane {
            return Err(format!(
                "augment: output of {} elements for {n_img} images of {channels} x {} x {}",
                out.len(),
                b.ch,
                b.cw
            ));
        }
        if plane == 0 {
            return Ok(());
        }
        out.par_chunks_mut(channels * plane)
            .enumerate()
            .for_each(|(img, o)| image(&b, &x, img, o));
        Ok(())
    }
}

/// An input pixel: uint8, or float32 already in [0, 1].
pub trait Pixel: Copy + Send + Sync + 'static {
    /// Whether it is uint8.
    const BYTES: bool;
    /// Its value in [0, 1]; `u` holds v / 255 for each byte v.
    fn unit(self, u: &[f32; 256]) -> f32;
    /// The byte (0 for a float: only bytes are asked).
    fn byte(self) -> u8;
    /// `b` as pixels of this type (empty for floats: only bytes are asked).
    fn of_bytes(b: &[u8]) -> &[Self];
}

impl Pixel for u8 {
    const BYTES: bool = true;
    #[inline(always)]
    fn unit(self, u: &[f32; 256]) -> f32 {
        u[self as usize]
    }
    #[inline(always)]
    fn byte(self) -> u8 {
        self
    }
    fn of_bytes(b: &[u8]) -> &[u8] {
        b
    }
}

impl Pixel for f32 {
    const BYTES: bool = false;
    #[inline(always)]
    fn unit(self, _: &[f32; 256]) -> f32 {
        self
    }
    #[inline(always)]
    fn byte(self) -> u8 {
        0
    }
    fn of_bytes(_: &[u8]) -> &[f32] {
        &[]
    }
}

/// A sample's RandAugment layers: the op (None: not applied) and its argument.
type RaLayers = Vec<(Option<RaOp>, f64)>;

/// One batch's draws as the kernels' per-sample tables.
struct Batch {
    /// Frames per sample.
    t: usize,
    h: usize,
    w: usize,
    ch: usize,
    cw: usize,
    /// Per sample: inv (source <- output, 2 x 3), affine_inv (2 x 3), the fill / 255; empty
    /// without geometric ops.
    geo: Vec<[f32; 15]>,
    affine: bool,
    fac: Vec<[f32; 4]>,
    ord: Vec<[i32; 4]>,
    gray: Vec<bool>,
    gamma: Vec<f32>,
    blur_on: Vec<bool>,
    sigma: Vec<f32>,
    ksize: Vec<i32>,
    boxed: bool,
    /// RandomSolarize's threshold (above 1: not solarized).
    solarize: Vec<f32>,
    noise_alpha: Vec<f32>,
    noise_key: Vec<u64>,
    noise_normal: bool,
    /// Normalize's mean and std.
    norm: Option<([f32; 3], [f32; 3])>,
    bgr: bool,
    /// Grayscale: one output channel.
    mono: bool,
    erase: bool,
    erase_pixel: bool,
    erase_box: Vec<[i32; 4]>,
    erase_value: Vec<[f32; 3]>,
    erase_key: Vec<u64>,
    /// Occlude's boxes per sample (y0, x0, h, w; h 0: none), when filled.
    occlude: Option<Vec<Vec<[i64; 4]>>>,
    occlude_fill: Option<[f32; 3]>,
    /// RandAugment's layers per sample.
    ra: Option<(Vec<RaLayers>, [i32; 3])>,
    /// uint8 / 255 in float32 (the kernels' division).
    unit: [f32; 256],
}

impl Batch {
    /// Whether no op of sample `s` moves, mixes or redraws its pixels: each output value is then one stored value,
    /// normalised.
    fn stored_values(&self, s: usize) -> bool {
        self.geo.is_empty()
            && !self.mono
            && self.ord[s].iter().all(|c| !(BRIGHTNESS..=HUE).contains(c))
            && !self.gray[s]
            && self.gamma[s] == 1.0
            && !self.blur_on[s]
            && self.solarize[s] > 1.0
            && self.noise_alpha[s] <= 0.0
            && !(self.erase && self.erase_box[s][2] > 0)
    }

    fn new(
        sp: &AugmentSpec,
        (h, w): (usize, usize),
        t: usize,
        draws: &[u64],
        column: u32,
        occlude: bool,
        rows: usize,
    ) -> Result<Self> {
        let g = if sp.geo.is_empty() {
            None
        } else {
            Some(geometric_params(&sp.geo, draws, h as u32, w as u32)?)
        };
        let (ch, cw) = g.as_ref().map_or((h as u32, w as u32), |g| (g.ch, g.cw));
        let a = augment_params(&sp.aug, draws, ch, cw, column, rows);
        let geo = g.as_ref().map_or_else(Vec::new, |g| {
            (0..draws.len())
                .map(|i| {
                    let (inv, ai) = (&g.inv[i], &g.affine_inv[i]);
                    let mut row = [0f32; 15];
                    let m = [
                        inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2],
                    ];
                    let am = [ai[0][0], ai[0][1], ai[0][2], ai[1][0], ai[1][1], ai[1][2]];
                    for k in 0..6 {
                        row[k] = m[k] as f32;
                        row[6 + k] = am[k] as f32;
                    }
                    for c in 0..3 {
                        row[12 + c] = (g.fill[c] / 255.0) as f32;
                    }
                    row
                })
                .collect()
        });
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let erase = sp.aug.erase.as_ref();
        let has_occlude = occlude && a.occlude.iter().flatten().any(|b| b[2] > 0);
        Ok(Batch {
            t,
            h,
            w,
            ch: ch as usize,
            cw: cw as usize,
            geo,
            affine: g.as_ref().is_some_and(|g| g.affine),
            fac: a.cj_factors.iter().map(|f| f.map(|v| v as f32)).collect(),
            ord: if sp.aug.jitter.is_some() {
                a.cj_order.clone()
            } else {
                vec![[4; 4]; draws.len()]
            },
            gray: a.gray.clone(),
            gamma: f32s(&a.gamma),
            blur_on: a.blur_on.clone(),
            sigma: f32s(&a.sigma),
            ksize: a.ksize.clone(),
            boxed: sp.aug.box_blur.is_some(),
            solarize: f32s(&a.solarize),
            noise_alpha: f32s(&a.noise_alpha),
            noise_key: a.noise_key.iter().map(|&k| k as u64).collect(),
            noise_normal: sp
                .aug
                .noise
                .as_ref()
                .is_some_and(|n| n.dist == NoiseDist::Normal),
            norm: sp.aug.normalize.as_ref().map(|n| (n.mean, n.std)),
            bgr: sp.aug.normalize.as_ref().is_some_and(|n| n.bgr) && !sp.aug.mono,
            mono: sp.aug.mono,
            erase: erase.is_some(),
            erase_pixel: erase.is_some_and(|e| e.mode == EraseMode::Pixel),
            erase_box: a.erase.iter().map(|b| b.map(|v| v as i32)).collect(),
            erase_value: a.erase_value.iter().map(|v| v.map(|x| x as f32)).collect(),
            erase_key: a.erase_key.iter().map(|&k| k as u64).collect(),
            occlude: has_occlude.then(|| a.occlude.clone()),
            occlude_fill: sp.aug.occlude_fill().map(|f| f.map(|v| v as f32)),
            ra: sp
                .ra
                .as_ref()
                .map(|ra| (randaugment_draws(ra, draws), ra.fill)),
            unit: std::array::from_fn(|v| v as f32 / 255.0),
        })
    }
}

/// A thread's buffers, reused across images.
#[derive(Default)]
struct Scratch {
    ra: [Vec<u8>; 2],
    planes: Vec<f32>,
    tmp: Vec<f32>,
    row: Vec<f32>,
    cols: Vec<Axis>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// The source image (after RandAugment, if any): element (c, y, x) at base + c sc + y sh + x sw.
struct Src<'s, I> {
    data: &'s [I],
    base: usize,
    sc: usize,
    sh: usize,
    sw: usize,
}

#[inline(always)]
fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// rgb_to_grayscale's weights (the kernels' Python floats, rounded to float32 as Triton does).
const LUMA: [f32; 3] = [0.2989_f64 as f32, 0.587_f64 as f32, 0.114_f64 as f32];

/// rgb_to_grayscale's luma (the kernels' contraction).
#[inline(always)]
fn luma(r: f32, g: f32, b: f32) -> f32 {
    b.mul_add(LUMA[2], r.mul_add(LUMA[0], g * LUMA[1]))
}

/// torchvision's adjust_hue on one pixel (`_rgb_to_hsv`, shift, `_hsv_to_rgb`), as the kernel.
#[inline(always)]
fn hue(r: f32, g: f32, b: f32, hf: f32) -> (f32, f32, f32) {
    let maxc = r.max(g).max(b);
    let minc = r.min(g).min(b);
    let eqc = maxc == minc;
    let cr = maxc - minc;
    let s = cr / if eqc { 1.0 } else { maxc };
    let div = if eqc { 1.0 } else { cr };
    let rc = (maxc - r) / div;
    let gc = (maxc - g) / div;
    let bc = (maxc - b) / div;
    let neq_r = maxc != r;
    let eq_g = maxc == g;
    let hg = if eq_g && neq_r { rc + 2.0 - bc } else { 0.0 };
    let hr = if neq_r { 0.0 } else { bc - gc };
    let hb = if neq_r && maxc != g {
        gc + 4.0 - rc
    } else {
        0.0
    };
    let h = (hr + hg + hb).mul_add((1.0_f64 / 6.0) as f32, 1.0);
    let h = h - h.floor();
    let h = h + hf;
    let h = h - h.floor();
    let v = maxc;
    let h6 = h * 6.0;
    let i = h6.floor();
    let f = h6 - i;
    let ii = i as i32; // (0 ..= 6: h in [0, 1); 6 is 0 mod 6)
    let sxf = s * f;
    let q = clamp01((1.0 - sxf) * v);
    let t = clamp01((sxf + (1.0 - s)) * v);
    let p = clamp01((1.0 - s) * v);
    // (selects, not a branch per pixel: the sector is data-dependent)
    macro_rules! pick {
        ($k0:expr, $k1:expr, $k2:expr, $k3:expr, $k4:expr, $k5:expr) => {{
            let o = if ii == 1 { $k1 } else { $k0 };
            let o = if ii == 2 { $k2 } else { o };
            let o = if ii == 3 { $k3 } else { o };
            let o = if ii == 4 { $k4 } else { o };
            if ii == 5 { $k5 } else { o }
        }};
    }
    (
        pick!(v, q, p, p, t, v),
        pick!(t, v, v, q, p, p),
        pick!(p, p, t, v, v, q),
    )
}

multiversion!(fn image[I: Pixel, O: AugElem](b: &Batch, x: &Planes<'_, I>, img: usize, out: &mut [O]) => image_body[I, O]);

/// Augment image `img` of the batch into `out` ([3, ch, cw], one channel with Grayscale).
///
/// (No closures around the work: they would not be compiled with the caller's target features.)
#[inline(always)]
fn image_body<I: Pixel, O: AugElem>(b: &Batch, input: &Planes<'_, I>, img: usize, out: &mut [O]) {
    let mut sc = SCRATCH.take();
    {
        let Scratch {
            ra,
            planes,
            tmp,
            row,
            cols,
        } = &mut sc;
        let s = img / b.t;
        let (h, w) = (b.h, b.w);
        let [sn, sc_, sh, sw] = input.strides;
        let src = match &b.ra {
            Some((layers, fill)) => {
                let n = 3 * h * w;
                let [a0, a1] = ra;
                a0.resize(n, 0);
                a1.resize(n, 0);
                for c in 0..3 {
                    for y in 0..h {
                        for x in 0..w {
                            a0[(c * h + y) * w + x] = input.at(img, c, y, x).byte();
                        }
                    }
                }
                // (run() refuses RandAugment on floats)
                let data = I::of_bytes(randaugment::apply(a0, a1, &layers[s], *fill, h, w));
                Src {
                    data,
                    base: 0,
                    sc: h * w,
                    sh: w,
                    sw: 1,
                }
            }
            None => Src {
                data: input.data,
                base: img * sn,
                sc: sc_,
                sh,
                sw,
            },
        };
        let (ch, cw) = (b.ch, b.cw);
        let p = ch * cw;
        row.resize(3 * cw, 0.0);
        cols.clear();
        if !b.geo.is_empty() && axis_aligned(b, s) {
            column_taps(b, s, cols);
        }
        if I::BYTES && b.ra.is_none() && b.stored_values(s) {
            table_rows(b, &src, out);
            if let Some(boxes) = &b.occlude {
                occlude(b, &boxes[s], out);
            }
            SCRATCH.set(sc);
            return;
        }
        let codes = b.ord[s];
        let cpos = codes.iter().position(|&c| c == CONTRAST);
        let blur = b.blur_on[s];
        if cpos.is_some() || blur {
            planes.resize(3 * p, 0.0);
        }
        // Pass 1: resample, the ColorJitter ops before contrast (all of them, then grayscale and
        // gamma, without one); the late ops and the store unless a contrast or blur follows.
        let pre = cpos.map_or(&codes[..], |k| &codes[..k]);
        let mut gsum = 0f64;
        for oy in 0..ch {
            let (r, rest) = row.split_at_mut(cw);
            let (g, bl) = rest.split_at_mut(cw);
            resample_row(b, &src, s, oy, cols, r, g, bl);
            jitter(b, s, pre, r, g, bl, 0.0);
            if let Some(_k) = cpos {
                let mut acc = 0f32;
                for x in 0..cw {
                    acc += luma(r[x], g[x], bl[x]);
                }
                gsum += acc as f64;
            } else {
                gray_gamma(b, s, r, g, bl);
            }
            if cpos.is_some() || blur {
                store_planes(planes, p, oy * cw, r, g, bl);
            } else {
                finish_row(b, img, oy, r, g, bl, out);
            }
        }
        // Pass 2: contrast and the ops after it.
        if let Some(k) = cpos {
            let mu = (gsum / p as f64) as f32;
            for oy in 0..ch {
                let (r, rest) = row.split_at_mut(cw);
                let (g, bl) = rest.split_at_mut(cw);
                load_planes(planes, p, oy * cw, r, g, bl);
                jitter(b, s, &codes[k..], r, g, bl, mu);
                gray_gamma(b, s, r, g, bl);
                if blur {
                    store_planes(planes, p, oy * cw, r, g, bl);
                } else {
                    finish_row(b, img, oy, r, g, bl, out);
                }
            }
        }
        // The blur (two separable passes), then the late ops.
        if blur {
            tmp.resize(3 * p, 0.0);
            blur_planes(b, s, planes, tmp);
            for oy in 0..ch {
                let (r, rest) = row.split_at_mut(cw);
                let (g, bl) = rest.split_at_mut(cw);
                load_planes(planes, p, oy * cw, r, g, bl);
                finish_row(b, img, oy, r, g, bl, out);
            }
        }
        if let Some(boxes) = &b.occlude {
            occlude(b, &boxes[s], out);
        }
    }
    SCRATCH.set(sc);
}

/// An image whose output values each depend on one stored value ([`Batch::stored_values`]): / 255 and Normalize, looked
/// up in a table per channel.
#[inline(always)]
fn table_rows<I: Pixel, O: AugElem>(b: &Batch, src: &Src<'_, I>, out: &mut [O]) {
    let (mean, std) = b.norm.unwrap_or(([0.0; 3], [1.0; 3]));
    let p = b.ch * b.cw;
    for (oc, plane) in out[..3 * p].chunks_exact_mut(p).enumerate() {
        let c = if b.bgr { 2 - oc } else { oc };
        let table: [O; 256] = std::array::from_fn(|v| O::from_unit((b.unit[v] - mean[c]) / std[c]));
        for (oy, row) in plane.chunks_exact_mut(b.cw).enumerate() {
            let from = &src.data[src.base + c * src.sc + oy * src.sh..];
            if src.sw == 1 {
                for (o, &v) in row.iter_mut().zip(from) {
                    *o = table[v.byte() as usize];
                }
            } else {
                for (o, &v) in row.iter_mut().zip(from.iter().step_by(src.sw)) {
                    *o = table[v.byte() as usize];
                }
            }
        }
    }
}

#[inline(always)]
fn store_planes(planes: &mut [f32], p: usize, o: usize, r: &[f32], g: &[f32], b: &[f32]) {
    let n = r.len();
    planes[o..o + n].copy_from_slice(r);
    planes[p + o..p + o + n].copy_from_slice(g);
    planes[2 * p + o..2 * p + o + n].copy_from_slice(b);
}

#[inline(always)]
fn load_planes(planes: &[f32], p: usize, o: usize, r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    let n = r.len();
    r.copy_from_slice(&planes[o..o + n]);
    g.copy_from_slice(&planes[p + o..p + o + n]);
    b.copy_from_slice(&planes[2 * p + o..2 * p + o + n]);
}

/// Whether sample `s`'s maps are axis-aligned (x from the column only, y from the row only): the
/// taps then come from per-column and per-row tables, with the kernel's arithmetic unchanged.
#[inline(always)]
fn axis_aligned(b: &Batch, s: usize) -> bool {
    let m = &b.geo[s];
    m[1] == 0.0 && m[3] == 0.0 && (!b.affine || (m[7] == 0.0 && m[9] == 0.0))
}

/// The per-column taps of an axis-aligned sample (`cols`, cw of them).
#[inline(always)]
fn column_taps(b: &Batch, s: usize, cols: &mut Vec<Axis>) {
    let m = &b.geo[s];
    cols.clear();
    cols.extend((0..b.cw).map(|ox| {
        let qx = ox as f32 + 0.5;
        // (m1 = 0: fma(m0, qx, m1 qy) = m0 qx; likewise the affine row)
        Axis::new(m[0] * qx + m[2], b.w, m[6] * qx + m[8], b.cw as f32)
    }));
}

/// The bilinear sample of one channel plane `p`, in [0, 1].
#[inline(always)]
fn sample<I: Pixel>(u: &[f32; 256], p: &[I], sh: usize, sw: usize, y: &Axis, x: &Axis) -> f32 {
    bilinear::<false>(x, y, |r, c| p[r * sh + c * sw].unit(u))
}

/// Output row `oy` before the photometric ops: the bilinear resample through the sample's map
/// (zero padding; the fill outside the pre-affine image), or the input row, as float / 255.
/// `cols`: the column taps when the sample is axis-aligned (else empty).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn resample_row<I: Pixel>(
    b: &Batch,
    src: &Src<'_, I>,
    s: usize,
    oy: usize,
    cols: &[Axis],
    r: &mut [f32],
    g: &mut [f32],
    bl: &mut [f32],
) {
    let u = &b.unit;
    let planes = [
        &src.data[src.base..],
        &src.data[src.base + src.sc..],
        &src.data[src.base + 2 * src.sc..],
    ];
    if b.geo.is_empty() {
        for (c, row) in [&mut *r, &mut *g, &mut *bl].into_iter().enumerate() {
            let p = &planes[c][oy * src.sh..];
            for (x, v) in row.iter_mut().enumerate() {
                *v = p[x * src.sw].unit(u);
            }
        }
        return;
    }
    let m = &b.geo[s];
    let fill = [m[12], m[13], m[14]];
    let (inv, pre) = (map_at(m, 0), map_at(m, 6));
    let qy = oy as f32 + 0.5;
    if !cols.is_empty() {
        let y = Axis::new(m[4] * qy + m[5], b.h, m[10] * qy + m[11], b.ch as f32);
        for (ox, x) in cols.iter().enumerate() {
            let v = [
                sample(u, planes[0], src.sh, src.sw, &y, x),
                sample(u, planes[1], src.sh, src.sw, &y, x),
                sample(u, planes[2], src.sh, src.sw, &y, x),
            ];
            let v = if b.affine && !(x.inside && y.inside) {
                fill
            } else {
                v
            };
            (r[ox], g[ox], bl[ox]) = (v[0], v[1], v[2]);
        }
        return;
    }
    for ox in 0..b.cw {
        let qx = ox as f32 + 0.5;
        let ((sx, sy), (px, py)) = (mapped(&inv, qx, qy), mapped(&pre, qx, qy));
        let x = Axis::new(sx, b.w, px, b.cw as f32);
        let y = Axis::new(sy, b.h, py, b.ch as f32);
        let v = [
            sample(u, planes[0], src.sh, src.sw, &y, &x),
            sample(u, planes[1], src.sh, src.sw, &y, &x),
            sample(u, planes[2], src.sh, src.sw, &y, &x),
        ];
        let v = if b.affine && !(x.inside && y.inside) {
            fill
        } else {
            v
        };
        (r[ox], g[ox], bl[ox]) = (v[0], v[1], v[2]);
    }
}

/// `$v = $e` on every value of the three rows (one loop per row: each vectorises). A macro, not a
/// closure: closures are separate functions, not compiled with the caller's target features.
macro_rules! each {
    ($r:expr, $g:expr, $b:expr, |$v:ident| $e:expr) => {
        for row in [&mut *$r, &mut *$g, &mut *$b] {
            for $v in row.iter_mut() {
                *$v = $e;
            }
        }
    };
}

/// ColorJitter's ops `codes` (in order; 4: none) on a row; `mu` the contrast mean.
#[inline(always)]
fn jitter(
    b: &Batch,
    s: usize,
    codes: &[i32],
    r: &mut [f32],
    g: &mut [f32],
    bl: &mut [f32],
    mu: f32,
) {
    let [bf, cf, sf, hf] = b.fac[s];
    for &code in codes {
        match code {
            BRIGHTNESS => each!(r, g, bl, |v| clamp01(*v * bf)),
            CONTRAST => {
                let m = mu * (1.0 - cf);
                each!(r, g, bl, |v| clamp01(v.mul_add(cf, m)));
            }
            SATURATION => {
                for x in 0..r.len() {
                    let gl = luma(r[x], g[x], bl[x]) * (1.0 - sf);
                    r[x] = clamp01(r[x].mul_add(sf, gl));
                    g[x] = clamp01(g[x].mul_add(sf, gl));
                    bl[x] = clamp01(bl[x].mul_add(sf, gl));
                }
            }
            HUE => {
                for x in 0..r.len() {
                    (r[x], g[x], bl[x]) = hue(r[x], g[x], bl[x], hf);
                }
            }
            _ => {}
        }
    }
}

/// RandomGrayscale and RandomGamma on a row.
#[inline(always)]
fn gray_gamma(b: &Batch, s: usize, r: &mut [f32], g: &mut [f32], bl: &mut [f32]) {
    if b.gray[s] {
        for x in 0..r.len() {
            let gl = luma(r[x], g[x], bl[x]);
            (r[x], g[x], bl[x]) = (gl, gl, gl);
        }
    }
    let gm = b.gamma[s];
    if gm != 1.0 {
        each!(r, g, bl, |v| (gm * v.log2()).exp2());
    }
}

/// RandomSolarize, RandomNoise, Grayscale, Normalize, BGR and RandomErasing on output row `oy` of image `img`, stored into
/// `out` ([3, ch, cw], one channel with Grayscale).
#[inline(always)]
fn finish_row<O: AugElem>(
    b: &Batch,
    img: usize,
    oy: usize,
    r: &mut [f32],
    g: &mut [f32],
    bl: &mut [f32],
    out: &mut [O],
) {
    let (s, fr) = (img / b.t, img % b.t);
    let (cw, p) = (b.cw, b.ch * b.cw);
    let row0 = (oy * cw) as u64;
    let threshold = b.solarize[s];
    if threshold <= 1.0 {
        each!(r, g, bl, |v| if *v >= threshold { 1.0 - *v } else { *v });
    }
    let alpha = b.noise_alpha[s];
    if alpha > 0.0 {
        let key = b.noise_key[s];
        for (c, v) in [&mut *r, &mut *g, &mut *bl].into_iter().enumerate() {
            let base = ((fr * 3 + c) * p) as u64 + row0;
            if b.noise_normal {
                for (x, v) in v.iter_mut().enumerate() {
                    *v = clamp01(alpha.mul_add(rand::normal(key, base + x as u64), *v));
                }
            } else {
                let keep = 1.0 - alpha;
                for (x, v) in v.iter_mut().enumerate() {
                    *v = clamp01(keep.mul_add(*v, alpha * rand::level(key, base + x as u64)));
                }
            }
        }
    }
    let channels = if b.mono { 1 } else { 3 };
    if b.mono {
        for x in 0..r.len() {
            r[x] = luma(r[x], g[x], bl[x]);
        }
    }
    if let Some((mean, std)) = b.norm {
        for (c, v) in [&mut *r, &mut *g, &mut *bl]
            .into_iter()
            .take(channels)
            .enumerate()
        {
            for v in v.iter_mut() {
                *v = (*v - mean[c]) / std[c];
            }
        }
    }
    let mut chans = [r, g, bl];
    if b.bgr {
        chans.swap(0, 2);
    }
    if b.erase {
        let [bi, bj, bh, bw] = b.erase_box[s];
        let y = oy as i32;
        if y >= bi && y < bi + bh {
            let (x0, x1) = (bj.max(0) as usize, (bj + bw).clamp(0, cw as i32) as usize);
            for (c, v) in chans.iter_mut().take(channels).enumerate() {
                if b.erase_pixel {
                    let key = b.erase_key[s];
                    let base = ((fr * 3 + c) * p) as u64 + row0;
                    for x in x0..x1 {
                        v[x] = rand::normal(key, base + x as u64);
                    }
                } else {
                    v[x0..x1].fill(b.erase_value[s][c]);
                }
            }
        }
    }
    for (c, v) in chans.iter().take(channels).enumerate() {
        let o = &mut out[c * p + oy * cw..c * p + oy * cw + cw];
        for (o, &v) in o.iter_mut().zip(v.iter()) {
            *o = O::from_unit(v);
        }
    }
}

/// The sample's Gaussian (or box) blur on the image's float planes, `tmp` a scratch of their size:
/// separable, x then y, reflect-101 borders, tap j at offset j - ks / 2; the kernel's weights
/// (unnormalised, the sum divided out) and accumulation order.
#[inline(always)]
fn blur_planes(b: &Batch, s: usize, planes: &mut [f32], tmp: &mut [f32]) {
    let ks = b.ksize[s].max(1) as usize;
    let half = (ks / 2) as isize;
    let sigma = b.sigma[s];
    let wts: Vec<f32> = (0..ks)
        .map(|k| {
            if b.boxed {
                1.0
            } else {
                let d = (k as isize - half) as f32;
                (-0.5 * (d / sigma) * (d / sigma)).exp()
            }
        })
        .collect();
    let wsum = wts.iter().fold(0f32, |a, &v| a + v);
    let (ch, cw) = (b.ch, b.cw);
    let refl = |t: isize, n: usize| -> usize {
        let n = n as isize;
        let t = if t < 0 { -t } else { t };
        let t = if t >= n { 2 * n - 2 - t } else { t };
        t.clamp(0, n - 1) as usize
    };
    let mut acc = vec![0f32; cw];
    // Along x: planes -> tmp.
    for (src, dst) in planes.chunks_exact(cw).zip(tmp.chunks_exact_mut(cw)) {
        acc.fill(0.0);
        for (k, &wk) in wts.iter().enumerate() {
            let d = k as isize - half;
            // (interior: x + d inside the row, a contiguous slice)
            let lo = (-d).clamp(0, cw as isize) as usize;
            let hi = (cw as isize - d).clamp(lo as isize, cw as isize) as usize;
            for x in 0..lo {
                acc[x] = wk.mul_add(src[refl(x as isize + d, cw)], acc[x]);
            }
            let sh = &src[(lo as isize + d) as usize..(hi as isize + d) as usize];
            for (a, &v) in acc[lo..hi].iter_mut().zip(sh) {
                *a = wk.mul_add(v, *a);
            }
            for x in hi..cw {
                acc[x] = wk.mul_add(src[refl(x as isize + d, cw)], acc[x]);
            }
        }
        for (o, &a) in dst.iter_mut().zip(&acc) {
            *o = a / wsum;
        }
    }
    // Along y: tmp -> planes.
    let p = ch * cw;
    for c in 0..3 {
        let (src, dst) = (&tmp[c * p..(c + 1) * p], &mut planes[c * p..(c + 1) * p]);
        for y in 0..ch {
            acc.fill(0.0);
            for (k, &wk) in wts.iter().enumerate() {
                let sy = refl(y as isize + k as isize - half, ch);
                for (a, &v) in acc.iter_mut().zip(&src[sy * cw..(sy + 1) * cw]) {
                    *a = wk.mul_add(v, *a);
                }
            }
            for (o, &a) in dst[y * cw..(y + 1) * cw].iter_mut().zip(&acc) {
                *o = a / wsum;
            }
        }
    }
}

/// Fill the image's Occlude boxes (clipped) with its per-channel mean, measured on the output
/// before any box is filled, or the constant fill.
#[inline(always)]
fn occlude<O: AugElem>(b: &Batch, boxes: &[[i64; 4]], out: &mut [O]) {
    if !boxes.iter().any(|bx| bx[2] > 0) {
        return;
    }
    let (ch, cw) = (b.ch as i64, b.cw as i64);
    let p = (ch * cw) as usize;
    let fill: [f32; 3] = b.occlude_fill.unwrap_or_else(|| {
        std::array::from_fn(|c| {
            // (one channel: its mean, three times)
            let c = c.min(out.len() / p - 1);
            let sum: f64 = out[c * p..(c + 1) * p]
                .iter()
                .map(|v| v.to_unit() as f64)
                .sum();
            (sum / p as f64) as f32
        })
    });
    for &[y0, x0, h, w] in boxes {
        if h <= 0 {
            continue;
        }
        let (ya, yb) = (y0.clamp(0, ch) as usize, (y0 + h).clamp(0, ch) as usize);
        let (xa, xb) = (x0.clamp(0, cw) as usize, (x0 + w).clamp(0, cw) as usize);
        for (c, &f) in fill.iter().take(out.len() / p).enumerate() {
            let v = O::from_unit(f);
            for y in ya..yb {
                let o = c * p + y * cw as usize;
                out[o + xa..o + xb].fill(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_plan::augment::{Blur, BoxBlur};

    fn image(n: usize, h: usize, w: usize) -> Vec<u8> {
        (0..n * 3 * h * w).map(|i| (i * 7919 % 251) as u8).collect()
    }

    fn spec(aug: AugSpec) -> AugmentSpec {
        AugmentSpec {
            geo: vec![],
            aug,
            ra: None,
        }
    }

    #[test]
    fn no_ops_is_the_input_over_255_and_strides_do_not_matter() {
        let (n, h, w) = (3, 9, 13);
        let x = image(n, h, w);
        let mut out = vec![0f32; x.len()];
        spec(AugSpec::default())
            .run(
                Planes::contiguous(&x, [n, 3, h, w]).unwrap(),
                1,
                &[0, 1, 2],
                0,
                true,
                1,
                &mut out,
            )
            .unwrap();
        assert!(out.iter().zip(&x).all(|(&o, &v)| o == v as f32 / 255.0));
        // Normalize and BGR alone: each value from one stored value.
        let norm = AugSpec {
            normalize: Some(forebay_plan::augment::Normalize {
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
                bgr: true,
            }),
            ..AugSpec::default()
        };
        let mut got = vec![0f32; x.len()];
        let planes = Planes::contiguous(&x, [n, 3, h, w]).unwrap();
        spec(norm)
            .run(planes, 1, &[0, 1, 2], 0, true, 1, &mut got)
            .unwrap();
        let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
        for (i, &g) in got.iter().enumerate() {
            let (img, oc, at) = (i / (3 * h * w), i / (h * w) % 3, i % (h * w));
            let c = 2 - oc;
            let v = x[(img * 3 + c) * h * w + at] as f32 / 255.0;
            assert_eq!(g, (v - mean[c]) / std[c], "{img} {oc} {at}");
        }
        // The same images channels-last ([N, H, W, 3] memory read as [N, 3, H, W]).
        let mut nhwc = vec![0u8; x.len()];
        for i in 0..n {
            for c in 0..3 {
                for p in 0..h * w {
                    nhwc[(i * h * w + p) * 3 + c] = x[(i * 3 + c) * h * w + p];
                }
            }
        }
        let v = Planes::new(&nhwc, [n, 3, h, w], [3 * h * w, 1, 3 * w, 3]).unwrap();
        let mut o2 = vec![0f32; x.len()];
        spec(AugSpec::default())
            .run(v, 1, &[0, 1, 2], 0, true, 1, &mut o2)
            .unwrap();
        assert_eq!(out, o2);
    }

    #[test]
    fn box_blur_of_a_constant_is_the_constant() {
        let (h, w) = (17, 23);
        let x = vec![200u8; 3 * h * w];
        for aug in [
            AugSpec {
                box_blur: Some(BoxBlur {
                    size: (5.0, 9.0),
                    p: 1.0,
                }),
                ..Default::default()
            },
            AugSpec {
                blur: Some(Blur {
                    sigma: (0.5, 2.0),
                    p: 1.0,
                    kernel_size: 9,
                }),
                ..Default::default()
            },
        ] {
            let mut out = vec![0f32; x.len()];
            spec(aug)
                .run(
                    Planes::contiguous(&x, [1, 3, h, w]).unwrap(),
                    1,
                    &[4],
                    0,
                    true,
                    1,
                    &mut out,
                )
                .unwrap();
            assert!(out.iter().all(|&v| (v - 200.0 / 255.0).abs() < 1e-6));
        }
    }

    #[test]
    fn shape_errors() {
        let x = image(2, 4, 4);
        let mut out = vec![0f32; x.len()];
        let p = Planes::contiguous(&x, [2, 3, 4, 4]).unwrap();
        assert!(
            spec(AugSpec::default())
                .run(p, 1, &[0], 0, true, 1, &mut out)
                .is_err()
        );
        assert!(Planes::new(&x, [2, 3, 4, 5], [48, 16, 4, 1]).is_err());
    }

    #[test]
    fn u8_output_preserves_values_and_refuses_normalize() {
        let (n, h, w) = (2, 8, 10);
        let x = image(n, h, w);
        let mut out = vec![0u8; x.len()];
        spec(AugSpec::default())
            .run(
                Planes::contiguous(&x, [n, 3, h, w]).unwrap(),
                1,
                &[0, 1],
                0,
                true,
                1,
                &mut out,
            )
            .unwrap();
        assert_eq!(out, x);
        let norm = AugSpec {
            normalize: Some(forebay_plan::augment::Normalize {
                mean: [0.5, 0.5, 0.5],
                std: [0.5, 0.5, 0.5],
                bgr: false,
            }),
            ..AugSpec::default()
        };
        assert!(
            spec(norm)
                .run(
                    Planes::contiguous(&x, [n, 3, h, w]).unwrap(),
                    1,
                    &[0, 1],
                    0,
                    true,
                    1,
                    &mut out,
                )
                .is_err()
        );
    }
}
