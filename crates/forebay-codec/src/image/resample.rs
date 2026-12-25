//! Crop and resize on the CPU, for every sample layout and filter: one table of taps per axis ([`Taps`]), then rows,
//! then columns, in float32.
//!
//! The filters are those of `forebay.kernels.image` on the GPU. Its sums over a pixel's footprint are products of an x
//! and a y weight, so summing one axis at a time gives the same values to float32 rounding.
use forebay_core::multiversion;

use super::Rect;
use super::native::{Depth, Pixels};

/// How an output pixel weighs the source pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// PIL's antialiased bilinear (a triangle as wide as the downscale), normalised over the image.
    Bilinear = 0,
    /// PIL's antialiased bicubic (Keys, a = -0.5), normalised over the image.
    Bicubic,
    /// Every source pixel under the footprint, weighted by its overlap (OpenCV's INTER_AREA).
    Area,
    /// The source pixel under the output pixel's centre: values never blend.
    Nearest,
    /// PIL's antialiased Lanczos (3 lobes), normalised over the image.
    Lanczos,
}

impl Filter {
    /// The image kernel's `MODE` argument.
    pub fn mode(self) -> i32 {
        self as i32
    }

    /// How far past a crop's edge its outermost output pixels weigh source pixels, for a crop of `s` source pixels
    /// per output pixel: the filter's support from the output pixel's centre, `s / 2` inside the edge, and a pixel
    /// for the source pixels it covers in part.
    pub fn reach(self, s: f64) -> f64 {
        match self {
            Filter::Bilinear => s.max(1.0) - s / 2.0 + 1.0,
            Filter::Bicubic => 2.0 * s.max(1.0) - s / 2.0 + 1.0,
            Filter::Lanczos => 3.0 * s.max(1.0) - s / 2.0 + 1.0,
            Filter::Area | Filter::Nearest => 0.0,
        }
    }
}

/// Keys cubic (a = -0.5).
fn cubic(x: f32) -> f32 {
    let a = -0.5f32;
    let t = x.abs();
    if t < 1.0 {
        ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a
    } else {
        0.0
    }
}

/// Lanczos with 3 lobes: sinc(x) sinc(x / 3).
fn lanczos(x: f32) -> f32 {
    let t = x.abs();
    if t < 1e-4 {
        1.0
    } else if t < 3.0 {
        let p = std::f32::consts::PI * t;
        3.0 * p.sin() * (p / 3.0).sin() / (p * p)
    } else {
        0.0
    }
}

/// One axis of a resize: per output pixel, the source pixels it reads and their weights.
#[derive(Default)]
struct Taps {
    /// Output pixel `u`'s taps are `at[u]..at[u + 1]`.
    at: Vec<usize>,
    index: Vec<usize>,
    weight: Vec<f32>,
    /// The share of each output pixel that is inside the image, where the box pads (else empty).
    cover: Vec<f32>,
}

impl Taps {
    /// Add `w` at source pixel `i` to the output pixel being built.
    fn add(&mut self, i: usize, w: f32) {
        let from = *self.at.last().unwrap();
        // (samples step forward: a pixel met again is one of the last two)
        for k in (from..self.index.len()).rev().take(2) {
            if self.index[k] == i {
                self.weight[k] += w;
                return;
            }
        }
        self.index.push(i);
        self.weight.push(w);
    }

    /// The taps of `out` pixels over `[c0, c0 + size)` of an axis of `n` source pixels. Past the image: black where
    /// the box pads (`pad`), else the edge pixel. `flip` mirrors the output. `round` rounds [`Filter::Area`]'s
    /// positions.
    #[allow(clippy::too_many_arguments)]
    fn new(
        filter: Filter,
        (c0, size): (f64, f64),
        n: usize,
        out: usize,
        pad: bool,
        flip: bool,
        round: fn(f64) -> f64,
    ) -> Taps {
        let mut t = Taps {
            at: vec![0],
            ..Taps::default()
        };
        for u in 0..out {
            let u = if flip { out - 1 - u } else { u };
            match filter {
                Filter::Area => t.area(c0, size, n, (u, out), pad, round),
                _ => t.point(filter, (c0 as f32, size as f32), n, (u, out), pad),
            }
            t.at.push(t.index.len());
        }
        t
    }

    /// `round` rounds each step of the arithmetic.
    fn area(
        &mut self,
        c0: f64,
        size: f64,
        n: usize,
        (u, out): (usize, usize),
        pad: bool,
        round: fn(f64) -> f64,
    ) {
        let s = round(size / out as f64);
        let a = round(c0 + round(u as f64 * s));
        let b = round(a + s);
        let mut x = a.floor();
        while x < b {
            let w = (x + 1.0).min(b) - x.max(a);
            if w > 0.0 && (!pad || (x >= 0.0 && x < n as f64)) {
                self.add((x.max(0.0) as usize).min(n - 1), (w / s) as f32);
            }
            x += 1.0;
        }
    }

    /// The other filters, in the kernel's float32 arithmetic.
    fn point(
        &mut self,
        filter: Filter,
        (c0, size): (f32, f32),
        n: usize,
        (u, out): (usize, usize),
        pad: bool,
    ) {
        let (s, u, nf) = (size / out as f32, u as f32, n as f32);
        let clamped = |x: f32| x.clamp(0.0, nf - 1.0) as usize;
        if filter == Filter::Nearest {
            let x = (u + 0.5).mul_add(s, c0).floor();
            if !pad || (0.0..nf).contains(&x) {
                self.add(clamped(x), 1.0);
            }
            return;
        }
        let f = s.max(1.0);
        let c = c0 + (u + 0.5) * s;
        let (support, kernel): (f32, fn(f32) -> f32) = match filter {
            Filter::Bicubic => (2.0, cubic),
            Filter::Lanczos => (3.0, lanczos),
            _ => (1.0, |x| (1.0 - x.abs()).max(0.0)),
        };
        let reach = support * f;
        // The pixels there are: the image, extended to the box by its edge pixels where it clamps.
        let (lo, hi) = match pad {
            true => (0.0, nf),
            false => (c0.floor().min(0.0), (c0 + size).ceil().max(nf)),
        };
        // Where the box pads, the share of the pixel inside the image.
        let inside = |x: &f32| (0.0..=nf).contains(x);
        let cover = if !pad {
            1.0
        } else if filter != Filter::Bilinear {
            inside(&c) as u32 as f32
        } else {
            let k = (s.ceil() as usize).clamp(1, 4);
            let at = |i: usize| c0 + (u + (i as f32 + 0.5) / k as f32) * s;
            (0..k).map(at).filter(inside).count() as f32 / k as f32
        };
        let from = (c - reach + 0.5).floor().max(lo);
        let to = (c + reach + 0.5).floor().min(hi);
        let per = 1.0 / f;
        let weight = |x: f32| kernel((x - c + 0.5) * per);
        let xs = || {
            (0..(2.0 * reach).ceil() as usize)
                .map(|i| from + i as f32)
                .take_while(|&x| x < to)
        };
        let sum: f32 = xs().map(weight).sum();
        if pad {
            self.cover.push(cover);
        }
        if cover == 0.0 || sum.abs() < 1e-6 {
            return; // (black)
        }
        for x in xs() {
            self.add(clamped(x), weight(x) / sum);
        }
    }

    /// The taps of output pixel `u`.
    #[inline(always)]
    fn of(&self, u: usize) -> (&[usize], &[f32]) {
        let r = self.at[u]..self.at[u + 1];
        (&self.index[r.clone()], &self.weight[r])
    }
}

/// Where the output's samples go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One plane per channel.
    Planar,
    /// A pixel's channels side by side.
    Packed,
}

/// Source rows resized along x together: each tap is then one vector operation.
const ROWS: usize = 8;

/// Crops and resizes images, keeping its buffers from one to the next.
#[derive(Default)]
pub struct Resampler {
    /// One channel of [`ROWS`] source rows, side by side.
    lines: Vec<[f32; ROWS]>,
    /// One channel of the source rows used, resized along x.
    rows: Vec<f32>,
    /// An output row.
    acc: Vec<f32>,
    /// Each source row's place in `rows` (`usize::MAX`: not used), and the source row at each place.
    place: Vec<usize>,
    used: Vec<usize>,
}

/// One image's resize.
struct Job<'a> {
    src: &'a [u8],
    /// Source pixels per row, and rows.
    width: usize,
    height: usize,
    px: Pixels,
    x: Taps,
    y: Taps,
    /// Output (height, width).
    out: (usize, usize),
    layout: Layout,
    /// Whether each pass (rows, then columns) rounds half up and clips to 8 bits, as PIL's do for 8-bit images.
    pil_rounding: bool,
}

impl Resampler {
    /// Resize `crop` of `src` (`w` x `h`, `px` interleaved) into `out` (`oh` x `ow`, `px`'s depth, as `layout`).
    /// Past the image: black where the box pads (`pad`), else the edge pixels. `flip` mirrors horizontally.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        src: &[u8],
        (w, h): (usize, usize),
        px: Pixels,
        crop: Rect,
        filter: Filter,
        (pad, flip): (bool, bool),
        (oh, ow): (usize, usize),
        layout: Layout,
        out: &mut [u8],
    ) {
        assert!(w > 0 && h > 0 && src.len() >= w * h * px.bytes());
        assert!(out.len() >= ow * oh * px.bytes());
        // 8-bit RGB's area footprints are placed in float64 (a dataset's stored images are resized with them), the
        // other layouts' in float32 as the kernel's are: 16-bit samples show the difference.
        let round: fn(f64) -> f64 = match px == Pixels::RGB8 {
            true => |v| v,
            false => |v| v as f32 as f64,
        };
        let job = Job {
            src,
            width: w,
            height: h,
            px,
            x: Taps::new(filter, (crop.x, crop.w), w, ow, pad, flip, round),
            y: Taps::new(filter, (crop.y, crop.h), h, oh, pad, false, round),
            out: (oh, ow),
            layout,
            pil_rounding: px.depth == Depth::U8 && filter != Filter::Area,
        };
        match (px.depth, filter) {
            (Depth::U8, Filter::Nearest) => pick::<1>(&job, out),
            (Depth::U16, Filter::Nearest) => pick::<2>(&job, out),
            (Depth::F32, Filter::Nearest) => pick::<4>(&job, out),
            (Depth::U8, _) => blend::<u8, 1>(self, &job, out),
            (Depth::U16, _) => blend::<u16, 2>(self, &job, out),
            (Depth::F32, _) => blend::<f32, 4>(self, &job, out),
        }
    }
}

/// A sample type of `B` bytes.
trait Sample<const B: usize>: Copy {
    fn load(b: [u8; B]) -> f32;
    fn store(v: f32) -> [u8; B];
}

/// `v` rounded half to even and clamped to `[0, hi]` (at most 65535). Adding 1.5 x 2^23 leaves no fraction bits, so
/// the addition rounds, without a libm call on the baseline target; `max` / `min` vectorise where `clamp` does not.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn level(v: f32, hi: f32) -> i32 {
    const MAGIC: f32 = 12_582_912.0;
    let r = (v.max(0.0).min(hi) + MAGIC) - MAGIC;
    // SAFETY: r is an integer in [0, 65535] (max returns 0 for NaN).
    unsafe { r.to_int_unchecked::<i32>() }
}

/// `v` rounded half up and clamped to [0, 255]. Exact halves are common (weights are often multiples of 1/(2 x size)):
/// the 2^-12 more than a half rounds them up whatever the float32 error, here and in the GPU kernel.
#[inline(always)]
#[allow(clippy::manual_clamp)] // (max / min vectorise)
fn half_up(v: f32) -> f32 {
    // SAFETY: the value is in [0, 255] (max returns 0 for NaN).
    unsafe {
        (v + 0.500_244_14)
            .max(0.0)
            .min(255.0)
            .to_int_unchecked::<i32>() as f32
    }
}

impl Sample<1> for u8 {
    #[inline(always)]
    fn load(b: [u8; 1]) -> f32 {
        b[0] as f32
    }
    #[inline(always)]
    fn store(v: f32) -> [u8; 1] {
        [level(v, 255.0) as u8]
    }
}

impl Sample<2> for u16 {
    #[inline(always)]
    fn load(b: [u8; 2]) -> f32 {
        u16::from_ne_bytes(b) as f32
    }
    #[inline(always)]
    fn store(v: f32) -> [u8; 2] {
        (level(v, 65535.0) as u16).to_ne_bytes()
    }
}

impl Sample<4> for f32 {
    #[inline(always)]
    fn load(b: [u8; 4]) -> f32 {
        f32::from_ne_bytes(b)
    }
    #[inline(always)]
    fn store(v: f32) -> [u8; 4] {
        v.to_ne_bytes()
    }
}

impl Job<'_> {
    /// Where channel `k` of output row `y` starts in the output's samples, and the step between its pixels.
    #[inline(always)]
    fn place(&self, y: usize, k: usize) -> (usize, usize) {
        let ((oh, ow), c) = (self.out, self.px.channels as usize);
        match self.layout {
            Layout::Planar => ((k * oh + y) * ow, 1),
            Layout::Packed => (y * ow * c + k, c),
        }
    }
}

/// [`Filter::Nearest`]: samples of `B` bytes copied, 0 where the box pads.
fn pick<const B: usize>(job: &Job<'_>, out: &mut [u8]) {
    let (src, out) = (job.src.as_chunks::<B>().0, out.as_chunks_mut::<B>().0);
    let ((oh, ow), c) = (job.out, job.px.channels as usize);
    for y in 0..oh {
        let line = job.y.of(y).0.first();
        let line = line.map(|&i| &src[i * job.width * c..(i + 1) * job.width * c]);
        for k in 0..c {
            let (at, step) = job.place(y, k);
            for (x, o) in out[at..].iter_mut().step_by(step).take(ow).enumerate() {
                *o = match (line, job.x.of(x).0.first()) {
                    (Some(l), Some(&i)) => l[i * c + k],
                    _ => [0; B],
                };
            }
        }
    }
}

multiversion!(fn blend[T: Sample<B>, const B: usize](r: &mut Resampler, job: &Job<'_>, out: &mut [u8]) => blend_body[T, B]);

/// The other filters: the source rows used resized along x, then each output row summed from them.
#[inline(always)]
fn blend_body<T: Sample<B>, const B: usize>(r: &mut Resampler, job: &Job<'_>, out: &mut [u8]) {
    let (src, out) = (job.src.as_chunks::<B>().0, out.as_chunks_mut::<B>().0);
    let ((oh, ow), c, w) = (job.out, job.px.channels as usize, job.width);
    r.place.clear();
    r.place.resize(job.height, usize::MAX);
    r.used.clear();
    for &i in &job.y.index {
        if r.place[i] == usize::MAX {
            r.place[i] = r.used.len();
            r.used.push(i);
        }
    }
    let first = job.x.index.iter().min().copied().unwrap_or(0);
    let last = job.x.index.iter().max().map_or(first, |i| i + 1);
    r.lines.resize(r.lines.len().max(last), [0.0; ROWS]);
    r.acc.resize(ow, 0.0);
    let room = r.used.len().next_multiple_of(ROWS) * ow;
    r.rows.resize(room.max(r.rows.len()), 0.0);
    for k in 0..c {
        for (rows, out) in r.used.chunks(ROWS).zip(r.rows.chunks_exact_mut(ROWS * ow)) {
            // (a short last group repeats its last row, into places nothing reads)
            let src: [&[[u8; B]]; ROWS] = std::array::from_fn(|j| {
                let i = rows[j.min(rows.len() - 1)];
                &src[i * w * c..(i + 1) * w * c]
            });
            for (i, l) in r.lines[..last].iter_mut().enumerate().skip(first) {
                // SAFETY: i < last <= w and k < c, and each row has w * c samples.
                *l = std::array::from_fn(|j| T::load(unsafe { *src[j].get_unchecked(i * c + k) }));
            }
            for x in 0..ow {
                let (index, weight) = job.x.of(x);
                let mut v = [0.0f32; ROWS];
                for (&i, &t) in index.iter().zip(weight) {
                    for (v, l) in v.iter_mut().zip(&r.lines[i]) {
                        *v += l * t;
                    }
                }
                if job.pil_rounding {
                    v = v.map(half_up);
                }
                for (o, v) in out[x..].iter_mut().step_by(ow).zip(v) {
                    *o = v;
                }
            }
        }
        for y in 0..oh {
            let acc = &mut r.acc[..ow];
            acc.fill(0.0);
            let (index, weight) = job.y.of(y);
            for (&i, &t) in index.iter().zip(weight) {
                let p = r.place[i];
                for (a, &v) in acc.iter_mut().zip(&r.rows[p * ow..(p + 1) * ow]) {
                    *a += v * t;
                }
            }
            if let Some(cy) = job.y.cover.get(y) {
                for (a, cx) in acc.iter_mut().zip(&job.x.cover) {
                    *a *= cx * cy;
                }
            }
            if job.pil_rounding {
                for a in acc.iter_mut() {
                    *a = half_up(*a);
                }
            }
            let (at, step) = job.place(y, k);
            if step == 1 {
                for (o, &v) in out[at..at + ow].iter_mut().zip(acc.iter()) {
                    *o = T::store(v);
                }
            } else {
                for (o, &v) in out[at..].iter_mut().step_by(step).zip(acc.iter()) {
                    *o = T::store(v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(depth: Depth) -> Pixels {
        Pixels {
            channels: 1,
            depth,
            values: false,
        }
    }

    fn whole(w: usize, h: usize) -> Rect {
        Rect {
            x: 0.0,
            y: 0.0,
            w: w as f64,
            h: h as f64,
        }
    }

    const FILTERS: [Filter; 5] = [
        Filter::Bilinear,
        Filter::Bicubic,
        Filter::Lanczos,
        Filter::Area,
        Filter::Nearest,
    ];

    #[test]
    fn area_taps_are_footprints() {
        // 3 -> 2 columns: footprints [0, 1.5) and [1.5, 3).
        let t = Taps::new(Filter::Area, (0.0, 3.0), 3, 2, false, false, |v| v);
        assert_eq!(t.of(0), (&[0, 1][..], &[1.0 / 1.5, 0.5 / 1.5][..]));
        assert_eq!(t.of(1), (&[1, 2][..], &[0.5 / 1.5, 1.0 / 1.5][..]));
    }

    #[test]
    fn an_images_own_size_keeps_it_and_a_flip_mirrors_it() {
        let (w, h, c) = (7usize, 5usize, 3usize);
        let v: Vec<u16> = (0..w * h * c).map(|i| (i * 1031) as u16).collect();
        let src: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let px = Pixels {
            channels: 3,
            depth: Depth::U16,
            values: false,
        };
        let mut r = Resampler::default();
        for f in FILTERS {
            let mut out = vec![0; src.len()];
            r.run(
                &src,
                (w, h),
                px,
                whole(w, h),
                f,
                (true, false),
                (h, w),
                Layout::Packed,
                &mut out,
            );
            assert_eq!(out, src, "{f:?}");
            r.run(
                &src,
                (w, h),
                px,
                whole(w, h),
                f,
                (true, true),
                (h, w),
                Layout::Planar,
                &mut out,
            );
            for (i, b) in out.as_chunks::<2>().0.iter().enumerate() {
                let (k, y, x) = (i / (w * h), i / w % h, w - 1 - i % w);
                assert_eq!(u16::from_ne_bytes(*b), v[(y * w + x) * c + k], "{f:?}");
            }
        }
    }

    #[test]
    fn a_constant_stays_constant_and_a_padded_box_is_black_past_the_image() {
        let (w, h) = (31usize, 23usize);
        let src = vec![200u8; w * h];
        // (the image is the box's middle third)
        let (wf, hf) = (w as f64, h as f64);
        let crop = Rect {
            x: -wf,
            y: -hf,
            w: 3.0 * wf,
            h: 3.0 * hf,
        };
        let mut r = Resampler::default();
        for f in FILTERS {
            let mut out = vec![1u8; 12 * 12];
            let px = grey(Depth::U8);
            r.run(
                &src,
                (w, h),
                px,
                crop,
                f,
                (false, false),
                (12, 12),
                Layout::Planar,
                &mut out,
            );
            assert!(out.iter().all(|&v| v == 200), "{f:?}");
            r.run(
                &src,
                (w, h),
                px,
                crop,
                f,
                (true, false),
                (12, 12),
                Layout::Planar,
                &mut out,
            );
            for (i, &v) in out.iter().enumerate() {
                let inside = (4..8).contains(&(i / 12)) && (4..8).contains(&(i % 12));
                assert_eq!(v, if inside { 200 } else { 0 }, "{f:?} {i}");
            }
        }
    }

    #[test]
    fn bicubic_past_a_clamped_image_repeats_its_edge() {
        let src: Vec<u8> = [1f32; 4].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut r = Resampler::default();
        for i in 0..40 {
            let x = -5.0 + i as f64 * 0.25;
            let c = Rect {
                x,
                y: 0.0,
                w: 1.0,
                h: 1.0,
            };
            let mut out = vec![0u8; 4];
            let f = Filter::Bicubic;
            r.run(
                &src,
                (4, 1),
                grey(Depth::F32),
                c,
                f,
                (false, false),
                (1, 1),
                Layout::Planar,
                &mut out,
            );
            let v = f32::from_ne_bytes(out.try_into().unwrap());
            assert!((v - 1.0).abs() < 1e-6, "{x}: {v}");
        }
    }

    /// The kernel's sums (image_crop_resize), pixel by pixel in float64.
    fn reference(
        src: &[f32],
        (w, h): (usize, usize),
        c: Rect,
        f: Filter,
        n: usize,
        pad: bool,
    ) -> Vec<f64> {
        let axis = |c0: f64, s: f64, u: usize, m: usize| -> Vec<(usize, f64)> {
            let (u, mf) = (u as f64, m as f64);
            let clamp = |x: f64| x.clamp(0.0, mf - 1.0) as usize;
            match f {
                Filter::Bilinear | Filter::Bicubic | Filter::Lanczos => {
                    let (g, x) = (s.max(1.0), c0 + (u + 0.5) * s);
                    let k = match f {
                        Filter::Bilinear => s.ceil().clamp(1.0, 4.0),
                        _ => 1.0,
                    };
                    let at = |i: usize| c0 + (u + (i as f64 + 0.5) / k) * s;
                    let inside = |x: &f64| !pad || (0.0..=mf).contains(x);
                    let cover = (0..k as usize).map(at).filter(inside).count() as f64 / k;
                    // (a clamping box: the edge pixels repeat as far as the box reaches)
                    let (lo, hi) = match pad {
                        true => (0, m as i64),
                        false => (
                            c0.floor().min(0.0) as i64,
                            (c0 + s * n as f64).ceil().max(mf) as i64,
                        ),
                    };
                    let all: Vec<_> = (lo..hi)
                        .map(|i| {
                            let d = (i as f64 + 0.5 - x) / g;
                            let t = match f {
                                Filter::Bicubic => cubic(d as f32) as f64,
                                Filter::Lanczos => lanczos(d as f32) as f64,
                                _ => (1.0 - d.abs()).max(0.0),
                            };
                            (clamp(i as f64), t)
                        })
                        .collect();
                    let sum: f64 = all.iter().map(|t| t.1).sum();
                    if cover == 0.0 {
                        return vec![];
                    }
                    all.into_iter().map(|(i, t)| (i, t * cover / sum)).collect()
                }
                Filter::Area => {
                    let (a, b) = (c0 + u * s, c0 + (u + 1.0) * s);
                    (a.floor() as i64..b.ceil() as i64)
                        .map(|x| x as f64)
                        .filter(|&x| !pad || (x >= 0.0 && x < mf))
                        .map(|x| (clamp(x), ((x + 1.0).min(b) - x.max(a)).max(0.0) / s))
                        .collect()
                }
                Filter::Nearest => unreachable!(),
            }
        };
        let (sx, sy) = (c.w / n as f64, c.h / n as f64);
        (0..n * n)
            .map(|i| {
                let (tx, ty) = (axis(c.x, sx, i % n, w), axis(c.y, sy, i / n, h));
                let at = |(y, b): &(usize, f64)| -> f64 {
                    tx.iter().map(|(x, a)| a * b * src[y * w + x] as f64).sum()
                };
                ty.iter().map(at).sum()
            })
            .collect()
    }

    #[test]
    fn the_filters_are_the_kernels() {
        let (w, h, n) = (61usize, 47usize, 16usize);
        let src: Vec<f32> = (0..w * h)
            .map(|i| (i * 7919 % 1009) as f32 / 1009.0)
            .collect();
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let boxes = [
            (3.25, 2.5, 50.5, 40.25),
            (10.0, 11.0, 9.0, 7.5),
            (-8.0, -5.5, 80.0, 60.0),
        ];
        let mut r = Resampler::default();
        for (x, y, bw, bh) in boxes {
            let c = Rect { x, y, w: bw, h: bh };
            for f in &FILTERS[..3] {
                for pad in [false, true] {
                    let mut out = vec![0u8; n * n * 4];
                    let px = grey(Depth::F32);
                    r.run(
                        &bytes,
                        (w, h),
                        px,
                        c,
                        *f,
                        (pad, false),
                        (n, n),
                        Layout::Planar,
                        &mut out,
                    );
                    let want = reference(&src, (w, h), c, *f, n, pad);
                    for (b, v) in out.as_chunks::<4>().0.iter().zip(&want) {
                        let g = f32::from_ne_bytes(*b) as f64;
                        assert!((g - v).abs() < 2e-5, "{f:?} pad {pad} {c:?}: {g} {v}");
                    }
                }
            }
        }
    }
}
