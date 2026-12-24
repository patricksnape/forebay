//! The sampling that the CPU stages share (forebay.kernels.sampling on the GPU): PyTorch's
//! `grid_sample` with zero padding, on float32 coordinates in pixels (pixel `i` spans `[i, i + 1)`).

/// A 2 x 3 map: its x row, then its y row.
pub type Map = [f32; 6];

/// The map whose values start at `p[at]`.
#[inline(always)]
pub fn map_at(p: &[f32], at: usize) -> Map {
    p[at..at + 6].try_into().unwrap()
}

/// The point (x, y) through the map `m`.
#[inline(always)]
pub fn mapped(m: &Map, x: f32, y: f32) -> (f32, f32) {
    (
        m[0].mul_add(x, m[1] * y) + m[2],
        m[3].mul_add(x, m[4] * y) + m[5],
    )
}

/// One axis of a sample point: its two bilinear taps, the pixel under it, and whether an output
/// pixel lies within the image there.
#[derive(Clone, Copy, Default)]
pub struct Axis {
    /// The taps' indices, clamped to the image.
    pub a: usize,
    pub b: usize,
    /// Their weights (0 for a tap outside the image: zero padding).
    pub wa: f32,
    pub wb: f32,
    /// Whether each tap is in the image.
    pub in_a: bool,
    pub in_b: bool,
    /// The pixel under the point (None: outside the image).
    pub under: Option<usize>,
    /// Whether the output pixel lies within the image before the affine.
    pub inside: bool,
}

impl Axis {
    /// `s`: the source coordinate, in an image of `n` pixels; `q`: the coordinate that must lie in
    /// [0, `lim`) for the pixel not to take the fill.
    #[inline(always)]
    pub fn new(s: f32, n: usize, q: f32, lim: f32) -> Axis {
        let i = s - 0.5;
        let i0f = i.floor();
        let (i0, n) = (i0f as i32, n as i32);
        let i1 = i0.saturating_add(1);
        let w = i - i0f;
        let (in_a, in_b) = (i0 >= 0 && i0 < n, i1 >= 0 && i1 < n);
        let under = s.floor() as i32;
        Axis {
            a: i0.clamp(0, n - 1) as usize,
            b: i1.clamp(0, n - 1) as usize,
            wa: if in_a { 1.0 - w } else { 0.0 },
            wb: if in_b { w } else { 0.0 },
            in_a,
            in_b,
            under: (under >= 0 && under < n).then_some(under as usize),
            inside: q >= 0.0 && q < lim,
        }
    }
}

/// The bilinear value at (`x`, `y`) of the plane that `at` (row, column) reads, in the kernel's
/// corner order. `PAD`: a tap outside the image is not read, so an infinite or NaN pixel at the
/// edge does not spread (a uint8 plane needs no such test: its weight is 0).
#[inline(always)]
pub fn bilinear<const PAD: bool>(x: &Axis, y: &Axis, at: impl Fn(usize, usize) -> f32) -> f32 {
    let tap = |ok: bool, r: usize, c: usize| if !PAD || ok { at(r, c) } else { 0.0 };
    let v00 = tap(y.in_a && x.in_a, y.a, x.a);
    let v01 = tap(y.in_a && x.in_b, y.a, x.b);
    let v10 = tap(y.in_b && x.in_a, y.b, x.a);
    let v11 = tap(y.in_b && x.in_b, y.b, x.b);
    let (w00, w01, w10, w11) = (x.wa * y.wa, x.wb * y.wa, x.wa * y.wb, x.wb * y.wb);
    v11.mul_add(w11, v10.mul_add(w10, v00.mul_add(w00, v01 * w01)))
}
