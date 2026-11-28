//! YUV -> RGB colour handling: matrix/range selection and a CPU reference of the GPU kernel.

/// Colour matrix (ITU-T H.273 `matrix_coefficients`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
    /// H.273 matrix coefficients 0 (GBR): RGB coded directly (G in the luma plane, B in Cb, R in Cr),
    /// as x265 / x264rgb store lossless RGB; only meaningful with 4:4:4.
    Identity,
}

impl Matrix {
    /// Map H.273 matrix coefficients. Unspecified/unknown follows FFmpeg/swscale's default (BT.601).
    pub fn from_h273(mc: u8) -> Self {
        match mc {
            0 => Matrix::Identity,
            1 => Matrix::Bt709,
            9 | 10 => Matrix::Bt2020,
            _ => Matrix::Bt601,
        }
    }

    fn kr_kb(self) -> (f32, f32) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
            Matrix::Identity => (0.299, 0.114), // unused (gbr)
        }
    }
}

/// Colour conversion parameters (passed as scalars to forebay.kernels.color.color_convert).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorParams {
    pub y_off: f32,
    pub y_scale: f32,
    pub c_scale: f32,
    pub r_cr: f32,
    pub g_cb: f32,
    pub g_cr: f32,
    pub b_cb: f32,
    /// 1: planes are G, B, R (identity matrix, full range); the other fields are ignored.
    pub gbr: i32,
    /// Crops: -1 = edge pixels outside the frame (clamp), else 0xRRGGBB there (padding).
    pub pad: i32,
}

// SAFETY: plain `repr(C)` struct of f32s, passed to the kernel by value.
unsafe impl cudarc::driver::DeviceRepr for ColorParams {}

impl ColorParams {
    pub fn new(matrix: Matrix, full_range: bool) -> Self {
        let (kr, kb) = matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let (y_off, y_scale, c_scale) = if full_range {
            (0.0, 1.0, 1.0)
        } else {
            (16.0, 255.0 / 219.0, 255.0 / 224.0)
        };
        Self {
            y_off,
            y_scale,
            c_scale,
            r_cr: 2.0 * (1.0 - kr),
            g_cb: -2.0 * kb * (1.0 - kb) / kg,
            g_cr: -2.0 * kr * (1.0 - kr) / kg,
            b_cb: 2.0 * (1.0 - kb),
            gbr: (matrix == Matrix::Identity) as i32,
            pad: -1,
        }
    }

    /// With padding colour `pad` (None: clamp to edge pixels).
    pub fn with_pad(mut self, pad: Option<[u8; 3]>) -> Self {
        self.pad = pad.map_or(-1, |[r, g, b]| {
            (r as i32) << 16 | (g as i32) << 8 | b as i32
        });
        self
    }
}

/// A decoded frame's planes in host memory for [`convert_host`]: each plane's bytes and pitch.
#[derive(Clone, Copy, Debug)]
pub struct HostPlanes<'a> {
    pub y: (&'a [u8], usize),
    pub u: (&'a [u8], usize),
    pub v: (&'a [u8], usize),
    /// 4:2:0 chroma (half resolution, (w + 1) / 2 x (h + 1) / 2); false: 4:4:4 (full resolution).
    pub half: bool,
}

/// Per output column (or row): the two source samples and the weight of each, for one plane.
struct Taps {
    i0: Vec<usize>,
    i1: Vec<usize>,
    /// The second sample's weight.
    f: Vec<f32>,
    /// The first sample's weight (`1 - f`).
    g: Vec<f32>,
    /// The largest index.
    hi: usize,
    /// The same taps as adjacent pairs (index `p`, then `p + 1`, weights `pg`, `pf`) when the
    /// plane is at least 2 wide: a tap clamped to the last sample (`i0 = i1 = n - 1`, weight 0
    /// on the second) is the pair (n - 2, n - 1) with weight 1 on the second, the same value
    /// (`a 1 + b 0 = a 0 + b 1` exactly, for finite samples). One 2-byte load per output.
    pairs: Option<Pairs>,
}

struct Pairs {
    p: Vec<usize>,
    f: Vec<f32>,
    g: Vec<f32>,
}

impl Taps {
    /// Bilinear taps of positions `x` (source pixels, clamped to [0, n - 1]) as the kernel's
    /// `_sample` takes them.
    fn of(x: impl Iterator<Item = f32>, n: usize) -> Taps {
        let (mut i0, mut i1, mut f, mut g) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for x in x {
            let x = x.clamp(0.0, (n - 1) as f32);
            let x0 = x as usize;
            i0.push(x0);
            i1.push((x0 + 1).min(n - 1));
            f.push(x - x0 as f32);
            g.push(1.0 - (x - x0 as f32));
        }
        let hi = i1.iter().chain(&i0).copied().max().unwrap_or(0);
        let pairs = (n >= 2).then(|| {
            let mut p = Pairs {
                p: i0.clone(),
                f: f.clone(),
                g: g.clone(),
            };
            for k in 0..i0.len() {
                if i1[k] == i0[k] {
                    // (only at the last sample: x clamped to n - 1, so f = 0)
                    debug_assert!(i0[k] == n - 1 && f[k] == 0.0);
                    (p.p[k], p.f[k], p.g[k]) = (n - 2, 1.0, 0.0);
                }
            }
            p
        });
        Taps {
            i0,
            i1,
            f,
            g,
            hi,
            pairs,
        }
    }
}

/// Where each output pixel samples the planes: the luma and chroma taps per output column and
/// row, and which columns / rows lie outside the frame.
struct Geometry {
    lx: Taps,
    ly: Taps,
    cx: Taps,
    cy: Taps,
    out_x: Vec<bool>,
    out_y: Vec<bool>,
}

impl Geometry {
    fn new(half: bool, sw: usize, sh: usize, dw: usize, dh: usize, rect: Option<[f32; 4]>) -> Self {
        let [rx, ry, rw, rh] = rect.unwrap_or([0.0, 0.0, sw as f32, sh as f32]);
        // (as the kernel: rx + (d + 0.5) * rw / dw - 0.5, in float32)
        let pos =
            |d: usize, r0: f32, rl: f32, n: usize| r0 + (d as f32 + 0.5) * rl / n as f32 - 0.5;
        let xs: Vec<f32> = (0..dw).map(|d| pos(d, rx, rw, dw)).collect();
        let ys: Vec<f32> = (0..dh).map(|d| pos(d, ry, rh, dh)).collect();
        let to_half = |p: f32| (p + 0.5) * 0.5 - 0.5;
        let (cw, ch) = if half {
            (sw.div_ceil(2), sh.div_ceil(2))
        } else {
            (sw, sh)
        };
        let (cx, cy) = if half {
            (
                Taps::of(xs.iter().map(|&x| to_half(x)), cw),
                Taps::of(ys.iter().map(|&y| to_half(y)), ch),
            )
        } else {
            (
                Taps::of(xs.iter().copied(), cw),
                Taps::of(ys.iter().copied(), ch),
            )
        };
        Geometry {
            lx: Taps::of(xs.iter().copied(), sw),
            ly: Taps::of(ys.iter().copied(), sh),
            cx,
            cy,
            out_x: xs
                .iter()
                .map(|&x| x < -0.5 || x > sw as f32 - 0.5)
                .collect(),
            out_y: ys
                .iter()
                .map(|&y| y < -0.5 || y > sh as f32 - 0.5)
                .collect(),
        }
    }
}

/// The padding colour of `cp` (None: edge pixels repeat).
fn pad_rgb(cp: &ColorParams) -> Option<[u8; 3]> {
    (cp.pad >= 0).then(|| {
        let p = cp.pad;
        [
            ((p >> 16) & 255) as u8,
            ((p >> 8) & 255) as u8,
            (p & 255) as u8,
        ]
    })
}

/// The CPU counterpart of the `color_convert` kernel (forebay.kernels.color, the same maths):
/// the `rect` (rx, ry, rw, rh; None: the whole frame; may reach past it) of an sw x sh frame,
/// bilinear at pixel centres (align_corners false) with chroma sampled at its own resolution, the
/// BT.601 / 709 / 2020 matrix of `cp` (or G, B, R planes), into a dw x dh RGB frame `out`
/// (planar [3, dh, dw] or packed [dh, dw, 3]); outside the frame edge pixels repeat, or `cp.pad`.
/// Equal to the GPU kernel up to its fused multiply-adds (at most one level, rarely).
///
/// Row by row and vectorised (AVX2 when the CPU has it): each source row's horizontal taps are
/// computed once into a float row, then the vertical taps, the matrix and the rounding run over
/// whole output rows. The same operations in the same order as [`convert_host_reference`], so
/// the output is identical to it.
#[allow(clippy::too_many_arguments)]
pub fn convert_host(
    planes: HostPlanes<'_>,
    sw: usize,
    sh: usize,
    out: &mut [u8],
    dw: usize,
    dh: usize,
    planar: bool,
    cp: &ColorParams,
    rect: Option<[f32; 4]>,
) {
    assert!(out.len() >= 3 * dw * dh, "convert_host: output too small");
    if dw == 0 || dh == 0 {
        return;
    }
    let g = Geometry::new(planes.half, sw, sh, dw, dh, rect);
    check_planes(&planes, sw, sh);
    convert_rows(&planes, &g, out, dw, dh, planar, cp);
}

/// Panics unless every tap of the planes lies inside their slices (convert_rows reads unchecked).
fn check_planes(planes: &HostPlanes<'_>, sw: usize, sh: usize) {
    let (cw, ch) = if planes.half {
        (sw.div_ceil(2), sh.div_ceil(2))
    } else {
        (sw, sh)
    };
    for (name, (p, pitch), w, h) in [
        ("y", planes.y, sw, sh),
        ("u", planes.u, cw, ch),
        ("v", planes.v, cw, ch),
    ] {
        assert!(
            w > 0 && h > 0 && pitch >= w && p.len() >= (h - 1) * pitch + w,
            "convert_host: plane {name} ({} bytes, pitch {pitch}) does not hold {w} x {h}",
            p.len()
        );
    }
}

forebay_cpu::multiversion!(fn convert_rows[](
    planes: &HostPlanes<'_>, g: &Geometry, out: &mut [u8], dw: usize, dh: usize, planar: bool,
    cp: &ColorParams) => convert_rows_body);

/// Two horizontally resampled source rows of one plane (the last ones used: output rows step
/// through the source rows in order, so neighbouring output rows share them).
struct RowPair {
    rows: [usize; 2],
    buf: [Vec<f32>; 2],
}

impl RowPair {
    fn new(dw: usize) -> Self {
        RowPair {
            rows: [usize::MAX; 2],
            buf: [vec![0.0; dw], vec![0.0; dw]],
        }
    }

    /// Source rows `r0` and `r1` of `(plane, pitch)` resampled at the taps `tx`.
    #[inline(always)]
    fn get(
        &mut self,
        (p, pitch): (&[u8], usize),
        tx: &Taps,
        r0: usize,
        r1: usize,
    ) -> (&[f32], &[f32]) {
        if self.rows != [r0, r1] {
            if self.rows[1] == r0 {
                self.buf.swap(0, 1);
            } else {
                hrow(&p[r0 * pitch..], tx, &mut self.buf[0]);
            }
            hrow(&p[r1 * pitch..], tx, &mut self.buf[1]);
            self.rows = [r0, r1];
        }
        (&self.buf[0], &self.buf[1])
    }
}

/// One source row at the taps `tx`: `a (1 - f) + b f` per output column.
#[inline(always)]
fn hrow(row: &[u8], tx: &Taps, out: &mut [f32]) {
    let n = out.len();
    let (i0, i1, f, g) = (&tx.i0[..n], &tx.i1[..n], &tx.f[..n], &tx.g[..n]);
    let row = &row[..=tx.hi];
    if let Some(pr) = &tx.pairs {
        let (p, f, g) = (&pr.p[..n], &pr.f[..n], &pr.g[..n]);
        for x in 0..n {
            // SAFETY: a pair starts at most at tx.hi - 1 (Taps::of), so both of its bytes lie
            // in `row` (which holds index tx.hi); an unaligned read of plain bytes.
            let w = unsafe { std::ptr::read_unaligned(row.as_ptr().add(p[x]).cast::<u16>()) };
            let [a, b] = w.to_le_bytes();
            out[x] = a as f32 * g[x] + b as f32 * f[x];
        }
        return;
    }
    for x in 0..n {
        // SAFETY: `row` holds index tx.hi (sliced just above), the largest of the taps.
        let (a, b) = unsafe {
            (
                *row.get_unchecked(i0[x]) as f32,
                *row.get_unchecked(i1[x]) as f32,
            )
        };
        out[x] = a * g[x] + b * f[x];
    }
}

/// Round to the nearest integer, ties to even, after clamping to [0, 255] (the order does not
/// matter: rounding is monotonic and keeps 0 and 255), as a byte. Adding 1.5 x 2^23 leaves no
/// fraction bits, so the addition itself rounds (the default rounding mode: to nearest even)
/// without a libm call on the baseline target. (max / min, not clamp, and an unchecked
/// conversion: these vectorise; NaN becomes 0, as in the reference.)
#[inline(always)]
#[allow(clippy::manual_clamp)] // (clamp keeps NaN and does not vectorise here)
fn to_u8(v: f32) -> u8 {
    const MAGIC: f32 = 12_582_912.0;
    let r = (v.max(0.0).min(255.0) + MAGIC) - MAGIC;
    // SAFETY: r is an integer in [0, 255] (max returns 0 for NaN), representable as an i32.
    unsafe { r.to_int_unchecked::<i32>() as u8 }
}

#[inline(always)]
fn convert_rows_body(
    planes: &HostPlanes<'_>,
    g: &Geometry,
    out: &mut [u8],
    dw: usize,
    dh: usize,
    planar: bool,
    cp: &ColorParams,
) {
    let pad = pad_rgb(cp);
    let gbr = cp.gbr != 0 && !planes.half;
    let (mut ry, mut ru, mut rv) = (RowPair::new(dw), RowPair::new(dw), RowPair::new(dw));
    // Packed output: the row is made planar here, then interleaved.
    let mut tmp = if planar {
        Vec::new()
    } else {
        vec![0u8; 3 * dw]
    };
    let pad_cols: Vec<usize> = (0..dw).filter(|&x| g.out_x[x]).collect();
    let plane = dw * dh;
    for dy in 0..dh {
        let (r, gg, b): (&mut [u8], &mut [u8], &mut [u8]) = if planar {
            let (r, rest) = out[dy * dw..].split_at_mut(dw);
            let (gg, rest) = rest[plane - dw..].split_at_mut(dw);
            (r, gg, &mut rest[plane - dw..][..dw])
        } else {
            let (r, rest) = tmp.split_at_mut(dw);
            let (gg, b) = rest.split_at_mut(dw);
            (r, gg, b)
        };
        match pad {
            Some(p) if g.out_y[dy] => {
                r.fill(p[0]);
                gg.fill(p[1]);
                b.fill(p[2]);
            }
            _ => {
                let (y0, y1) = ry.get(planes.y, &g.lx, g.ly.i0[dy], g.ly.i1[dy]);
                let (u0, u1) = ru.get(planes.u, &g.cx, g.cy.i0[dy], g.cy.i1[dy]);
                let (v0, v1) = rv.get(planes.v, &g.cx, g.cy.i0[dy], g.cy.i1[dy]);
                let (lf, lg) = (g.ly.f[dy], g.ly.g[dy]);
                let (cf, cg) = (g.cy.f[dy], g.cy.g[dy]);
                let (y0, y1, u0, u1, v0, v1) = (
                    &y0[..dw],
                    &y1[..dw],
                    &u0[..dw],
                    &u1[..dw],
                    &v0[..dw],
                    &v1[..dw],
                );
                let (r, gg, b) = (&mut r[..dw], &mut gg[..dw], &mut b[..dw]);
                if gbr {
                    for x in 0..dw {
                        let y = y0[x] * lg + y1[x] * lf;
                        let u = u0[x] * cg + u1[x] * cf;
                        let v = v0[x] * cg + v1[x] * cf;
                        r[x] = to_u8(v);
                        gg[x] = to_u8(y);
                        b[x] = to_u8(u);
                    }
                } else {
                    let (yo, ys, cs) = (cp.y_off, cp.y_scale, cp.c_scale);
                    let (r_cr, g_cb, g_cr, b_cb) = (cp.r_cr, cp.g_cb, cp.g_cr, cp.b_cb);
                    for x in 0..dw {
                        let y = y0[x] * lg + y1[x] * lf;
                        let u = u0[x] * cg + u1[x] * cf;
                        let v = v0[x] * cg + v1[x] * cf;
                        let yy = (y - yo) * ys;
                        let (u, v) = ((u - 128.0) * cs, (v - 128.0) * cs);
                        r[x] = to_u8(yy + r_cr * v);
                        gg[x] = to_u8(yy + g_cb * u + g_cr * v);
                        b[x] = to_u8(yy + b_cb * u);
                    }
                }
                if let Some(p) = pad {
                    for &x in &pad_cols {
                        (r[x], gg[x], b[x]) = (p[0], p[1], p[2]);
                    }
                }
            }
        }
        if !planar {
            let row = &mut out[3 * dw * dy..][..3 * dw];
            for x in 0..dw {
                row[3 * x] = tmp[x];
                row[3 * x + 1] = tmp[dw + x];
                row[3 * x + 2] = tmp[2 * dw + x];
            }
        }
    }
}

/// [`convert_host`] pixel by pixel, as the GPU kernel computes each output pixel: the oracle of
/// the vectorised version (tests, benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn convert_host_reference(
    planes: HostPlanes<'_>,
    sw: usize,
    sh: usize,
    out: &mut [u8],
    dw: usize,
    dh: usize,
    planar: bool,
    cp: &ColorParams,
    rect: Option<[f32; 4]>,
) {
    assert!(out.len() >= 3 * dw * dh, "convert_host: output too small");
    let geo = Geometry::new(planes.half, sw, sh, dw, dh, rect);
    let (lx, ly, cx, cy) = (&geo.lx, &geo.ly, &geo.cx, &geo.cy);
    let pad = pad_rgb(cp);
    let u8_ = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as u8;
    let plane = dw * dh;
    let sample = |(p, pitch): (&[u8], usize), tx: &Taps, ty: &Taps, dx: usize, dy: usize| {
        let (r0, r1, fy) = (ty.i0[dy] * pitch, ty.i1[dy] * pitch, ty.f[dy]);
        let (x0, x1, fx) = (tx.i0[dx], tx.i1[dx], tx.f[dx]);
        let (a, b) = (p[r0 + x0] as f32, p[r0 + x1] as f32);
        let (c, d) = (p[r1 + x0] as f32, p[r1 + x1] as f32);
        (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
    };
    for dy in 0..dh {
        let row_out = geo.out_y[dy];
        for (dx, &col_out) in geo.out_x.iter().enumerate() {
            let rgb = match pad {
                Some(p) if row_out || col_out => p,
                _ => {
                    let y = sample(planes.y, lx, ly, dx, dy);
                    let u = sample(planes.u, cx, cy, dx, dy);
                    let v = sample(planes.v, cx, cy, dx, dy);
                    if cp.gbr != 0 && !planes.half {
                        [u8_(v), u8_(y), u8_(u)]
                    } else {
                        let yy = (y - cp.y_off) * cp.y_scale;
                        let (u, v) = ((u - 128.0) * cp.c_scale, (v - 128.0) * cp.c_scale);
                        [
                            u8_(yy + cp.r_cr * v),
                            u8_(yy + cp.g_cb * u + cp.g_cr * v),
                            u8_(yy + cp.b_cb * u),
                        ]
                    }
                }
            };
            let i = dy * dw + dx;
            for (c, val) in rgb.into_iter().enumerate() {
                if planar {
                    out[c * plane + i] = val
                } else {
                    out[3 * i + c] = val
                }
            }
        }
    }
}

/// [`convert_host_reference`] of a packed NV12 frame (`sw * sh` luma bytes, then `sw * sh / 2` interleaved
/// chroma bytes; even sizes), whole frame: the tests' reference.
pub fn nv12_to_rgb_reference(
    nv12: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    planar: bool,
    cp: ColorParams,
) -> Vec<u8> {
    let (luma, chroma) = nv12.split_at(sw * sh);
    let (u, v): (Vec<u8>, Vec<u8>) = chroma
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .unzip();
    let mut out = vec![0u8; dw * dh * 3];
    let planes = HostPlanes {
        y: (luma, sw),
        u: (&u, sw / 2),
        v: (&v, sw / 2),
        half: true,
    };
    convert_host_reference(planes, sw, sh, &mut out, dw, dh, planar, &cp, None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limited_range_grey_and_primaries() {
        let cp = ColorParams::new(Matrix::Bt709, false);
        // 2x2 frame, all mid grey (Y=126, U=V=128) -> ~ (128,128,128)
        let nv12 = [126u8, 126, 126, 126, 128, 128];
        let out = nv12_to_rgb_reference(&nv12, 2, 2, 2, 2, false, cp);
        assert!(out.iter().all(|&v| (127..=129).contains(&v)), "{out:?}");
        // black and white in limited range
        let black = nv12_to_rgb_reference(&[16, 16, 16, 16, 128, 128], 2, 2, 2, 2, false, cp);
        let white = nv12_to_rgb_reference(&[235, 235, 235, 235, 128, 128], 2, 2, 2, 2, false, cp);
        assert!(black.iter().all(|&v| v == 0) && white.iter().all(|&v| v == 255));
    }

    /// xorshift64* bytes.
    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
            })
            .collect()
    }

    /// The vectorised conversion equals the per-pixel reference on random frames of every
    /// format (4:2:0, 4:4:4, G/B/R), matrix and range, with padded pitches, odd sizes, crops
    /// inside and past the frame, padding or edge clamping, down- and upscaling, both layouts.
    #[test]
    fn vectorised_matches_reference() {
        let rects = [
            None,
            Some([10.3, 7.9, 200.0, 151.5]),
            Some([-40.0, -12.5, 400.0, 260.0]),
            Some([300.0, 200.0, 90.0, 60.0]),
        ];
        let sizes: [(usize, usize, usize, usize); 4] = [
            (427, 320, 224, 224),
            (31, 17, 64, 40),
            (568, 320, 112, 63),
            (1, 1, 3, 2),
        ];
        let mut seed = 1;
        for half in [true, false] {
            for (matrix, full) in [
                (Matrix::Bt601, false),
                (Matrix::Bt709, false),
                (Matrix::Bt709, true),
                (Matrix::Bt2020, false),
                (Matrix::Identity, true),
            ] {
                for &(sw, sh, dw, dh) in &sizes {
                    for rect in rects {
                        for pad in [None, Some([7, 128, 250])] {
                            for planar in [true, false] {
                                seed += 1;
                                let (cw, ch) = if half {
                                    (sw.div_ceil(2), sh.div_ceil(2))
                                } else {
                                    (sw, sh)
                                };
                                let (yp, cp_) = (sw + 13, cw + 5);
                                let y = noise(yp * sh, seed);
                                let u = noise(cp_ * ch, seed + 1000);
                                let v = noise(cp_ * ch, seed + 2000);
                                let planes = HostPlanes {
                                    y: (&y, yp),
                                    u: (&u, cp_),
                                    v: (&v, cp_),
                                    half,
                                };
                                let cp = ColorParams::new(matrix, full).with_pad(pad);
                                let mut want = vec![0u8; 3 * dw * dh];
                                let mut got = vec![1u8; 3 * dw * dh];
                                convert_host_reference(
                                    planes, sw, sh, &mut want, dw, dh, planar, &cp, rect,
                                );
                                convert_host(planes, sw, sh, &mut got, dw, dh, planar, &cp, rect);
                                // (the baseline body too: convert_host runs the AVX2 one here)
                                let mut base = vec![2u8; 3 * dw * dh];
                                let g = Geometry::new(half, sw, sh, dw, dh, rect);
                                convert_rows_body(&planes, &g, &mut base, dw, dh, planar, &cp);
                                assert!(
                                    want == got && want == base,
                                    "half {half} {matrix:?} full {full} {sw}x{sh}->{dw}x{dh} \
                                     rect {rect:?} pad {pad:?} planar {planar}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn planar_matches_interleaved() {
        let cp = ColorParams::new(Matrix::Bt601, false);
        let nv12: Vec<u8> = (0..(8 * 4 * 3 / 2)).map(|i| (i * 37 % 256) as u8).collect();
        let hwc = nv12_to_rgb_reference(&nv12, 8, 4, 5, 3, false, cp);
        let chw = nv12_to_rgb_reference(&nv12, 8, 4, 5, 3, true, cp);
        for i in 0..15 {
            for c in 0..3 {
                assert_eq!(hwc[3 * i + c], chw[c * 15 + i]);
            }
        }
    }
}

/// A decoded frame's planes (device pointers) for [`ColorConvert`].
#[derive(Clone, Copy, Debug)]
pub enum Planes {
    /// NV12: pitched luma, interleaved Cb / Cr at half resolution.
    Nv12 { luma: u64, chroma: u64 },
    /// Planar 8-bit 4:4:4 (NVDEC's YUV444 surfaces, libavcodec's yuv444p / gbrp).
    Yuv444 { y: u64, u: u64, v: u64 },
}

/// Decoded frame -> RGB uint8 (forebay.kernels.color.color_convert through crate::triton).
#[derive(Clone)]
pub struct ColorConvert {
    kernel: crate::triton::Kernel,
}

impl ColorConvert {
    pub fn load(
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
    ) -> Result<Self, cudarc::driver::DriverError> {
        Ok(ColorConvert {
            kernel: crate::triton::load(ctx, "color_convert")?,
        })
    }

    /// Convert the `rect` (rx, ry, rw, rh) of an sw x sh frame (None: the whole frame) into a
    /// dw x dh RGB frame at `out` (planar [3, dh, dw] or packed [dh, dw, 3]) on `stream`.
    ///
    /// # Safety
    /// The planes hold the frame at `pitch` (luma sh rows, NV12 chroma (sh + 1) / 2 rows; 4:4:4
    /// planes sh rows each), `out` dw x dh x 3 bytes, all device memory of `stream`'s context,
    /// valid until the stream has run the launch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        stream: cudarc::driver::sys::CUstream,
        planes: Planes,
        pitch: i32,
        sw: i32,
        sh: i32,
        out: u64,
        dw: i32,
        dh: i32,
        planar: bool,
        cp: &ColorParams,
        rect: Option<[f32; 4]>,
    ) -> Result<(), String> {
        use crate::triton::Arg::{F32, I32, Ptr};
        let r = rect.unwrap_or([0.0, 0.0, sw as f32, sh as f32]);
        let (a, b, c, mode) = match planes {
            Planes::Nv12 { luma, chroma } => (luma, chroma, chroma, 0),
            Planes::Yuv444 { y, u, v } => (y, u, v, 1),
        };
        let grid = ((dw * dh) as u32).div_ceil(self.kernel.meta.block.max(1));
        // SAFETY: the caller guarantees the planes and output; the arguments follow color_convert.
        unsafe {
            self.kernel.launch_raw(
                stream,
                (grid, 1, 1),
                &[
                    Ptr(a),
                    Ptr(b),
                    Ptr(c),
                    I32(pitch),
                    I32(sw),
                    I32(sh),
                    Ptr(out),
                    I32(dw),
                    I32(dh),
                    I32(planar as i32),
                    F32(cp.y_off),
                    F32(cp.y_scale),
                    F32(cp.c_scale),
                    F32(cp.r_cr),
                    F32(cp.g_cb),
                    F32(cp.g_cr),
                    F32(cp.b_cb),
                    I32(cp.gbr),
                    I32(cp.pad),
                    F32(r[0]),
                    F32(r[1]),
                    F32(r[2]),
                    F32(r[3]),
                    I32(mode),
                ],
            )
        }
    }
}
