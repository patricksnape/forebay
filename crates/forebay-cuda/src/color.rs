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

/// Kernel parameters; layout must match `ColorParams` in kernels/nv12_to_rgb.cu.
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

/// CPU reference of the `nv12_to_rgb` kernel (same maths), used by tests.
/// `nv12` is packed: `sw * sh` luma bytes then `sw * sh / 2` interleaved chroma bytes.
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
    let sample = |p: &[u8],
                  pitch: usize,
                  w: usize,
                  h: usize,
                  stride: usize,
                  comp: usize,
                  x: f32,
                  y: f32|
     -> f32 {
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |xx: usize, yy: usize| p[yy * pitch + xx * stride + comp] as f32;
        (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy)
            + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy
    };
    let clamp = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as u8;
    let (cw, ch) = (sw.div_ceil(2), sh.div_ceil(2));
    let mut out = vec![0u8; dw * dh * 3];
    for dy in 0..dh {
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let sy = (dy as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
            let yv = if sw == dw && sh == dh {
                luma[dy * sw + dx] as f32
            } else {
                sample(luma, sw, sw, sh, 1, 0, sx, sy)
            };
            let (cx, cy) = ((sx + 0.5) * 0.5 - 0.5, (sy + 0.5) * 0.5 - 0.5);
            let u = sample(chroma, sw, cw, ch, 2, 0, cx, cy);
            let v = sample(chroma, sw, cw, ch, 2, 1, cx, cy);
            let y = (yv - cp.y_off) * cp.y_scale;
            let (u, v) = ((u - 128.0) * cp.c_scale, (v - 128.0) * cp.c_scale);
            let rgb = [
                clamp(y + cp.r_cr * v),
                clamp(y + cp.g_cb * u + cp.g_cr * v),
                clamp(y + cp.b_cb * u),
            ];
            let i = dy * dw + dx;
            for (c, val) in rgb.into_iter().enumerate() {
                if planar {
                    out[c * dw * dh + i] = val
                } else {
                    out[3 * i + c] = val
                }
            }
        }
    }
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
