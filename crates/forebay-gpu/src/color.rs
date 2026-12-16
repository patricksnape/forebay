//! YUV -> RGB colour handling: matrix/range selection and the GPU conversion kernel.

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
