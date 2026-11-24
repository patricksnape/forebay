//! CUDA kernels, compiled at runtime with NVRTC (no nvcc needed to build forebay).
use cudarc::driver::{CudaContext, CudaFunction, DriverError};
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, OnceLock};

const NV12_TO_RGB_SRC: &str = include_str!("kernels/nv12_to_rgb.cu");

fn nv12_to_rgb_ptx() -> &'static Result<Ptx, String> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    PTX.get_or_init(|| cudarc::nvrtc::compile_ptx(NV12_TO_RGB_SRC).map_err(|e| format!("{e:?}")))
}

/// Load the NV12 -> RGB kernel into `ctx`.
pub fn nv12_to_rgb(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function("nv12_to_rgb")
}

/// Load the planar YUV 4:4:4 -> RGB crop + resize kernel (`py, pu, pv, pitch, sw, sh, out, dw, dh,
/// planar, color, rx, ry, rw, rh`).
pub fn yuv444_to_rgb_crop(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function("yuv444_to_rgb_crop")
}

/// Load the NV12 -> RGB crop + resize kernel (`nv12_to_rgb` args + source rect rx, ry, rw, rh).
pub fn nv12_to_rgb_crop(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function("nv12_to_rgb_crop")
}

const CROP_RESIZE_SRC: &str = include_str!("kernels/crop_resize.cu");

/// Per-image crop + resize descriptor for [`crop_resize`] (layout matches `CropDesc` in the kernel).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CropDesc {
    /// Byte offset of the packed RGB image in the staging buffer.
    pub offset: u64,
    pub width: i32,
    pub height: i32,
    /// Crop inside the image, in pixels.
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Bit 0: mirror horizontally; bit 1: samples outside the image are black (letterbox).
    pub flip: i32,
}

// SAFETY: plain-old-data with the kernel's layout (repr(C)); any bit pattern is a valid value.
unsafe impl cudarc::driver::DeviceRepr for CropDesc {}
// SAFETY: all fields are integers / floats, for which all-zero bits are valid.
unsafe impl cudarc::driver::ValidAsZeroBits for CropDesc {}

/// Load the batched crop + resize kernel (packed RGB staging -> planar uint8 [B, 3, h, w]):
/// `crop_resize(staging, descs, out, dw, dh)`, grid (ceil(dw/32), ceil(dh/8), B), block (32, 8).
pub fn crop_resize(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(CROP_RESIZE_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile crop_resize.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function("crop_resize")
}

const UNSHUFFLE_SRC: &str = include_str!("kernels/unshuffle.cu");

fn blob_filters(ctx: &Arc<CudaContext>, name: &str) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(UNSHUFFLE_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile unshuffle.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function(name)
}

/// Byte un-shuffle: `unshuffle(in, out, n, elem, in_stride, out_stride)`, grid (ceil(n/256), rows),
/// block 256 (see kernels/unshuffle.cu).
pub fn unshuffle(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    blob_filters(ctx, "unshuffle")
}

/// Undo the Rgb8 filter in place: `unfilter_rgb8(base, images)` with [`Rgb8Image`] descriptors,
/// grid (ceil(max_width / 128), images), block 128.
pub fn unfilter_rgb8(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    blob_filters(ctx, "unfilter_rgb8")
}

/// One image for [`unfilter_rgb8`] (layout matches the kernel's struct).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Rgb8Image {
    pub offset: u64,
    pub width: i32,
    pub height: i32,
}
// SAFETY: plain-old-data with the kernel's layout (repr(C)).
unsafe impl cudarc::driver::DeviceRepr for Rgb8Image {}
// SAFETY: integers only: all-zero bits are valid.
unsafe impl cudarc::driver::ValidAsZeroBits for Rgb8Image {}
