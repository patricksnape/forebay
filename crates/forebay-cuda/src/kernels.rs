//! CUDA kernels, compiled at runtime with NVRTC (no nvcc needed to build forebay).
use cudarc::driver::{CudaContext, CudaFunction, DriverError};
use cudarc::nvrtc::Ptx;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Functions already loaded, per (device, source, function): loading a module JIT-compiles its PTX
/// for the device (~4 ms each; every lane and CPU decode worker loads its kernels: 45 ms of a video
/// lane's start-up). forebay uses each device's primary context, so the ordinal identifies it.
fn cached(
    ctx: &Arc<CudaContext>,
    src: &'static str,
    name: &'static str,
    ptx: &Ptx,
) -> Result<CudaFunction, DriverError> {
    type Key = (usize, usize, &'static str);
    static LOADED: OnceLock<Mutex<HashMap<Key, CudaFunction>>> = OnceLock::new();
    let key = (ctx.ordinal(), src.as_ptr() as usize, name);
    let map = LOADED.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(f) = map.lock().unwrap().get(&key) {
        return Ok(f.clone());
    }
    let f = ctx.load_module(ptx.clone())?.load_function(name)?;
    map.lock().unwrap().insert(key, f.clone());
    Ok(f)
}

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
    cached(ctx, NV12_TO_RGB_SRC, "nv12_to_rgb", &ptx)
}

/// Load the planar YUV 4:4:4 -> RGB crop + resize kernel (`py, pu, pv, pitch, sw, sh, out, dw, dh,
/// planar, color, rx, ry, rw, rh`).
pub fn yuv444_to_rgb_crop(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    cached(ctx, NV12_TO_RGB_SRC, "yuv444_to_rgb_crop", &ptx)
}

/// Load the NV12 -> RGB crop + resize kernel (`nv12_to_rgb` args + source rect rx, ry, rw, rh).
pub fn nv12_to_rgb_crop(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    cached(ctx, NV12_TO_RGB_SRC, "nv12_to_rgb_crop", &ptx)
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

/// The CUDA C reference of the crop + resize kernel, kept for examples/triton_vs_cuda (re-measuring
/// Triton against CUDA C on new GPUs): the image lane runs the Triton port (forebay.kernels.crop_resize
/// through [`crate::triton`]). Load the batched crop + resize kernel (packed RGB staging -> planar
/// uint8 [B, 3, h, w]):
/// `crop_resize(staging, descs, out, dw, dh)`, grid (ceil(dw/32), ceil(dh/8), B), block (32, 8).
pub fn crop_resize(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(CROP_RESIZE_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile crop_resize.cu (a bug in forebay): {e}"),
    };
    cached(ctx, CROP_RESIZE_SRC, "crop_resize", &ptx)
}

const JPEG_YCC_SRC: &str = include_str!("kernels/jpeg_ycc.cu");

/// Load the JPEG planes -> interleaved RGB kernel (libjpeg-turbo's fancy upsampling and colour
/// conversion, bit-exact): `jpeg_ycc_to_rgbi(py, y_pitch, pcb, pcr, c_pitch, cw, ch, hs, vs, gray,
/// out, w, h)`, grid (ceil(w / 32), ceil(h / 8)), block (32, 8).
pub fn jpeg_ycc_to_rgbi(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(JPEG_YCC_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile jpeg_ycc.cu (a bug in forebay): {e}"),
    };
    cached(ctx, JPEG_YCC_SRC, "jpeg_ycc_to_rgbi", &ptx)
}

const UNSHUFFLE_SRC: &str = include_str!("kernels/unshuffle.cu");

fn blob_filters(ctx: &Arc<CudaContext>, name: &'static str) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(UNSHUFFLE_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile unshuffle.cu (a bug in forebay): {e}"),
    };
    cached(ctx, UNSHUFFLE_SRC, name, &ptx)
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

const PATCH_GATHER_SRC: &str = include_str!("kernels/patch_gather.cu");

/// A patch slot for [`patch_gather`] (layout matches `SlotDesc` in kernels/patch_gather.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchSlotDesc {
    pub start: [i64; 3],
    pub dims: [i32; 3],
    pub chunk: [i32; 3],
    pub c0: [i32; 3],
    pub tn: [i32; 3],
    pub table: i32,
    pub valid: i32,
}

/// A decompressed chunk for [`patch_gather`] (layout matches `ChunkDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchChunkDesc {
    pub img: u64,
    pub lab: u64,
    pub img_elem: i32,
    pub lab_elem: i32,
    pub cs: [i32; 3],
    pub ok: i32,
}

// SAFETY: plain-old-data with the kernel's SlotDesc layout (repr(C)); any bit pattern is valid.
unsafe impl cudarc::driver::DeviceRepr for PatchSlotDesc {}
// SAFETY: integers only: all-zero bits are a valid value.
unsafe impl cudarc::driver::ValidAsZeroBits for PatchSlotDesc {}
// SAFETY: plain-old-data with the kernel's ChunkDesc layout (repr(C)); any bit pattern is valid.
unsafe impl cudarc::driver::DeviceRepr for PatchChunkDesc {}
// SAFETY: integers only: all-zero bits are a valid value.
unsafe impl cudarc::driver::ValidAsZeroBits for PatchChunkDesc {}

/// Load the patch gather kernel: `patch_gather(dec, slots, chunks, out_img, out_lab, pd, ph, pw,
/// channels, esize, pad)`, grid (ceil(pw / 64), ph, pd * B), block 64.
pub fn patch_gather(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    let ptx = match PTX
        .get_or_init(|| cudarc::nvrtc::compile_ptx(PATCH_GATHER_SRC).map_err(|e| format!("{e:?}")))
    {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile patch_gather.cu (a bug in forebay): {e}"),
    };
    cached(ctx, PATCH_GATHER_SRC, "patch_gather", &ptx)
}
