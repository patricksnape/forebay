//! GPU TIFF decoding with NVIDIA nvTIFF, loaded at run time.
//!
//! nvTIFF is not linked: it comes from the `nvidia-nvtiff-cu13` wheel (whose path the caller passes) or the
//! loader's path; it decodes LZW, deflate (with nvCOMP), PackBits and uncompressed strips and tiles on the GPU.
//! Every decoding thread owns a [`TiffDecoder`] (a decoder and decode params). A decode opens the file's stream on
//! the calling thread, asks the caller where the first image goes, decodes it on the caller's stream as
//! interleaved samples at the stored layout (`NVTIFF_OUTPUT_UNCHANGED_I`), and waits for that stream: nvTIFF allows
//! one decode in flight per decoder, and reads the file's bytes until its work completes.
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::CudaStream;

type Status = i32;
type Handle = *mut c_void;

const MAX_SAMPLES: usize = 16;
const OUTPUT_UNCHANGED_I: i32 = 0;
const SAMPLEFORMAT_UINT: i32 = 1;
const SAMPLEFORMAT_IEEEFP: i32 = 3;
const PHOTOMETRIC_MINISBLACK: i32 = 1;
const PHOTOMETRIC_RGB: i32 = 2;
/// Samples stored pixel by pixel, not one plane per channel.
const PLANARCONFIG_CONTIG: i32 = 1;

#[repr(C)]
#[derive(Default)]
struct StreamHeader {
    variant: i32,
    first_ifd_offset: usize,
}

#[repr(C)]
#[derive(Default)]
struct ImageInfo {
    image_type: u32,
    image_width: u32,
    image_height: u32,
    compression: i32,
    photometric_int: i32,
    planar_config: i32,
    samples_per_pixel: u16,
    bits_per_pixel: u16,
    bits_per_sample: [u16; MAX_SAMPLES],
    sample_format: [i32; MAX_SAMPLES],
}

#[repr(C)]
struct Image {
    plane_data: *mut *mut c_void,
    plane_pitch_bytes: *mut usize,
    num_planes: u32,
}

#[repr(C)]
struct Region {
    ifd_offset: usize,
    offset_x: i32,
    offset_y: i32,
    width: u32,
    height: u32,
}

type DecoderCreate = unsafe extern "C" fn(*mut Handle, *mut c_void) -> Status;
type DecoderDestroy = unsafe extern "C" fn(Handle, *mut c_void) -> Status;
type Create1 = unsafe extern "C" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type StreamOpen = unsafe extern "C" fn(*const u8, usize, *mut Handle) -> Status;
type GetHeader = unsafe extern "C" fn(Handle, *mut StreamHeader) -> Status;
type GetInfo = unsafe extern "C" fn(Handle, usize, *mut ImageInfo) -> Status;
type SetFormat = unsafe extern "C" fn(Handle, i32) -> Status;
type SetRegions = unsafe extern "C" fn(Handle, *const Region, u32) -> Status;
type Decode = unsafe extern "C" fn(Handle, Handle, Handle, *mut Image, *mut c_void) -> Status;

/// The library (shared by the decoding threads).
pub struct Nvtiff {
    _lib: libloading::Library,
    decoder_create: DecoderCreate,
    decoder_destroy: DecoderDestroy,
    params_create: Create1,
    params_destroy: Destroy,
    stream_open: StreamOpen,
    stream_close: Destroy,
    get_header: GetHeader,
    get_info: GetInfo,
    set_format: SetFormat,
    set_regions: SetRegions,
    decode: Decode,
}

// SAFETY: plain C function pointers; per-thread state lives in TiffDecoder.
unsafe impl Send for Nvtiff {}
// SAFETY: as above.
unsafe impl Sync for Nvtiff {}

fn ok(s: Status, what: &str) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("{what}: nvTIFF status {s}"))
    }
}

impl Nvtiff {
    /// Load libnvtiff (`path`, else the loader's search path).
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        let names: Vec<std::ffi::OsString> = match path {
            Some(p) => vec![p.as_os_str().to_owned()],
            None => crate::dylib::NVTIFF.iter().map(|s| (*s).into()).collect(),
        };
        let mut last = String::new();
        let lib = names
            .iter()
            .find_map(|n| {
                // SAFETY: loading a shared library runs its initialisers; nvTIFF's are benign.
                unsafe { crate::dylib::open(n) }
                    .map_err(|e| last = format!("{}: {e}", n.to_string_lossy()))
                    .ok()
            })
            .ok_or_else(|| format!("nvTIFF not found ({last}): pip install nvidia-nvtiff-cu13"))?;
        // SAFETY: the symbols have the C signatures declared above (nvtiff.h 0.6).
        unsafe {
            macro_rules! sym {
                ($t:ty, $n:literal) => {
                    *lib.get::<$t>(concat!($n, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", $n))?
                };
            }
            Ok(Arc::new(Nvtiff {
                decoder_create: sym!(DecoderCreate, "nvtiffDecoderCreateSimple"),
                decoder_destroy: sym!(DecoderDestroy, "nvtiffDecoderDestroy"),
                params_create: sym!(Create1, "nvtiffDecodeParamsCreate"),
                params_destroy: sym!(Destroy, "nvtiffDecodeParamsDestroy"),
                stream_open: sym!(StreamOpen, "nvtiffStreamOpen"),
                stream_close: sym!(Destroy, "nvtiffStreamClose"),
                get_header: sym!(GetHeader, "nvtiffStreamGetHeader"),
                get_info: sym!(GetInfo, "nvtiffStreamGetImageInfo"),
                set_format: sym!(SetFormat, "nvtiffDecodeParamsSetOutputFormat"),
                set_regions: sym!(SetRegions, "nvtiffDecodeParamsSetRegions"),
                decode: sym!(Decode, "nvtiffDecode"),
                _lib: lib,
            }))
        }
    }
}

/// The sample type of a TIFF nvTIFF decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Samples {
    U8,
    U16,
    F32,
}

/// The first image of a TIFF: its size, samples per pixel and sample type (None: not one forebay reads on the GPU:
/// mixed or signed samples, palette, CMYK, YCbCr, or other depths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiffInfo {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub samples: Option<Samples>,
}

/// An open nvTIFF stream, closed on drop.
struct OpenStream<'a> {
    lib: &'a Nvtiff,
    handle: Handle,
}

impl Drop for OpenStream<'_> {
    fn drop(&mut self) {
        // SAFETY: opened by nvtiffStreamOpen; the decode reading it completed (TiffDecoder::decode waits).
        unsafe { (self.lib.stream_close)(self.handle) };
    }
}

/// A thread's TIFF decoder (not shared between threads), bound to one CUDA stream.
pub struct TiffDecoder {
    lib: Arc<Nvtiff>,
    decoder: Handle,
    params: Handle,
    stream: Arc<CudaStream>,
}

// SAFETY: a TiffDecoder is used by one thread at a time (moved, not shared).
unsafe impl Send for TiffDecoder {}

impl TiffDecoder {
    pub fn new(lib: Arc<Nvtiff>, stream: Arc<CudaStream>) -> Result<Self, String> {
        let mut d = TiffDecoder {
            lib: lib.clone(),
            decoder: std::ptr::null_mut(),
            params: std::ptr::null_mut(),
            stream,
        };
        // SAFETY: out-pointers are valid; created objects are destroyed in Drop (null ones are skipped).
        unsafe {
            let s = d.stream.cu_stream() as *mut c_void;
            ok(
                (lib.decoder_create)(&mut d.decoder, s),
                "nvtiffDecoderCreateSimple",
            )?;
            ok(
                (lib.params_create)(&mut d.params),
                "nvtiffDecodeParamsCreate",
            )?;
            ok(
                (lib.set_format)(d.params, OUTPUT_UNCHANGED_I),
                "nvtiffDecodeParamsSetOutputFormat",
            )?;
        }
        Ok(d)
    }

    /// Open `data`, then decode its first image where `place` says, as interleaved samples at the stored layout,
    /// and wait for it: `place` gets the image's [`TiffInfo`] (only for images with a sample type) and returns the
    /// destination's device address, its row pitch in bytes, and the region [x, y, w, h] to decode (None: the
    /// whole image). Returns None, decoding nothing, when `place` does or the image is not one nvTIFF decodes here.
    pub fn decode(
        &mut self,
        data: &[u8],
        place: impl FnOnce(&TiffInfo) -> Option<(u64, usize, Option<[u32; 4]>)>,
    ) -> Result<Option<TiffInfo>, String> {
        let lib = self.lib.clone();
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: `data` outlives the stream (closed below, after the decode reading it completed).
        let opened = unsafe { (lib.stream_open)(data.as_ptr(), data.len(), &mut handle) };
        ok(opened, "nvtiffStreamOpen")?;
        let st = OpenStream { lib: &lib, handle };
        let (mut hd, mut ii) = (StreamHeader::default(), ImageInfo::default());
        // SAFETY: an open stream and out-pointers to the declared structs.
        unsafe {
            ok(
                (lib.get_header)(st.handle, &mut hd),
                "nvtiffStreamGetHeader",
            )?;
            ok(
                (lib.get_info)(st.handle, hd.first_ifd_offset, &mut ii),
                "nvtiffStreamGetImageInfo",
            )?;
        }
        let c = (ii.samples_per_pixel as usize).clamp(1, MAX_SAMPLES);
        let same = |i: usize| {
            ii.bits_per_sample[i] == ii.bits_per_sample[0]
                && ii.sample_format[i] == ii.sample_format[0]
        };
        let samples = match (ii.sample_format[0], ii.bits_per_sample[0]) {
            _ if !(0..c).all(same) => None,
            _ if c > 1 && ii.planar_config != PLANARCONFIG_CONTIG => None,
            _ if !matches!(ii.photometric_int, PHOTOMETRIC_MINISBLACK | PHOTOMETRIC_RGB) => None,
            (SAMPLEFORMAT_UINT, 8) => Some(Samples::U8),
            (SAMPLEFORMAT_UINT, 16) => Some(Samples::U16),
            (SAMPLEFORMAT_IEEEFP, 32) => Some(Samples::F32),
            _ => None,
        };
        let info = TiffInfo {
            width: ii.image_width,
            height: ii.image_height,
            channels: c as u32,
            samples,
        };
        if samples.is_none() {
            return Ok(None);
        }
        let Some((ptr, pitch, region)) = place(&info) else {
            return Ok(None);
        };
        let [x, y, w, h] = region.unwrap_or([0, 0, 0, 0]); // (0 x 0: to the image's edges)
        let r = Region {
            ifd_offset: hd.first_ifd_offset,
            offset_x: x as i32,
            offset_y: y as i32,
            width: w,
            height: h,
        };
        let mut plane = ptr as *mut c_void;
        let mut pitch_b = pitch;
        let mut out = Image {
            plane_data: &mut plane,
            plane_pitch_bytes: &mut pitch_b,
            num_planes: 1,
        };
        // SAFETY: the decoder, params and stream are live; `out` points at the caller's device buffer of at least
        // pitch x rows bytes, alive until the stream's work completes (waited for below, also on failure: nvTIFF
        // may have queued work before reporting an error).
        let status = unsafe {
            ok(
                (lib.set_regions)(self.params, &r, 1),
                "nvtiffDecodeParamsSetRegions",
            )?;
            (lib.decode)(
                st.handle,
                self.decoder,
                self.params,
                &mut out,
                self.stream.cu_stream() as *mut c_void,
            )
        };
        let waited = self.stream.synchronize().map_err(|e| e.to_string());
        ok(status, "nvtiffDecode")?;
        waited?;
        Ok(Some(info))
    }
}

impl Drop for TiffDecoder {
    fn drop(&mut self) {
        let l = &self.lib;
        // SAFETY: created in new(); every decode waited for its work.
        unsafe {
            if !self.params.is_null() {
                (l.params_destroy)(self.params);
            }
            if !self.decoder.is_null() {
                (l.decoder_destroy)(self.decoder, self.stream.cu_stream() as *mut c_void);
            }
        }
    }
}
