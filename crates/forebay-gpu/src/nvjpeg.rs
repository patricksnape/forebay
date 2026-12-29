//! GPU JPEG decoding with NVIDIA nvJPEG, loaded at run time: per image on many threads (decoupled API,
//! hybrid backend: [`JpegDecoder`]) or in batches ([`BatchDecoder`]: the hardware JPEG engine of
//! A100 / A30 / H100 / L4-class GPUs when [`Nvjpeg::load_backend`] got the hardware backend, else nvJPEG's
//! GPU-assisted batched decode).
//!
//! nvJPEG is not linked: it comes from the CUDA toolkit (`libnvjpeg.so.13` / `.12` on the loader's
//! path) or the `nvidia-nvjpeg` wheel, whose path the caller passes. One [`Nvjpeg`] (library +
//! handle) is shared; every decoding thread owns a [`JpegDecoder`] (decoder, two states with their
//! pinned / device buffers, parsed streams, decode params): `nvjpegDecodeJpeg` runs the Huffman
//! decode on the calling thread and queues the IDCT on the given stream, so many CPU threads feed
//! the GPU at once. Output is the planes (NVJPEG_OUTPUT_YUV): forebay.kernels.jpeg.jpeg_ycc_to_rgb then
//! upsamples and converts them with libjpeg-turbo's arithmetic (nvJPEG's own RGB output replicates
//! chroma: ~8 levels mean error at sharp colour edges of 4:2:0 images); what remains is nvJPEG's
//! IDCT, which is not libjpeg's islow (<= 3 levels on a few % of pixels). A state is reused only after its previous image's device
//! work completed (two alternate).
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaStream};

type Status = i32;
type Handle = *mut c_void;

#[repr(C)]
struct Image {
    channel: [*mut u8; 4],
    pitch: [usize; 4],
}

const BACKEND_DEFAULT: i32 = 0;
const BACKEND_HYBRID: i32 = 1;
const BACKEND_GPU_HYBRID: i32 = 2;
const BACKEND_HARDWARE: i32 = 3;
const OUTPUT_YUV: i32 = 1;

/// The backend a [`Nvjpeg`] handle was created with (batched decoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// nvJPEG's default (per-image decoding through [`JpegDecoder`]).
    Default,
    /// The GPU's hardware JPEG engine (baseline single-scan JPEGs).
    Hardware,
    /// GPU-assisted Huffman + IDCT (no JPEG engine on this GPU).
    GpuHybrid,
}

/// A JPEG's header: size, components and chroma subsampling (nvjpegChromaSubsampling_t), and each
/// component's (width, height).
#[derive(Debug, Clone, Copy)]
pub struct JpegInfo {
    pub width: u32,
    pub height: u32,
    pub components: u32,
    /// 0 4:4:4, 1 4:2:2, 2 4:2:0, 3 4:4:0, 4 4:1:1, 5 4:1:0, 6 grey, 7 4:1:0V, -1 unknown.
    pub subsampling: i32,
    pub planes: [(u32, u32); 4],
}

impl JpegInfo {
    /// (horizontal, vertical) chroma sampling factor relative to luma, or None for layouts the
    /// planes -> RGB kernel does not handle (unknown, 4:1:0V).
    pub fn chroma_factors(&self) -> Option<(u32, u32)> {
        match self.subsampling {
            0 | 6 => Some((1, 1)),
            1 => Some((2, 1)),
            2 => Some((2, 2)),
            3 => Some((1, 2)),
            4 => Some((4, 1)),
            5 => Some((4, 2)),
            _ => None,
        }
    }
}

type CreateEx = unsafe extern "C" fn(i32, *mut c_void, *mut c_void, u32, *mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type DecoderCreate = unsafe extern "C" fn(Handle, i32, *mut Handle) -> Status;
type StateCreate = unsafe extern "C" fn(Handle, Handle, *mut Handle) -> Status;
type Create1 = unsafe extern "C" fn(Handle, *mut Handle) -> Status;
type BufferCreate = unsafe extern "C" fn(Handle, *mut c_void, *mut Handle) -> Status;
type Attach = unsafe extern "C" fn(Handle, Handle) -> Status;
type StreamParse = unsafe extern "C" fn(Handle, *const u8, usize, i32, i32, Handle) -> Status;
type SetOutput = unsafe extern "C" fn(Handle, i32) -> Status;
type SetRoi = unsafe extern "C" fn(Handle, i32, i32, i32, i32) -> Status;
type DecodeJpeg =
    unsafe extern "C" fn(Handle, Handle, Handle, Handle, *mut Image, Handle, *mut c_void) -> Status;
type JpegStateCreate = unsafe extern "C" fn(Handle, *mut Handle) -> Status;
type BatchedInit = unsafe extern "C" fn(Handle, Handle, i32, i32, i32) -> Status;
type Batched = unsafe extern "C" fn(
    Handle,
    Handle,
    *const *const u8,
    *const usize,
    *mut Image,
    *mut c_void,
) -> Status;
type BatchedSupported = unsafe extern "C" fn(Handle, Handle, *mut i32) -> Status;
type HwInfo = unsafe extern "C" fn(Handle, *mut u32, *mut u32) -> Status;
type ImageInfo = unsafe extern "C" fn(
    Handle,
    *const u8,
    usize,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
) -> Status;

/// The loaded library and its handle (shared by every decoder).
pub struct Nvjpeg {
    _lib: libloading::Library,
    handle: Handle,
    backend: Backend,
    /// The batched API (optional symbols: older libraries load without it).
    batched: Option<BatchedApi>,
    destroy: Destroy,
    decoder_create: DecoderCreate,
    decoder_destroy: Destroy,
    state_create: StateCreate,
    state_destroy: Destroy,
    stream_create: Create1,
    stream_destroy: Destroy,
    stream_parse: StreamParse,
    params_create: Create1,
    params_destroy: Destroy,
    set_output: SetOutput,
    set_roi: SetRoi,
    pinned_create: BufferCreate,
    pinned_destroy: Destroy,
    device_create: BufferCreate,
    device_destroy: Destroy,
    attach_pinned: Attach,
    attach_device: Attach,
    decode: DecodeJpeg,
    info: ImageInfo,
}

#[derive(Clone, Copy)]
struct BatchedApi {
    state_create: JpegStateCreate,
    init: BatchedInit,
    decode: Batched,
    supported: BatchedSupported,
    hw_info: Option<HwInfo>,
}

// SAFETY: the nvJPEG handle may be used from several threads (each with its own decoder state,
// streams and buffers: JpegDecoder); the function pointers are plain C symbols.
unsafe impl Send for Nvjpeg {}
// SAFETY: as above: shared use only through the thread-safe handle; per-thread state lives in
// JpegDecoder.
unsafe impl Sync for Nvjpeg {}

fn ok(s: Status, what: &str) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("{what}: nvJPEG status {s}"))
    }
}

impl Nvjpeg {
    /// Load libnvjpeg (`path`, else `dylib::NVJPEG` from the loader's path: CUDA 13's, then 12's).
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        Self::open(path, Backend::Default)
    }

    /// Load libnvjpeg for batched decoding: the hardware backend when this GPU has a JPEG engine,
    /// else the GPU-hybrid backend ([`Nvjpeg::backend`] says which).
    pub fn load_backend(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        Self::open(path, Backend::Hardware).or_else(|_| Self::open(path, Backend::GpuHybrid))
    }

    /// The backend this handle was created with.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// (engines, cores per engine) of the hardware JPEG decoder (hardware backend only).
    pub fn hardware_engines(&self) -> Option<(u32, u32)> {
        let f = self.batched?.hw_info?;
        if self.backend != Backend::Hardware {
            return None;
        }
        let (mut e, mut c) = (0u32, 0u32);
        // SAFETY: valid handle; out-pointers are valid.
        let s = unsafe { f(self.handle, &mut e, &mut c) };
        (s == 0).then_some((e, c))
    }

    fn open(path: Option<&std::path::Path>, backend: Backend) -> Result<Arc<Self>, String> {
        let names: Vec<std::ffi::OsString> = match path {
            Some(p) => vec![p.as_os_str().to_owned()],
            None => crate::dylib::NVJPEG.iter().map(|s| (*s).into()).collect(),
        };
        let mut last = String::new();
        let lib = names
            .iter()
            .find_map(|n| {
                // SAFETY: loading a shared library runs its initialisers; nvJPEG's are benign.
                unsafe { crate::dylib::open(n) }
                    .map_err(|e| last = format!("{}: {e}", n.to_string_lossy()))
                    .ok()
            })
            .ok_or_else(|| {
                format!("nvJPEG not found ({last}): install the CUDA toolkit or pip install nvidia-nvjpeg")
            })?;
        // SAFETY: the symbols have the C signatures declared above (nvjpeg.h, CUDA 12-13).
        unsafe {
            macro_rules! sym {
                ($t:ty, $n:literal) => {
                    *lib.get::<$t>(concat!($n, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", $n))?
                };
            }
            let create: CreateEx = sym!(CreateEx, "nvjpegCreateEx");
            let mut handle: Handle = std::ptr::null_mut();
            let code = match backend {
                Backend::Default => BACKEND_DEFAULT,
                Backend::Hardware => BACKEND_HARDWARE,
                Backend::GpuHybrid => BACKEND_GPU_HYBRID,
            };
            macro_rules! opt {
                ($t:ty, $n:literal) => {
                    lib.get::<$t>(concat!($n, "\0").as_bytes()).ok().map(|f| *f)
                };
            }
            let batched = (|| {
                Some(BatchedApi {
                    state_create: opt!(JpegStateCreate, "nvjpegJpegStateCreate")?,
                    init: opt!(BatchedInit, "nvjpegDecodeBatchedInitialize")?,
                    decode: opt!(Batched, "nvjpegDecodeBatched")?,
                    supported: opt!(BatchedSupported, "nvjpegDecodeBatchedSupported")?,
                    hw_info: opt!(HwInfo, "nvjpegGetHardwareDecoderInfo"),
                })
            })();
            if backend != Backend::Default && batched.is_none() {
                return Err("nvJPEG: this library has no batched decoding".into());
            }
            ok(
                create(
                    code,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut handle,
                ),
                "nvjpegCreateEx",
            )?;
            log::debug!("nvJPEG decodes with its {backend:?} backend");
            Ok(Arc::new(Nvjpeg {
                handle,
                backend,
                batched,
                destroy: sym!(Destroy, "nvjpegDestroy"),
                decoder_create: sym!(DecoderCreate, "nvjpegDecoderCreate"),
                decoder_destroy: sym!(Destroy, "nvjpegDecoderDestroy"),
                state_create: sym!(StateCreate, "nvjpegDecoderStateCreate"),
                state_destroy: sym!(Destroy, "nvjpegJpegStateDestroy"),
                stream_create: sym!(Create1, "nvjpegJpegStreamCreate"),
                stream_destroy: sym!(Destroy, "nvjpegJpegStreamDestroy"),
                stream_parse: sym!(StreamParse, "nvjpegJpegStreamParse"),
                params_create: sym!(Create1, "nvjpegDecodeParamsCreate"),
                params_destroy: sym!(Destroy, "nvjpegDecodeParamsDestroy"),
                set_output: sym!(SetOutput, "nvjpegDecodeParamsSetOutputFormat"),
                set_roi: sym!(SetRoi, "nvjpegDecodeParamsSetROI"),
                pinned_create: sym!(BufferCreate, "nvjpegBufferPinnedCreate"),
                pinned_destroy: sym!(Destroy, "nvjpegBufferPinnedDestroy"),
                device_create: sym!(BufferCreate, "nvjpegBufferDeviceCreate"),
                device_destroy: sym!(Destroy, "nvjpegBufferDeviceDestroy"),
                attach_pinned: sym!(Attach, "nvjpegStateAttachPinnedBuffer"),
                attach_device: sym!(Attach, "nvjpegStateAttachDeviceBuffer"),
                decode: sym!(DecodeJpeg, "nvjpegDecodeJpeg"),
                info: sym!(ImageInfo, "nvjpegGetImageInfo"),
                _lib: lib,
            }))
        }
    }

    /// A JPEG's header (no decode).
    pub fn info(&self, jpeg: &[u8]) -> Result<JpegInfo, String> {
        let (mut nc, mut ss) = (0i32, 0i32);
        let (mut w, mut h) = ([0i32; 4], [0i32; 4]);
        // SAFETY: the arrays hold NVJPEG_MAX_COMPONENT entries; `jpeg` is a valid slice.
        let s = unsafe {
            (self.info)(
                self.handle,
                jpeg.as_ptr(),
                jpeg.len(),
                &mut nc,
                &mut ss,
                w.as_mut_ptr(),
                h.as_mut_ptr(),
            )
        };
        ok(s, "nvjpegGetImageInfo")?;
        if w[0] <= 0 || h[0] <= 0 {
            return Err("nvjpegGetImageInfo: empty image".into());
        }
        Ok(JpegInfo {
            width: w[0] as u32,
            height: h[0] as u32,
            components: nc.max(0) as u32,
            subsampling: ss,
            planes: [0, 1, 2, 3].map(|k| (w[k].max(0) as u32, h[k].max(0) as u32)),
        })
    }
}

impl Drop for Nvjpeg {
    fn drop(&mut self) {
        // SAFETY: the handle was created by nvjpegCreateEx; decoders hold an Arc, so none is live.
        unsafe { (self.destroy)(self.handle) };
    }
}

/// How many decode states a [`JpegDecoder`] rotates through: a state's pinned buffer feeds its image's transfer, so
/// reusing it waits for that transfer (more states: the wait is for an older image, and rarely blocks).
const SLOTS: usize = 4;

/// One decode state with its buffers and parsed stream, and the event after its last device work.
struct Slot {
    state: Handle,
    pinned: Handle,
    device: Handle,
    stream: Handle,
    done: Option<CudaEvent>,
}

/// A thread's JPEG decoder (not shared between threads).
/// Where a [`JpegDecoder`] runs the Huffman decode: on the calling thread (nvJPEG's hybrid backend), or on the GPU
/// (its GPU-hybrid backend, which pays off on large images: DALI's default above 1 MP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Huffman {
    Cpu,
    Gpu,
}

pub struct JpegDecoder {
    lib: Arc<Nvjpeg>,
    decoder: Handle,
    params: Handle,
    slots: Vec<Slot>,
    next: usize,
}

// SAFETY: a JpegDecoder is used by one thread at a time (moved, not shared).
unsafe impl Send for JpegDecoder {}

impl JpegDecoder {
    pub fn new(lib: Arc<Nvjpeg>, huffman: Huffman) -> Result<Self, String> {
        let h = lib.handle;
        let mut d = JpegDecoder {
            lib: lib.clone(),
            decoder: std::ptr::null_mut(),
            params: std::ptr::null_mut(),
            slots: Vec::new(),
            next: 0,
        };
        // SAFETY: out-pointers are valid; every created object is destroyed in Drop.
        unsafe {
            ok(
                (lib.decoder_create)(
                    h,
                    match huffman {
                        Huffman::Cpu => BACKEND_HYBRID,
                        Huffman::Gpu => BACKEND_GPU_HYBRID,
                    },
                    &mut d.decoder,
                ),
                "nvjpegDecoderCreate",
            )?;
            ok(
                (lib.params_create)(h, &mut d.params),
                "nvjpegDecodeParamsCreate",
            )?;
            ok(
                (lib.set_output)(d.params, OUTPUT_YUV),
                "nvjpegDecodeParamsSetOutputFormat",
            )?;
            for _ in 0..SLOTS {
                let mut s = Slot {
                    state: std::ptr::null_mut(),
                    pinned: std::ptr::null_mut(),
                    device: std::ptr::null_mut(),
                    stream: std::ptr::null_mut(),
                    done: None,
                };
                ok(
                    (lib.state_create)(h, d.decoder, &mut s.state),
                    "nvjpegDecoderStateCreate",
                )?;
                ok(
                    (lib.pinned_create)(h, std::ptr::null_mut(), &mut s.pinned),
                    "nvjpegBufferPinnedCreate",
                )?;
                ok(
                    (lib.device_create)(h, std::ptr::null_mut(), &mut s.device),
                    "nvjpegBufferDeviceCreate",
                )?;
                ok(
                    (lib.attach_pinned)(s.state, s.pinned),
                    "nvjpegStateAttachPinnedBuffer",
                )?;
                ok(
                    (lib.attach_device)(s.state, s.device),
                    "nvjpegStateAttachDeviceBuffer",
                )?;
                ok(
                    (lib.stream_create)(h, &mut s.stream),
                    "nvjpegJpegStreamCreate",
                )?;
                d.slots.push(s);
            }
        }
        Ok(d)
    }

    /// Decode `jpeg`'s planes (Y, Cb, Cr at their sampled sizes, as JpegInfo::planes; grey: Y only)
    /// into device memory at `planes` [(address, pitch)], the device work queued on `stream`
    /// (Huffman decode on this thread). The planes must stay alive until that work completes.
    /// `region` [x, y, w, h] decodes only that part of the image (its origin on an MCU boundary, so
    /// the chroma planes cover it at their sampled sizes); None decodes the whole image.
    pub fn decode_planes(
        &mut self,
        jpeg: &[u8],
        planes: [(u64, usize); 3],
        region: Option<[u32; 4]>,
        stream: &Arc<CudaStream>,
    ) -> Result<(), String> {
        if !has_eoi(jpeg) {
            return Err("truncated JPEG: missing EOI marker".into());
        }
        let i = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let lib = self.lib.clone();
        let s = &mut self.slots[i];
        if let Some(ev) = &s.done {
            // The state's pinned buffer feeds its previous image's transfer: wait for it.
            crate::wait::wait(ev).map_err(|e| e.to_string())?;
        }
        let mut img = Image {
            channel: [
                planes[0].0 as *mut u8,
                planes[1].0 as *mut u8,
                planes[2].0 as *mut u8,
                std::ptr::null_mut(),
            ],
            pitch: [planes[0].1, planes[1].1, planes[2].1, 0],
        };
        // SAFETY: the stream object, state, decoder and params are live; `jpeg` is valid for the
        // parse (save_stream = 0 copies what it needs); the destination is the caller's.
        unsafe {
            let [x, y, w, h] = region.map_or([0, 0, -1, -1], |r| r.map(|v| v as i32));
            ok(
                (lib.set_roi)(self.params, x, y, w, h),
                "nvjpegDecodeParamsSetROI",
            )?;
            ok(
                (lib.stream_parse)(lib.handle, jpeg.as_ptr(), jpeg.len(), 0, 0, s.stream),
                "nvjpegJpegStreamParse",
            )?;
            ok(
                (lib.decode)(
                    lib.handle,
                    self.decoder,
                    s.state,
                    s.stream,
                    &mut img,
                    self.params,
                    stream.cu_stream() as *mut c_void,
                ),
                "nvjpegDecodeJpeg",
            )?;
        }
        match &s.done {
            Some(ev) => ev.record(stream).map_err(|e| e.to_string())?,
            None => s.done = Some(stream.record_event(None).map_err(|e| e.to_string())?),
        }
        Ok(())
    }

    pub fn info(&self, jpeg: &[u8]) -> Result<JpegInfo, String> {
        self.lib.info(jpeg)
    }
}

impl Drop for JpegDecoder {
    fn drop(&mut self) {
        let l = &self.lib;
        for s in &self.slots {
            if let Some(ev) = &s.done {
                let _ = ev.synchronize();
            }
            // SAFETY: created in new(); no device work uses them after the wait above.
            unsafe {
                (l.stream_destroy)(s.stream);
                (l.state_destroy)(s.state);
                (l.pinned_destroy)(s.pinned);
                (l.device_destroy)(s.device);
            }
        }
        // SAFETY: as above.
        unsafe {
            (l.params_destroy)(self.params);
            (l.decoder_destroy)(self.decoder);
        }
    }
}

/// Whether `jpeg` ends with the EOI marker (`0xFF 0xD9`), ignoring trailing padding.
/// nvJPEG can return `NVJPEG_STATUS_SUCCESS` with partial/corrupted pixels on truncated bitstreams.
fn has_eoi(jpeg: &[u8]) -> bool {
    let end = jpeg
        .iter()
        .rposition(|&x| !matches!(x, 0x00 | b'\t' | b'\r' | b'\n' | b' '));
    match end {
        Some(i) if i >= 1 => jpeg[i - 1] == 0xFF && jpeg[i] == 0xD9,
        _ => false,
    }
}

/// Whether the hardware JPEG engine decodes this JPEG, from its markers and header alone (no nvJPEG
/// parse): baseline / extended sequential Huffman (SOF0 / SOF1), 8-bit, 1 or 3 components, a subsampling
/// the engine supports (not 4:1:0 / 4:1:1). A batch that still fails falls back to the CPU.
pub fn hw_decodable(jpeg: &[u8], info: &JpegInfo) -> bool {
    if !(info.components == 1 || info.components == 3)
        || !matches!(info.subsampling, 0 | 1 | 2 | 3 | 6)
    {
        return false;
    }
    let mut i = 2;
    while i + 4 < jpeg.len() {
        if jpeg[i] != 0xFF {
            i += 1;
            continue;
        }
        let m = jpeg[i + 1];
        match m {
            0xFF => i += 1,                                    // fill byte
            0x01 | 0xD0..=0xD8 => i += 2,                      // no length
            0xC0 | 0xC1 => return jpeg.get(i + 4) == Some(&8), // sequential Huffman: 8-bit precision
            0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xDA => return false,
            _ => i += 2 + u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize,
        }
    }
    false
}

/// Batched decoding (one JPEG state, its parsed stream for support checks, the batch size it was
/// initialised for, and the event after its last device work). One per thread.
pub struct BatchDecoder {
    lib: Arc<Nvjpeg>,
    api: BatchedApi,
    state: Handle,
    stream: Handle,
    size: usize,
    done: Option<CudaEvent>,
}

// SAFETY: a BatchDecoder is used by one thread at a time (moved, not shared).
unsafe impl Send for BatchDecoder {}

impl BatchDecoder {
    /// A batched decoder on `lib` (loaded with [`Nvjpeg::load_backend`]).
    pub fn new(lib: Arc<Nvjpeg>) -> Result<Self, String> {
        let api = lib
            .batched
            .ok_or("nvJPEG: this library has no batched decoding")?;
        let (mut state, mut stream) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: out-pointers are valid; both objects are destroyed in Drop.
        unsafe {
            ok(
                (api.state_create)(lib.handle, &mut state),
                "nvjpegJpegStateCreate",
            )?;
            ok(
                (lib.stream_create)(lib.handle, &mut stream),
                "nvjpegJpegStreamCreate",
            )?;
        }
        Ok(BatchDecoder {
            lib,
            api,
            state,
            stream,
            size: 0,
            done: None,
        })
    }

    /// Whether the batched backend decodes `jpeg` (the hardware engine: baseline single-scan JPEGs,
    /// no 4:1:0 / 4:1:1); the others go to the CPU decoder.
    pub fn supported(&mut self, jpeg: &[u8]) -> bool {
        if !has_eoi(jpeg) {
            return false;
        }
        let mut s = 1i32;
        // SAFETY: valid handle and stream object; `jpeg` is valid for the parse (not kept).
        unsafe {
            (self.lib.stream_parse)(
                self.lib.handle,
                jpeg.as_ptr(),
                jpeg.len(),
                0,
                0,
                self.stream,
            ) == 0
                && (self.api.supported)(self.lib.handle, self.stream, &mut s) == 0
                && s == 0
        }
    }

    /// Decode `jpegs` (each [`BatchDecoder::supported`]) into their planes [(address, pitch)] (Y,
    /// Cb, Cr at the sampled sizes, as JpegInfo::planes), the device work queued on `stream`; the
    /// planes must stay alive until it completes. Waits for this decoder's previous batch first
    /// (its internal buffers are reused).
    pub fn decode(
        &mut self,
        jpegs: &[&[u8]],
        planes: &[[(u64, usize); 3]],
        stream: &Arc<CudaStream>,
    ) -> Result<(), String> {
        assert_eq!(jpegs.len(), planes.len(), "one planes entry per jpeg");
        if jpegs.is_empty() {
            return Ok(());
        }
        if let Some(ev) = &self.done {
            ev.synchronize().map_err(|e| e.to_string())?;
        }
        let h = self.lib.handle;
        if self.size != jpegs.len() {
            // SAFETY: valid handle and state.
            let s = unsafe { (self.api.init)(h, self.state, jpegs.len() as i32, 1, OUTPUT_YUV) };
            ok(s, "nvjpegDecodeBatchedInitialize")?;
            self.size = jpegs.len();
        }
        let data: Vec<*const u8> = jpegs.iter().map(|j| j.as_ptr()).collect();
        let lens: Vec<usize> = jpegs.iter().map(|j| j.len()).collect();
        let mut imgs: Vec<Image> = planes
            .iter()
            .map(|p| Image {
                channel: [
                    p[0].0 as *mut u8,
                    p[1].0 as *mut u8,
                    p[2].0 as *mut u8,
                    std::ptr::null_mut(),
                ],
                pitch: [p[0].1, p[1].1, p[2].1, 0],
            })
            .collect();
        // SAFETY: arrays of batch-size entries; the bitstreams are valid for the call (nvJPEG copies
        // what it needs into its pinned buffers before returning); destinations are the caller's.
        let s = unsafe {
            (self.api.decode)(
                h,
                self.state,
                data.as_ptr(),
                lens.as_ptr(),
                imgs.as_mut_ptr(),
                stream.cu_stream() as *mut c_void,
            )
        };
        ok(s, "nvjpegDecodeBatched")?;
        let ev = stream
            .record_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            ))
            .map_err(|e| e.to_string())?;
        self.done = Some(ev);
        Ok(())
    }

    pub fn info(&self, jpeg: &[u8]) -> Result<JpegInfo, String> {
        self.lib.info(jpeg)
    }
}

impl Drop for BatchDecoder {
    fn drop(&mut self) {
        if let Some(ev) = &self.done {
            let _ = ev.synchronize();
        }
        // SAFETY: created in new(); no device work uses them after the wait above.
        unsafe {
            (self.lib.stream_destroy)(self.stream);
            (self.lib.state_destroy)(self.state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_eoi_catches_truncated_bitstreams() {
        assert!(has_eoi(&[0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9]));
        assert!(has_eoi(&[0xFF, 0xD8, 0x01, 0xFF, 0xD9, 0x00, 0x00]));
        assert!(!has_eoi(&[0xFF, 0xD8, 0x01, 0x02, 0x03]));
        assert!(!has_eoi(&[]));
        assert!(!has_eoi(&[0xD9]));
    }
}
