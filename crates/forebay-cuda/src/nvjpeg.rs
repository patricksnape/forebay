//! GPU JPEG decoding with NVIDIA nvJPEG (decoupled API, hybrid backend), loaded at run time.
//!
//! nvJPEG is not linked: it comes from the CUDA toolkit (`libnvjpeg.so.13` / `.12` on the loader's
//! path) or the `nvidia-nvjpeg-cu13` wheel, whose path the caller passes. One [`Nvjpeg`] (library +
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
const OUTPUT_YUV: i32 = 1;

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
type DecodeJpeg =
    unsafe extern "C" fn(Handle, Handle, Handle, Handle, *mut Image, Handle, *mut c_void) -> Status;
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
    pinned_create: BufferCreate,
    pinned_destroy: Destroy,
    device_create: BufferCreate,
    device_destroy: Destroy,
    attach_pinned: Attach,
    attach_device: Attach,
    decode: DecodeJpeg,
    info: ImageInfo,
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
    /// Load libnvjpeg (`path`, else libnvjpeg.so.13 / .12 / .so from the loader's path).
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        let names: Vec<std::ffi::OsString> = match path {
            Some(p) => vec![p.as_os_str().to_owned()],
            None => ["libnvjpeg.so.13", "libnvjpeg.so.12", "libnvjpeg.so"]
                .iter()
                .map(|s| (*s).into())
                .collect(),
        };
        let mut last = String::new();
        let lib = names
            .iter()
            .find_map(|n| {
                // SAFETY: loading a shared library runs its initialisers; nvJPEG's are benign.
                unsafe { libloading::Library::new(n) }
                    .map_err(|e| last = format!("{}: {e}", n.to_string_lossy()))
                    .ok()
            })
            .ok_or_else(|| {
                format!("nvJPEG not found ({last}): install the CUDA toolkit or pip install nvidia-nvjpeg-cu13")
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
            ok(
                create(
                    BACKEND_DEFAULT,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut handle,
                ),
                "nvjpegCreateEx",
            )?;
            Ok(Arc::new(Nvjpeg {
                handle,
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

/// One decode state with its buffers and parsed stream, and the event after its last device work.
struct Slot {
    state: Handle,
    pinned: Handle,
    device: Handle,
    stream: Handle,
    done: Option<CudaEvent>,
}

/// A thread's JPEG decoder (not shared between threads).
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
    pub fn new(lib: Arc<Nvjpeg>) -> Result<Self, String> {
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
                (lib.decoder_create)(h, BACKEND_HYBRID, &mut d.decoder),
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
            for _ in 0..2 {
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
    pub fn decode_planes(
        &mut self,
        jpeg: &[u8],
        planes: [(u64, usize); 3],
        stream: &Arc<CudaStream>,
    ) -> Result<(), String> {
        let i = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let lib = self.lib.clone();
        let s = &mut self.slots[i];
        if let Some(ev) = &s.done {
            // The state's pinned buffer feeds its previous image's transfer: wait for it.
            ev.synchronize().map_err(|e| e.to_string())?;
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
