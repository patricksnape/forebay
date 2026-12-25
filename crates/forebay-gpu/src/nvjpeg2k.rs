//! GPU JPEG 2000 decoding with NVIDIA nvJPEG2000, loaded at run time.
//!
//! nvJPEG2000 is not linked: it comes from the `nvidia-nvjpeg2k-cu13` wheel (whose path the caller passes) or the
//! loader's path. One [`Nvjpeg2k`] (library + handle) is shared; every decoding thread owns a [`J2kDecoder`] (two
//! decode states, each with its parsed stream, and decode params). A state is reused only after its previous image's
//! decode completed on the GPU: nvJPEG2000 gives wrong pixels otherwise. A decode parses the codestream on the calling thread, asks
//! the caller where the image goes, and queues the decode on the caller's stream, writing interleaved samples
//! (`NVJPEG2K_FORMAT_INTERLEAVED`) of the stored precision: uint8 up to 8 bits, uint16 up to 16, values as stored.
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaStream};

type Status = i32;
type Handle = *mut c_void;

const UINT8: i32 = 0;
const UINT16: i32 = 1;
const FORMAT_INTERLEAVED: i32 = 1;

#[repr(C)]
#[derive(Default)]
struct ImageInfo {
    image_width: u32,
    image_height: u32,
    tile_width: u32,
    tile_height: u32,
    num_tiles_x: u32,
    num_tiles_y: u32,
    num_components: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ComponentInfo {
    component_width: u32,
    component_height: u32,
    precision: u8,
    sgn: u8,
}

#[repr(C)]
struct Image {
    pixel_data: *mut *mut c_void,
    pitch_in_bytes: *mut usize,
    pixel_type: i32,
    num_components: u32,
}

type CreateSimple = unsafe extern "C" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type Create1 = unsafe extern "C" fn(*mut Handle) -> Status;
type StateCreate = unsafe extern "C" fn(Handle, *mut Handle) -> Status;
type StreamParse = unsafe extern "C" fn(Handle, *const u8, usize, i32, i32, Handle) -> Status;
type GetInfo = unsafe extern "C" fn(Handle, *mut ImageInfo) -> Status;
type GetComp = unsafe extern "C" fn(Handle, *mut ComponentInfo, u32) -> Status;
type SetArea = unsafe extern "C" fn(Handle, u32, u32, u32, u32) -> Status;
type SetI32 = unsafe extern "C" fn(Handle, i32) -> Status;
type DecodeImage =
    unsafe extern "C" fn(Handle, Handle, Handle, Handle, *mut Image, *mut c_void) -> Status;

/// The library and its handle (shared by the decoding threads).
pub struct Nvjpeg2k {
    _lib: libloading::Library,
    handle: Handle,
    destroy: Destroy,
    state_create: StateCreate,
    state_destroy: Destroy,
    stream_create: Create1,
    stream_destroy: Destroy,
    stream_parse: StreamParse,
    get_info: GetInfo,
    get_comp: GetComp,
    params_create: Create1,
    params_destroy: Destroy,
    set_area: SetArea,
    set_rgb: SetI32,
    set_format: SetI32,
    decode: DecodeImage,
}

// SAFETY: the handle is thread-safe for nvJPEG2000's API (per-thread state lives in J2kDecoder); the function
// pointers are plain C symbols.
unsafe impl Send for Nvjpeg2k {}
// SAFETY: as above.
unsafe impl Sync for Nvjpeg2k {}

fn ok(s: Status, what: &str) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("{what}: nvJPEG2000 status {s}"))
    }
}

impl Nvjpeg2k {
    /// Load libnvjpeg2k (`path`, else the loader's search path) and create a handle.
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        let names: Vec<std::ffi::OsString> = match path {
            Some(p) => vec![p.as_os_str().to_owned()],
            None => crate::dylib::NVJPEG2K.iter().map(|s| (*s).into()).collect(),
        };
        let mut last = String::new();
        let lib = names
            .iter()
            .find_map(|n| {
                // SAFETY: loading a shared library runs its initialisers; nvJPEG2000's are benign.
                unsafe { crate::dylib::open(n) }
                    .map_err(|e| last = format!("{}: {e}", n.to_string_lossy()))
                    .ok()
            })
            .ok_or_else(|| {
                format!("nvJPEG2000 not found ({last}): pip install nvidia-nvjpeg2k-cu13")
            })?;
        // SAFETY: the symbols have the C signatures declared above (nvjpeg2k.h, 0.8-0.10).
        unsafe {
            macro_rules! sym {
                ($t:ty, $n:literal) => {
                    *lib.get::<$t>(concat!($n, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", $n))?
                };
            }
            let create: CreateSimple = sym!(CreateSimple, "nvjpeg2kCreateSimple");
            let mut handle: Handle = std::ptr::null_mut();
            ok(create(&mut handle), "nvjpeg2kCreateSimple")?;
            Ok(Arc::new(Nvjpeg2k {
                handle,
                destroy: sym!(Destroy, "nvjpeg2kDestroy"),
                state_create: sym!(StateCreate, "nvjpeg2kDecodeStateCreate"),
                state_destroy: sym!(Destroy, "nvjpeg2kDecodeStateDestroy"),
                stream_create: sym!(Create1, "nvjpeg2kStreamCreate"),
                stream_destroy: sym!(Destroy, "nvjpeg2kStreamDestroy"),
                stream_parse: sym!(StreamParse, "nvjpeg2kStreamParse"),
                get_info: sym!(GetInfo, "nvjpeg2kStreamGetImageInfo"),
                get_comp: sym!(GetComp, "nvjpeg2kStreamGetImageComponentInfo"),
                params_create: sym!(Create1, "nvjpeg2kDecodeParamsCreate"),
                params_destroy: sym!(Destroy, "nvjpeg2kDecodeParamsDestroy"),
                set_area: sym!(SetArea, "nvjpeg2kDecodeParamsSetDecodeArea"),
                set_rgb: sym!(SetI32, "nvjpeg2kDecodeParamsSetRGBOutput"),
                set_format: sym!(SetI32, "nvjpeg2kDecodeParamsSetOutputFormat"),
                decode: sym!(DecodeImage, "nvjpeg2kDecodeImage"),
                _lib: lib,
            }))
        }
    }
}

impl Drop for Nvjpeg2k {
    fn drop(&mut self) {
        // SAFETY: created in load(); the decoders holding states keep the Arc alive until they are dropped.
        unsafe { (self.destroy)(self.handle) };
    }
}

/// What a parsed JPEG 2000 image will decode to: its size, components, and the sample depth (8 or 16 bits) every
/// component fits; `interleavable` is false when a component is subsampled or signed (the caller then decodes on
/// the CPU).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct J2kInfo {
    pub width: u32,
    pub height: u32,
    pub components: u32,
    pub sixteen: bool,
    pub interleavable: bool,
}

/// How many decode states a [`J2kDecoder`] rotates through: one image is parsed while the one before it decodes.
const STATES: usize = 2;

/// One decode state with its parsed stream, and the event after its last device work.
struct State {
    state: Handle,
    stream: Handle,
    done: Option<CudaEvent>,
}

/// A thread's JPEG 2000 decoder (not shared between threads).
pub struct J2kDecoder {
    lib: Arc<Nvjpeg2k>,
    states: Vec<State>,
    /// The state the next image takes.
    next: usize,
    params: Handle,
}

// SAFETY: a J2kDecoder is used by one thread at a time (moved, not shared).
unsafe impl Send for J2kDecoder {}

impl J2kDecoder {
    pub fn new(lib: Arc<Nvjpeg2k>) -> Result<Self, String> {
        let mut d = J2kDecoder {
            lib: lib.clone(),
            states: Vec::with_capacity(STATES),
            next: 0,
            params: std::ptr::null_mut(),
        };
        // SAFETY: out-pointers are valid; every created object is destroyed in Drop (null ones are skipped).
        unsafe {
            for _ in 0..STATES {
                d.states.push(State {
                    state: std::ptr::null_mut(),
                    stream: std::ptr::null_mut(),
                    done: None,
                });
                let s = d.states.last_mut().unwrap();
                ok(
                    (lib.state_create)(lib.handle, &mut s.state),
                    "nvjpeg2kDecodeStateCreate",
                )?;
                ok((lib.stream_create)(&mut s.stream), "nvjpeg2kStreamCreate")?;
            }
            ok(
                (lib.params_create)(&mut d.params),
                "nvjpeg2kDecodeParamsCreate",
            )?;
            ok(
                (lib.set_format)(d.params, FORMAT_INTERLEAVED),
                "nvjpeg2kDecodeParamsSetOutputFormat",
            )?;
            ok(
                (lib.set_rgb)(d.params, 1),
                "nvjpeg2kDecodeParamsSetRGBOutput",
            )?;
        }
        Ok(d)
    }

    /// Parse `data`, then decode it on `stream` where `place` says, as interleaved samples: `place` gets the
    /// image's [`J2kInfo`] and returns the destination's device address, its row pitch in bytes, and the region
    /// [x, y, w, h] to decode (None: the whole image; the destination holds the region's w x h pixels). When it
    /// returns None, or the image cannot be written interleaved, nothing is decoded and this returns Ok(None).
    /// The destination must stay alive until the stream's work completes.
    pub fn decode(
        &mut self,
        data: &[u8],
        stream: &Arc<CudaStream>,
        place: impl FnOnce(&J2kInfo) -> Option<(u64, usize, Option<[u32; 4]>)>,
    ) -> Result<Option<J2kInfo>, String> {
        let lib = self.lib.clone();
        let s = &mut self.states[self.next];
        if let Some(ev) = s.done.take() {
            crate::wait::wait(&ev).map_err(|e| e.to_string())?;
        }
        let mut ii = ImageInfo::default();
        // SAFETY: the stream object and params are live; `data` outlives the decode call below (parsed without
        // saving the stream: nvJPEG2000 reads `data` during the parse and the decode call).
        unsafe {
            ok(
                (lib.stream_parse)(lib.handle, data.as_ptr(), data.len(), 0, 0, s.stream),
                "nvjpeg2kStreamParse",
            )?;
            ok(
                (lib.get_info)(s.stream, &mut ii),
                "nvjpeg2kStreamGetImageInfo",
            )?;
        }
        let mut comps = vec![ComponentInfo::default(); ii.num_components as usize];
        for (k, c) in comps.iter_mut().enumerate() {
            // SAFETY: k < num_components of the parsed stream.
            let got = unsafe { (lib.get_comp)(s.stream, c, k as u32) };
            ok(got, "nvjpeg2kStreamGetImageComponentInfo")?;
        }
        let prec = comps.iter().map(|c| c.precision).max().unwrap_or(8);
        let info = J2kInfo {
            width: ii.image_width,
            height: ii.image_height,
            components: ii.num_components,
            sixteen: prec > 8,
            interleavable: !comps.is_empty()
                && prec <= 16
                && comps.iter().all(|c| {
                    c.sgn == 0
                        && (c.component_width, c.component_height)
                            == (ii.image_width, ii.image_height)
                }),
        };
        if !info.interleavable {
            return Ok(None);
        }
        let Some((ptr, pitch, region)) = place(&info) else {
            return Ok(None);
        };
        let (x, y, w, h) = match region {
            Some([x, y, w, h]) => (x, y, w, h),
            None => (0, 0, 0, 0), // (0, 0, 0, 0: the whole image)
        };
        let mut data_ptr = ptr as *mut c_void;
        let mut pitch_b = pitch;
        let mut out = Image {
            pixel_data: &mut data_ptr,
            pitch_in_bytes: &mut pitch_b,
            pixel_type: if info.sixteen { UINT16 } else { UINT8 },
            num_components: info.components,
        };
        // SAFETY: the state, stream and params are live; `out` points at the caller's device buffer of at least
        // pitch x rows bytes, alive until the stream's work completes (the caller's promise).
        let made = unsafe {
            ok(
                (lib.set_area)(self.params, x, x + w, y, y + h),
                "nvjpeg2kDecodeParamsSetDecodeArea",
            )
            .and_then(|()| {
                ok(
                    (lib.decode)(
                        lib.handle,
                        s.state,
                        s.stream,
                        self.params,
                        &mut out,
                        stream.cu_stream() as *mut c_void,
                    ),
                    "nvjpeg2kDecodeImage",
                )
            })
        };
        // (after a failed decode too: it may have queued work that uses the state)
        match stream.record_event(None) {
            Ok(ev) => s.done = Some(ev),
            Err(_) => stream.synchronize().map_err(|e| e.to_string())?,
        }
        made?;
        self.next = (self.next + 1) % STATES;
        Ok(Some(info))
    }
}

impl Drop for J2kDecoder {
    fn drop(&mut self) {
        for s in &self.states {
            if let Some(ev) = &s.done {
                let _ = ev.synchronize();
            }
        }
        let l = &self.lib;
        // SAFETY: created in new(); every state's last decode completed (above).
        unsafe {
            if !self.params.is_null() {
                (l.params_destroy)(self.params);
            }
            for s in &self.states {
                if !s.stream.is_null() {
                    (l.stream_destroy)(s.stream);
                }
                if !s.state.is_null() {
                    (l.state_destroy)(s.state);
                }
            }
        }
    }
}
