//! Runtime loader for `libnvcuvid` (ships with the NVIDIA driver). Nothing proprietary is linked at
//! build time; this mirrors how FFmpeg loads NVDEC.
use crate::sys;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Function table for the NVDEC entry points forebay uses.
pub struct Api {
    _lib: libloading::Library,
    pub create_video_parser:
        unsafe extern "C" fn(*mut sys::CUvideoparser, *mut sys::CUVIDPARSERPARAMS) -> sys::CUresult,
    pub parse_video_data:
        unsafe extern "C" fn(sys::CUvideoparser, *mut sys::CUVIDSOURCEDATAPACKET) -> sys::CUresult,
    pub destroy_video_parser: unsafe extern "C" fn(sys::CUvideoparser) -> sys::CUresult,
    pub create_decoder: unsafe extern "C" fn(
        *mut sys::CUvideodecoder,
        *mut sys::CUVIDDECODECREATEINFO,
    ) -> sys::CUresult,
    pub destroy_decoder: unsafe extern "C" fn(sys::CUvideodecoder) -> sys::CUresult,
    pub decode_picture:
        unsafe extern "C" fn(sys::CUvideodecoder, *mut sys::CUVIDPICPARAMS) -> sys::CUresult,
    pub map_video_frame: unsafe extern "C" fn(
        sys::CUvideodecoder,
        i32,
        *mut sys::CUdeviceptr,
        *mut u32,
        *mut sys::CUVIDPROCPARAMS,
    ) -> sys::CUresult,
    pub unmap_video_frame:
        unsafe extern "C" fn(sys::CUvideodecoder, sys::CUdeviceptr) -> sys::CUresult,
    pub ctx_lock_create:
        unsafe extern "C" fn(*mut sys::CUvideoctxlock, sys::CUcontext) -> sys::CUresult,
    pub ctx_lock_destroy: unsafe extern "C" fn(sys::CUvideoctxlock) -> sys::CUresult,
    pub get_decoder_caps: unsafe extern "C" fn(*mut sys::CUVIDDECODECAPS) -> sys::CUresult,
    pub reconfigure_decoder: unsafe extern "C" fn(
        sys::CUvideodecoder,
        *mut sys::CUVIDRECONFIGUREDECODERINFO,
    ) -> sys::CUresult,
    pub get_decode_status: unsafe extern "C" fn(
        sys::CUvideodecoder,
        i32,
        *mut sys::CUVIDGETDECODESTATUS,
    ) -> sys::CUresult,
}

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("could not load libnvcuvid (is the NVIDIA driver installed?): {0}")]
    Library(String),
    #[error("libnvcuvid is missing symbol {0}")]
    Symbol(&'static str),
}

static API: OnceLock<Result<Api, LoadError>> = OnceLock::new();

/// Load (once) and return the NVDEC function table.
pub fn api() -> Result<&'static Api, &'static LoadError> {
    API.get_or_init(load).as_ref()
}

// The transmute target of each symbol is pinned by the corresponding `Api` field's type.
#[allow(clippy::missing_transmute_annotations)]
fn load() -> Result<Api, LoadError> {
    // SAFETY (each open): loading the driver's NVDEC library runs its initialisers, which have no preconditions.
    let mut last = None;
    let lib = crate::dylib::NVCUVID
        .iter()
        .find_map(|n| {
            // SAFETY: as above.
            unsafe { crate::dylib::open(n.as_ref()) }
                .map_err(|e| last = Some(e.to_string()))
                .ok()
        })
        .ok_or_else(|| LoadError::Library(last.unwrap_or_default()))?;
    macro_rules! sym {
        ($name:literal) => {{
            // SAFETY: we only reinterpret the symbol address as the function type declared by
            // NVIDIA's header for that symbol (see vendor/ffnvcodec/dynlink_nvcuvid.h).
            unsafe {
                let p: libloading::Symbol<*mut c_void> = lib
                    .get(concat!($name, "\0").as_bytes())
                    .map_err(|_| LoadError::Symbol($name))?;
                if p.is_null() {
                    return Err(LoadError::Symbol($name));
                }
                core::mem::transmute::<*mut c_void, _>(*p)
            }
        }};
    }
    Ok(Api {
        create_video_parser: sym!("cuvidCreateVideoParser"),
        parse_video_data: sym!("cuvidParseVideoData"),
        destroy_video_parser: sym!("cuvidDestroyVideoParser"),
        create_decoder: sym!("cuvidCreateDecoder"),
        destroy_decoder: sym!("cuvidDestroyDecoder"),
        decode_picture: sym!("cuvidDecodePicture"),
        map_video_frame: sym!("cuvidMapVideoFrame64"),
        unmap_video_frame: sym!("cuvidUnmapVideoFrame64"),
        ctx_lock_create: sym!("cuvidCtxLockCreate"),
        ctx_lock_destroy: sym!("cuvidCtxLockDestroy"),
        get_decoder_caps: sym!("cuvidGetDecoderCaps"),
        reconfigure_decoder: sym!("cuvidReconfigureDecoder"),
        get_decode_status: sym!("cuvidGetDecodeStatus"),
        _lib: lib,
    })
}
