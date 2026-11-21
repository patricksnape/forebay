//! NVDEC decoder fed with forebay's own bitstream bytes (no FFmpeg).
//!
//! Bytes go into the NVDEC parser (`cuvidParseVideoData`), which calls back synchronously on the
//! feeding thread: `sequence` (create/reconfigure the decoder), `decode` (submit a picture) and
//! `display` (a picture is ready in output order). On display we map the decoded surface and copy it
//! into a tightly packed NV12 device buffer owned by forebay, then unmap.
use crate::nvcuvid::{self, Api};
use crate::sys;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtrMut};
use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Vp9,
    Av1,
}

impl Codec {
    fn raw(self) -> sys::cudaVideoCodec {
        match self {
            Codec::H264 => sys::cudaVideoCodec::cudaVideoCodec_H264,
            Codec::Hevc => sys::cudaVideoCodec::cudaVideoCodec_HEVC,
            Codec::Vp9 => sys::cudaVideoCodec::cudaVideoCodec_VP9,
            Codec::Av1 => sys::cudaVideoCodec::cudaVideoCodec_AV1,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error(transparent)]
    Load(&'static nvcuvid::LoadError),
    #[error("CUDA driver error: {0}")]
    Cuda(#[from] cudarc::driver::DriverError),
    #[error("{call} failed with CUresult {code}")]
    Nvdec { call: &'static str, code: u32 },
    #[error("decoder callback failed: {0}")]
    Callback(String),
    #[error("unsupported stream: {0}")]
    Unsupported(String),
}

fn check(call: &'static str, r: sys::CUresult) -> Result<(), DecodeError> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(DecodeError::Nvdec { call, code: r.0 })
    }
}

/// A decoded frame: tightly packed NV12 (luma `height` rows of `width`, then interleaved chroma
/// `height / 2` rows of `width`), resident on the device.
pub struct Frame {
    pub data: CudaSlice<u8>,
    pub width: u32,
    pub height: u32,
    /// Timestamp passed in with the packet that produced this picture (`None` if not given).
    pub pts: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
pub struct DecoderConfig {
    /// Parser display delay. 0 = lowest latency; higher lets NVDEC pipeline more work.
    pub max_display_delay: u32,
    /// Extra decode surfaces on top of the stream's minimum.
    pub extra_surfaces: u32,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        // Same defaults FFmpeg's cuviddec uses for throughput.
        Self {
            max_display_delay: 4,
            extra_surfaces: 4,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct DecoderStats {
    pub pictures_decoded: u64,
    pub frames_output: u64,
    pub bytes_in: u64,
    pub reconfigures: u64,
}

/// Mutable state shared with the parser callbacks (lives in a `Box` so its address is stable).
struct Inner {
    api: &'static Api,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    lock: sys::CUvideoctxlock,
    decoder: sys::CUvideodecoder,
    cfg: DecoderConfig,
    width: u32,
    height: u32,
    surface_height: u32,
    out: VecDeque<Frame>,
    pool: Vec<CudaSlice<u8>>,
    error: Option<String>,
    stats: DecoderStats,
}

pub struct Decoder {
    api: &'static Api,
    parser: sys::CUvideoparser,
    inner: Box<Inner>,
}

// SAFETY: the parser and decoder handles are only used from the thread that currently owns the
// `Decoder` (all calls take `&mut self`), and CUDA contexts may be made current on any thread.
unsafe impl Send for Decoder {}

impl Decoder {
    pub fn new(
        ctx: Arc<CudaContext>,
        codec: Codec,
        cfg: DecoderConfig,
    ) -> Result<Self, DecodeError> {
        let api = nvcuvid::api().map_err(DecodeError::Load)?;
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        let mut lock: sys::CUvideoctxlock = std::ptr::null_mut();
        // SAFETY: cudarc's and nv-codec-headers' CUcontext are both pointers to the driver's opaque
        // context struct; `lock` is a valid out-pointer.
        check("cuvidCtxLockCreate", unsafe {
            (api.ctx_lock_create)(&mut lock, ctx.cu_ctx() as sys::CUcontext)
        })?;
        let mut inner = Box::new(Inner {
            api,
            ctx,
            stream,
            lock,
            decoder: std::ptr::null_mut(),
            cfg,
            width: 0,
            height: 0,
            surface_height: 0,
            out: VecDeque::new(),
            pool: Vec::new(),
            error: None,
            stats: DecoderStats::default(),
        });
        // SAFETY: zero is a valid bit pattern for this plain C struct (null pointers, zero counts).
        let mut params: sys::CUVIDPARSERPARAMS = unsafe { std::mem::zeroed() };
        params.CodecType = codec.raw();
        params.ulMaxNumDecodeSurfaces = 1; // raised by the sequence callback's return value
        params.ulMaxDisplayDelay = cfg.max_display_delay;
        params.pUserData = (&mut *inner as *mut Inner).cast::<c_void>();
        params.pfnSequenceCallback = Some(on_sequence);
        params.pfnDecodePicture = Some(on_decode);
        params.pfnDisplayPicture = Some(on_display);
        let mut parser: sys::CUvideoparser = std::ptr::null_mut();
        // SAFETY: `params` is fully initialised; `inner` outlives the parser (destroyed in Drop first).
        check("cuvidCreateVideoParser", unsafe {
            (api.create_video_parser)(&mut parser, &mut params)
        })?;
        Ok(Self { api, parser, inner })
    }

    /// Feed bitstream bytes (Annex-B for H.264/HEVC). Any chunking works; `pts` is attached to the
    /// first picture that starts in this chunk.
    pub fn feed(&mut self, data: &[u8], pts: Option<i64>) -> Result<(), DecodeError> {
        self.parse(data, pts, 0)
    }

    /// Signal end of stream: flushes all pending pictures to the output queue.
    pub fn finish(&mut self) -> Result<(), DecodeError> {
        self.parse(
            &[],
            None,
            sys::CUvideopacketflags::CUVID_PKT_ENDOFSTREAM.0 as u64,
        )
    }

    fn parse(&mut self, data: &[u8], pts: Option<i64>, mut flags: u64) -> Result<(), DecodeError> {
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut pkt: sys::CUVIDSOURCEDATAPACKET = unsafe { std::mem::zeroed() };
        pkt.payload = data.as_ptr();
        pkt.payload_size = data.len() as _;
        if let Some(t) = pts {
            flags |= sys::CUvideopacketflags::CUVID_PKT_TIMESTAMP.0 as u64;
            pkt.timestamp = t;
        }
        pkt.flags = flags as _;
        self.inner.ctx.bind_to_thread()?;
        // SAFETY: `pkt` points at `data`, which outlives this synchronous call; callbacks only touch
        // `self.inner`, which we hold exclusively via `&mut self`.
        let r = unsafe { (self.api.parse_video_data)(self.parser, &mut pkt) };
        self.inner.stats.bytes_in += data.len() as u64;
        if let Some(e) = self.inner.error.take() {
            return Err(DecodeError::Callback(e));
        }
        check("cuvidParseVideoData", r)
    }

    /// Take the next decoded frame in display order, if any.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.inner.out.pop_front()
    }

    /// Return a frame's buffer to the pool for reuse.
    pub fn recycle(&mut self, frame: Frame) {
        if frame.width == self.inner.width && frame.height == self.inner.height {
            self.inner.pool.push(frame.data);
        }
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.inner.stream
    }

    pub fn stats(&self) -> DecoderStats {
        self.inner.stats
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.inner.ctx.bind_to_thread();
        // SAFETY: handles were created by us and are destroyed exactly once, parser first.
        unsafe {
            (self.api.destroy_video_parser)(self.parser);
            if !self.inner.decoder.is_null() {
                (self.api.destroy_decoder)(self.inner.decoder);
            }
            (self.api.ctx_lock_destroy)(self.inner.lock);
        }
    }
}

/// Recover `&mut Inner` from the parser's user data.
///
/// # Safety
/// `user` must be the `pUserData` we registered, and no other reference to `Inner` may be live.
unsafe fn inner<'a>(user: *mut c_void) -> &'a mut Inner {
    // SAFETY: guaranteed by the caller.
    unsafe { &mut *user.cast::<Inner>() }
}

unsafe extern "C" fn on_sequence(user: *mut c_void, fmt: *mut sys::CUVIDEOFORMAT) -> c_int {
    // SAFETY: called by the parser with our user data and a valid format pointer.
    let (st, fmt) = unsafe { (inner(user), &*fmt) };
    match st.configure(fmt) {
        Ok(n) => n as c_int,
        Err(e) => {
            st.error = Some(e);
            0
        }
    }
}

unsafe extern "C" fn on_decode(user: *mut c_void, pic: *mut sys::CUVIDPICPARAMS) -> c_int {
    // SAFETY: called by the parser with our user data and valid picture params.
    let st = unsafe { inner(user) };
    if st.decoder.is_null() {
        st.error = Some("picture before sequence header".into());
        return 0;
    }
    // SAFETY: decoder is live; `pic` is valid for the duration of the callback.
    let r = unsafe { (st.api.decode_picture)(st.decoder, pic) };
    if r != sys::CUresult::CUDA_SUCCESS {
        st.error = Some(format!("cuvidDecodePicture failed: {}", r.0));
        return 0;
    }
    st.stats.pictures_decoded += 1;
    1
}

unsafe extern "C" fn on_display(user: *mut c_void, disp: *mut sys::CUVIDPARSERDISPINFO) -> c_int {
    // SAFETY: called by the parser with our user data.
    let st = unsafe { inner(user) };
    if disp.is_null() {
        return 1; // end of stream marker
    }
    // SAFETY: non-null display info is valid for the duration of the callback.
    match st.output(unsafe { &*disp }) {
        Ok(()) => 1,
        Err(e) => {
            st.error = Some(e);
            0
        }
    }
}

impl Inner {
    /// Create (or recreate) the decoder for a new sequence. Returns the number of decode surfaces.
    fn configure(&mut self, fmt: &sys::CUVIDEOFORMAT) -> Result<u32, String> {
        if fmt.bit_depth_luma_minus8 != 0
            || fmt.chroma_format != sys::cudaVideoChromaFormat::cudaVideoChromaFormat_420
        {
            return Err(format!(
                "only 8-bit 4:2:0 supported for now (bit depth {}, chroma {})",
                fmt.bit_depth_luma_minus8 + 8,
                fmt.chroma_format.0
            ));
        }
        let da = fmt.display_area;
        let (w, h) = ((da.right - da.left) as u32, (da.bottom - da.top) as u32);
        let surfaces = fmt.min_num_decode_surfaces as u32 + self.cfg.extra_surfaces;
        if !self.decoder.is_null() {
            if (w, h) == (self.width, self.height) {
                return Ok(surfaces);
            }
            // SAFETY: decoder is live and owned by us.
            unsafe { (self.api.destroy_decoder)(self.decoder) };
            self.decoder = std::ptr::null_mut();
            self.pool.clear();
            self.stats.reconfigures += 1;
        }
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut ci: sys::CUVIDDECODECREATEINFO = unsafe { std::mem::zeroed() };
        ci.ulWidth = fmt.coded_width as _;
        ci.ulHeight = fmt.coded_height as _;
        ci.ulMaxWidth = fmt.coded_width as _;
        ci.ulMaxHeight = fmt.coded_height as _;
        ci.ulNumDecodeSurfaces = surfaces as _;
        ci.CodecType = fmt.codec;
        ci.ChromaFormat = fmt.chroma_format;
        ci.ulCreationFlags = sys::cudaVideoCreateFlags::cudaVideoCreate_PreferCUVID.0 as _;
        ci.bitDepthMinus8 = 0;
        ci.OutputFormat = sys::cudaVideoSurfaceFormat::cudaVideoSurfaceFormat_NV12;
        ci.DeinterlaceMode = if fmt.progressive_sequence != 0 {
            sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Weave
        } else {
            sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Adaptive
        };
        ci.display_area.left = da.left as _;
        ci.display_area.top = da.top as _;
        ci.display_area.right = da.right as _;
        ci.display_area.bottom = da.bottom as _;
        ci.ulTargetWidth = w as _;
        ci.ulTargetHeight = h as _;
        ci.ulNumOutputSurfaces = 2;
        ci.vidLock = self.lock;
        // SAFETY: `ci` is fully initialised; the context is current on this thread (bound in parse()).
        let r = unsafe { (self.api.create_decoder)(&mut self.decoder, &mut ci) };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuvidCreateDecoder failed: {}", r.0));
        }
        self.width = w;
        self.height = h;
        self.surface_height = h;
        Ok(surfaces)
    }

    /// Map a displayed picture, copy it into a packed NV12 buffer, unmap.
    fn output(&mut self, disp: &sys::CUVIDPARSERDISPINFO) -> Result<(), String> {
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut pp: sys::CUVIDPROCPARAMS = unsafe { std::mem::zeroed() };
        pp.progressive_frame = disp.progressive_frame;
        pp.top_field_first = disp.top_field_first;
        pp.unpaired_field = (disp.repeat_first_field < 0) as c_int;
        pp.output_stream = self.stream.cu_stream() as sys::CUstream;
        let (mut src, mut pitch) = (0 as sys::CUdeviceptr, 0u32);
        // SAFETY: decoder is live; out-pointers are valid.
        let r = unsafe {
            (self.api.map_video_frame)(
                self.decoder,
                disp.picture_index,
                &mut src,
                &mut pitch,
                &mut pp,
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuvidMapVideoFrame failed: {}", r.0));
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let mut dst = match self.pool.pop() {
            Some(b) => b,
            // SAFETY: every byte is written by the two copies below before the frame is handed out.
            None => unsafe { self.stream.alloc::<u8>(w * h * 3 / 2) }.map_err(|e| e.to_string())?,
        };
        let copy_result = {
            let (dptr, _guard) = dst.device_ptr_mut(&self.stream);
            let chroma_src = src + pitch as u64 * self.surface_height.next_multiple_of(2) as u64;
            let planes = [(src, dptr, h), (chroma_src, dptr + (w * h) as u64, h / 2)];
            let mut res = Ok(());
            for (s, d, rows) in planes {
                // Built field by field: cudarc's CUmemorytype is a Rust enum with no zero variant.
                let c = cudarc::driver::sys::CUDA_MEMCPY2D {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                    srcHost: std::ptr::null(),
                    srcDevice: s,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: pitch as usize,
                    dstXInBytes: 0,
                    dstY: 0,
                    dstMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: d,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: w,
                    WidthInBytes: w,
                    Height: rows,
                };
                // SAFETY: source is the mapped surface (pitch x rows), destination our w x rows buffer.
                let r =
                    unsafe { cudarc::driver::sys::cuMemcpy2DAsync_v2(&c, self.stream.cu_stream()) };
                if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                    res = Err(format!("cuMemcpy2DAsync failed: {r:?}"));
                    break;
                }
            }
            res
        };
        // The mapped surface must not be unmapped until the copies have completed.
        let sync = self.stream.synchronize().map_err(|e| e.to_string());
        // SAFETY: `src` was returned by the map call above.
        let r = unsafe { (self.api.unmap_video_frame)(self.decoder, src) };
        copy_result?;
        sync?;
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuvidUnmapVideoFrame failed: {}", r.0));
        }
        self.stats.frames_output += 1;
        self.out.push_back(Frame {
            data: dst,
            width: self.width,
            height: self.height,
            pts: Some(disp.timestamp),
        });
        Ok(())
    }
}
