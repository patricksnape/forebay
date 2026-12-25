//! NVDEC decoder fed with forebay's own bitstream bytes (no FFmpeg).
//!
//! Bytes go into the NVDEC parser (`cuvidParseVideoData`), which calls back synchronously on the
//! feeding thread: `sequence` (create/reconfigure the decoder), `decode` (submit a picture) and
//! `display` (a picture is ready in output order). On display we map the decoded surface and copy it
//! straight into a forebay-owned device buffer (packed NV12, or RGB via a fused convert+resize
//! kernel that reads the mapped surface directly, so each output pixel is written once), then unmap.
use crate::color::{ColorParams, Matrix};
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

    /// The frame sizes at which the NVDEC of `ctx`'s GPU decodes 8-bit video of this codec, 4:4:4 or 4:2:0
    /// (`cuvidGetDecoderCaps`; binds `ctx` to the calling thread). None: it does not.
    pub fn supported(
        self,
        ctx: &Arc<CudaContext>,
        c444: bool,
    ) -> Result<Option<FrameSizes>, DecodeError> {
        let api = nvcuvid::api().map_err(DecodeError::Load)?;
        ctx.bind_to_thread()?;
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut caps: sys::CUVIDDECODECAPS = unsafe { std::mem::zeroed() };
        caps.eCodecType = self.raw();
        caps.eChromaFormat = match c444 {
            true => sys::cudaVideoChromaFormat::cudaVideoChromaFormat_444,
            false => sys::cudaVideoChromaFormat::cudaVideoChromaFormat_420,
        };
        caps.nBitDepthMinus8 = 0;
        // SAFETY: `caps` is initialised and outlives the synchronous call; a context is current on this thread.
        check("cuvidGetDecoderCaps", unsafe {
            (api.get_decoder_caps)(&mut caps)
        })?;
        Ok((caps.bIsSupported != 0).then_some(FrameSizes {
            min: (caps.nMinWidth as u32, caps.nMinHeight as u32),
            max: (caps.nMaxWidth, caps.nMaxHeight),
        }))
    }
}

/// The smallest and largest (width, height) a decoder takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSizes {
    pub min: (u32, u32),
    pub max: (u32, u32),
}

impl FrameSizes {
    pub fn hold(&self, w: u32, h: u32) -> bool {
        (self.min.0..=self.max.0).contains(&w) && (self.min.1..=self.max.1).contains(&h)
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

/// Pixel layout of a [`Frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFormat {
    /// Packed NV12: `height` rows of `width` luma, then `height / 2` rows of `width` interleaved UV.
    Nv12,
    /// RGB uint8, interleaved (HWC).
    RgbInterleaved,
    /// RGB uint8, planar (CHW).
    RgbPlanar,
    /// NV12 at pitch `width` rounded up to even: `height` luma rows (allocated rounded up to even),
    /// then ceil(height / 2) interleaved UV rows, at byte pitch * even height.
    Nv12Even,
    /// 8-bit 4:4:4: Y, Cb, Cr planes of `height` rows at pitch `width`.
    Yuv444,
}

impl FrameFormat {
    /// (pitch, chroma offset) of a raw frame of `w` x `h` (Nv12Even, Yuv444; pitch `w` otherwise).
    pub fn raw_layout(self, w: u32, h: u32) -> (u32, u64) {
        match self {
            FrameFormat::Nv12Even => {
                let (pw, he) = (w.next_multiple_of(2), h.next_multiple_of(2));
                (pw, pw as u64 * he as u64)
            }
            _ => (w, w as u64 * h as u64),
        }
    }
}

/// Requested decoder output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Nv12,
    /// The decoded surface, compact, for kernels that convert it later (decoded pools): 4:2:0 as
    /// NV12 at an even pitch (FrameFormat::Nv12Even), 4:4:4 as three planes (FrameFormat::Yuv444),
    /// the layouts the CPU decoder uploads, so either decoder's frames convert identically.
    Raw,
    /// RGB uint8, optionally resized to `size` (width, height), interleaved or planar.
    Rgb {
        size: Option<(u32, u32)>,
        planar: bool,
    },
}

/// A decoded frame resident on the device.
pub struct Frame {
    pub data: CudaSlice<u8>,
    pub format: FrameFormat,
    pub width: u32,
    pub height: u32,
    /// Timestamp passed in with the packet that produced this picture (`None` if not given).
    pub pts: Option<i64>,
    /// Recorded on the decoder's stream after the frame was written; consumers on other streams
    /// must wait on it before reading `data`.
    pub ready: cudarc::driver::CudaEvent,
}

impl Frame {
    /// The frame as an array: (H, W, 3), (3, H, W), (H x 3 / 2, W) for NV12, or flat bytes.
    pub fn shape(&self) -> Vec<i64> {
        let (w, h) = (self.width as i64, self.height as i64);
        match self.format {
            FrameFormat::RgbInterleaved => vec![h, w, 3],
            FrameFormat::RgbPlanar => vec![3, h, w],
            FrameFormat::Nv12 => vec![h * 3 / 2, w],
            FrameFormat::Nv12Even | FrameFormat::Yuv444 => vec![self.data.len() as i64],
        }
    }

    /// Raw device pointer of the frame data (valid while the frame is alive).
    pub fn device_ptr(&self, stream: &CudaStream) -> u64 {
        use cudarc::driver::DevicePtr;
        let (p, _sync) = self.data.device_ptr(stream);
        p
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DecoderConfig {
    /// Parser display delay. 0 = lowest latency; higher lets NVDEC pipeline more work.
    pub max_display_delay: u32,
    /// Extra decode surfaces on top of the stream's minimum.
    pub extra_surfaces: u32,
    pub output: Output,
    /// Override the stream's colour matrix (default: from the bitstream; unspecified -> BT.601).
    pub matrix: Option<Matrix>,
    /// Override the stream's range flag (default: from the bitstream).
    pub full_range: Option<bool>,
    /// With a crop rectangle: samples outside the frame get this colour (padding, e.g. letterbox
    /// bars) instead of the nearest edge pixel.
    pub pad: Option<[u8; 3]>,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        // Same defaults FFmpeg's cuviddec uses for throughput.
        Self {
            max_display_delay: 4,
            extra_surfaces: 4,
            output: Output::Nv12,
            matrix: None,
            full_range: None,
            pad: None,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct DecoderStats {
    pub pictures_decoded: u64,
    pub frames_output: u64,
    pub bytes_in: u64,
    /// Sequence changes handled by reconfiguring the decoder in place / by rebuilding it.
    pub reconfigures: u64,
    pub rebuilds: u64,
    /// Frames decoded but not output because they fell outside the keep window.
    pub frames_skipped: u64,
    /// Time inside cuvidDecodePicture (blocks while every decode surface is in use) and in frame
    /// output (map, convert, wait for the copy, unmap), nanoseconds.
    pub decode_call_ns: u64,
    pub output_ns: u64,
}

/// Output surfaces per decoder (mapped frames in flight + 1).
const OUTPUT_SURFACES: usize = 4;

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
    /// The live decoder's coded size, its creation limits (coded size, decode surfaces) and codec:
    /// a new sequence that fits is reconfigured in place instead of rebuilding the decoder.
    coded: (u32, u32),
    max: (u32, u32, u32),
    /// Output (target) size the decoder was created with: its post-processing output surfaces are
    /// allocated at this size, so a reconfigure must not target anything larger.
    created_target: (u32, u32),
    codec: i32,
    /// The live decoder outputs planar YUV444 surfaces (else NV12).
    c444: bool,
    out_w: u32,
    out_h: u32,
    /// Only frames with pts in this window are mapped and output (pre-roll is decoded, not copied).
    keep: Option<std::ops::Range<i64>>,
    color: ColorParams,
    /// Clockwise quarter turns of the frames converted next.
    turn: u8,
    /// RGB outputs: the conversion kernel (forebay.kernels.color through crate::triton).
    convert: Option<crate::color::ColorConvert>,
    /// The source rectangle (display pixels) to output, when set.
    crop: Option<[f32; 4]>,
    out: VecDeque<Frame>,
    pool: Vec<CudaSlice<u8>>,
    /// Mapped output surfaces whose conversion is in flight: unmapped once their event completes
    /// (no stream synchronisation per frame; at most OUTPUT_SURFACES - 1 stay mapped).
    mapped: VecDeque<(sys::CUdeviceptr, cudarc::driver::CudaEvent)>,
    /// Spent events, re-recorded instead of created: two fresh events per output frame cost a
    /// create + destroy each, and cuEventDestroy contends with the context lock.
    events: Vec<cudarc::driver::CudaEvent>,
    error: Option<String>,
    /// Pictures decoded and not output since the last one that was.
    unseen: Vec<c_int>,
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
            ctx: ctx.clone(),
            stream,
            lock,
            decoder: std::ptr::null_mut(),
            cfg,
            width: 0,
            height: 0,
            surface_height: 0,
            coded: (0, 0),
            max: (0, 0, 0),
            created_target: (0, 0),
            codec: -1,
            c444: false,
            out_w: 0,
            out_h: 0,
            keep: None,
            color: ColorParams::new(Matrix::Bt601, false).with_pad(cfg.pad),
            turn: 0,
            convert: match cfg.output {
                Output::Nv12 | Output::Raw => None,
                Output::Rgb { .. } => Some(crate::color::ColorConvert::load(&ctx)?),
            },
            crop: None,
            out: VecDeque::new(),
            pool: Vec::new(),
            mapped: VecDeque::new(),
            events: Vec::new(),
            error: None,
            unseen: Vec::new(),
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
        if flags & sys::CUvideopacketflags::CUVID_PKT_ENDOFSTREAM.0 as u64 != 0
            && let Err(e) = self.inner.unmap_until(0)
        {
            self.inner.error.get_or_insert(e);
        }
        if let Some(e) = self.inner.error.take() {
            return Err(DecodeError::Callback(e));
        }
        check("cuvidParseVideoData", r)
    }

    /// Output only frames whose pts is in `keep` (e.g. a clip's window); frames outside it are
    /// decoded (they may be references) but never mapped, copied or converted. `None` keeps all.
    /// RGB output only: output this source rectangle `[x, y, w, h]` (display pixels) of each frame,
    /// resized to the output size, instead of the whole frame. `None` = whole frame.
    pub fn set_crop(&mut self, crop: Option<[f32; 4]>) {
        self.inner.crop = crop;
    }

    /// Clockwise quarter turns that bring the next frames upright; the output and the crop are the upright frame's.
    pub fn set_turn(&mut self, turn: u8) {
        self.inner.turn = turn;
        self.inner.color = self.inner.color.with_turn(turn);
    }

    pub fn set_keep(&mut self, keep: Option<std::ops::Range<i64>>) {
        self.inner.keep = keep;
    }

    /// Take the next decoded frame in display order, if any.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.inner.out.pop_front()
    }

    /// Return a frame's buffer to the pool for reuse.
    pub fn recycle(&mut self, frame: Frame) {
        // The frame's ready event is spent once its consumer has ordered after it (recycle comes
        // after the copy out of the frame was queued on this decoder's stream).
        if self.inner.events.len() < 64 {
            self.inner.events.push(frame.ready);
        }
        if frame.width == self.inner.out_w && frame.height == self.inner.out_h {
            self.inner.pool.push(frame.data);
        }
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.inner.stream
    }

    /// The colour conversion of the current sequence (matrix, range, pad): what a later conversion
    /// of a raw frame must use.
    pub fn color(&self) -> ColorParams {
        self.inner.color
    }

    pub fn stats(&self) -> DecoderStats {
        self.inner.stats
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.inner.ctx.bind_to_thread();
        let _ = self.inner.unmap_until(0);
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
    let t = std::time::Instant::now();
    // SAFETY: decoder is live; `pic` is valid for the duration of the callback.
    let r = unsafe { (st.api.decode_picture)(st.decoder, pic) };
    st.stats.decode_call_ns += t.elapsed().as_nanos() as u64;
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
    let t = std::time::Instant::now();
    // SAFETY: non-null display info is valid for the duration of the callback.
    let r = st.output(unsafe { &*disp });
    st.stats.output_ns += t.elapsed().as_nanos() as u64;
    match r {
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
        // 8-bit 4:2:0 (NV12 surfaces) and 8-bit 4:4:4 (planar YUV444 surfaces; RGB output only).
        //
        // 4:4:4 is what near-lossless video needs (e.g. HEVC 4:4:4 CRF 10: ~20x smaller than PNG at
        // ~43 dB on MPI-Sintel). Lossless RGB video (x265 lossless / x264rgb qp 0, GBR identity
        // matrix) also decodes exactly through this path, but it is not worth storing: tested on an
        // RTX 2060 SUPER (Turing), NVDEC decoded x265-lossless 1024x436 RGB at only 87-90 frames/s
        // (FFmpeg hevc_cuvid; H.264 4:4:4 is not supported by NVDEC at all), libavcodec at 25-34
        // frames/s per thread, versus PNG at 120 (FFmpeg) / 208 (forebay, zune-png) per thread, and
        // it is only ~1.4x smaller than PNG (3.0x vs 2.1x of raw). Exact data: store PNG.
        let c444 = fmt.chroma_format == sys::cudaVideoChromaFormat::cudaVideoChromaFormat_444;
        if fmt.bit_depth_luma_minus8 != 0
            || !(c444 || fmt.chroma_format == sys::cudaVideoChromaFormat::cudaVideoChromaFormat_420)
        {
            return Err(format!(
                "only 8-bit 4:2:0 and 4:4:4 supported (bit depth {}, chroma {})",
                fmt.bit_depth_luma_minus8 + 8,
                fmt.chroma_format.0
            ));
        }
        if c444 && matches!(self.cfg.output, Output::Nv12) {
            return Err("4:4:4 decodes to RGB or raw output only (no NV12 for 4:4:4)".into());
        }
        let da = fmt.display_area;
        let (w, h) = ((da.right - da.left) as u32, (da.bottom - da.top) as u32);
        let surfaces = fmt.min_num_decode_surfaces as u32 + self.cfg.extra_surfaces;
        let coded = (fmt.coded_width, fmt.coded_height);
        if !self.decoder.is_null() {
            if (w, h) == (self.width, self.height) && coded == self.coded {
                return Ok(self.max.2);
            }
            self.unmap_until(0)?;
            let (mw, mh, ms) = self.max;
            // The target must also fit the output surfaces allocated at creation: reconfiguring to a
            // larger target left the driver's ConvertNV12BLtoNV12 (inside cuvidMapVideoFrame)
            // writing past them (compute-sanitizer: out-of-bounds global writes), which surfaced as
            // intermittent CUDA_ERROR_ILLEGAL_ADDRESS and segfaults on mixed-aspect K400 clips.
            if fmt.codec.0 as i32 == self.codec
                && c444 == self.c444
                && coded.0 <= mw
                && coded.1 <= mh
                && surfaces <= ms
                && w <= self.created_target.0
                && h <= self.created_target.1
            {
                // Same codec, fits the decoder's limits: reconfigure in place (cheap) instead of
                // destroying and creating a decoder (tens of ms) whenever clips change resolution.
                let r = self.reconfigure_to(coded, (w, h), ms, &da);
                if r == sys::CUresult::CUDA_SUCCESS {
                    self.stats.reconfigures += 1;
                    self.coded = coded;
                    self.set_size(w, h, fmt);
                    return Ok(ms);
                }
            }
            // SAFETY: decoder is live and owned by us.
            unsafe { (self.api.destroy_decoder)(self.decoder) };
            self.decoder = std::ptr::null_mut();
            self.pool.clear();
            self.stats.rebuilds += 1;
        }
        // Room to reconfigure for later sequences up to 1080p (or this one, if larger), with spare
        // decode surfaces.
        let (mw, mh) = (coded.0.max(1920), coded.1.max(1088));
        let ms = surfaces.max(20);
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut ci: sys::CUVIDDECODECREATEINFO = unsafe { std::mem::zeroed() };
        ci.ulWidth = fmt.coded_width as _;
        ci.ulHeight = fmt.coded_height as _;
        ci.ulMaxWidth = mw as _;
        ci.ulMaxHeight = mh as _;
        ci.ulNumDecodeSurfaces = ms as _;
        ci.CodecType = fmt.codec;
        ci.ChromaFormat = fmt.chroma_format;
        ci.ulCreationFlags = sys::cudaVideoCreateFlags::cudaVideoCreate_PreferCUVID.0 as _;
        ci.bitDepthMinus8 = 0;
        ci.OutputFormat = if c444 {
            sys::cudaVideoSurfaceFormat::cudaVideoSurfaceFormat_YUV444
        } else {
            sys::cudaVideoSurfaceFormat::cudaVideoSurfaceFormat_NV12
        };
        ci.DeinterlaceMode = if fmt.progressive_sequence != 0 {
            sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Weave
        } else {
            sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Adaptive
        };
        ci.display_area.left = da.left as _;
        ci.display_area.top = da.top as _;
        ci.display_area.right = da.right as _;
        ci.display_area.bottom = da.bottom as _;
        // Output surfaces at the largest target the decoder may be reconfigured to (they are sized
        // at creation), then reconfigure down to this sequence: later sequences up to the limits
        // reconfigure in place (cheap) instead of rebuilding (tens of ms) whenever the size grows.
        let (tw, th) = (mw.max(w), mh.max(h));
        ci.ulTargetWidth = tw as _;
        ci.ulTargetHeight = th as _;
        ci.ulNumOutputSurfaces = OUTPUT_SURFACES as _;
        ci.vidLock = self.lock;
        // SAFETY: `ci` is fully initialised; the context is current on this thread (bound in parse()).
        let r = unsafe { (self.api.create_decoder)(&mut self.decoder, &mut ci) };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuvidCreateDecoder failed: {}", r.0));
        }
        self.created_target = (tw, th);
        if (tw, th) != (w, h) {
            let r = self.reconfigure_to(coded, (w, h), ms, &da);
            if r != sys::CUresult::CUDA_SUCCESS {
                // Fall back to a decoder whose surfaces are exactly this size.
                // SAFETY: decoder is live and owned by us.
                unsafe { (self.api.destroy_decoder)(self.decoder) };
                self.decoder = std::ptr::null_mut();
                ci.ulTargetWidth = w as _;
                ci.ulTargetHeight = h as _;
                // SAFETY: as above.
                let r = unsafe { (self.api.create_decoder)(&mut self.decoder, &mut ci) };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(format!("cuvidCreateDecoder failed: {}", r.0));
                }
                self.created_target = (w, h);
            }
        }
        self.coded = coded;
        self.max = (mw, mh, ms);
        self.codec = fmt.codec.0 as i32;
        self.c444 = c444;
        self.set_size(w, h, fmt);
        Ok(ms)
    }

    /// cuvidReconfigureDecoder to `coded` size, output `target` (must fit `created_target`).
    fn reconfigure_to(
        &mut self,
        coded: (u32, u32),
        target: (u32, u32),
        surfaces: u32,
        da: &sys::CUVIDEOFORMAT__bindgen_ty_2,
    ) -> sys::CUresult {
        debug_assert!(target.0 <= self.created_target.0 && target.1 <= self.created_target.1);
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut rc: sys::CUVIDRECONFIGUREDECODERINFO = unsafe { std::mem::zeroed() };
        rc.ulWidth = coded.0;
        rc.ulHeight = coded.1;
        rc.ulTargetWidth = target.0;
        rc.ulTargetHeight = target.1;
        rc.ulNumDecodeSurfaces = surfaces;
        rc.display_area.left = da.left as _;
        rc.display_area.top = da.top as _;
        rc.display_area.right = da.right as _;
        rc.display_area.bottom = da.bottom as _;
        // SAFETY: the decoder is live; `rc` is fully initialised.
        unsafe { (self.api.reconfigure_decoder)(self.decoder, &mut rc) }
    }

    /// Unmap the oldest mapped surfaces (after their conversion finished) until at most `keep` stay
    /// mapped.
    /// An event recorded on the stream now (a spent one when available).
    fn record(&mut self) -> Result<cudarc::driver::CudaEvent, String> {
        match self.events.pop() {
            Some(ev) => {
                ev.record(&self.stream).map_err(|e| e.to_string())?;
                Ok(ev)
            }
            None => self.stream.record_event(None).map_err(|e| e.to_string()),
        }
    }

    fn unmap_until(&mut self, keep: usize) -> Result<(), String> {
        while self.mapped.len() > keep {
            let (src, ev) = self.mapped.pop_front().unwrap();
            let sync = crate::wait::wait(&ev).map_err(|e| e.to_string());
            // SAFETY: `src` was mapped from this decoder and the work reading it has completed.
            let r = unsafe { (self.api.unmap_video_frame)(self.decoder, src) };
            sync?;
            self.events.push(ev);
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(format!("cuvidUnmapVideoFrame failed: {}", r.0));
            }
        }
        Ok(())
    }

    /// Display size of the current sequence: output size, frame pool, colour parameters.
    fn set_size(&mut self, w: u32, h: u32, fmt: &sys::CUVIDEOFORMAT) {
        self.width = w;
        self.height = h;
        self.surface_height = h;
        let out = match self.cfg.output {
            Output::Rgb { size: Some(sz), .. } => sz,
            _ => (w, h),
        };
        if out != (self.out_w, self.out_h) {
            self.pool.clear();
        }
        (self.out_w, self.out_h) = out;
        let vsd = &fmt.video_signal_description;
        let matrix = self
            .cfg
            .matrix
            .unwrap_or(Matrix::from_h273(vsd.matrix_coefficients));
        let full = self
            .cfg
            .full_range
            .unwrap_or(vsd.video_full_range_flag() != 0);
        self.color = ColorParams::new(matrix, full)
            .with_pad(self.cfg.pad)
            .with_turn(self.turn);
    }

    /// Whether NVDEC met an error in `picture`, which is decoded, or in one since the last such call: those may be
    /// what it was predicted from.
    fn damaged(&mut self, picture: c_int) -> bool {
        self.unseen.push(picture);
        let (api, decoder) = (self.api, self.decoder);
        self.unseen.drain(..).fold(false, |bad, p| {
            // SAFETY: zero is a valid bit pattern for this plain C struct.
            let mut s: sys::CUVIDGETDECODESTATUS = unsafe { std::mem::zeroed() };
            // SAFETY: the decoder is live, and `s` a valid out-pointer.
            let r = unsafe { (api.get_decode_status)(decoder, p, &mut s) };
            use sys::cuvidDecodeStatus_enum as S;
            bad | (r == sys::CUresult::CUDA_SUCCESS
                && matches!(
                    s.decodeStatus,
                    S::cuvidDecodeStatus_Error | S::cuvidDecodeStatus_Error_Concealed
                ))
        })
    }

    /// Map a displayed picture, copy it into a packed NV12 buffer, unmap.
    fn output(&mut self, disp: &sys::CUVIDPARSERDISPINFO) -> Result<(), String> {
        if let Some(k) = &self.keep
            && !k.contains(&disp.timestamp)
        {
            self.stats.frames_skipped += 1;
            self.unseen.push(disp.picture_index);
            return Ok(());
        }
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
        let damaged = self.damaged(disp.picture_index);
        let (w, h) = (self.width as usize, self.height as usize);
        let (ow, oh) = (self.out_w as usize, self.out_h as usize);
        let (len, format) = match self.cfg.output {
            Output::Nv12 => (w * h * 3 / 2, FrameFormat::Nv12),
            Output::Raw if self.c444 => (3 * w * h, FrameFormat::Yuv444),
            Output::Raw => {
                let (pw, he) = (w.next_multiple_of(2), h.next_multiple_of(2));
                (pw * he + pw * he / 2, FrameFormat::Nv12Even)
            }
            Output::Rgb { planar, .. } => (
                ow * oh * 3,
                if planar {
                    FrameFormat::RgbPlanar
                } else {
                    FrameFormat::RgbInterleaved
                },
            ),
        };
        let mut dst = match self.pool.pop() {
            // (A pooled buffer from an earlier sequence of another format may be smaller.)
            Some(b) if b.len() >= len => b,
            // SAFETY: every byte is written by the copies / kernel below before the frame is handed out.
            _ => unsafe { self.stream.alloc::<u8>(len) }.map_err(|e| e.to_string())?,
        };
        let chroma_src = src + pitch as u64 * self.surface_height.next_multiple_of(2) as u64;
        let copy_result = if let Some(conv) = &self.convert {
            let planar = matches!(self.cfg.output, Output::Rgb { planar: true, .. });
            let planes = if self.c444 {
                // Planar 4:4:4 surface: Y, then Cb, then Cr planes of `surface_height` rows.
                let plane = pitch as u64 * self.surface_height as u64;
                crate::color::Planes::Yuv444 {
                    y: src,
                    u: src + plane,
                    v: src + 2 * plane,
                }
            } else {
                crate::color::Planes::Nv12 {
                    luma: src,
                    chroma: chroma_src,
                }
            };
            let (dptr, _guard) = dst.device_ptr_mut(&self.stream);
            // SAFETY: the planes lie in the mapped surface (pitch x surface height, x 1.5 for NV12,
            // x 3 for 4:4:4); dst holds ow * oh * 3 bytes; both on this decoder's stream.
            unsafe {
                conv.launch(
                    self.stream.cu_stream(),
                    planes,
                    pitch as i32,
                    w as i32,
                    h as i32,
                    dptr,
                    ow as i32,
                    oh as i32,
                    planar,
                    &self.color,
                    self.crop,
                )
            }
        } else {
            let (dptr, _guard) = dst.device_ptr_mut(&self.stream);
            // (source, destination, rows, row bytes, destination pitch) per plane.
            let planes: Vec<(u64, u64, usize, usize, usize)> = match format {
                FrameFormat::Yuv444 => {
                    let sp = pitch as u64 * self.surface_height as u64;
                    let dp = (w * h) as u64;
                    (0..3)
                        .map(|k| (src + k * sp, dptr + k * dp, h, w, w))
                        .collect()
                }
                FrameFormat::Nv12Even => {
                    let pw = w.next_multiple_of(2);
                    let co = (pw * h.next_multiple_of(2)) as u64;
                    vec![
                        (src, dptr, h, w, pw),
                        (chroma_src, dptr + co, h.div_ceil(2), pw, pw),
                    ]
                }
                _ => vec![
                    (src, dptr, h, w, w),
                    (chroma_src, dptr + (w * h) as u64, h / 2, w, w),
                ],
            };
            let mut res = Ok(());
            for (s, d, rows, row_bytes, dpitch) in planes {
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
                    dstPitch: dpitch,
                    WidthInBytes: row_bytes,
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
        // The mapped surface must not be unmapped until the conversion has read it: unmap once this
        // event completes (when another surface is needed, or at end of stream).
        let done = self.record();
        match done {
            Ok(ev) => self.mapped.push_back((src, ev)),
            Err(e) => {
                let _ = self.stream.synchronize();
                // SAFETY: `src` was returned by the map call above; the stream is idle.
                unsafe { (self.api.unmap_video_frame)(self.decoder, src) };
                return Err(e);
            }
        }
        let unmapped = self.unmap_until(OUTPUT_SURFACES - 1);
        copy_result?;
        unmapped?;
        if damaged {
            return Err(format!(
                "the video is damaged at or before the picture at {} (in its own time units)",
                disp.timestamp
            ));
        }
        self.stats.frames_output += 1;
        let ready = self.record()?;
        self.out.push_back(Frame {
            data: dst,
            format,
            width: self.out_w,
            height: self.out_h,
            pts: Some(disp.timestamp),
            ready,
        });
        Ok(())
    }
}
