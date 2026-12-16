//! CPU video decoding (libavcodec) for the video lane: the "decode on CPU" counterpart of the image
//! lane's CPU resize, and extra decode capacity next to NVDEC ("hybrid").
//!
//! A CPU worker decodes an item's runs with libavcodec (one thread per decoder, many workers),
//! writes each wanted frame as NV12 into pinned staging, uploads it, and runs the *same* NV12 -> RGB
//! and resize kernel the NVDEC path uses. H.264 / HEVC decoding is bit-exact across conforming
//! decoders, so a clip comes out byte-identical whichever decoder handled it.
//!
//! Without CUDA (the video lane on [`Device::Cpu`](forebay_runtime::device::Device::Cpu)) the worker converts and
//! resizes on its own thread instead ([`crate::video_color::convert_host`], the kernel's maths)
//! straight from the decoded picture into the host batch.
use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream};
use ffmpeg_sys_next as ff;
use forebay_core::arena::Region;
use forebay_gpu::pinned::PinnedRegion;
use forebay_gpu::{ColorParams, Matrix};
use forebay_index::VideoCodec;

/// An item's decode runs: Annex-B parameter sets, then (access unit, pts) in decode order.
pub(crate) type Runs<'a> = Vec<(Vec<u8>, Vec<(std::borrow::Cow<'a, [u8]>, i64)>)>;

/// Frames in flight per worker (pinned staging + device NV12 scratch, reused round robin).
const RING: usize = 4;

pub(crate) struct CpuDecoder {
    ctx: *mut ff::AVCodecContext,
    pkt: *mut ff::AVPacket,
    frame: *mut ff::AVFrame,
    /// Packet bytes + AV_INPUT_BUFFER_PADDING_SIZE zeros (libavcodec reads past the end).
    padded: Vec<u8>,
}

// SAFETY: the libavcodec objects are owned by one worker thread at a time.
unsafe impl Send for CpuDecoder {}

impl CpuDecoder {
    /// A decoder for `codec`; `extradata`: the stream's codec configuration (AV1: the av1C box
    /// with its sequence header; H.264 / HEVC parameter sets ride in the packets instead).
    pub fn new(codec: VideoCodec, extradata: &[u8]) -> Result<Self, String> {
        // SAFETY: plain libavcodec allocation calls; results are checked.
        unsafe {
            let dec = match codec {
                VideoCodec::H264 => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_H264),
                VideoCodec::Hevc => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_HEVC),
                // libdav1d (software): libavcodec's native AV1 decoder needs a hardware accelerator.
                VideoCodec::Av1 => ff::avcodec_find_decoder_by_name(c"libdav1d".as_ptr()),
                c => return Err(format!("no CPU decoder for {c:?}")),
            };
            if dec.is_null() {
                return Err(format!(
                    "libavcodec has no decoder for {codec:?} (AV1 needs libdav1d)"
                ));
            }
            let ctx = ff::avcodec_alloc_context3(dec);
            if ctx.is_null() {
                return Err("avcodec_alloc_context3".into());
            }
            (*ctx).thread_count = 1;
            if codec == VideoCodec::Av1 && !extradata.is_empty() {
                let pad = ff::AV_INPUT_BUFFER_PADDING_SIZE as usize;
                let buf = ff::av_mallocz(extradata.len() + pad) as *mut u8;
                if buf.is_null() {
                    return Err("av_mallocz".into());
                }
                ptr::copy_nonoverlapping(extradata.as_ptr(), buf, extradata.len());
                (*ctx).extradata = buf;
                (*ctx).extradata_size = extradata.len() as i32;
            }
            let r = ff::avcodec_open2(ctx, dec, ptr::null_mut());
            if r < 0 {
                let mut c = ctx;
                ff::avcodec_free_context(&mut c);
                return Err(format!("avcodec_open2: {r}"));
            }
            Ok(CpuDecoder {
                ctx,
                pkt: ff::av_packet_alloc(),
                frame: ff::av_frame_alloc(),
                padded: Vec::new(),
            })
        }
    }

    /// Feed one Annex-B access unit (`data` empty = drain). Calls `out` for each decoded frame.
    fn send(
        &mut self,
        data: &[u8],
        pts: i64,
        out: &mut dyn FnMut(&ff::AVFrame) -> Result<(), String>,
    ) -> Result<(), String> {
        // SAFETY: the packet borrows `data` only for this call (no ownership: buf is null, so
        // libavcodec copies it); frames are unreferenced after `out`.
        unsafe {
            let r = if data.is_empty() {
                ff::avcodec_send_packet(self.ctx, ptr::null())
            } else {
                self.padded.clear();
                self.padded.extend_from_slice(data);
                self.padded
                    .resize(data.len() + ff::AV_INPUT_BUFFER_PADDING_SIZE as usize, 0);
                (*self.pkt).data = self.padded.as_mut_ptr();
                (*self.pkt).size = data.len() as i32;
                (*self.pkt).pts = pts;
                (*self.pkt).dts = ff::AV_NOPTS_VALUE;
                let r = ff::avcodec_send_packet(self.ctx, self.pkt);
                (*self.pkt).data = ptr::null_mut();
                (*self.pkt).size = 0;
                r
            };
            if r < 0 && r != ff::AVERROR_EOF {
                return Err(format!("avcodec_send_packet: {r}"));
            }
            loop {
                let r = ff::avcodec_receive_frame(self.ctx, self.frame);
                if r == ff::AVERROR(ff::EAGAIN) || r == ff::AVERROR_EOF {
                    return Ok(());
                }
                if r < 0 {
                    return Err(format!("avcodec_receive_frame: {r}"));
                }
                let res = out(&*self.frame);
                ff::av_frame_unref(self.frame);
                res?;
            }
        }
    }

    /// End of a run: drain the remaining frames, then reset for the next run.
    fn finish(
        &mut self,
        out: &mut dyn FnMut(&ff::AVFrame) -> Result<(), String>,
    ) -> Result<(), String> {
        let r = self.send(&[], 0, out);
        // SAFETY: context is open.
        unsafe { ff::avcodec_flush_buffers(self.ctx) };
        r
    }
}

impl Drop for CpuDecoder {
    fn drop(&mut self) {
        // SAFETY: each object was allocated in `new` and is freed once.
        unsafe {
            ff::av_frame_free(&mut self.frame);
            ff::av_packet_free(&mut self.pkt);
            ff::avcodec_free_context(&mut self.ctx);
        }
    }
}

/// One output frame to produce: the decoded picture with this pts goes to these batch frame slots.
pub(crate) struct Target {
    /// Address of each output frame (3 x H x W planar RGB) that shows this pts: on the device, or
    /// in host memory for a worker without CUDA.
    pub dst: Vec<u64>,
}

/// A CPU decode worker: decoders by codec, and (with CUDA) pinned NV12 staging + device scratch
/// ring and the kernel.
pub(crate) struct CpuWorker {
    /// None: host output (the CPU lane), converted on this thread.
    cuda: Option<WorkerCuda>,
    decoders: HashMap<VideoCodec, CpuDecoder>,
    /// Crops: samples outside the frame get this colour (padding) instead of edge pixels.
    pad: Option<[u8; 3]>,
    /// Decoded pool fill in progress: each target frame's uploaded raw planes, by pts.
    keep: Option<HashMap<i64, crate::video_pool::PooledFrame>>,
}

/// A CUDA worker's GPU side: its stream, the conversion kernel and the upload ring.
struct WorkerCuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// NV12 / 4:4:4 -> RGB (forebay.kernels.color: the decoders' conversion).
    convert: forebay_gpu::color::ColorConvert,
    ring: Vec<(PinnedRegion, CudaSlice<u8>, Option<CudaEvent>)>,
    slot: usize,
}

/// Frames converted by one decode call: output slots written and the timestamps already done.
#[derive(Default)]
struct Done {
    n: usize,
    seen: std::collections::HashSet<i64>,
}

impl CpuWorker {
    /// A worker that uploads to `ctx`'s GPU and converts there, or (None) converts on its thread
    /// into host batches.
    pub fn new(ctx: Option<Arc<CudaContext>>, pad: Option<[u8; 3]>) -> Result<Self, String> {
        let cuda = match ctx {
            None => None,
            Some(ctx) => {
                let stream = ctx.new_stream().map_err(|e| e.to_string())?;
                let convert =
                    forebay_gpu::color::ColorConvert::load(&ctx).map_err(|e| e.to_string())?;
                Some(WorkerCuda {
                    ctx,
                    stream,
                    convert,
                    ring: Vec::new(),
                    slot: 0,
                })
            }
        };
        Ok(CpuWorker {
            cuda,
            decoders: HashMap::new(),
            pad,
            keep: None,
        })
    }

    /// The worker's CUDA stream (None: a host worker).
    pub fn stream(&self) -> Option<&Arc<CudaStream>> {
        self.cuda.as_ref().map(|c| &c.stream)
    }
}

impl WorkerCuda {
    /// Pinned + device buffers of at least `bytes` for the next ring slot (waits until its previous
    /// upload and conversion finished).
    fn buffers(&mut self, bytes: usize) -> Result<usize, String> {
        let i = self.slot;
        self.slot = (self.slot + 1) % RING;
        if self.ring.len() < RING {
            let p = PinnedRegion::alloc(&self.ctx, bytes).map_err(|e| e.to_string())?;
            // SAFETY: fully written by the upload before the kernel reads it.
            let d = unsafe { self.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
            self.ring.push((p, d, None));
            return Ok(self.ring.len() - 1);
        }
        // The slot's event is created once and re-recorded per use: a fresh event per frame cost a
        // create + destroy each (cuEventDestroy waits on the context lock NVDEC holds: 7.5 s of a
        // 10 s hybrid run on 112p clips).
        if let Some(ev) = &self.ring[i].2 {
            ev.synchronize().map_err(|e| e.to_string())?;
        }
        if self.ring[i].0.len() < bytes || self.ring[i].1.len() < bytes {
            self.ring[i].0 = PinnedRegion::alloc(&self.ctx, bytes).map_err(|e| e.to_string())?;
            // SAFETY: as above.
            self.ring[i].1 =
                unsafe { self.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
        }
        Ok(i)
    }
}

impl CpuWorker {
    /// The raw frames kept by the last decode(keep = true), by pts.
    pub fn take_kept(&mut self) -> HashMap<i64, crate::video_pool::PooledFrame> {
        self.keep.take().unwrap_or_default()
    }

    /// Decode `runs` (each: Annex-B parameter sets, then (access unit, pts) in decode order) and
    /// convert every decoded frame whose pts is in `targets` into its output slots ((h, w) RGB);
    /// `keep`: also keep each target frame's raw planes on the device (take_kept), for the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        codec: VideoCodec,
        extradata: &[u8],
        runs: Runs<'_>,
        targets: &HashMap<i64, Target>,
        size: (u32, u32),
        crop: Option<[f32; 4]>,
        keep: bool,
    ) -> Result<usize, String> {
        if keep && self.cuda.is_none() {
            return Err("the decoded pool needs a CUDA device".into());
        }
        self.keep = keep.then(HashMap::new);
        let mut dec = match self.decoders.remove(&codec) {
            Some(d) => d,
            None => CpuDecoder::new(codec, extradata)?,
        };
        let mut done = Done::default();
        let mut res = Ok(());
        for (param_sets, aus) in runs {
            let mut out = |f: &ff::AVFrame| self.convert(f, targets, size, crop, &mut done);
            res = (|| {
                // Parameter sets ride in the run's first access unit (a packet without a slice is
                // rejected).
                for (i, (au, pts)) in aus.into_iter().enumerate() {
                    if i == 0 {
                        let mut first = param_sets.clone();
                        first.extend_from_slice(&au);
                        dec.send(&first, pts, &mut out)?;
                    } else {
                        dec.send(&au, pts, &mut out)?;
                    }
                }
                dec.finish(&mut out)
            })();
            if res.is_err() {
                // SAFETY: context is open; reset after a failed run.
                unsafe { ff::avcodec_flush_buffers(dec.ctx) };
                break;
            }
        }
        self.decoders.insert(codec, dec);
        res.map(|_| done.n)
    }

    /// Planar 8-bit 4:4:4 (yuv444p, or gbrp: G, B, R planes with the identity matrix): the three
    /// planes into pinned staging (pitch w), then the 4:4:4 kernel (the NVDEC path's).
    #[allow(clippy::too_many_arguments)]
    fn convert_444(
        &mut self,
        f: &ff::AVFrame,
        pts: i64,
        t: &Target,
        (oh, ow): (u32, u32),
        crop: Option<[f32; 4]>,
        done: &mut Done,
        gbr: bool,
        full: bool,
    ) -> Result<(), String> {
        let (w, h) = (f.width as usize, f.height as usize);
        let bytes = 3 * w * h;
        let cu = self.cuda.as_mut().expect("convert_444: a CUDA worker");
        let i = cu.buffers(bytes)?;
        let host = cu.ring[i].0.as_ptr();
        // gbrp's data[0..3] are G, B, R: as Y, Cb, Cr under the identity matrix.
        // SAFETY: the pinned region holds >= 3 w h bytes; each plane has h rows of >= w bytes.
        unsafe {
            for p in 0..3 {
                for y in 0..h {
                    ptr::copy_nonoverlapping(
                        f.data[p].add(y * f.linesize[p] as usize),
                        host.add(p * w * h + y * w),
                        w,
                    );
                }
            }
        }
        let (pinned, dev, ev) = &mut cu.ring[i];
        // SAFETY: `pinned` holds `bytes` initialised bytes; `dev` >= bytes.
        let hostb = unsafe { std::slice::from_raw_parts(pinned.as_ptr() as *const u8, bytes) };
        cu.stream
            .memcpy_htod(hostb, &mut dev.slice_mut(0..bytes))
            .map_err(|e| e.to_string())?;
        let matrix = if gbr {
            Matrix::Identity
        } else {
            Matrix::from_h273(f.colorspace as u8)
        };
        let color = ColorParams::new(matrix, full || gbr).with_pad(self.pad);
        if let Some(k) = &mut self.keep {
            // SAFETY: fully written by the copy below.
            let mut d = unsafe { cu.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
            cu.stream
                .memcpy_dtod(&dev.slice(0..bytes), &mut d)
                .map_err(|e| e.to_string())?;
            k.insert(
                pts,
                crate::video_pool::PooledFrame {
                    data: d,
                    width: w as u32,
                    height: h as u32,
                    format: forebay_gpu::FrameFormat::Yuv444,
                    color,
                },
            );
        }
        let (py, _g) = cudarc::driver::DevicePtr::device_ptr(&*dev, &cu.stream);
        let (pu, pv) = (py + (w * h) as u64, py + (2 * w * h) as u64);
        let planes = forebay_gpu::color::Planes::Yuv444 {
            y: py,
            u: pu,
            v: pv,
        };
        for &dst in &t.dst {
            // SAFETY: planes are w x h each in `dev` (pitch w); dst is an output frame (3 x oh x ow)
            // inside the batch buffer; both on this worker's stream.
            unsafe {
                cu.convert.launch(
                    cu.stream.cu_stream(),
                    planes,
                    w as i32,
                    w as i32,
                    h as i32,
                    dst,
                    ow as i32,
                    oh as i32,
                    true,
                    &color,
                    crop,
                )
            }?;
        }
        match ev {
            Some(e) => e.record(&cu.stream).map_err(|e| e.to_string())?,
            None => *ev = Some(cu.stream.record_event(None).map_err(|e| e.to_string())?),
        }
        done.n += t.dst.len();
        Ok(())
    }

    /// A worker without CUDA: convert + resize the decoded picture on this thread straight into
    /// its host output frames (the GPU kernel's maths: [`crate::video_color::convert_host`]).
    #[allow(clippy::too_many_arguments)]
    fn convert_host(
        &mut self,
        f: &ff::AVFrame,
        t: &Target,
        (oh, ow): (u32, u32),
        crop: Option<[f32; 4]>,
        done: &mut Done,
        is444: bool,
        gbr: bool,
        full: bool,
    ) -> Result<(), String> {
        let (w, h) = (f.width as usize, f.height as usize);
        let ch = if is444 { h } else { h.div_ceil(2) };
        // SAFETY: a decoded frame's planes hold h luma rows / ch chroma rows of their (positive)
        // linesizes; they stay valid until the frame is unreferenced after this call.
        let plane = |p: usize, rows: usize| unsafe {
            let pitch = f.linesize[p] as usize;
            (std::slice::from_raw_parts(f.data[p], pitch * rows), pitch)
        };
        let planes = crate::video_color::HostPlanes {
            y: plane(0, h),
            u: plane(1, ch),
            v: plane(2, ch),
            half: !is444,
        };
        let matrix = if gbr {
            Matrix::Identity
        } else {
            Matrix::from_h273(f.colorspace as u8)
        };
        let color = ColorParams::new(matrix, full || gbr).with_pad(self.pad);
        let n = 3 * (oh * ow) as usize;
        // (a frame shown in several clips: converted once, then copied)
        let Some((&first, rest)) = t.dst.split_first() else {
            return Ok(());
        };
        // SAFETY: each dst is an output frame (3 x oh x ow bytes) of the host batch, this item's
        // slot alone (no other worker writes it); the frames of one target are distinct.
        let out = unsafe { std::slice::from_raw_parts_mut(first as *mut u8, n) };
        crate::video_color::convert_host(
            planes,
            w,
            h,
            out,
            ow as usize,
            oh as usize,
            true,
            &color,
            crop,
        );
        for &dst in rest {
            // SAFETY: as above (distinct frames: the copy does not overlap its source).
            unsafe { std::ptr::copy_nonoverlapping(first as *const u8, dst as *mut u8, n) };
        }
        done.n += t.dst.len();
        Ok(())
    }

    fn convert(
        &mut self,
        f: &ff::AVFrame,
        targets: &HashMap<i64, Target>,
        (oh, ow): (u32, u32),
        crop: Option<[f32; 4]>,
        done: &mut Done,
    ) -> Result<(), String> {
        let pts = if f.pts != ff::AV_NOPTS_VALUE {
            f.pts
        } else {
            f.best_effort_timestamp
        };
        let Some(t) = targets.get(&pts) else {
            return Ok(());
        };
        // Once per timestamp: re-encoded streams can repeat a PTS (the CPU decoder then emitted a
        // target twice: "produced 10 of 8 frames" on the face tracks' pre-cut videos).
        if !done.seen.insert(pts) {
            return Ok(());
        }
        let fmt = f.format;
        let full = fmt == ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
            || f.color_range == ff::AVColorRange::AVCOL_RANGE_JPEG;
        use ff::AVPixelFormat as Px;
        let p444 = [
            Px::AV_PIX_FMT_YUV444P,
            Px::AV_PIX_FMT_YUVJ444P,
            Px::AV_PIX_FMT_GBRP,
        ];
        let is444 = p444.iter().any(|&p| fmt == p as i32);
        if !is444
            && fmt != ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32
            && fmt != ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
        {
            return Err(format!(
                "CPU decode: pixel format {fmt} (8-bit 4:2:0 / 4:4:4 / GBR only)"
            ));
        }
        let gbr = fmt == Px::AV_PIX_FMT_GBRP as i32;
        if self.cuda.is_none() {
            return self.convert_host(f, t, (oh, ow), crop, done, is444, gbr, full);
        }
        if is444 {
            return self.convert_444(f, pts, t, (oh, ow), crop, done, gbr, full);
        }
        let (w, h) = (f.width as usize, f.height as usize);
        // NV12 at an even pitch: Y rows, then interleaved U/V rows (what an NVDEC surface holds).
        let (pw, he) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let bytes = pw * he + pw * he / 2;
        let cu = self.cuda.as_mut().expect("convert: a CUDA worker");
        let i = cu.buffers(bytes)?;
        let host = cu.ring[i].0.as_ptr();
        // SAFETY: the pinned region holds >= bytes; the frame's planes hold h luma / ceil(h/2) chroma
        // rows of their linesizes (>= w / ceil(w/2) bytes); this ring slot's GPU work has completed.
        unsafe {
            for y in 0..h {
                ptr::copy_nonoverlapping(
                    f.data[0].add(y * f.linesize[0] as usize),
                    host.add(y * pw),
                    w,
                );
            }
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let uv = host.add(pw * he);
            for y in 0..ch {
                // Row slices and zipped iterators: the compiler vectorises the interleave (a raw
                // pointer loop ran at a tenth of the speed).
                let u = std::slice::from_raw_parts(f.data[1].add(y * f.linesize[1] as usize), cw);
                let v = std::slice::from_raw_parts(f.data[2].add(y * f.linesize[2] as usize), cw);
                let row = std::slice::from_raw_parts_mut(uv.add(y * pw), 2 * cw);
                for ((o, a), b) in row.as_chunks_mut::<2>().0.iter_mut().zip(u).zip(v) {
                    *o = [*a, *b];
                }
            }
        }
        let (pinned, dev, ev) = &mut cu.ring[i];
        // SAFETY: `pinned` holds `bytes` initialised bytes; `dev` >= bytes.
        let host = unsafe { std::slice::from_raw_parts(pinned.as_ptr() as *const u8, bytes) };
        cu.stream
            .memcpy_htod(host, &mut dev.slice_mut(0..bytes))
            .map_err(|e| e.to_string())?;
        let matrix = Matrix::from_h273(f.colorspace as u8);
        let color = ColorParams::new(matrix, full).with_pad(self.pad);
        if let Some(k) = &mut self.keep {
            // SAFETY: fully written by the copy below.
            let mut d = unsafe { cu.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
            cu.stream
                .memcpy_dtod(&dev.slice(0..bytes), &mut d)
                .map_err(|e| e.to_string())?;
            k.insert(
                pts,
                crate::video_pool::PooledFrame {
                    data: d,
                    width: w as u32,
                    height: h as u32,
                    format: forebay_gpu::FrameFormat::Nv12Even,
                    color,
                },
            );
        }
        let (src, _g) = cudarc::driver::DevicePtr::device_ptr(&*dev, &cu.stream);
        let chroma = src + (pw * he) as u64;
        let planes = forebay_gpu::color::Planes::Nv12 { luma: src, chroma };
        for &dst in &t.dst {
            // SAFETY: src / chroma hold the NV12 frame (pitch pw, he rows + he / 2 chroma rows); dst
            // is a 3 x oh x ow output frame inside the batch buffer; both on this worker's stream.
            unsafe {
                cu.convert.launch(
                    cu.stream.cu_stream(),
                    planes,
                    pw as i32,
                    w as i32,
                    h as i32,
                    dst,
                    ow as i32,
                    oh as i32,
                    true,
                    &color,
                    crop,
                )
            }?;
        }
        match ev {
            Some(e) => e.record(&cu.stream).map_err(|e| e.to_string())?,
            None => *ev = Some(cu.stream.record_event(None).map_err(|e| e.to_string())?),
        }
        done.n += t.dst.len();
        Ok(())
    }
}

/// Decode an AVIF still image (its AV1 item, libdav1d) to packed 8-bit RGB `out` (w x h x 3).
/// Returns (width, height).
pub fn decode_avif_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32), String> {
    thread_local! {
        static DEC: std::cell::RefCell<Option<CpuDecoder>> = const { std::cell::RefCell::new(None) };
    }
    let a = forebay_codec::image::avif::parse(b).map_err(|e| e.to_string())?;
    let need = a.width as usize * a.height as usize * 3;
    if out.len() < need {
        return Err(format!("avif: output {} < {need} bytes", out.len()));
    }
    let mut data = a.config_obus.clone();
    data.extend_from_slice(&a.data);
    DEC.with(|d| {
        let mut d = d.borrow_mut();
        if d.is_none() {
            *d = Some(CpuDecoder::new(VideoCodec::Av1, &[])?);
        }
        let dec = d.as_mut().unwrap();
        let mut got = None;
        let mut on_frame = |f: &ff::AVFrame| -> Result<(), String> {
            // SAFETY: a decoded frame's planes / strides are valid for its size and format.
            unsafe {
                let (w, h) = (f.width as usize, f.height as usize);
                let fmt = f.format;
                // Without an nclx box, the AV1 sequence header's colour (as libavif): its matrix,
                // else BT.601; its range.
                let matrix = a.matrix.unwrap_or(match f.colorspace as u16 {
                    2 => 6, // (unspecified)
                    m => m,
                });
                let full_range = a
                    .full_range
                    .unwrap_or(f.color_range == ff::AVColorRange::AVCOL_RANGE_JPEG);
                if fmt == ff::AVPixelFormat::AV_PIX_FMT_GRAY8 as i32 {
                    // Monochrome (4:0:0): Y in all three channels.
                    let (w, h, ys) = (f.width as usize, f.height as usize, f.linesize[0] as usize);
                    if w != a.width as usize || h != a.height as usize {
                        return Err(format!(
                            "avif: decoded {w} x {h}, ispe {} x {}",
                            a.width, a.height
                        ));
                    }
                    let y = std::slice::from_raw_parts(f.data[0], ys * h);
                    for r in 0..h {
                        for c in 0..w {
                            let v = y[r * ys + c] as f32;
                            let v = if full_range {
                                v
                            } else {
                                (v - 16.0) * 255.0 / 219.0
                            };
                            let v = v.round().clamp(0.0, 255.0) as u8;
                            out[(r * w + c) * 3..(r * w + c) * 3 + 3].fill(v);
                        }
                    }
                    got = Some((w as u32, h as u32));
                    return Ok(());
                }
                let (ssx, ssy) = if fmt == ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32
                    || fmt == ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
                {
                    (true, true)
                } else if fmt == ff::AVPixelFormat::AV_PIX_FMT_YUV422P as i32 {
                    (true, false)
                } else if fmt == ff::AVPixelFormat::AV_PIX_FMT_YUV444P as i32 {
                    (false, false)
                } else {
                    return Err(format!(
                        "avif: pixel format {fmt} (8-bit 4:2:0 / 4:2:2 / 4:4:4 only)"
                    ));
                };
                if w != a.width as usize || h != a.height as usize {
                    return Err(format!(
                        "avif: decoded {w} x {h}, ispe {} x {}",
                        a.width, a.height
                    ));
                }
                let (ys, cs) = (f.linesize[0] as usize, f.linesize[1] as usize);
                let ch = if ssy { h.div_ceil(2) } else { h };
                let y = std::slice::from_raw_parts(f.data[0], ys * h);
                let u = std::slice::from_raw_parts(f.data[1], cs * ch);
                let v = std::slice::from_raw_parts(f.data[2], cs * ch);
                forebay_codec::image::avif::yuv_to_rgb(
                    y,
                    ys,
                    u,
                    v,
                    cs,
                    (w, h),
                    (ssx, ssy),
                    matrix,
                    full_range,
                    out,
                );
                got = Some((w as u32, h as u32));
            }
            Ok(())
        };
        dec.send(&data, 0, &mut on_frame)?;
        dec.finish(&mut on_frame)?;
        got.ok_or_else(|| "avif: no picture decoded".to_string())
    })
}

/// Decode an AVIF's AV1 item without the RGB conversion (timing: examples/avif_bench).
pub fn decode_avif_planes_only(b: &[u8]) -> Result<(), String> {
    let a = forebay_codec::image::avif::parse(b).map_err(|e| e.to_string())?;
    let mut dec = CpuDecoder::new(VideoCodec::Av1, &[])?;
    let mut data = a.config_obus.clone();
    data.extend_from_slice(&a.data);
    let mut f = |_: &ff::AVFrame| -> Result<(), String> { Ok(()) };
    dec.send(&data, 0, &mut f)?;
    dec.finish(&mut f)
}
