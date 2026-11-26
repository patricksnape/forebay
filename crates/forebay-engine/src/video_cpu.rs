//! CPU video decoding (libavcodec) for the video lane: the "decode on CPU" counterpart of the image
//! lane's CPU resize, and extra decode capacity next to NVDEC ("hybrid").
//!
//! A CPU worker decodes an item's runs with libavcodec (one thread per decoder, many workers),
//! writes each wanted frame as NV12 into pinned staging, uploads it, and runs the *same* NV12 -> RGB
//! and resize kernel the NVDEC path uses. H.264 / HEVC decoding is bit-exact across conforming
//! decoders, so a clip comes out byte-identical whichever decoder handled it.
use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use ffmpeg_sys_next as ff;
use forebay_core::arena::Region;
use forebay_cuda::pinned::PinnedRegion;
use forebay_cuda::{ColorParams, Matrix};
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
    /// Device address of each output frame (3 x H x W planar RGB) that shows this pts.
    pub dst: Vec<u64>,
}

/// A CPU decode worker: decoders by codec, pinned NV12 staging + device scratch ring, the kernel.
pub(crate) struct CpuWorker {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    kernel_crop: CudaFunction,
    kernel_444: CudaFunction,
    decoders: HashMap<VideoCodec, CpuDecoder>,
    ring: Vec<(PinnedRegion, CudaSlice<u8>, Option<CudaEvent>)>,
    slot: usize,
    /// Crops: samples outside the frame get this colour (padding) instead of edge pixels.
    pad: Option<[u8; 3]>,
    /// Decoded pool fill in progress: each target frame's uploaded raw planes, by pts.
    keep: Option<HashMap<i64, crate::video_pool::PooledFrame>>,
}

impl CpuWorker {
    pub fn new(ctx: Arc<CudaContext>, pad: Option<[u8; 3]>) -> Result<Self, String> {
        let stream = ctx.new_stream().map_err(|e| e.to_string())?;
        let kernel = forebay_cuda::kernels::nv12_to_rgb(&ctx).map_err(|e| e.to_string())?;
        let kernel_crop =
            forebay_cuda::kernels::nv12_to_rgb_crop(&ctx).map_err(|e| e.to_string())?;
        let kernel_444 =
            forebay_cuda::kernels::yuv444_to_rgb_crop(&ctx).map_err(|e| e.to_string())?;
        Ok(CpuWorker {
            ctx,
            stream,
            kernel,
            kernel_crop,
            kernel_444,
            decoders: HashMap::new(),
            ring: Vec::new(),
            slot: 0,
            pad,
            keep: None,
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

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
        self.keep = keep.then(HashMap::new);
        let mut dec = match self.decoders.remove(&codec) {
            Some(d) => d,
            None => CpuDecoder::new(codec, extradata)?,
        };
        let mut done = 0usize;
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
        res.map(|_| done)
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
        done: &mut usize,
        gbr: bool,
        full: bool,
    ) -> Result<(), String> {
        let (w, h) = (f.width as usize, f.height as usize);
        let bytes = 3 * w * h;
        let i = self.buffers(bytes)?;
        let host = self.ring[i].0.as_ptr();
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
        let (pinned, dev, ev) = &mut self.ring[i];
        // SAFETY: `pinned` holds `bytes` initialised bytes; `dev` >= bytes.
        let hostb = unsafe { std::slice::from_raw_parts(pinned.as_ptr() as *const u8, bytes) };
        self.stream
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
            let mut d = unsafe { self.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
            self.stream
                .memcpy_dtod(&dev.slice(0..bytes), &mut d)
                .map_err(|e| e.to_string())?;
            k.insert(
                pts,
                crate::video_pool::PooledFrame {
                    data: d,
                    width: w as u32,
                    height: h as u32,
                    format: forebay_cuda::FrameFormat::Yuv444,
                    color,
                },
            );
        }
        let (py, _g) = cudarc::driver::DevicePtr::device_ptr(&*dev, &self.stream);
        let (pu, pv) = (py + (w * h) as u64, py + (2 * w * h) as u64);
        let (pitch, sw, sh, dw, dh, planar) =
            (w as i32, w as i32, h as i32, ow as i32, oh as i32, 1i32);
        let r = crop.unwrap_or([0.0, 0.0, w as f32, h as f32]);
        for &dst in &t.dst {
            let cfg = LaunchConfig {
                grid_dim: (ow.div_ceil(32), oh.div_ceil(8), 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.stream.launch_builder(&self.kernel_444);
            b.arg(&py)
                .arg(&pu)
                .arg(&pv)
                .arg(&pitch)
                .arg(&sw)
                .arg(&sh)
                .arg(&dst);
            b.arg(&dw).arg(&dh).arg(&planar).arg(&color);
            b.arg(&r[0]).arg(&r[1]).arg(&r[2]).arg(&r[3]);
            // SAFETY: matches yuv444_to_rgb_crop; planes are w x h each in `dev`; dst is an output
            // frame (3 x oh x ow) inside the batch buffer.
            unsafe { b.launch(cfg) }.map_err(|e| e.to_string())?;
        }
        match ev {
            Some(e) => e.record(&self.stream).map_err(|e| e.to_string())?,
            None => *ev = Some(self.stream.record_event(None).map_err(|e| e.to_string())?),
        }
        *done += t.dst.len();
        Ok(())
    }

    fn convert(
        &mut self,
        f: &ff::AVFrame,
        targets: &HashMap<i64, Target>,
        (oh, ow): (u32, u32),
        crop: Option<[f32; 4]>,
        done: &mut usize,
    ) -> Result<(), String> {
        let pts = if f.pts != ff::AV_NOPTS_VALUE {
            f.pts
        } else {
            f.best_effort_timestamp
        };
        let Some(t) = targets.get(&pts) else {
            return Ok(());
        };
        let fmt = f.format;
        let full = fmt == ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
            || f.color_range == ff::AVColorRange::AVCOL_RANGE_JPEG;
        use ff::AVPixelFormat as Px;
        let p444 = [
            Px::AV_PIX_FMT_YUV444P,
            Px::AV_PIX_FMT_YUVJ444P,
            Px::AV_PIX_FMT_GBRP,
        ];
        if p444.iter().any(|&p| fmt == p as i32) {
            let gbr = fmt == Px::AV_PIX_FMT_GBRP as i32;
            return self.convert_444(f, pts, t, (oh, ow), crop, done, gbr, full);
        }
        if fmt != ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32
            && fmt != ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
        {
            return Err(format!(
                "CPU decode: pixel format {fmt} (8-bit 4:2:0 / 4:4:4 / GBR only)"
            ));
        }
        let (w, h) = (f.width as usize, f.height as usize);
        // NV12 at an even pitch: Y rows, then interleaved U/V rows (what an NVDEC surface holds).
        let (pw, he) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let bytes = pw * he + pw * he / 2;
        let i = self.buffers(bytes)?;
        let host = self.ring[i].0.as_ptr();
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
                let u = f.data[1].add(y * f.linesize[1] as usize);
                let v = f.data[2].add(y * f.linesize[2] as usize);
                let row = uv.add(y * pw);
                for x in 0..cw {
                    *row.add(2 * x) = *u.add(x);
                    *row.add(2 * x + 1) = *v.add(x);
                }
            }
        }
        let (pinned, dev, ev) = &mut self.ring[i];
        // SAFETY: `pinned` holds `bytes` initialised bytes; `dev` >= bytes.
        let host = unsafe { std::slice::from_raw_parts(pinned.as_ptr() as *const u8, bytes) };
        self.stream
            .memcpy_htod(host, &mut dev.slice_mut(0..bytes))
            .map_err(|e| e.to_string())?;
        let matrix = Matrix::from_h273(f.colorspace as u8);
        let color = ColorParams::new(matrix, full).with_pad(self.pad);
        if let Some(k) = &mut self.keep {
            // SAFETY: fully written by the copy below.
            let mut d = unsafe { self.stream.alloc::<u8>(bytes) }.map_err(|e| e.to_string())?;
            self.stream
                .memcpy_dtod(&dev.slice(0..bytes), &mut d)
                .map_err(|e| e.to_string())?;
            k.insert(
                pts,
                crate::video_pool::PooledFrame {
                    data: d,
                    width: w as u32,
                    height: h as u32,
                    format: forebay_cuda::FrameFormat::Nv12Even,
                    color,
                },
            );
        }
        let (src, _g) = cudarc::driver::DevicePtr::device_ptr(&*dev, &self.stream);
        let chroma = src + (pw * he) as u64;
        let (pitch, sw, sh, dw, dh, planar) =
            (pw as i32, w as i32, h as i32, ow as i32, oh as i32, 1i32);
        for &dst in &t.dst {
            let cfg = LaunchConfig {
                grid_dim: (ow.div_ceil(32), oh.div_ceil(8), 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            let mut b = match crop {
                Some(_) => self.stream.launch_builder(&self.kernel_crop),
                None => self.stream.launch_builder(&self.kernel),
            };
            b.arg(&src)
                .arg(&chroma)
                .arg(&pitch)
                .arg(&sw)
                .arg(&sh)
                .arg(&dst)
                .arg(&dw)
                .arg(&dh)
                .arg(&planar)
                .arg(&color);
            let r = crop.unwrap_or_default();
            if crop.is_some() {
                b.arg(&r[0]).arg(&r[1]).arg(&r[2]).arg(&r[3]);
            }
            // SAFETY: arguments match nv12_to_rgb(src, chroma, pitch, sw, sh, dst, dw, dh, planar,
            // color); src/chroma hold the NV12 frame (pitch pw, he rows + he/2 chroma rows); dst is
            // a 3 x oh x ow output frame inside the batch buffer.
            unsafe { b.launch(cfg) }.map_err(|e| e.to_string())?;
        }
        match ev {
            Some(e) => e.record(&self.stream).map_err(|e| e.to_string())?,
            None => *ev = Some(self.stream.record_event(None).map_err(|e| e.to_string())?),
        }
        *done += t.dst.len();
        Ok(())
    }
}

/// Decode an AVIF still image (its AV1 item, libdav1d) to packed 8-bit RGB `out` (w x h x 3).
/// Returns (width, height).
pub fn decode_avif_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32), String> {
    thread_local! {
        static DEC: std::cell::RefCell<Option<CpuDecoder>> = const { std::cell::RefCell::new(None) };
    }
    let a = forebay_image::avif::parse(b).map_err(|e| e.to_string())?;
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
                forebay_image::avif::yuv_to_rgb(
                    y,
                    ys,
                    u,
                    v,
                    cs,
                    (w, h),
                    (ssx, ssy),
                    a.matrix,
                    a.full_range,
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
    let a = forebay_image::avif::parse(b).map_err(|e| e.to_string())?;
    let mut dec = CpuDecoder::new(VideoCodec::Av1, &[])?;
    let mut data = a.config_obus.clone();
    data.extend_from_slice(&a.data);
    let mut f = |_: &ff::AVFrame| -> Result<(), String> { Ok(()) };
    dec.send(&data, 0, &mut f)?;
    dec.finish(&mut f)
}
