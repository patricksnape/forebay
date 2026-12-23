//! In-process libavcodec decoding (feature `libav`): [`CpuDecoder`], one software decoder (H.264, HEVC, AV1
//! through libdav1d, VP9, VP8 or MPEG-4 Part 2) fed whole access units (H.264 / HEVC as Annex-B); with the `image`
//! feature also AVIF still images
//! (`decode_avif_rgb`: the AV1 item decoded here, then `crate::image::avif::yuv_to_rgb`).
use std::ptr;

use ffmpeg_sys_next as ff;

/// The codecs [`CpuDecoder`] decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Av1,
    Vp9,
    Vp8,
    /// MPEG-4 Part 2.
    Mpeg4,
}

/// One libavcodec software decoder (one thread), reused across runs.
pub struct CpuDecoder {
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
    /// with its sequence header; H.264 / HEVC parameter sets and MPEG-4 Part 2's VOL headers ride in the packets
    /// instead, and VP8 / VP9 need none).
    pub fn new(codec: Codec, extradata: &[u8]) -> Result<Self, String> {
        // SAFETY: plain libavcodec allocation calls; results are checked.
        unsafe {
            let dec = match codec {
                Codec::H264 => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_H264),
                Codec::Hevc => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_HEVC),
                // libdav1d (software): libavcodec's native AV1 decoder needs a hardware accelerator.
                Codec::Av1 => ff::avcodec_find_decoder_by_name(c"libdav1d".as_ptr()),
                Codec::Vp9 => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_VP9),
                Codec::Vp8 => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_VP8),
                Codec::Mpeg4 => ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_MPEG4),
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
            if codec == Codec::Av1 && !extradata.is_empty() {
                let pad = ff::AV_INPUT_BUFFER_PADDING_SIZE as usize;
                let buf = ff::av_mallocz(extradata.len() + pad) as *mut u8;
                if buf.is_null() {
                    return Err("av_mallocz".into());
                }
                ptr::copy_nonoverlapping(extradata.as_ptr(), buf, extradata.len());
                (*ctx).extradata = buf;
                (*ctx).extradata_size = extradata.len() as i32;
            }
            if codec == Codec::Hevc {
                // (or it makes up what a damaged slice held; H.264 streams need that where they start at a picture
                // whose references came before it)
                (*ctx).err_recognition |= ff::AV_EF_EXPLODE;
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
    pub fn send(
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
                let res = match (*self.frame).decode_error_flags {
                    0 => out(&*self.frame),
                    e => Err(format!(
                        "the video is damaged at the picture at {} (libavcodec's error flags {e:#x})",
                        (*self.frame).pts
                    )),
                };
                ff::av_frame_unref(self.frame);
                res?;
            }
        }
    }

    /// End of a run: drain the remaining frames, then reset for the next run.
    pub fn finish(
        &mut self,
        out: &mut dyn FnMut(&ff::AVFrame) -> Result<(), String>,
    ) -> Result<(), String> {
        let r = self.send(&[], 0, out);
        // SAFETY: context is open.
        unsafe { ff::avcodec_flush_buffers(self.ctx) };
        r
    }

    /// Reset after a failed run: drop the frames and state of the run.
    pub fn flush(&mut self) {
        // SAFETY: context is open.
        unsafe { ff::avcodec_flush_buffers(self.ctx) };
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

#[cfg(feature = "image")]
/// Decode an AVIF still image (its AV1 item, libdav1d) to packed 8-bit RGB `out` (w x h x 3).
/// Returns (width, height).
pub fn decode_avif_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32), String> {
    thread_local! {
        static DEC: std::cell::RefCell<Option<CpuDecoder>> = const { std::cell::RefCell::new(None) };
    }
    let a = crate::image::avif::parse(b).map_err(|e| e.to_string())?;
    let need = a.width as usize * a.height as usize * 3;
    if out.len() < need {
        return Err(format!("avif: output {} < {need} bytes", out.len()));
    }
    let mut data = a.config_obus.clone();
    data.extend_from_slice(&a.data);
    DEC.with(|d| {
        let mut d = d.borrow_mut();
        if d.is_none() {
            *d = Some(CpuDecoder::new(Codec::Av1, &[])?);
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
                crate::image::avif::yuv_to_rgb(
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

#[cfg(feature = "image")]
/// Decode an AVIF's AV1 item without the RGB conversion (timing: examples/avif_bench).
pub fn decode_avif_planes_only(b: &[u8]) -> Result<(), String> {
    let a = crate::image::avif::parse(b).map_err(|e| e.to_string())?;
    let mut dec = CpuDecoder::new(Codec::Av1, &[])?;
    let mut data = a.config_obus.clone();
    data.extend_from_slice(&a.data);
    let mut f = |_: &ff::AVFrame| -> Result<(), String> { Ok(()) };
    dec.send(&data, 0, &mut f)?;
    dec.finish(&mut f)
}
