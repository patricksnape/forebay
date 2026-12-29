//! The in-process NVENC encodes. [`transcode`] does what `ffmpeg -i SRC -map 0:v:0 -map 0:a? [-vf scale] -fps_mode passthrough
//! -c:v h264_nvenc -preset p4 -rc vbr -cq CRF -b:v 0 [-forced-idr 1 -g 100000 -no-scenecut 1
//! -force_key_frames expr:gte(t,n_forced*GOP)] -pix_fmt yuv420p -c:a copy -movflags +faststart DST` does, through
//! libavformat / libavcodec / libswscale. [`encode_frames`] encodes RGB frames held in memory with the same
//! settings, as `ffmpeg -f rawvideo -pix_fmt rgb24 -i - ...` does with h264_nvenc.
use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;

use ffmpeg_sys_next as ff;

use crate::{VideoEncode, scaled_size};

pub(crate) fn err(r: i32, what: &str) -> String {
    let mut buf = [0 as std::ffi::c_char; 256];
    // SAFETY: av_strerror writes a NUL-terminated message of at most buf.len() bytes.
    unsafe { ff::av_strerror(r, buf.as_mut_ptr(), buf.len()) };
    // SAFETY: NUL-terminated by av_strerror.
    let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
    format!("{what}: {msg}")
}

pub(crate) fn check(r: i32, what: &str) -> Result<i32, String> {
    if r < 0 { Err(err(r, what)) } else { Ok(r) }
}

/// FFmpeg's messages at error level only (as `ffmpeg -loglevel error`): its info lines ("Starting second pass")
/// would otherwise print for every encode. Process-wide, for forebay's own FFmpeg.
pub(crate) fn quiet() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: sets an integer in FFmpeg's logging state.
    ONCE.call_once(|| unsafe { ff::av_log_set_level(ff::AV_LOG_ERROR) });
}

pub(crate) fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes())
        .map_err(|_| format!("{}: NUL in path", p.display()))
}

/// Every FFmpeg object of one transcode, freed on drop (null fields are skipped by FFmpeg's free functions).
struct Job {
    ic: *mut ff::AVFormatContext,
    oc: *mut ff::AVFormatContext,
    dec: *mut ff::AVCodecContext,
    enc: *mut ff::AVCodecContext,
    sws: *mut ff::SwsContext,
    pkt: *mut ff::AVPacket,
    frame: *mut ff::AVFrame,
    scaled: *mut ff::AVFrame,
    opened_output: bool,
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: each pointer is null or owned by this job; FFmpeg's free functions accept null.
        unsafe {
            ff::av_frame_free(&mut self.scaled);
            ff::av_frame_free(&mut self.frame);
            ff::av_packet_free(&mut self.pkt);
            ff::sws_freeContext(self.sws);
            ff::avcodec_free_context(&mut self.enc);
            ff::avcodec_free_context(&mut self.dec);
            if !self.oc.is_null() {
                if self.opened_output {
                    ff::avio_closep(&mut (*self.oc).pb);
                }
                ff::avformat_free_context(self.oc);
            }
            ff::avformat_close_input(&mut self.ic);
        }
    }
}

/// The forced-keyframe rule of `-force_key_frames expr:gte(t,n_forced*GOP)`.
struct Keyframes {
    gop: Option<f64>,
    forced: u64,
}

impl Keyframes {
    fn force(&mut self, t: f64) -> bool {
        match self.gop {
            Some(g) if t >= self.forced as f64 * g => {
                self.forced += 1;
                true
            }
            _ => false,
        }
    }
}

pub(crate) fn transcode(src: &Path, dst: &Path, spec: &VideoEncode) -> Result<(), String> {
    quiet();
    let (csrc, cdst) = (cpath(src)?, cpath(dst)?);
    let mut j = Job {
        ic: ptr::null_mut(),
        oc: ptr::null_mut(),
        dec: ptr::null_mut(),
        enc: ptr::null_mut(),
        sws: ptr::null_mut(),
        pkt: ptr::null_mut(),
        frame: ptr::null_mut(),
        scaled: ptr::null_mut(),
        opened_output: false,
    };
    // SAFETY: FFmpeg's C API, used as documented; every object lives in `j` until it is dropped, and every
    // result is checked before use.
    unsafe { run(&mut j, &csrc, &cdst, spec) }.map_err(|e| format!("{}: {e}", src.display()))
}

unsafe fn set(obj: *mut std::ffi::c_void, key: &CStr, value: &str) -> Result<(), String> {
    let v = CString::new(value).unwrap();
    // SAFETY: obj is an AVOptions-enabled object (a codec context's priv_data).
    check(
        unsafe { ff::av_opt_set(obj, key.as_ptr(), v.as_ptr(), 0) },
        &key.to_string_lossy(),
    )
    .map(|_| ())
}

unsafe fn run(j: &mut Job, src: &CStr, dst: &CStr, spec: &VideoEncode) -> Result<(), String> {
    // SAFETY: (the whole function) see transcode.
    unsafe {
        check(
            ff::avformat_open_input(&mut j.ic, src.as_ptr(), ptr::null(), ptr::null_mut()),
            "open",
        )?;
        check(
            ff::avformat_find_stream_info(j.ic, ptr::null_mut()),
            "stream info",
        )?;
        let ic = &*j.ic;
        let streams = std::slice::from_raw_parts(ic.streams, ic.nb_streams as usize);
        // -map 0:v:0: the first video stream; -map 0:a?: every audio stream.
        let vi = streams
            .iter()
            .position(|&s| (*(*s).codecpar).codec_type == ff::AVMediaType::AVMEDIA_TYPE_VIDEO)
            .ok_or("no video stream")?;
        let ist = streams[vi];
        let par = &*(*ist).codecpar;

        let decoder = ff::avcodec_find_decoder(par.codec_id);
        if decoder.is_null() {
            return Err(format!("no decoder for {:?} in this FFmpeg", par.codec_id));
        }
        j.dec = ff::avcodec_alloc_context3(decoder);
        check(
            ff::avcodec_parameters_to_context(j.dec, (*ist).codecpar),
            "decoder parameters",
        )?;
        (*j.dec).pkt_timebase = (*ist).time_base;
        (*j.dec).thread_count = 0;
        check(
            ff::avcodec_open2(j.dec, decoder, ptr::null_mut()),
            "open decoder",
        )?;

        let (iw, ih) = (par.width as u32, par.height as u32);
        let (ow, oh) = spec.short_side.map_or((iw, ih), |s| scaled_size(iw, ih, s));

        // The scale filter's SAR: the input's, corrected for the change of shape.
        let sar = par.sample_aspect_ratio;
        let framerate = ff::av_guess_frame_rate(j.ic, ist, ptr::null_mut());
        let vost = open_encoder(j, dst, (ow, oh), (*ist).time_base, framerate, spec, |enc| {
            if sar.num > 0 && (ow, oh) != (iw, ih) {
                ff::av_reduce(
                    &mut enc.sample_aspect_ratio.num,
                    &mut enc.sample_aspect_ratio.den,
                    sar.num as i64 * oh as i64 * iw as i64,
                    sar.den as i64 * ow as i64 * ih as i64,
                    i32::MAX as i64,
                );
            } else {
                enc.sample_aspect_ratio = sar;
            }
            enc.color_range = par.color_range;
            enc.color_primaries = par.color_primaries;
            enc.color_trc = par.color_trc;
            enc.colorspace = par.color_space;
            enc.chroma_sample_location = par.chroma_location;
        })?;
        let oc = j.oc;
        // Audio streams copied (input index -> output stream).
        let mut audio: Vec<Option<*mut ff::AVStream>> = vec![None; streams.len()];
        for (i, &s) in streams.iter().enumerate() {
            if (*(*s).codecpar).codec_type == ff::AVMediaType::AVMEDIA_TYPE_AUDIO {
                let os = ff::avformat_new_stream(oc, ptr::null());
                if os.is_null() {
                    return Err("new stream".into());
                }
                check(
                    ff::avcodec_parameters_copy((*os).codecpar, (*s).codecpar),
                    "audio stream parameters",
                )?;
                (*(*os).codecpar).codec_tag = 0;
                (*os).time_base = (*s).time_base;
                audio[i] = Some(os);
            }
        }
        copy_display_matrix(&*(*ist).codecpar, &mut *(*vost).codecpar)?;
        write_header(j, dst)?;

        // ffmpeg's default: the output starts at 0 (every stream shifted by the file's start time).
        let start = if ic.start_time == ff::AV_NOPTS_VALUE {
            0
        } else {
            ic.start_time
        };
        let offset = |tb: ff::AVRational| ff::av_rescale_q(start, ff::AV_TIME_BASE_Q, tb);
        let voff = offset((*ist).time_base);
        let tb = (*ist).time_base;
        let mut kf = Keyframes {
            gop: spec.gop,
            forced: 0,
        };

        j.pkt = ff::av_packet_alloc();
        j.frame = ff::av_frame_alloc();
        j.scaled = ff::av_frame_alloc();
        loop {
            let r = ff::av_read_frame(j.ic, j.pkt);
            if r == ff::AVERROR_EOF {
                break;
            }
            check(r, "read")?;
            let si = (*j.pkt).stream_index as usize;
            if si == vi {
                check(ff::avcodec_send_packet(j.dec, j.pkt), "decode")?;
                ff::av_packet_unref(j.pkt);
                frames(j, vost, voff, tb, (ow, oh), &mut kf)?;
            } else if let Some(Some(os)) = audio.get(si) {
                let is = streams[si];
                let p = &mut *j.pkt;
                let off = offset((*is).time_base);
                if p.pts != ff::AV_NOPTS_VALUE {
                    p.pts -= off;
                }
                if p.dts != ff::AV_NOPTS_VALUE {
                    p.dts -= off;
                }
                ff::av_packet_rescale_ts(j.pkt, (*is).time_base, (**os).time_base);
                p.stream_index = (**os).index;
                p.pos = -1;
                check(ff::av_interleaved_write_frame(oc, j.pkt), "write audio")?;
            } else {
                ff::av_packet_unref(j.pkt);
            }
        }
        check(ff::avcodec_send_packet(j.dec, ptr::null()), "flush decoder")?;
        frames(j, vost, voff, tb, (ow, oh), &mut kf)?;
        check(ff::avcodec_send_frame(j.enc, ptr::null()), "flush encoder")?;
        packets(j, vost)?;
        check(ff::av_write_trailer(oc), "write trailer")?;
        Ok(())
    }
}

/// Allocate the MP4 muxer for `dst` and open an `h264_nvenc` encoder of `ow x oh` frames at `time_base` and
/// `framerate` (preset p4, constant quality `spec.crf`, only forced keyframes when `spec.gop` is set), with its
/// video stream. `configure` sets the rest of the context (aspect ratio, colour) before the encoder opens.
unsafe fn open_encoder(
    j: &mut Job,
    dst: &CStr,
    (ow, oh): (u32, u32),
    time_base: ff::AVRational,
    framerate: ff::AVRational,
    spec: &VideoEncode,
    configure: impl FnOnce(&mut ff::AVCodecContext),
) -> Result<*mut ff::AVStream, String> {
    // SAFETY: (the whole function) FFmpeg's C API; the objects live in `j`.
    unsafe {
        let encoder = ff::avcodec_find_encoder_by_name(c"h264_nvenc".as_ptr());
        if encoder.is_null() {
            return Err("this FFmpeg has no h264_nvenc encoder".into());
        }
        check(
            ff::avformat_alloc_output_context2(
                &mut j.oc,
                ptr::null(),
                c"mp4".as_ptr(),
                dst.as_ptr(),
            ),
            "mp4 muxer",
        )?;
        let oc = j.oc;
        j.enc = ff::avcodec_alloc_context3(encoder);
        let enc = &mut *j.enc;
        enc.width = ow as i32;
        enc.height = oh as i32;
        enc.pix_fmt = ff::AVPixelFormat::AV_PIX_FMT_YUV420P;
        enc.time_base = time_base;
        enc.framerate = framerate;
        configure(enc);
        enc.bit_rate = 0;
        if (*(*oc).oformat).flags & ff::AVFMT_GLOBALHEADER != 0 {
            enc.flags |= ff::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
        }
        let priv_ = enc.priv_data;
        set(priv_, c"preset", "p4")?;
        set(priv_, c"rc", "vbr")?;
        set(priv_, c"cq", &spec.crf.to_string())?;
        if spec.gop.is_some() {
            // Only the forced keyframes (a GOP longer than any clip), as IDRs; no scene-cut I-frames
            // or B-frames (random-access clip decode stays sequential and avoids reordering).
            enc.gop_size = 100_000;
            enc.max_b_frames = 0;
            set(priv_, c"forced-idr", "1")?;
            set(priv_, c"no-scenecut", "1")?;
        }
        check(
            ff::avcodec_open2(j.enc, encoder, ptr::null_mut()),
            "open h264_nvenc (needs an NVIDIA GPU with NVENC: the A100 and H100 have none, re-encode with x264 there; and frames of at least NVENC's minimum size)",
        )?;
        let vost = ff::avformat_new_stream(oc, ptr::null());
        if vost.is_null() {
            return Err("new stream".into());
        }
        check(
            ff::avcodec_parameters_from_context((*vost).codecpar, j.enc),
            "video stream parameters",
        )?;
        (*vost).time_base = (*j.enc).time_base;
        (*vost).sample_aspect_ratio = (*j.enc).sample_aspect_ratio;
        Ok(vost)
    }
}

/// Open `dst` and write the MP4 header, with `+faststart` (the index moves to the front at the trailer).
/// Copy the display matrix (a phone video's rotation) of an input stream to its encoded output.
///
/// SAFETY: both belong to open streams.
unsafe fn copy_display_matrix(
    from: &ff::AVCodecParameters,
    to: &mut ff::AVCodecParameters,
) -> Result<(), String> {
    let kind = ff::AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX;
    // SAFETY: each side data array belongs to its stream; the new entry holds `size` bytes.
    unsafe {
        let sd = ff::av_packet_side_data_get(from.coded_side_data, from.nb_coded_side_data, kind);
        let Some(sd) = sd.as_ref() else {
            return Ok(());
        };
        let new = ff::av_packet_side_data_new(
            &mut to.coded_side_data,
            &mut to.nb_coded_side_data,
            kind,
            sd.size,
            0,
        );
        if new.is_null() {
            return Err("the output's display matrix".into());
        }
        ptr::copy_nonoverlapping(sd.data, (*new).data, sd.size);
    }
    Ok(())
}

unsafe fn write_header(j: &mut Job, dst: &CStr) -> Result<(), String> {
    // SAFETY: (the whole function) j.oc is the muxer open_encoder allocated.
    unsafe {
        let oc = j.oc;
        check(
            ff::avio_open(&mut (*oc).pb, dst.as_ptr(), ff::AVIO_FLAG_WRITE),
            "open output",
        )?;
        j.opened_output = true;
        let mut opts: *mut ff::AVDictionary = ptr::null_mut();
        ff::av_dict_set(&mut opts, c"movflags".as_ptr(), c"+faststart".as_ptr(), 0);
        let r = ff::avformat_write_header(oc, &mut opts);
        ff::av_dict_free(&mut opts);
        check(r, "write header").map(|_| ())
    }
}

/// Encode `rgb`, whole `width x height` RGB frames one after another shown at `fps`, into the MP4 `dst` with
/// NVENC: each frame converted to yuv420p (and scaled to the spec's short side) with swscale, keyframes forced
/// at `t >= n * gop`.
pub(crate) fn encode_frames(
    rgb: &[u8],
    width: u32,
    height: u32,
    fps: f64,
    dst: &Path,
    spec: &VideoEncode,
) -> Result<(), String> {
    quiet();
    let cdst = cpath(dst)?;
    let mut j = Job {
        ic: ptr::null_mut(),
        oc: ptr::null_mut(),
        dec: ptr::null_mut(),
        enc: ptr::null_mut(),
        sws: ptr::null_mut(),
        pkt: ptr::null_mut(),
        frame: ptr::null_mut(),
        scaled: ptr::null_mut(),
        opened_output: false,
    };
    // SAFETY: as in transcode; `rgb` holds whole frames (checked by the caller).
    unsafe { run_frames(&mut j, rgb, (width, height), fps, &cdst, spec) }
        .map_err(|e| format!("{}: {e}", dst.display()))
}

unsafe fn run_frames(
    j: &mut Job,
    rgb: &[u8],
    (iw, ih): (u32, u32),
    fps: f64,
    dst: &CStr,
    spec: &VideoEncode,
) -> Result<(), String> {
    // SAFETY: (the whole function) see encode_frames.
    unsafe {
        let (ow, oh) = spec.short_side.map_or((iw, ih), |s| scaled_size(iw, ih, s));
        let framerate = ff::av_d2q(fps, 1 << 20);
        let vost = open_encoder(
            j,
            dst,
            (ow, oh),
            ff::av_inv_q(framerate),
            framerate,
            spec,
            |enc| {
                // (swscale's RGB to YUV: BT.601, limited range, as ffmpeg's rgb24 input gets)
                enc.color_range = ff::AVColorRange::AVCOL_RANGE_MPEG;
            },
        )?;
        write_header(j, dst)?;
        j.sws = ff::sws_getContext(
            iw as i32,
            ih as i32,
            ff::AVPixelFormat::AV_PIX_FMT_RGB24,
            ow as i32,
            oh as i32,
            ff::AVPixelFormat::AV_PIX_FMT_YUV420P,
            // (the scale filter's default)
            ff::SwsFlags::SWS_BICUBIC as i32,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        );
        if j.sws.is_null() {
            return Err("swscale context".into());
        }
        j.pkt = ff::av_packet_alloc();
        j.scaled = ff::av_frame_alloc();
        let mut kf = Keyframes {
            gop: spec.gop,
            forced: 0,
        };
        let row = iw as usize * 3;
        for (i, frame) in rgb.chunks_exact(row * ih as usize).enumerate() {
            // (a fresh buffer per frame: the encoder may still hold the previous one)
            ff::av_frame_unref(j.scaled);
            let s = &mut *j.scaled;
            s.width = ow as i32;
            s.height = oh as i32;
            s.format = ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
            check(ff::av_frame_get_buffer(j.scaled, 0), "frame buffer")?;
            let src = [frame.as_ptr(), ptr::null(), ptr::null(), ptr::null()];
            let strides = [row as i32, 0, 0, 0];
            check(
                ff::sws_scale(
                    j.sws,
                    src.as_ptr(),
                    strides.as_ptr(),
                    0,
                    ih as i32,
                    s.data.as_ptr(),
                    s.linesize.as_ptr(),
                ),
                "scale",
            )?;
            s.pts = i as i64;
            s.pict_type = if kf.force(i as f64 / fps) {
                ff::AVPictureType::AV_PICTURE_TYPE_I
            } else {
                ff::AVPictureType::AV_PICTURE_TYPE_NONE
            };
            check(ff::avcodec_send_frame(j.enc, j.scaled), "encode")?;
            packets(j, vost)?;
        }
        check(ff::avcodec_send_frame(j.enc, ptr::null()), "flush encoder")?;
        packets(j, vost)?;
        check(ff::av_write_trailer(j.oc), "write trailer").map(|_| ())
    }
}

/// Encode every frame the decoder has ready.
unsafe fn frames(
    j: &mut Job,
    vost: *mut ff::AVStream,
    voff: i64,
    tb: ff::AVRational,
    (ow, oh): (u32, u32),
    kf: &mut Keyframes,
) -> Result<(), String> {
    // SAFETY: (the whole function) the job's objects are open (see run).
    unsafe {
        loop {
            let r = ff::avcodec_receive_frame(j.dec, j.frame);
            if r == ff::AVERROR(ff::EAGAIN) || r == ff::AVERROR_EOF {
                return Ok(());
            }
            check(r, "decode")?;
            let f = &*j.frame;
            let pts = if f.best_effort_timestamp == ff::AV_NOPTS_VALUE {
                f.pts
            } else {
                f.best_effort_timestamp
            };
            let pts = if pts == ff::AV_NOPTS_VALUE {
                0
            } else {
                pts - voff
            };
            let same = f.width as u32 == ow
                && f.height as u32 == oh
                && f.format == ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
            let out = if same {
                j.frame
            } else {
                j.sws = ff::sws_getCachedContext(
                    j.sws,
                    f.width,
                    f.height,
                    std::mem::transmute::<i32, ff::AVPixelFormat>(f.format),
                    ow as i32,
                    oh as i32,
                    ff::AVPixelFormat::AV_PIX_FMT_YUV420P,
                    // (the scale filter's default)
                    ff::SwsFlags::SWS_BICUBIC as i32,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                if j.sws.is_null() {
                    return Err("swscale context".into());
                }
                ff::av_frame_unref(j.scaled);
                let s = &mut *j.scaled;
                s.width = ow as i32;
                s.height = oh as i32;
                s.format = ff::AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
                check(ff::av_frame_get_buffer(j.scaled, 0), "frame buffer")?;
                check(
                    ff::sws_scale(
                        j.sws,
                        f.data.as_ptr() as *const *const u8,
                        f.linesize.as_ptr(),
                        0,
                        f.height,
                        s.data.as_ptr(),
                        s.linesize.as_ptr(),
                    ),
                    "scale",
                )?;
                check(
                    ff::av_frame_copy_props(j.scaled, j.frame),
                    "frame properties",
                )?;
                j.scaled
            };
            (*out).pts = pts;
            let t = pts as f64 * tb.num as f64 / tb.den as f64;
            (*out).pict_type = if kf.force(t) {
                ff::AVPictureType::AV_PICTURE_TYPE_I
            } else {
                ff::AVPictureType::AV_PICTURE_TYPE_NONE
            };
            let r = ff::avcodec_send_frame(j.enc, out);
            ff::av_frame_unref(j.frame);
            check(r, "encode")?;
            packets(j, vost)?;
        }
    }
}

/// Write every packet the encoder has ready.
unsafe fn packets(j: &mut Job, vost: *mut ff::AVStream) -> Result<(), String> {
    // SAFETY: (the whole function) the job's objects are open (see run).
    unsafe {
        loop {
            let r = ff::avcodec_receive_packet(j.enc, j.pkt);
            if r == ff::AVERROR(ff::EAGAIN) || r == ff::AVERROR_EOF {
                return Ok(());
            }
            check(r, "encode")?;
            (*j.pkt).stream_index = (*vost).index;
            // NVENC leaves packet durations at 0; the MP4 muxer's edit list would then end at the last frame's
            // start and drop it. One frame at the frame rate, as ffmpeg's muxing does.
            let fr = (*j.enc).framerate;
            if (*j.pkt).duration <= 0 && fr.num > 0 && fr.den > 0 {
                (*j.pkt).duration = ff::av_rescale_q(1, ff::av_inv_q(fr), (*j.enc).time_base);
            }
            ff::av_packet_rescale_ts(j.pkt, (*j.enc).time_base, (*vost).time_base);
            check(ff::av_interleaved_write_frame(j.oc, j.pkt), "write video")?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Keyframes;

    #[test]
    fn keyframes_follow_ffmpeg_expr() {
        // 25 fps, GOP 1 s: frames 0, 25, 50 forced.
        let mut k = Keyframes {
            gop: Some(1.0),
            forced: 0,
        };
        let forced: Vec<usize> = (0..60).filter(|&i| k.force(i as f64 / 25.0)).collect();
        assert_eq!(forced, [0, 25, 50]);
        // A gap: after a jump past two grid points, the next frames catch up one at a time (n_forced).
        let mut k = Keyframes {
            gop: Some(1.0),
            forced: 0,
        };
        let forced: Vec<bool> = [0.0, 2.5, 2.54, 2.58].iter().map(|&t| k.force(t)).collect();
        assert_eq!(forced, [true, true, true, false]);
        let mut k = Keyframes {
            gop: None,
            forced: 0,
        };
        assert!(!k.force(0.0));
    }
}
