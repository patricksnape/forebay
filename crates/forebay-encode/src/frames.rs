//! The first frames of a video held in memory, as RGB: what a primed dataset compares between a source video and its
//! re-encode.
use std::ffi::{c_int, c_void};
use std::ptr;

use ffmpeg_sys_next as ff;

use crate::nvenc::{check, quiet};

/// One decoded frame: `height x width x 3` RGB bytes, rows packed.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

unsafe extern "C" fn read(opaque: *mut c_void, buf: *mut u8, size: c_int) -> c_int {
    // SAFETY: opaque is the Reader decode_frames passed; buf holds `size` bytes.
    let r = unsafe { &mut *(opaque as *mut Reader) };
    let n = (r.data.len() - r.pos).min(size.max(0) as usize);
    if n == 0 {
        return ff::AVERROR_EOF;
    }
    // SAFETY: n bytes fit in both.
    unsafe { ptr::copy_nonoverlapping(r.data.as_ptr().add(r.pos), buf, n) };
    r.pos += n;
    n as c_int
}

unsafe extern "C" fn seek(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    // SAFETY: as in read.
    let r = unsafe { &mut *(opaque as *mut Reader) };
    let len = r.data.len() as i64;
    let to = match whence & !(ff::AVSEEK_FORCE as c_int) {
        w if w == ff::AVSEEK_SIZE as c_int => return len,
        0 => offset,                // SEEK_SET
        1 => r.pos as i64 + offset, // SEEK_CUR
        2 => len + offset,          // SEEK_END
        _ => return -1,
    };
    if !(0..=len).contains(&to) {
        return -1;
    }
    r.pos = to as usize;
    to
}

struct Job {
    ic: *mut ff::AVFormatContext,
    avio: *mut ff::AVIOContext,
    dec: *mut ff::AVCodecContext,
    sws: *mut ff::SwsContext,
    pkt: *mut ff::AVPacket,
    frame: *mut ff::AVFrame,
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: each pointer is null or owned by this job.
        unsafe {
            ff::av_frame_free(&mut self.frame);
            ff::av_packet_free(&mut self.pkt);
            ff::sws_freeContext(self.sws);
            ff::avcodec_free_context(&mut self.dec);
            ff::avformat_close_input(&mut self.ic);
            if !self.avio.is_null() {
                ff::av_freep(&mut (*self.avio).buffer as *mut *mut u8 as *mut c_void);
                ff::avio_context_free(&mut self.avio);
            }
        }
    }
}

/// Decode the first `k` frames (presentation order) of the first video stream of the container in `data`,
/// as RGB; `size`: resized to `(width, height)` with area averaging, else at the stream's size.
pub fn decode_frames(
    data: &[u8],
    k: usize,
    size: Option<(u32, u32)>,
) -> Result<Vec<Frame>, String> {
    quiet();
    let mut reader = Reader { data, pos: 0 };
    let mut j = Job {
        ic: ptr::null_mut(),
        avio: ptr::null_mut(),
        dec: ptr::null_mut(),
        sws: ptr::null_mut(),
        pkt: ptr::null_mut(),
        frame: ptr::null_mut(),
    };
    // SAFETY: FFmpeg's C API as documented; `reader` outlives the job (dropped first, at the end of this
    // function), and every result is checked.
    unsafe { run(&mut j, &mut reader, k, size) }
}

unsafe fn run(
    j: &mut Job,
    reader: &mut Reader,
    k: usize,
    size: Option<(u32, u32)>,
) -> Result<Vec<Frame>, String> {
    // SAFETY: (the whole function) see decode_frames.
    unsafe {
        const BUF: usize = 1 << 16;
        let buf = ff::av_malloc(BUF) as *mut u8;
        if buf.is_null() {
            return Err("av_malloc".into());
        }
        j.avio = ff::avio_alloc_context(
            buf,
            BUF as c_int,
            0,
            reader as *mut Reader as *mut c_void,
            Some(read),
            None,
            Some(seek),
        );
        if j.avio.is_null() {
            ff::av_free(buf as *mut c_void);
            return Err("avio_alloc_context".into());
        }
        j.ic = ff::avformat_alloc_context();
        (*j.ic).pb = j.avio;
        check(
            ff::avformat_open_input(&mut j.ic, ptr::null(), ptr::null(), ptr::null_mut()),
            "open",
        )?;
        check(
            ff::avformat_find_stream_info(j.ic, ptr::null_mut()),
            "stream info",
        )?;
        let ic = &*j.ic;
        let streams = std::slice::from_raw_parts(ic.streams, ic.nb_streams as usize);
        let vi = streams
            .iter()
            .position(|&s| (*(*s).codecpar).codec_type == ff::AVMediaType::AVMEDIA_TYPE_VIDEO)
            .ok_or("no video stream")?;
        let par = (*streams[vi]).codecpar;
        let decoder = ff::avcodec_find_decoder((*par).codec_id);
        if decoder.is_null() {
            return Err(format!(
                "no decoder for {:?} in this FFmpeg",
                (*par).codec_id
            ));
        }
        j.dec = ff::avcodec_alloc_context3(decoder);
        check(
            ff::avcodec_parameters_to_context(j.dec, par),
            "decoder parameters",
        )?;
        (*j.dec).pkt_timebase = (*streams[vi]).time_base;
        check(
            ff::avcodec_open2(j.dec, decoder, ptr::null_mut()),
            "open decoder",
        )?;
        j.pkt = ff::av_packet_alloc();
        j.frame = ff::av_frame_alloc();
        let mut out = Vec::with_capacity(k);
        let mut eof = false;
        while out.len() < k {
            if !eof {
                let r = ff::av_read_frame(j.ic, j.pkt);
                if r == ff::AVERROR_EOF {
                    eof = true;
                    check(ff::avcodec_send_packet(j.dec, ptr::null()), "flush decoder")?;
                } else {
                    check(r, "read")?;
                    if (*j.pkt).stream_index as usize == vi {
                        check(ff::avcodec_send_packet(j.dec, j.pkt), "decode")?;
                    }
                    ff::av_packet_unref(j.pkt);
                }
            }
            loop {
                if out.len() >= k {
                    break;
                }
                let r = ff::avcodec_receive_frame(j.dec, j.frame);
                if r == ff::AVERROR(ff::EAGAIN) {
                    break;
                }
                if r == ff::AVERROR_EOF {
                    return Ok(out);
                }
                check(r, "decode")?;
                out.push(rgb(j, size)?);
                ff::av_frame_unref(j.frame);
            }
        }
        Ok(out)
    }
}

unsafe fn rgb(j: &mut Job, size: Option<(u32, u32)>) -> Result<Frame, String> {
    // SAFETY: (the whole function) j.frame holds a decoded frame.
    unsafe {
        let f = &*j.frame;
        let (w, h) = size.unwrap_or((f.width as u32, f.height as u32));
        j.sws = ff::sws_getCachedContext(
            j.sws,
            f.width,
            f.height,
            std::mem::transmute::<i32, ff::AVPixelFormat>(f.format),
            w as i32,
            h as i32,
            ff::AVPixelFormat::AV_PIX_FMT_RGB24,
            ff::SwsFlags::SWS_AREA as i32,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        );
        if j.sws.is_null() {
            return Err("swscale context".into());
        }
        // swscale's SIMD writes whole vectors: a 64-byte-aligned stride plus slack, then the rows packed.
        let row = w as usize * 3;
        let stride = row.div_ceil(64) * 64;
        let mut buf = vec![0u8; stride * h as usize + 64];
        let dst = [
            buf.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        ];
        let strides = [stride as c_int, 0, 0, 0];
        check(
            ff::sws_scale(
                j.sws,
                f.data.as_ptr() as *const *const u8,
                f.linesize.as_ptr(),
                0,
                f.height,
                dst.as_ptr(),
                strides.as_ptr(),
            ),
            "scale",
        )?;
        let mut rgb = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            rgb.extend_from_slice(&buf[y * stride..y * stride + row]);
        }
        Ok(Frame {
            width: w,
            height: h,
            rgb,
        })
    }
}
