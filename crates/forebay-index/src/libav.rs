//! Ingest in-process with libavformat (the FFmpeg libraries the wheel bundles): one pass over the container's
//! packets records what the index needs. The fields are the ones `ffprobe -show_streams -show_packets` prints,
//! read from the same library, so an index does not depend on an external program.
use crate::annexb;
use crate::{AudioTrack, Chroma, Packets, TimeBase, VideoCodec, VideoTrack};
use std::ffi::{CStr, CString, c_int, c_void};
use std::path::Path;
use std::ptr;

use ffmpeg_sys_next as ff;

use crate::ingest::{Demuxed, IngestError};

fn averr(r: c_int, what: &str) -> IngestError {
    let mut buf = [0 as std::ffi::c_char; 256];
    // SAFETY: av_strerror writes a NUL-terminated message of at most buf.len() bytes.
    unsafe { ff::av_strerror(r, buf.as_mut_ptr(), buf.len()) };
    // SAFETY: NUL-terminated by av_strerror.
    let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
    IngestError::Demux(format!("{what}: {msg}"))
}

/// The demuxer and packet (and, for media in memory, its reader), freed on every path out.
struct Input {
    ic: *mut ff::AVFormatContext,
    pkt: *mut ff::AVPacket,
    avio: *mut ff::AVIOContext,
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: each was allocated by libav (or is null, which the free functions accept); a custom reader is
        // freed after the demuxer that used it.
        unsafe {
            ff::av_packet_free(&mut self.pkt);
            ff::avformat_close_input(&mut self.ic);
            if !self.avio.is_null() {
                ff::av_freep(&mut (*self.avio).buffer as *mut *mut u8 as *mut c_void);
                ff::avio_context_free(&mut self.avio);
            }
        }
    }
}

/// Media held in memory, read through a custom AVIO context.
struct Memory<'a> {
    data: &'a [u8],
    pos: usize,
}

unsafe extern "C" fn read(opaque: *mut c_void, buf: *mut u8, size: c_int) -> c_int {
    // SAFETY: opaque is the Memory demux_bytes passed; buf holds `size` bytes.
    let m = unsafe { &mut *(opaque as *mut Memory) };
    let n = (m.data.len() - m.pos).min(size.max(0) as usize);
    if n == 0 {
        return ff::AVERROR_EOF;
    }
    // SAFETY: n bytes fit in both.
    unsafe { ptr::copy_nonoverlapping(m.data.as_ptr().add(m.pos), buf, n) };
    m.pos += n;
    n as c_int
}

unsafe extern "C" fn seek(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    // SAFETY: as in read.
    let m = unsafe { &mut *(opaque as *mut Memory) };
    let len = m.data.len() as i64;
    let to = match whence & !(ff::AVSEEK_FORCE as c_int) {
        w if w == ff::AVSEEK_SIZE as c_int => return len,
        0 => offset,                // SEEK_SET
        1 => m.pos as i64 + offset, // SEEK_CUR
        2 => len + offset,          // SEEK_END
        _ => return -1,
    };
    if !(0..=len).contains(&to) {
        return -1;
    }
    m.pos = to as usize;
    to
}

fn tb(r: ff::AVRational) -> TimeBase {
    TimeBase {
        num: r.num as _,
        den: r.den as _,
    }
}

/// SAFETY: `p` points to `n` readable bytes, or `n` is 0.
unsafe fn bytes(p: *const u8, n: c_int) -> Vec<u8> {
    if p.is_null() || n <= 0 {
        return Vec::new();
    }
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec()
}

fn codec_name(id: ff::AVCodecID) -> String {
    // SAFETY: avcodec_get_name returns a static NUL-terminated string for any id.
    unsafe { CStr::from_ptr(ff::avcodec_get_name(id)) }
        .to_string_lossy()
        .into_owned()
}

/// Clockwise quarter turns that bring the stream's frames upright, from its display matrix.
///
/// SAFETY: `par` belongs to an open demuxer.
unsafe fn quarter_turns(par: &ff::AVCodecParameters) -> u8 {
    // SAFETY: coded_side_data holds nb_coded_side_data entries.
    let sd = unsafe {
        ff::av_packet_side_data_get(
            par.coded_side_data,
            par.nb_coded_side_data,
            ff::AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX,
        )
    };
    // SAFETY: null, or an entry of the array above.
    let Some(sd) = (unsafe { sd.as_ref() }).filter(|s| s.size >= 9 * 4) else {
        return 0;
    };
    // SAFETY: a display matrix is nine 32-bit integers (native order), of any alignment.
    let m = unsafe { ptr::read_unaligned(sd.data as *const [i32; 9]) };
    let degrees = (m[1] as f64).atan2(m[0] as f64).to_degrees();
    (degrees / 90.0).round().rem_euclid(4.0) as u8
}

/// The bits per sample and chroma sampling of a stream (0 and unknown when it does not say).
fn pixel_format(par: &ff::AVCodecParameters) -> (u8, Chroma) {
    if par.format < 0 {
        return (0, Chroma::Unknown);
    }
    // SAFETY: a video stream's format is an AVPixelFormat of this libavutil; an unknown one gives null.
    let d = unsafe {
        ff::av_pix_fmt_desc_get(std::mem::transmute::<c_int, ff::AVPixelFormat>(par.format))
            .as_ref()
    };
    let Some(d) = d else {
        return (0, Chroma::Unknown);
    };
    let chroma = match (d.nb_components, d.log2_chroma_w, d.log2_chroma_h) {
        (3, 1, 1) => Chroma::Yuv420,
        (3, 1, 0) => Chroma::Yuv422,
        (3, 0, 0) => Chroma::Yuv444,
        _ => Chroma::Other,
    };
    (d.comp[0].depth.clamp(0, 255) as u8, chroma)
}

/// Whether an MPEG-4 Part 2 packet holds a B-frame (the coding type after its VOP start code).
fn mpeg4_b_frame(packet: &[u8]) -> bool {
    packet
        .windows(5)
        .find(|w| w[..4] == [0, 0, 1, 0xB6])
        .is_some_and(|w| w[4] >> 6 == 2)
}

/// The demuxed side of [`crate::ingest_with`]: format name, size, duration and the tracks with their packets.
pub(crate) fn demux(path: &Path) -> Result<Demuxed, IngestError> {
    let c = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| IngestError::Demux(format!("{}: a NUL in the path", path.display())))?;
    let mut inp = Input {
        ic: ptr::null_mut(),
        pkt: ptr::null_mut(),
        avio: ptr::null_mut(),
    };
    // SAFETY: libavformat opens the file; `inp` owns what it allocates.
    let r =
        unsafe { ff::avformat_open_input(&mut inp.ic, c.as_ptr(), ptr::null(), ptr::null_mut()) };
    if r < 0 {
        return Err(averr(r, &format!("opening {}", path.display())));
    }
    // SAFETY: inp.ic is open.
    unsafe { read_packets(&mut inp) }
}

/// [`demux`] of a whole media file held in memory.
pub(crate) fn demux_bytes(data: &[u8]) -> Result<Demuxed, IngestError> {
    const BUF: usize = 1 << 16;
    let mut mem = Memory { data, pos: 0 };
    let mut inp = Input {
        ic: ptr::null_mut(),
        pkt: ptr::null_mut(),
        avio: ptr::null_mut(),
    };
    // SAFETY: a custom AVIO context over `mem`, which outlives `inp` (declared before it, dropped after); every
    // allocation is checked and owned by `inp`.
    unsafe {
        let buf = ff::av_malloc(BUF) as *mut u8;
        if buf.is_null() {
            return Err(IngestError::Demux("allocating a read buffer".into()));
        }
        inp.avio = ff::avio_alloc_context(
            buf,
            BUF as c_int,
            0,
            &mut mem as *mut Memory as *mut c_void,
            Some(read),
            None,
            Some(seek),
        );
        if inp.avio.is_null() {
            ff::av_free(buf as *mut c_void);
            return Err(IngestError::Demux("allocating a reader".into()));
        }
        inp.ic = ff::avformat_alloc_context();
        if inp.ic.is_null() {
            return Err(IngestError::Demux("allocating a demuxer".into()));
        }
        (*inp.ic).pb = inp.avio;
        let r = ff::avformat_open_input(&mut inp.ic, ptr::null(), ptr::null(), ptr::null_mut());
        if r < 0 {
            return Err(averr(r, "opening the media in memory"));
        }
        read_packets(&mut inp)
    }
}

/// Probe the streams of the open demuxer, then read its packets until EOF.
///
/// SAFETY: `inp.ic` is an open demuxer.
unsafe fn read_packets(inp: &mut Input) -> Result<Demuxed, IngestError> {
    // SAFETY: standard libavformat use: probe the streams, then read packets until EOF; every pointer read below
    // belongs to `inp.ic` or `inp.pkt`, which live until `inp` drops.
    unsafe {
        let r = ff::avformat_find_stream_info(inp.ic, ptr::null_mut());
        if r < 0 {
            return Err(averr(r, "reading the stream parameters"));
        }
        let ic = &*inp.ic;
        let format = CStr::from_ptr((*ic.iformat).name)
            .to_string_lossy()
            .into_owned();
        let size = if ic.pb.is_null() {
            0
        } else {
            ff::avio_size(ic.pb).max(0) as u64
        };
        let duration_s = if ic.duration == ff::AV_NOPTS_VALUE {
            0.0
        } else {
            ic.duration as f64 / ff::AV_TIME_BASE as f64
        };

        let mut video: Option<VideoTrack> = None;
        let mut audio: Vec<AudioTrack> = Vec::new();
        let n = ic.nb_streams as usize;
        let mut slot: Vec<Option<(bool, usize)>> = vec![None; n]; // stream index -> (is video, audio slot)
        for (si, entry) in slot.iter_mut().enumerate() {
            let st = &**ic.streams.add(si);
            let par = &*st.codecpar;
            match par.codec_type {
                ff::AVMediaType::AVMEDIA_TYPE_VIDEO if video.is_none() => {
                    if st.disposition & ff::AV_DISPOSITION_ATTACHED_PIC as c_int != 0 {
                        continue; // cover art
                    }
                    let codec = match par.codec_id {
                        ff::AVCodecID::AV_CODEC_ID_H264 => VideoCodec::H264,
                        ff::AVCodecID::AV_CODEC_ID_HEVC => VideoCodec::Hevc,
                        ff::AVCodecID::AV_CODEC_ID_VP9 => VideoCodec::Vp9,
                        ff::AVCodecID::AV_CODEC_ID_AV1 => VideoCodec::Av1,
                        ff::AVCodecID::AV_CODEC_ID_MPEG4 => VideoCodec::Mpeg4,
                        ff::AVCodecID::AV_CODEC_ID_VP8 => VideoCodec::Vp8,
                        _ => VideoCodec::Other,
                    };
                    let ex = bytes(par.extradata, par.extradata_size);
                    let cfg = match codec {
                        VideoCodec::H264 => annexb::parse_avcc(&ex)?,
                        VideoCodec::Hevc => annexb::parse_hvcc(&ex)?,
                        // (the decoder configuration: VOS / VOL headers with their start codes, sent in-band
                        // before a run's first frame so one decoder serves every video)
                        VideoCodec::Mpeg4 => annexb::CodecConfig {
                            nal_length_size: 0,
                            param_sets: ex.clone(),
                        },
                        _ => annexb::CodecConfig {
                            nal_length_size: 0,
                            param_sets: Vec::new(),
                        },
                    };
                    let turn = quarter_turns(par);
                    let (bits, chroma) = pixel_format(par);
                    let stored = (par.width.max(0) as u32, par.height.max(0) as u32);
                    let (width, height) = match turn % 2 {
                        1 => (stored.1, stored.0),
                        _ => stored,
                    };
                    video = Some(VideoTrack {
                        stream_index: si as u32,
                        codec,
                        width,
                        height,
                        turn,
                        bits,
                        chroma,
                        time_base: tb(st.time_base),
                        extradata: ex,
                        nal_length_size: cfg.nal_length_size,
                        param_sets: cfg.param_sets,
                        packets: Packets::default(),
                    });
                    *entry = Some((true, 0));
                }
                ff::AVMediaType::AVMEDIA_TYPE_AUDIO => {
                    *entry = Some((false, audio.len()));
                    let start_time_s = if st.start_time == ff::AV_NOPTS_VALUE {
                        0.0
                    } else {
                        st.start_time as f64 * st.time_base.num as f64
                            / st.time_base.den.max(1) as f64
                    };
                    audio.push(AudioTrack {
                        stream_index: si as u32,
                        codec: codec_name(par.codec_id),
                        sample_rate: par.sample_rate.max(0) as _,
                        channels: par.ch_layout.nb_channels.max(0) as _,
                        time_base: tb(st.time_base),
                        extradata: bytes(par.extradata, par.extradata_size),
                        initial_padding: par.initial_padding.max(0) as _,
                        start_time_s,
                        packets: Packets::default(),
                    });
                }
                _ => {}
            }
        }

        inp.pkt = ff::av_packet_alloc();
        if inp.pkt.is_null() {
            return Err(IngestError::Demux("allocating a packet".into()));
        }
        // Frames without a presentation time, and any stored out of display order.
        let (mut untimed, mut b_frames) = (false, false);
        let mut head: Vec<Vec<u8>> = Vec::new();
        loop {
            let r = ff::av_read_frame(inp.ic, inp.pkt);
            if r == ff::AVERROR_EOF {
                break;
            }
            if r < 0 {
                return Err(averr(r, "reading packets"));
            }
            let p = &*inp.pkt;
            let si = p.stream_index as usize;
            if let Some(Some((is_video, ai))) = slot.get(si).copied() {
                if is_video && head.len() < Demuxed::HEAD {
                    head.push(bytes(p.data, p.size));
                }
                // With B-frames, AVI leaves the other frames without a time.
                if is_video {
                    untimed |= p.pts == ff::AV_NOPTS_VALUE;
                    let codec = video.as_ref().unwrap().codec;
                    let par = &*(**ic.streams.add(si)).codecpar;
                    b_frames |= match codec {
                        VideoCodec::Mpeg4 => mpeg4_b_frame(std::slice::from_raw_parts(
                            p.data,
                            p.size.max(0) as usize,
                        )),
                        _ => par.video_delay > 0,
                    };
                }
                let packets = if is_video {
                    &mut video.as_mut().unwrap().packets
                } else {
                    &mut audio[ai].packets
                };
                if p.pos < 0 {
                    ff::av_packet_unref(inp.pkt);
                    return Err(IngestError::Parse(format!(
                        "packet without a byte position in stream {si}"
                    )));
                }
                let pts = if p.pts != ff::AV_NOPTS_VALUE {
                    p.pts
                } else if p.dts != ff::AV_NOPTS_VALUE {
                    p.dts
                } else {
                    0
                };
                packets.pts.push(pts);
                packets.dts.push(if p.dts != ff::AV_NOPTS_VALUE {
                    p.dts
                } else {
                    pts
                });
                packets.duration.push(p.duration);
                packets.pos.push(p.pos as u64);
                packets.size.push(p.size.max(0) as u32);
                packets
                    .key
                    .push(p.flags & ff::AV_PKT_FLAG_KEY as c_int != 0);
                packets
                    .discard
                    .push(p.flags & ff::AV_PKT_FLAG_DISCARD as c_int != 0);
                let mut sd_size: usize = 0;
                let sd = ff::av_packet_get_side_data(
                    inp.pkt,
                    ff::AVPacketSideDataType::AV_PKT_DATA_SKIP_SAMPLES,
                    &mut sd_size,
                );
                let skip = if !sd.is_null() && sd_size >= 4 {
                    u32::from_le_bytes([*sd, *sd.add(1), *sd.add(2), *sd.add(3)])
                } else {
                    0
                };
                packets.skip_start.push(skip);
            }
            ff::av_packet_unref(inp.pkt);
        }
        if untimed && b_frames {
            return Err(IngestError::Parse(format!(
                "its {format} container records no display order for its B-frames; rewrite it as MP4 without \
                 re-encoding: ffmpeg -fflags +genpts -i in.avi -c copy out.mp4"
            )));
        }
        Ok(Demuxed {
            format,
            size,
            duration_s,
            video,
            audio,
            head,
        })
    }
}
