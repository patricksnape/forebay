//! Ingest in-process with libavformat (the FFmpeg libraries the wheel bundles): one pass over the container's
//! packets records what the index needs. The fields are the ones `ffprobe -show_streams -show_packets` prints,
//! read from the same library, so an index does not depend on an external program.
use crate::annexb;
use crate::{AudioTrack, Packets, TimeBase, VideoCodec, VideoTrack};
use std::ffi::{CStr, CString, c_int};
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

/// The demuxer and packet, freed on every path out.
struct Input {
    ic: *mut ff::AVFormatContext,
    pkt: *mut ff::AVPacket,
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: both were allocated by libav (or are null, which the free functions accept).
        unsafe {
            ff::av_packet_free(&mut self.pkt);
            ff::avformat_close_input(&mut self.ic);
        }
    }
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

/// The demuxed side of [`crate::ingest_with`]: format name, size, duration and the tracks with their packets.
pub(crate) fn demux(path: &Path) -> Result<Demuxed, IngestError> {
    let c = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| IngestError::Demux(format!("{}: a NUL in the path", path.display())))?;
    let mut inp = Input {
        ic: ptr::null_mut(),
        pkt: ptr::null_mut(),
    };
    // SAFETY: standard libavformat use: open, probe the streams, then read packets until EOF; every pointer read
    // below belongs to `inp.ic` or `inp.pkt`, which live until `inp` drops.
    unsafe {
        let r = ff::avformat_open_input(&mut inp.ic, c.as_ptr(), ptr::null(), ptr::null_mut());
        if r < 0 {
            return Err(averr(r, &format!("opening {}", path.display())));
        }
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
                        _ => VideoCodec::Other,
                    };
                    let ex = bytes(par.extradata, par.extradata_size);
                    let cfg = match codec {
                        VideoCodec::H264 => annexb::parse_avcc(&ex)?,
                        VideoCodec::Hevc => annexb::parse_hvcc(&ex)?,
                        _ => annexb::CodecConfig {
                            nal_length_size: 0,
                            param_sets: Vec::new(),
                        },
                    };
                    video = Some(VideoTrack {
                        stream_index: si as u32,
                        codec,
                        width: par.width.max(0) as _,
                        height: par.height.max(0) as _,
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
        Ok(Demuxed {
            format,
            size,
            duration_s,
            video,
            audio,
        })
    }
}
