//! Ingest via `ffprobe` (offline, robust across containers). The index format does not depend on
//! it; a libav-based ingester can replace this module later.
use crate::annexb::{self, AnnexBError};
use crate::{AudioTrack, MediaIndex, Packets, TimeBase, VideoCodec, VideoTrack};
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;

#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("failed to run ffprobe: {0}")]
    Spawn(#[from] std::io::Error),
    #[error("ffprobe failed: {0}")]
    Ffprobe(String),
    #[error("unexpected ffprobe output: {0}")]
    Parse(String),
    #[error("codec config: {0}")]
    Config(#[from] AnnexBError),
    #[error("matroska: {0}")]
    Matroska(#[from] crate::matroska::BlockError),
    #[error("video packet {index} at byte {pos} is not a valid length-prefixed packet")]
    BadPacket { index: usize, pos: u64 },
}

fn run(args: &[&str], path: &Path) -> Result<Value, IngestError> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-of", "json"])
        .args(args)
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(IngestError::Ffprobe(
            String::from_utf8_lossy(&out.stderr).trim().to_string(),
        ));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| IngestError::Parse(e.to_string()))
}

fn s<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str)
}
fn num<T: std::str::FromStr>(v: &Value, k: &str) -> Option<T> {
    match v.get(k)? {
        Value::String(x) => x.parse().ok(),
        Value::Number(n) => n.to_string().parse().ok(),
        _ => None,
    }
}

fn time_base(v: &Value) -> Result<TimeBase, IngestError> {
    let tb = s(v, "time_base").ok_or_else(|| IngestError::Parse("missing time_base".into()))?;
    let (a, b) = tb
        .split_once('/')
        .ok_or_else(|| IngestError::Parse(format!("bad time_base {tb}")))?;
    Ok(TimeBase {
        num: a.parse().map_err(|_| IngestError::Parse(tb.into()))?,
        den: b.parse().map_err(|_| IngestError::Parse(tb.into()))?,
    })
}

/// Parse ffprobe's extradata hexdump ("00000000: 0164 001f ...  ascii").
fn extradata(v: &Value) -> Vec<u8> {
    let Some(dump) = s(v, "extradata") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in dump.lines() {
        let Some((_, rest)) = line.split_once(": ") else {
            continue;
        };
        let hex: String = rest
            .chars()
            .take(40)
            .filter(|c| !c.is_whitespace())
            .collect();
        for i in (0..hex.len() - hex.len() % 2).step_by(2) {
            if let Ok(b) = u8::from_str_radix(&hex[i..i + 2], 16) {
                out.push(b);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct IngestOptions {
    /// Read every video packet back from the file and check it parses (local files only).
    pub validate: bool,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self { validate: true }
    }
}

/// Index a local media file (first video track and all audio tracks).
pub fn ingest(path: impl AsRef<Path>) -> Result<MediaIndex, IngestError> {
    ingest_with(path, IngestOptions::default())
}

pub fn ingest_with(path: impl AsRef<Path>, opts: IngestOptions) -> Result<MediaIndex, IngestError> {
    let path = path.as_ref();
    let meta = run(&["-show_format", "-show_streams", "-show_data"], path)?;
    let pk = run(
        &[
            "-show_entries",
            "packet=stream_index,pts,dts,duration,pos,size,flags:packet_side_data=skip_samples",
            "-show_packets",
        ],
        path,
    )?;
    let format = &meta["format"];
    let streams = meta["streams"].as_array().cloned().unwrap_or_default();
    let mut video: Option<VideoTrack> = None;
    let mut audio: Vec<AudioTrack> = Vec::new();
    let mut slot: Vec<Option<(bool, usize)>> = Vec::new(); // stream_index -> (is_video, audio slot)
    for st in &streams {
        let si: usize = num(st, "index").unwrap_or(0);
        if slot.len() <= si {
            slot.resize(si + 1, None);
        }
        match s(st, "codec_type") {
            Some("video") if video.is_none() => {
                if st["disposition"]["attached_pic"].as_i64() == Some(1) {
                    continue; // cover art
                }
                let codec = match s(st, "codec_name") {
                    Some("h264") => VideoCodec::H264,
                    Some("hevc") => VideoCodec::Hevc,
                    Some("vp9") => VideoCodec::Vp9,
                    Some("av1") => VideoCodec::Av1,
                    _ => VideoCodec::Other,
                };
                let ex = extradata(st);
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
                    width: num(st, "width").unwrap_or(0),
                    height: num(st, "height").unwrap_or(0),
                    time_base: time_base(st)?,
                    extradata: ex,
                    nal_length_size: cfg.nal_length_size,
                    param_sets: cfg.param_sets,
                    packets: Packets::default(),
                });
                slot[si] = Some((true, 0));
            }
            Some("audio") => {
                slot[si] = Some((false, audio.len()));
                audio.push(AudioTrack {
                    stream_index: si as u32,
                    codec: s(st, "codec_name").unwrap_or("unknown").to_string(),
                    sample_rate: num(st, "sample_rate").unwrap_or(0),
                    channels: num(st, "channels").unwrap_or(0),
                    time_base: time_base(st)?,
                    extradata: extradata(st),
                    initial_padding: num(st, "initial_padding").unwrap_or(0),
                    start_time_s: num(st, "start_time").unwrap_or(0.0),
                    packets: Packets::default(),
                });
            }
            _ => {}
        }
    }
    for p in pk["packets"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let si: usize = num(p, "stream_index").unwrap_or(usize::MAX);
        let Some(Some((is_video, ai))) = slot.get(si).copied() else {
            continue;
        };
        let packets = if is_video {
            &mut video.as_mut().unwrap().packets
        } else {
            &mut audio[ai].packets
        };
        let flags = s(p, "flags").unwrap_or("");
        let (Some(pos), Some(size)) = (num::<u64>(p, "pos"), num::<u32>(p, "size")) else {
            return Err(IngestError::Parse(format!(
                "packet without pos/size in stream {si}"
            )));
        };
        let pts: i64 = num(p, "pts").or_else(|| num(p, "dts")).unwrap_or(0);
        packets.pts.push(pts);
        packets.dts.push(num(p, "dts").unwrap_or(pts));
        packets.duration.push(num(p, "duration").unwrap_or(0));
        packets.pos.push(pos);
        packets.size.push(size);
        packets.key.push(flags.contains('K'));
        packets.discard.push(flags.contains('D'));
        let skip = p["side_data_list"]
            .as_array()
            .and_then(|l| l.iter().find_map(|d| num::<u32>(d, "skip_samples")))
            .unwrap_or(0);
        packets.skip_start.push(skip);
    }
    let format_name = s(format, "format_name").unwrap_or("").to_string();
    if format_name.contains("matroska") || format_name.contains("webm") {
        let mut f = std::fs::File::open(path)?;
        if let Some(v) = video.as_mut() {
            crate::matroska::fix_positions(&mut f, &mut v.packets)?;
        }
        for a in audio.iter_mut() {
            crate::matroska::fix_positions(&mut f, &mut a.packets)?;
        }
    }
    if opts.validate
        && let Some(v) = &video
        && v.nal_length_size > 0
    {
        let mut f = std::fs::File::open(path)?;
        let mut buf = Vec::new();
        for i in 0..v.packets.len() {
            buf.resize(v.packets.size[i] as usize, 0);
            f.seek(SeekFrom::Start(v.packets.pos[i]))?;
            f.read_exact(&mut buf)?;
            let mut out = Vec::with_capacity(buf.len() + 16);
            annexb::append(&mut out, &buf, v.nal_length_size).map_err(|_| {
                IngestError::BadPacket {
                    index: i,
                    pos: v.packets.pos[i],
                }
            })?;
        }
    }
    Ok(MediaIndex {
        format: format_name,
        size: num(format, "size").unwrap_or(0),
        duration_s: num(format, "duration").unwrap_or(0.0),
        video,
        audio,
    })
}
