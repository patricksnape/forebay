//! Ingest-time media index and clip planning.
//!
//! At ingest, [`ingest`] records, per media file, every video and audio packet's byte position,
//! size, timestamps and flags, plus codec configuration (extradata) and audio priming. At read time,
//! [`plan_clip`] turns a time window into one contiguous byte range to fetch (interleaved audio comes
//! along) and the exact packets to feed, and [`annexb`] rewrites length-prefixed (MP4/MKV "AVCC")
//! H.264/HEVC packets into the Annex-B form NVDEC's parser takes, in place. No demuxer runs at read time.
pub mod annexb;
pub mod audio;
mod codec;
mod ingest;
#[cfg(feature = "libav")]
mod libav;
mod matroska;

pub use codec::CodecError;
pub use ingest::{IngestError, IngestOptions, ingest, ingest_bytes, ingest_with};
use serde::{Deserialize, Serialize};

/// Rational time base: a timestamp `t` means `t * num / den` seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeBase {
    pub num: i64,
    pub den: i64,
}

impl TimeBase {
    pub fn seconds(&self, t: i64) -> f64 {
        t as f64 * self.num as f64 / self.den as f64
    }
    /// Smallest timestamp whose time is >= `s` seconds.
    pub fn ceil_ts(&self, s: f64) -> i64 {
        (s * self.den as f64 / self.num as f64 - 1e-9).ceil() as i64
    }
}

/// Packet tables are stored column-wise (they become Lance list columns).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Packets {
    /// Presentation timestamps (stream time base; edit lists already applied by the demuxer).
    pub pts: Vec<i64>,
    pub dts: Vec<i64>,
    pub duration: Vec<i64>,
    /// Byte offset of the packet payload in the file.
    pub pos: Vec<u64>,
    pub size: Vec<u32>,
    pub key: Vec<bool>,
    /// Packet must be decoded but its output discarded (e.g. AAC priming).
    pub discard: Vec<bool>,
    /// Samples to drop from the start of this packet's decoded output (audio priming).
    pub skip_start: Vec<u32>,
    /// Audio only: sample index (at the track's sample rate) of this packet's first decoded sample.
    /// Each packet's first sample as decoded (container timestamps can be off by rounding or coarser
    /// than a sample); filled by [`audio::refine_timeline`] at indexing. Empty = derive from `pts`.
    #[serde(default)]
    pub sample_start: Vec<i64>,
}

impl AudioTrack {
    /// Sample index of packet `i`'s first decoded sample.
    pub fn sample_start(&self, i: usize) -> i64 {
        match self.packets.sample_start.get(i) {
            Some(&s) => s,
            None => {
                let tb = self.time_base;
                (self.packets.pts[i] as f64 * self.sample_rate as f64 * tb.num as f64
                    / tb.den as f64)
                    .round() as i64
            }
        }
    }

    /// Number of samples packet `i` decodes to.
    pub fn sample_len(&self, i: usize) -> i64 {
        if i + 1 < self.packets.sample_start.len() {
            return self.packets.sample_start[i + 1] - self.packets.sample_start[i];
        }
        let tb = self.time_base;
        (self.packets.duration[i] as f64 * self.sample_rate as f64 * tb.num as f64 / tb.den as f64)
            .round() as i64
    }
}

impl Packets {
    pub fn len(&self) -> usize {
        self.pts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }
    pub fn end(&self, i: usize) -> u64 {
        self.pos[i] + self.size[i] as u64
    }
}

/// A video track's codec, as the index records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VideoCodec {
    H264,
    Hevc,
    Vp9,
    Av1,
    /// MPEG-4 Part 2 (Simple and Advanced Simple Profile: Xvid, DivX, FFmpeg's `mpeg4`).
    Mpeg4,
    Vp8,
    /// A codec forebay does not decode.
    Other,
}

impl VideoCodec {
    /// The codec's common name, for messages.
    pub fn name(self) -> &'static str {
        match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::Hevc => "HEVC",
            VideoCodec::Vp9 => "VP9",
            VideoCodec::Av1 => "AV1",
            VideoCodec::Mpeg4 => "MPEG-4 Part 2",
            VideoCodec::Vp8 => "VP8",
            VideoCodec::Other => "another codec",
        }
    }
}

/// How a video's chroma planes are sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Chroma {
    Unknown,
    Yuv420,
    Yuv422,
    /// 4:4:4, and RGB stored as such.
    Yuv444,
    /// Any other: grey, 4:1:1, 4:4:0, with alpha.
    Other,
}

impl VideoTrack {
    /// The size of the frames as stored, before `turn`.
    pub fn stored_size(&self) -> (u32, u32) {
        match self.turn % 2 {
            1 => (self.height, self.width),
            _ => (self.width, self.height),
        }
    }

    /// Why no decoder of forebay takes the track (None: one may, going by its format).
    pub fn undecodable(&self) -> Option<String> {
        if self.codec == VideoCodec::Other {
            return Some(
                "a video codec other than H.264, HEVC, AV1, VP9, VP8 and MPEG-4 Part 2".into(),
            );
        }
        if self.bits > 8 {
            return Some(format!("{}-bit video", self.bits));
        }
        match self.chroma {
            Chroma::Yuv422 => Some("4:2:2 video".into()),
            Chroma::Other => Some("video of an unusual pixel format".into()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoTrack {
    pub stream_index: u32,
    pub codec: VideoCodec,
    /// The size of the upright frame, after `turn`.
    pub width: u32,
    pub height: u32,
    /// Clockwise quarter turns that bring the stored frames upright (0 to 3): a phone's portrait video is stored on
    /// its side.
    pub turn: u8,
    /// Bits per sample (0: unknown).
    pub bits: u8,
    pub chroma: Chroma,
    pub time_base: TimeBase,
    /// Raw codec configuration (avcC / hvcC / ...).
    pub extradata: Vec<u8>,
    /// NAL length prefix size for length-prefixed H.264/HEVC packets; 0 if packets are Annex-B.
    pub nal_length_size: u8,
    /// Configuration to prepend before the first packet of a clip: H.264 / HEVC parameter sets (SPS/PPS/VPS) as
    /// Annex-B, MPEG-4 Part 2's VOS / VOL headers.
    pub param_sets: Vec<u8>,
    /// Packets in decode order.
    pub packets: Packets,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioTrack {
    pub stream_index: u32,
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub time_base: TimeBase,
    pub extradata: Vec<u8>,
    /// Encoder delay declared by the stream (informational; per-packet `skip_start` is authoritative).
    pub initial_padding: u32,
    /// Presentation start of the track in seconds (first sample after priming), as the demuxer reports it.
    #[serde(default)]
    pub start_time_s: f64,
    pub packets: Packets,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaIndex {
    pub format: String,
    pub size: u64,
    pub duration_s: f64,
    pub video: Option<VideoTrack>,
    pub audio: Vec<AudioTrack>,
}

/// What to fetch and feed for one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipPlan {
    /// One contiguous byte range covering every needed packet (audio and video interleave).
    pub range: std::ops::Range<u64>,
    /// Video packets to feed, in decode order: (index into the track's packets, offset within `range`).
    pub video: Vec<(usize, u64)>,
    /// Video timestamps to keep: frames with `keep.start <= pts < keep.end` (others are pre-roll).
    pub keep: std::ops::Range<i64>,
    /// Audio packets to decode (decode order) and the sample window to keep, per audio track.
    pub audio: Vec<AudioCut>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioCut {
    pub track: usize,
    /// (packet index, offset within `range`).
    pub packets: Vec<(usize, u64)>,
    /// Samples to drop from the start of the decoded packets (pre-roll + priming), then keep `len`.
    pub drop: u64,
    pub len: u64,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum PlanError {
    #[error("no video track")]
    NoVideo,
    #[error("window [{0}, {1}) s has no video frames")]
    Empty(f64, f64),
}

/// Plan a clip covering `[t0, t1)` seconds.
///
/// Video: start at the last keyframe (in decode order) at or before the first frame in the window,
/// and run through the last packet (in decode order) whose frame is in the window, which also covers
/// B-frame references. Audio: packets overlapping the window, with sample-accurate trimming that
/// accounts for priming. Audio frames are independent, so audio adds no over-read beyond the window.
pub fn plan_clip(ix: &MediaIndex, t0: f64, t1: f64) -> Result<ClipPlan, PlanError> {
    let v = ix.video.as_ref().ok_or(PlanError::NoVideo)?;
    let p = &v.packets;
    let (k0, k1) = (v.time_base.ceil_ts(t0), v.time_base.ceil_ts(t1));
    let inside: Vec<usize> = (0..p.len())
        .filter(|&i| p.pts[i] >= k0 && p.pts[i] < k1)
        .collect();
    let (&first, &last) = match (inside.iter().min(), inside.iter().max()) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(PlanError::Empty(t0, t1)),
    };
    let min_pts = inside.iter().map(|&i| p.pts[i]).min().unwrap();
    // Last keyframe in decode order at or before `first` whose pts <= the first kept frame.
    let start = (0..=first)
        .rev()
        .find(|&i| p.key[i] && p.pts[i] <= min_pts)
        .unwrap_or(0);
    let video_ix: Vec<usize> = (start..=last).collect();

    let mut audio_cuts = Vec::new();
    // (over every packet: a file's packets in decode order need not ascend in file position)
    let mut lo = video_ix
        .iter()
        .map(|&i| p.pos[i])
        .min()
        .unwrap_or(p.pos[start]);
    let mut hi = video_ix
        .iter()
        .map(|&i| p.end(i))
        .max()
        .unwrap_or(p.end(last));
    for (ti, a) in ix.audio.iter().enumerate() {
        let ap = &a.packets;
        let sr = a.sample_rate as f64;
        let (s0, s1) = ((t0 * sr).round() as i64, (t1 * sr).round() as i64);
        // Packets whose samples overlap [s0, s1) (priming packets come along).
        let mut idx: Vec<usize> = (0..ap.len())
            .filter(|&i| {
                let st = a.sample_start(i);
                st + a.sample_len(i) > s0 && st < s1
            })
            .collect();
        if idx.is_empty() {
            continue;
        }
        // Include the preceding packet too: many codecs (AAC, Opus) need one packet of pre-roll for
        // the overlap-add of the first kept packet to be correct.
        if idx[0] > 0 {
            idx.insert(0, idx[0] - 1);
        }
        // Decoded output starts at the first packet's first sample, after its own skip_start.
        let out_start = a.sample_start(idx[0]) + ap.skip_start[idx[0]] as i64;
        let drop = (s0 - out_start).max(0) as u64;
        let len = (s1 - s0) as u64;
        for &i in &idx {
            lo = lo.min(ap.pos[i]);
            hi = hi.max(ap.end(i));
        }
        audio_cuts.push(AudioCut {
            track: ti,
            packets: idx.iter().map(|&i| (i, ap.pos[i])).collect(),
            drop,
            len,
        });
    }
    for c in &mut audio_cuts {
        for (_, off) in &mut c.packets {
            *off -= lo;
        }
    }
    Ok(ClipPlan {
        range: lo..hi,
        video: video_ix.into_iter().map(|i| (i, p.pos[i] - lo)).collect(),
        keep: k0..k1,
        audio: audio_cuts,
    })
}

/// One decode run of a frame set: decode `video` (decode order) and output the frames with the
/// `keep` presentation timestamps.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameGroup {
    /// Byte range of the run's packets (within the media object).
    pub range: std::ops::Range<u64>,
    /// (packet index, offset within `range`), decode order.
    pub video: Vec<(usize, u64)>,
    /// Presentation timestamps to output, ascending, deduplicated.
    pub keep: Vec<i64>,
}

/// Packet indices of the displayable frames (not `discard`) in presentation order; all packets if
/// every one is marked discard.
pub fn display_order(v: &VideoTrack) -> Vec<usize> {
    let p = &v.packets;
    let mut by_pts: Vec<usize> = (0..p.len()).filter(|&i| !p.discard[i]).collect();
    if by_pts.is_empty() {
        by_pts = (0..p.len()).collect();
    }
    by_pts.sort_by_key(|&i| p.pts[i]);
    by_pts
}

/// A video track's frame timeline, derived once per index: what every clip plan reads. (Deriving it
/// per clip re-sorted all of a video's packets six times for each clip: a 2-frame clip of LeRobot
/// pusht's 25,650-frame video allocated ~1 MB, and the clips in flight held GBs of malloc arenas.)
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    /// [`display_order`].
    pub order: Vec<usize>,
    /// The displayable frames' pts, ascending (a frame's display number is its index here). The hidden frames before
    /// the cut of a trimmed video are not among them.
    pub pts: Vec<i64>,
    /// The frame period: the median positive pts gap (seconds).
    pub period: f64,
    /// The displayable keyframes' times (seconds from the first pts), ascending.
    pub keyframes: Vec<f64>,
}

impl Timeline {
    pub fn new(v: &VideoTrack) -> Self {
        let order = display_order(v);
        let pts: Vec<i64> = order.iter().map(|&i| v.packets.pts[i]).collect();
        let mut gaps: Vec<i64> = pts
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&g| g > 0)
            .collect();
        gaps.sort_unstable();
        let g = gaps.get(gaps.len() / 2).copied().unwrap_or(1);
        let period = v.time_base.seconds(g) - v.time_base.seconds(0);
        let first = pts.first().map_or(0.0, |&p| v.time_base.seconds(p));
        let p = &v.packets;
        let keyframes: Vec<f64> = order
            .iter()
            .filter(|&&i| p.key[i])
            .map(|&i| v.time_base.seconds(p.pts[i]) - first)
            .collect();
        Timeline {
            order,
            pts,
            period,
            keyframes,
        }
    }
}

/// The packet index of the frame shown at time `t` (seconds): the last frame with pts <= t, the
/// first frame for earlier times. Rounds down with a tolerance so a time exactly on a frame (0.1 s
/// at 1/90000) does not slip to the previous frame through float error. `order` is
/// [`display_order`]; [`plan_frames`] uses the same rule, so its `keep` lists hold exactly these.
pub fn shown_at(v: &VideoTrack, order: &[usize], t: f64) -> usize {
    let p = &v.packets;
    let x = t * v.time_base.den as f64 / v.time_base.num as f64;
    let ts = (x + 1e-6).floor() as i64;
    let k = order.partition_point(|&i| p.pts[i] <= ts);
    order[k.saturating_sub(1)]
}

/// Plan a set of individual frames: the frame shown at each time in `times` (the last frame whose
/// pts <= t; the first frame for times before it). Each frame needs a decode run from its keyframe
/// (the same rule as [`plan_clip`]); frames whose runs overlap — same GOP, or a run that passes
/// through the next one's keyframe — share one run, so sparse frames in one GOP are decoded once.
pub fn plan_frames(ix: &MediaIndex, times: &[f64]) -> Result<Vec<FrameGroup>, PlanError> {
    let v = ix.video.as_ref().ok_or(PlanError::NoVideo)?;
    plan_frames_ordered(ix, &display_order(v), times)
}

/// [`plan_frames`] with the track's [`display_order`] given (e.g. a cached [`Timeline`]'s).
pub fn plan_frames_ordered(
    ix: &MediaIndex,
    by_pts: &[usize],
    times: &[f64],
) -> Result<Vec<FrameGroup>, PlanError> {
    let v = ix.video.as_ref().ok_or(PlanError::NoVideo)?;
    let p = &v.packets;
    if p.is_empty() {
        return Err(PlanError::Empty(0.0, 0.0));
    }
    // Target packets (decode indices) and their decode-run starts.
    let mut runs: Vec<(usize, usize, i64)> = Vec::with_capacity(times.len()); // (start, last, pts)
    for &t in times {
        let i = shown_at(v, by_pts, t);
        let start = (0..=i)
            .rev()
            .find(|&j| p.key[j] && p.pts[j] <= p.pts[i])
            .unwrap_or(0);
        runs.push((start, i, p.pts[i]));
    }
    runs.sort_unstable();
    let mut groups: Vec<(usize, usize, Vec<i64>)> = Vec::new();
    for (start, last, pts) in runs {
        match groups.last_mut() {
            // Overlapping or adjacent decode runs: continue the previous one.
            Some(g) if start <= g.1 + 1 => {
                g.1 = g.1.max(last);
                g.2.push(pts);
            }
            _ => groups.push((start, last, vec![pts])),
        }
    }
    Ok(groups
        .into_iter()
        .map(|(start, last, mut keep)| {
            keep.sort_unstable();
            keep.dedup();
            let lo = (start..=last).map(|i| p.pos[i]).min().unwrap();
            let hi = (start..=last).map(|i| p.end(i)).max().unwrap();
            FrameGroup {
                range: lo..hi,
                video: (start..=last).map(|i| (i, p.pos[i] - lo)).collect(),
                keep,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(pts: &[i64], key: &[bool]) -> MediaIndex {
        let n = pts.len();
        let pk = Packets {
            pts: pts.to_vec(),
            dts: (0..n as i64).collect(),
            duration: vec![1; n],
            pos: (0..n as u64).map(|i| i * 100).collect(),
            size: vec![100; n],
            key: key.to_vec(),
            discard: vec![false; n],
            skip_start: vec![0; n],
            sample_start: vec![],
        };
        MediaIndex {
            format: "test".into(),
            size: n as u64 * 100,
            duration_s: n as f64,
            video: Some(VideoTrack {
                stream_index: 0,
                codec: VideoCodec::H264,
                width: 2,
                height: 2,
                turn: 0,
                bits: 8,
                chroma: Chroma::Yuv420,
                time_base: TimeBase { num: 1, den: 1 },
                extradata: vec![],
                nal_length_size: 4,
                param_sets: vec![],
                packets: pk,
            }),
            audio: vec![],
        }
    }

    #[test]
    fn starts_at_keyframe_and_covers_bframe_refs() {
        // Decode order I0 P3 B1 B2 | I4 P7 B5 B6 (pts shown), keyframes at decode idx 0 and 4.
        let ix = track(
            &[0, 3, 1, 2, 4, 7, 5, 6],
            &[true, false, false, false, true, false, false, false],
        );
        // Window [1, 3): frames pts 1, 2 -> need I0 (key), P3 (ref), B1, B2.
        let p = plan_clip(&ix, 1.0, 3.0).unwrap();
        assert_eq!(
            p.video.iter().map(|v| v.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(p.keep, 1..3);
        assert_eq!(p.range, 0..400);
        // Window [5, 7): pts 5, 6 -> key at decode idx 4, through idx 7.
        let p = plan_clip(&ix, 5.0, 7.0).unwrap();
        assert_eq!(
            p.video.iter().map(|v| v.0).collect::<Vec<_>>(),
            vec![4, 5, 6, 7]
        );
        assert_eq!(p.range, 400..800);
        assert_eq!(p.video[0].1, 0);
    }

    #[test]
    fn binary_roundtrip_and_truncation() {
        let mut ix = track(
            &[0, 3, 1, 2, 4, 7, 5, 6],
            &[true, false, false, false, true, false, false, false],
        );
        ix.audio.push(AudioTrack {
            stream_index: 1,
            codec: "aac".into(),
            sample_rate: 48000,
            channels: 2,
            time_base: TimeBase { num: 1, den: 48000 },
            extradata: vec![0x11, 0x90],
            initial_padding: 1024,
            start_time_s: 0.0,
            packets: Packets {
                pts: vec![-1024, 0, 1024],
                dts: vec![-1024, 0, 1024],
                duration: vec![1024; 3],
                pos: vec![50, 250, 450],
                size: vec![10, 11, 12],
                key: vec![true; 3],
                discard: vec![true, false, false],
                skip_start: vec![1024, 0, 0],
                sample_start: vec![-1024, 0, 1024],
            },
        });
        let b = ix.to_bytes();
        assert_eq!(MediaIndex::from_bytes(&b).unwrap(), ix);
        for n in 0..b.len() {
            assert!(
                MediaIndex::from_bytes(&b[..n]).is_err(),
                "prefix {n} accepted"
            );
        }
    }

    #[test]
    fn sparse_frames_share_decode_runs_per_gop() {
        // Decode order I0 P3 B1 B2 | I4 P7 B5 B6 | I8 P9 (pts), keyframes at decode idx 0, 4, 8.
        let ix = track(
            &[0, 3, 1, 2, 4, 7, 5, 6, 8, 9],
            &[
                true, false, false, false, true, false, false, false, true, false,
            ],
        );
        // Frames at t=1.5 (pts 1), 2 (pts 2) share GOP 0; t=9.9 (pts 9) is in GOP 2.
        let g = plan_frames(&ix, &[9.9, 1.5, 2.0]).unwrap();
        assert_eq!(g.len(), 2);
        // pts 2 is B2 at decode idx 3: run I0..B2 covers pts 1 (B1, idx 2) too.
        assert_eq!(
            g[0].video.iter().map(|v| v.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(g[0].keep, vec![1, 2]);
        assert_eq!(
            g[1].video.iter().map(|v| v.0).collect::<Vec<_>>(),
            vec![8, 9]
        );
        assert_eq!(g[1].keep, vec![9]);
        assert_eq!(g[1].range, 800..1000);
        // A keyframe itself decodes alone; the same frame twice is decoded once.
        let g = plan_frames(&ix, &[4.0, 4.2]).unwrap();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].video.len(), 1);
        assert_eq!(g[0].keep, vec![4]);
        // Before the first frame: the first frame.
        assert_eq!(plan_frames(&ix, &[-3.0]).unwrap()[0].keep, vec![0]);
    }

    #[test]
    fn empty_window_is_an_error() {
        let ix = track(&[0, 1, 2], &[true, false, false]);
        assert_eq!(
            plan_clip(&ix, 10.0, 11.0),
            Err(PlanError::Empty(10.0, 11.0))
        );
    }
}
