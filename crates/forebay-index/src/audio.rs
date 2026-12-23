//! Audio decode against the index: a track's decoder fed with forebay's own packets (no demuxer),
//! sample-accurate clip cutting, and the decoded timeline that makes cuts sample-accurate.
use crate::{AudioCut, AudioTrack, MediaIndex};
use forebay_codec::audio::{Audio, AudioError, codec_id, registry, supported};
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoder, AudioDecoderOptions};
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration, Timestamp};

/// A decoder for one audio track; reuse it across clips of the same track.
pub struct TrackDecoder {
    dec: Box<dyn AudioDecoder>,
    channels: u32,
    rate: u32,
    scratch: Vec<f32>,
}

impl TrackDecoder {
    pub fn new(track: &AudioTrack) -> Result<Self, AudioError> {
        let id =
            codec_id(&track.codec).ok_or_else(|| AudioError::Unsupported(track.codec.clone()))?;
        let mut p = AudioCodecParameters::new();
        p.for_codec(id).with_sample_rate(track.sample_rate);
        if track.channels > 0 {
            p.with_channels(symphonia::core::audio::Channels::Discrete(
                track.channels as u16,
            ));
        }
        if !track.extradata.is_empty() {
            p.with_extra_data(track.extradata.clone().into_boxed_slice());
        }
        // Trimming (priming/padding) is done by forebay from the index, not by the decoder.
        let mut opts = AudioDecoderOptions::default();
        opts.gapless = false;
        let dec = registry()
            .make_audio_decoder(&p, &opts)
            .map_err(|e| match e {
                symphonia::core::errors::Error::Unsupported(_) => {
                    AudioError::Unsupported(track.codec.clone())
                }
                e => AudioError::Decode(e),
            })?;
        Ok(Self {
            dec,
            channels: track.channels,
            rate: track.sample_rate,
            scratch: Vec::new(),
        })
    }

    /// Decode the packets of `cut` from `buf` (the bytes of the clip's fetched range) and return
    /// exactly `cut.len` frames starting at the clip start (zero-padded if the track ends early).
    pub fn decode_cut(
        &mut self,
        track: &AudioTrack,
        cut: &AudioCut,
        buf: &[u8],
    ) -> Result<Audio, AudioError> {
        self.dec.reset();
        let ch = self.channels.max(1) as usize;
        let mut out: Vec<f32> = Vec::with_capacity((cut.drop + cut.len) as usize * ch);
        let p = &track.packets;
        for &(pi, off) in &cut.packets {
            let data = buf
                .get(off as usize..off as usize + p.size[pi] as usize)
                .ok_or(AudioError::Range(pi))?;
            let pkt = PacketRef::new(
                0,
                Timestamp::new(p.pts[pi]),
                Duration::new(p.duration[pi].max(0) as u64),
                data,
            );
            let decoded = self.dec.decode_ref(&pkt)?;
            // (a damaged packet can decode to another length, which would move all that follows it)
            if let Some(&[a, b]) = p.sample_start.get(pi..pi + 2)
                && decoded.frames() as i64 != b - a
            {
                return Err(AudioError::Damaged(format!(
                    "packet {pi} decodes to {} samples, not {}",
                    decoded.frames(),
                    b - a
                )));
            }
            self.scratch.clear();
            decoded.copy_to_vec_interleaved(&mut self.scratch);
            let skip = (p.skip_start[pi] as usize * ch).min(self.scratch.len());
            out.extend_from_slice(&self.scratch[skip..]);
        }
        let start = (cut.drop as usize * ch).min(out.len());
        let want = cut.len as usize * ch;
        let mut samples: Vec<f32> = out[start..].iter().take(want).copied().collect();
        samples.resize(want, 0.0);
        Ok(Audio {
            sample_rate: self.rate,
            channels: self.channels,
            samples,
        })
    }
}

/// Fill `packets.sample_start` for every audio track, so clip cuts are sample-accurate.
///
/// Each track is decoded once and its samples placed contiguously from the presentation start:
/// `round(start_time * rate) - skip_start[0]`, then the running count of decoded samples, as the
/// decoders output them (and as FFmpeg-based loaders concatenate them). Container timestamps are not
/// enough even at a 1/sample_rate time base: muxers round them (an MP4 sample table listing AAC
/// frames of 1023 and 1025 samples, which decode to 1024 each), and Matroska ticks are 1 ms. Tracks
/// whose codec has no decoder, or that fail to decode, are left unrefined (placed by pts). `read(pos, len)` returns file
/// bytes. Returns the number of tracks refined.
pub fn refine_timeline(
    ix: &mut MediaIndex,
    read: &mut dyn FnMut(u64, usize) -> std::io::Result<Vec<u8>>,
) -> Result<usize, AudioError> {
    let mut decoded = 0;
    for a in ix.audio.iter_mut() {
        let n = a.packets.len();
        if n == 0 {
            continue;
        }
        if !supported(&a.codec) {
            continue;
        }
        let mut dec = TrackDecoder::new(a)?;
        let mut pos =
            (a.start_time_s * a.sample_rate as f64).round() as i64 - a.packets.skip_start[0] as i64;
        let mut starts = Vec::with_capacity(n);
        for i in 0..n {
            starts.push(pos);
            let data = read(a.packets.pos[i], a.packets.size[i] as usize)
                .map_err(|_| AudioError::Range(i))?;
            let pkt = PacketRef::new(
                0,
                Timestamp::new(a.packets.pts[i]),
                Duration::new(a.packets.duration[i].max(0) as u64),
                &data,
            );
            pos += dec.dec.decode_ref(&pkt)?.frames() as i64;
        }
        a.packets.sample_start = starts;
        decoded += 1;
    }
    Ok(decoded)
}

/// [`refine_timeline`] for a media file on local disk.
pub fn refine_file(ix: &mut MediaIndex, path: &std::path::Path) -> Result<usize, AudioError> {
    use std::io::{Read, Seek, SeekFrom};
    if ix.audio.iter().all(|a| !supported(&a.codec)) {
        return Ok(0);
    }
    let mut f = std::fs::File::open(path)?;
    refine_timeline(ix, &mut |pos, len| {
        let mut buf = vec![0u8; len];
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(&mut buf)?;
        Ok(buf)
    })
}
