//! CPU audio decode and sample-accurate clip cutting, fed with forebay's own packets (no demuxer).
//!
//! Decoders come from Symphonia (pure Rust, MPL-2.0) through its codec registry; extra codecs are
//! added by registering more decoders (Opus is registered from `symphonia-opus`). Codecs with no
//! decoder are reported by [`supported`] so ingest can flag or transcode them.
use forebay_index::{AudioCut, AudioTrack, MediaIndex};
use std::sync::OnceLock;
use symphonia::core::codecs::audio::well_known::*;
use symphonia::core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions,
};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration, Timestamp};

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("no decoder for audio codec `{0}`")]
    Unsupported(String),
    #[error("decoder: {0}")]
    Decode(#[from] symphonia::core::errors::Error),
    #[error("packet {0} lies outside the fetched range")]
    Range(usize),
    #[error("reading the media: {0}")]
    Io(#[from] std::io::Error),
}

fn registry() -> &'static CodecRegistry {
    static R: OnceLock<CodecRegistry> = OnceLock::new();
    R.get_or_init(|| {
        let mut r = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut r);
        r.register_audio_decoder::<symphonia_opus::OpusDecoder>();
        r
    })
}

/// Map an FFmpeg/ffprobe codec name (as stored in the index) to a Symphonia codec id.
pub fn codec_id(name: &str) -> Option<AudioCodecId> {
    Some(match name {
        "aac" => CODEC_ID_AAC,
        "mp3" | "mp3float" => CODEC_ID_MP3,
        "flac" => CODEC_ID_FLAC,
        "vorbis" => CODEC_ID_VORBIS,
        "opus" => CODEC_ID_OPUS,
        "alac" => CODEC_ID_ALAC,
        "pcm_s16le" => CODEC_ID_PCM_S16LE,
        "pcm_s24le" => CODEC_ID_PCM_S24LE,
        "pcm_s32le" => CODEC_ID_PCM_S32LE,
        "pcm_f32le" => CODEC_ID_PCM_F32LE,
        _ => return None,
    })
}

/// Whether forebay can decode this codec.
pub fn supported(name: &str) -> bool {
    codec_id(name).is_some_and(|id| registry().get_audio_decoder(id).is_some())
}

/// Decoded audio: interleaved f32, `frames * channels` samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

impl Audio {
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }
}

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

/// Decode a whole audio file held in memory (FLAC, MP3, Ogg Vorbis / Opus, AAC in MP4, ALAC, as
/// enabled): its default audio track as interleaved f32. For datasets of short utterances (ASR),
/// where each sample is one file and no media index is needed.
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

pub fn decode_file(bytes: &[u8]) -> Result<Audio, AudioError> {
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), Default::default());
    let mut reader = symphonia::default::get_probe().probe(
        &Hint::new(),
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let track = reader
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioError::Unsupported("no audio track".into()))?;
    let id = track.id;
    let Some(symphonia::core::codecs::CodecParameters::Audio(params)) = track.codec_params.clone()
    else {
        return Err(AudioError::Unsupported("no audio codec parameters".into()));
    };
    let mut dec = registry().make_audio_decoder(&params, &AudioDecoderOptions::default())?;
    let (mut rate, mut channels) = (
        params.sample_rate.unwrap_or(0),
        params.channels.as_ref().map_or(0, |c| c.count() as u32),
    );
    let mut samples: Vec<f32> = Vec::new();
    while let Some(pkt) = reader.next_packet()? {
        if pkt.track_id != id {
            continue;
        }
        let buf = match dec.decode(&pkt) {
            Ok(b) => b,
            // A corrupt packet is skipped, as ffmpeg and torchaudio do (the decoder recovers at the
            // next one).
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        if rate == 0 || channels == 0 {
            rate = buf.spec().rate();
            channels = buf.spec().channels().count() as u32;
        }
        // Each packet straight into the end of the clip's samples (no intermediate buffer).
        let at = samples.len();
        samples.resize(at + buf.samples_interleaved(), 0.0);
        buf.copy_to_slice_interleaved(&mut samples[at..]);
    }
    Ok(Audio {
        sample_rate: rate,
        channels: channels.max(1),
        samples,
    })
}

/// Interleaved PCM -> `channels` planes of `n` samples at `rate`, written into `out` [C, n]. Mono =
/// channel average, stereo = first two channels (mono duplicated). Band-limited windowed-sinc
/// interpolation (Hann window, 16 zero crossings per side; cutoff at the lower Nyquist frequency of
/// the two rates, so downsampling does not alias). Samples past the cut are zero.
///
/// Output sample `i` sits at input position `i * in / out`, so its fractional part takes one of
/// `out / gcd(in, out)` values (one at 48 -> 16 kHz, 160 at 44.1 -> 16 kHz). The taps of each phase are
/// computed once per call, and every output sample is a dot product with its phase's taps.
pub fn resample_into(a: &Audio, rate: u32, channels: u32, out: &mut [f32]) {
    let (ch_in, n) = (a.channels.max(1) as usize, out.len() / channels as usize);
    let frames = a.frames();
    let filter = (a.sample_rate != rate).then(|| Polyphase::new(a.sample_rate, rate));
    let mut src = vec![0f32; frames];
    for c in 0..channels as usize {
        // The source signal for this output channel.
        for (f, s) in src.iter_mut().enumerate() {
            let row = &a.samples[f * ch_in..(f + 1) * ch_in];
            *s = if channels == 1 {
                row.iter().sum::<f32>() / ch_in as f32
            } else {
                row[c.min(ch_in - 1)]
            };
        }
        let plane = &mut out[c * n..(c + 1) * n];
        match &filter {
            None => {
                for (i, o) in plane.iter_mut().enumerate() {
                    *o = src.get(i).copied().unwrap_or(0.0);
                }
            }
            Some(p) => p.apply(&src, plane),
        }
    }
}

/// The windowed-sinc taps of a rate change, one row per phase (see `resample_into`). Above `MAX_PHASES`
/// phases (rates with a small common divisor) the table would cost more than it saves, and each output
/// sample computes its taps instead.
struct Polyphase {
    /// Input samples per output sample, as the fraction `step / den`.
    step: u64,
    den: u64,
    /// Taps per phase: input samples `centre - half + 1 ..= centre + half`.
    half: isize,
    cutoff: f64,
    /// `den` rows of `2 * half` taps; empty above `MAX_PHASES`.
    taps: Vec<f64>,
}

impl Polyphase {
    const ZEROS: f64 = 16.0;
    const MAX_PHASES: u64 = 4096;

    /// The tap at distance `d = x - k` input samples: a Hann-windowed sinc over 16 zero crossings.
    fn tap(d: f64, cutoff: f64) -> f64 {
        let t = d * cutoff; // in output-rate sample units
        if t.abs() > Self::ZEROS {
            return 0.0;
        }
        let sinc = if t.abs() < 1e-9 {
            1.0
        } else {
            (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t)
        };
        sinc * (0.5 + 0.5 * (std::f64::consts::PI * t / Self::ZEROS).cos()) * cutoff
    }

    fn new(from: u32, to: u32) -> Self {
        let g = gcd(from as u64, to as u64);
        let (step, den) = (from as u64 / g, to as u64 / g);
        let ratio = from as f64 / to as f64;
        let cutoff = (1.0 / ratio).min(1.0); // relative to the input Nyquist
        let half = (Self::ZEROS / cutoff).ceil() as isize; // kernel half-width in input samples
        let width = 2 * half as usize;
        let mut taps = Vec::new();
        if den <= Self::MAX_PHASES {
            taps = vec![0f64; den as usize * width];
            for ph in 0..den as usize {
                let row = &mut taps[ph * width..(ph + 1) * width];
                Self::row(ph as f64 / den as f64, half, cutoff, row);
            }
        }
        Polyphase {
            step,
            den,
            half,
            cutoff,
            taps,
        }
    }

    /// The taps of an output sample `frac` input samples past its centre input sample, for inputs
    /// `centre - half + 1 ..= centre + half` (so `x - k = frac + half - 1 - j`).
    fn row(frac: f64, half: isize, cutoff: f64, row: &mut [f64]) {
        for (j, w) in row.iter_mut().enumerate() {
            *w = Self::tap(frac + half as f64 - 1.0 - j as f64, cutoff);
        }
    }

    fn apply(&self, src: &[f32], plane: &mut [f32]) {
        let width = 2 * self.half as usize;
        let mut own = vec![0f64; if self.taps.is_empty() { width } else { 0 }];
        for (i, o) in plane.iter_mut().enumerate() {
            let pos = i as u64 * self.step; // the input position, in units of 1 / den
            let (centre, ph) = ((pos / self.den) as isize, (pos % self.den) as usize);
            let taps = if self.taps.is_empty() {
                Self::row(
                    ph as f64 / self.den as f64,
                    self.half,
                    self.cutoff,
                    &mut own,
                );
                &own[..]
            } else {
                &self.taps[ph * width..(ph + 1) * width]
            };
            let k0 = centre - self.half + 1;
            let (lo, hi) = (
                (-k0).clamp(0, width as isize) as usize,
                (src.len() as isize - k0).clamp(0, width as isize) as usize,
            );
            let mut acc = 0.0f64;
            for j in lo..hi {
                acc += src[(k0 + j as isize) as usize] as f64 * taps[j];
            }
            *o = acc as f32;
        }
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct form `resample_into` replaces: every tap computed at every output sample.
    fn direct(a: &Audio, rate: u32, out: &mut [f32]) {
        const ZEROS: f64 = 16.0;
        let src: Vec<f32> = a.samples.clone(); // (mono)
        let ratio = a.sample_rate as f64 / rate as f64;
        let cutoff = (1.0 / ratio).min(1.0);
        let half = (ZEROS / cutoff).ceil() as isize;
        for (i, o) in out.iter_mut().enumerate() {
            let x = i as f64 * ratio;
            let centre = x.floor() as isize;
            let mut acc = 0.0f64;
            for k in (centre - half + 1)..=(centre + half) {
                if k < 0 || k as usize >= src.len() {
                    continue;
                }
                let t = (x - k as f64) * cutoff;
                let sinc = if t.abs() < 1e-9 {
                    1.0
                } else {
                    (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t)
                };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * t / ZEROS).cos();
                if t.abs() <= ZEROS {
                    acc += src[k as usize] as f64 * sinc * w * cutoff;
                }
            }
            *o = acc as f32;
        }
    }

    #[test]
    fn polyphase_matches_the_direct_form() {
        let mut state = 1u64;
        let noise: Vec<f32> = (0..48000 * 2)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        // (one phase, 160 phases, upsampling, and 44,101 phases: the per-sample fallback)
        for (from, to) in [
            (48000, 16000),
            (44100, 16000),
            (16000, 48000),
            (48000, 44101),
        ] {
            let a = Audio {
                sample_rate: from,
                channels: 1,
                samples: noise[..from as usize].to_vec(),
            };
            let n = to as usize;
            let (mut got, mut want) = (vec![0f32; n], vec![0f32; n]);
            resample_into(&a, to, 1, &mut got);
            direct(&a, to, &mut want);
            let err = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(err < 1e-6, "{from} -> {to}: max error {err}");
        }
    }

    #[test]
    #[ignore] // (timing: cargo test --release -p forebay-audio -- --ignored --nocapture)
    fn resample_speed() {
        let a = Audio {
            sample_rate: 48000,
            channels: 2,
            samples: vec![0.25; 48000 * 2 * 4],
        };
        for to in [16000u32, 44100] {
            let mut out = vec![0f32; to as usize * 4];
            let t = std::time::Instant::now();
            for _ in 0..10 {
                resample_into(&a, to, 1, &mut out);
            }
            println!(
                "4 s of 48 kHz stereo -> {to} Hz mono: {:.2} ms",
                t.elapsed().as_secs_f64() * 100.0
            );
            let mono = Audio {
                sample_rate: 48000,
                channels: 1,
                samples: vec![0.25; 48000 * 4],
            };
            let t = std::time::Instant::now();
            direct(&mono, to, &mut out);
            println!(
                "  direct form (mono input): {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    #[test]
    fn registry_covers_common_codecs() {
        for c in ["aac", "mp3", "flac", "vorbis", "opus", "alac", "pcm_s16le"] {
            assert!(supported(c), "{c}");
        }
        assert!(!supported("ac3"));
        assert!(!supported("eac3"));
    }

    /// Whole files in every container the docs name decode (needs ffmpeg; skipped without it).
    #[test]
    fn decode_file_containers() {
        let dir = std::env::temp_dir().join(format!("forebay-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (ext, codec) in [
            ("wav", "pcm_s16le"),
            ("flac", "flac"),
            ("mp3", "libmp3lame"),
            ("ogg", "libvorbis"),
            ("opus", "libopus"),
            ("m4a", "aac"),
            ("mka", "flac"),
        ] {
            let path = dir.join(format!("a.{ext}"));
            let ok = std::process::Command::new("ffmpeg")
                .args([
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=1",
                ])
                .args(["-ar", "48000", "-c:a", codec])
                .arg(&path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !ok {
                eprintln!("skip {ext}: ffmpeg could not write it");
                continue;
            }
            let a = decode_file(&std::fs::read(&path).unwrap())
                .unwrap_or_else(|e| panic!("{ext}: {e}"));
            let secs = a.frames() as f64 / a.sample_rate as f64;
            assert!((0.9..1.2).contains(&secs), "{ext}: {secs} s");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
