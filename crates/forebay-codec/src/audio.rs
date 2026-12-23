//! CPU audio decode (bytes -> interleaved f32 samples) and resampling.
//!
//! Whole FLAC files have a decoder here (`flac.rs`). The others, and streams inside containers, come from
//! Symphonia (pure Rust, MPL-2.0) through its codec registry; extra codecs are
//! added by registering more decoders (Opus is registered from `symphonia-opus`). Codecs with no
//! decoder are reported by [`supported`] so ingest can flag or transcode them.
use std::sync::OnceLock;
use symphonia::core::codecs::audio::well_known::*;
use symphonia::core::codecs::audio::{AudioCodecId, AudioDecoderOptions};
use symphonia::core::codecs::registry::CodecRegistry;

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

/// The codec registry: Symphonia's enabled decoders plus Opus.
pub fn registry() -> &'static CodecRegistry {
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

/// Decode a whole audio file held in memory (FLAC, MP3, Ogg Vorbis / Opus, AAC in MP4, ALAC, as
/// enabled): its default audio track as interleaved f32. For datasets of short utterances (ASR),
/// where each sample is one file and no media index is needed.
pub fn decode_file(bytes: &[u8]) -> Result<Audio, AudioError> {
    match crate::flac::decode(bytes) {
        Some(a) => Ok(a),
        None => decode_any(bytes),
    }
}

/// [`decode_file`] with Symphonia, whatever the format.
pub(crate) fn decode_any(bytes: &[u8]) -> Result<Audio, AudioError> {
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
    let n = out.len() / channels as usize;
    resample_planes(a, rate, channels, n, n, out);
}

/// [`resample_into`], the planes `stride` samples apart in `out` (plane `c` is `out[c * stride..c * stride + n]`;
/// samples between the planes are left as they are). The first `n` samples of a plane are the same whatever `n`:
/// a clip cut to `n` samples can be resampled straight into a slot of that size.
pub fn resample_planes(
    a: &Audio,
    rate: u32,
    channels: u32,
    n: usize,
    stride: usize,
    out: &mut [f32],
) {
    let ch_in = a.channels.max(1) as usize;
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
        let plane = &mut out[c * stride..c * stride + n];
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

    /// Planes resampled into a strided slot, cut short, are the first samples of the whole planes, and leave the
    /// slot's samples between them as they were.
    #[test]
    fn strided_planes_cut_short_are_the_start_of_the_whole_ones() {
        let samples: Vec<f32> = (0..2 * 3000)
            .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
            .collect();
        let a = Audio {
            sample_rate: 44100,
            channels: 2,
            samples,
        };
        for (to, ch) in [(16000u32, 1u32), (16000, 2), (44100, 2)] {
            let total = 3000 * to as usize / 44100;
            let mut whole = vec![0f32; ch as usize * total];
            resample_into(&a, to, ch, &mut whole);
            let (n, stride) = (total - 7, total + 5);
            let mut slot = vec![-1f32; ch as usize * stride];
            resample_planes(&a, to, ch, n, stride, &mut slot);
            for c in 0..ch as usize {
                assert_eq!(
                    slot[c * stride..c * stride + n],
                    whole[c * total..c * total + n]
                );
                assert!(
                    slot[c * stride + n..(c + 1) * stride]
                        .iter()
                        .all(|&v| v == -1.0)
                );
            }
        }
    }

    #[test]
    #[ignore] // (timing: cargo test --release -p forebay-codec -- --ignored --nocapture)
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
