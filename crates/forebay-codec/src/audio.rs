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
    #[error("the audio is damaged: {0}")]
    Damaged(String),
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
///
/// Every sample returned is at its own time. A file that lost some of its audio is an error, wherever that shows:
/// leaving the lost part out would move all that follows it, away from its transcript or its video.
pub fn decode_file(bytes: &[u8]) -> Result<Audio, AudioError> {
    match crate::flac::decode(bytes) {
        Some(a) => Ok(a),
        None => {
            crate::framing::check(bytes).map_err(AudioError::Damaged)?;
            decode_any(bytes)
        }
    }
}

/// The seconds of audio in a file, as [`decode_file`] decodes it, without keeping its samples: what a loader
/// delivers of it. A FLAC file states its length (and [`decode_file`] checks it).
pub fn seconds(bytes: &[u8]) -> Result<f64, AudioError> {
    if let Some((rate, total)) = crate::flac::stated(bytes) {
        return Ok(total as f64 / f64::from(rate));
    }
    crate::framing::check(bytes).map_err(AudioError::Damaged)?;
    let (a, frames) = decode_symphonia(bytes, false)?;
    Ok(frames as f64 / f64::from(a.sample_rate.max(1)))
}

/// Checks that a file's packets follow each other in time, as the samples made of them do.
#[derive(Default)]
struct Timeline {
    /// When the first samples start, in seconds.
    start: Option<f64>,
    /// The seconds decoded so far.
    decoded: f64,
}

impl Timeline {
    /// A packet from `at` to `end`, which holds `length` seconds of samples, follows those before it.
    fn follow(&mut self, at: f64, end: f64, length: f64) -> Result<(), AudioError> {
        if length == 0.0 {
            return Ok(());
        }
        // (the first packet's start is cut off, where the encoder's delay is)
        let gap = match self.start {
            Some(start) => at - start - self.decoded,
            None => {
                self.start = Some(end - length);
                0.0
            }
        };
        // (containers round their times, to the millisecond in Matroska)
        if gap.abs() > (length / 2.0).max(0.003) {
            return Err(AudioError::Damaged(format!(
                "its packets are {:.0} ms apart at {at:.3} s, where they should follow each other",
                gap * 1e3
            )));
        }
        self.decoded += length;
        Ok(())
    }
}

/// [`decode_file`] with Symphonia, whatever the format.
pub(crate) fn decode_any(bytes: &[u8]) -> Result<Audio, AudioError> {
    decode_symphonia(bytes, true).map(|(a, _)| a)
}

/// A file decoded by Symphonia, and its samples per channel; `keep`: the samples too (else none).
fn decode_symphonia(bytes: &[u8], keep: bool) -> Result<(Audio, usize), AudioError> {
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
    let (id, tick) = (track.id, track.time_base);
    // (a FLAC file states its length; other containers estimate it)
    let expected = track.num_frames.filter(|_| bytes.starts_with(b"fLaC"));
    // (a Matroska file states when its last track ends)
    let info = reader.media_info();
    let ends = match (info.time_base, info.duration) {
        (Some(b), Some(d))
            if bytes.starts_with(b"\x1a\x45\xdf\xa3") && reader.tracks().len() == 1 =>
        {
            Some(d.get() as f64 * f64::from(b.numer.get()) / f64::from(b.denom.get()))
        }
        _ => None,
    };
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
    let mut frames = 0usize;
    let mut timeline = Timeline::default();
    while let Some(pkt) = reader.next_packet()? {
        if pkt.track_id != id {
            continue;
        }
        let buf = dec.decode(&pkt)?;
        if rate == 0 || channels == 0 {
            rate = buf.spec().rate();
            channels = buf.spec().channels().count() as u32;
        }
        if let Some(b) = tick {
            let second = f64::from(b.numer.get()) / f64::from(b.denom.get());
            let at = pkt.pts.get() as f64 * second;
            let end = at + pkt.dur.get() as f64 * second;
            timeline.follow(at, end, buf.frames() as f64 / f64::from(rate.max(1)))?;
        }
        frames += buf.frames();
        if keep {
            // Each packet straight into the end of the clip's samples (no intermediate buffer).
            let at = samples.len();
            samples.resize(at + buf.samples_interleaved(), 0.0);
            buf.copy_to_slice_interleaved(&mut samples[at..]);
        }
    }
    let audio = Audio {
        sample_rate: rate,
        channels: channels.max(1),
        samples,
    };
    let seconds = frames as f64 / f64::from(rate.max(1));
    if let Some(s) = ends.filter(|s| s - seconds > 0.1) {
        return Err(AudioError::Damaged(format!(
            "it states {s:.2} s of audio and holds {seconds:.2} s"
        )));
    }
    match expected {
        Some(n) if n > 0 && n != frames as u64 => Err(AudioError::Damaged(format!(
            "it states {n} samples and holds {frames}"
        ))),
        _ => Ok((audio, frames)),
    }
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

    /// Two seconds of a sweep, whose samples tell where in the clip they are, as each codec's file (needs ffmpeg).
    fn sweeps() -> Vec<(&'static str, Vec<u8>)> {
        let dir = std::env::temp_dir().join(format!("forebay-damage-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut out = Vec::new();
        for (ext, args) in [
            ("wav", &["-c:a", "pcm_s16le"][..]),
            ("flac", &["-c:a", "flac"]),
            ("mp3", &["-c:a", "libmp3lame", "-b:a", "96k"]),
            ("ogg", &["-c:a", "libvorbis"]),
            ("opus", &["-c:a", "libopus"]),
            ("m4a", &["-c:a", "aac"]),
            ("mka", &["-c:a", "flac"]),
        ] {
            let path = dir.join(format!("a.{ext}"));
            let ok = std::process::Command::new("ffmpeg")
                .args(["-loglevel", "error", "-y", "-f", "lavfi", "-i"])
                .arg("aevalsrc=0.5*sin(2*PI*(100*t+400*t*t)):s=48000:d=2")
                .args(args)
                .arg(&path)
                .status()
                .is_ok_and(|s| s.success());
            if ok {
                out.push((ext, std::fs::read(&path).unwrap()));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        out
    }

    /// The samples of a damaged file are each at their own time, or the file fails: none is left out and the gap
    /// closed (needs ffmpeg; skipped without it).
    #[test]
    fn damage_never_shifts_the_samples() {
        let mut shifted = Vec::new();
        for (ext, file) in sweeps() {
            let clean = decode_file(&file).unwrap();
            let (mut fails, mut kept) = (0, 0);
            let mut noise = 0x9e37_79b9u32;
            for at in 2..18 {
                for kind in ["noise", "zeros", "cut", "repeat", "end"] {
                    // (nothing in a WAV file tells bytes that are there twice)
                    if (ext, kind) == ("wav", "repeat") {
                        continue;
                    }
                    for n in [16, 700, 3000] {
                        let a = file.len() * at / 20;
                        let b = (a + n).min(file.len());
                        let mut f = file.clone();
                        match kind {
                            "noise" => f[a..b].iter_mut().for_each(|x| {
                                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                *x = (noise >> 24) as u8;
                            }),
                            "zeros" => f[a..b].fill(0),
                            "cut" => drop(f.drain(a..b)),
                            "repeat" => {
                                let again = f[a..b].to_vec();
                                f.splice(b..b, again);
                            }
                            _ => f.truncate(a),
                        }
                        let Ok(got) = decode_file(&f) else {
                            fails += 1;
                            continue;
                        };
                        // (what is far from the damage sounds as it did, at its own time)
                        let good = got
                            .samples
                            .iter()
                            .zip(&clean.samples)
                            .filter(|(x, y)| (*x - *y).abs() < 0.05)
                            .count();
                        let lost = clean.samples.len() - good;
                        if got.samples.len() != clean.samples.len()
                            || lost > clean.samples.len() * 45 / 100
                        {
                            shifted.push(format!(
                                "{ext}: {kind} of {n} bytes at {at}/20: {} of {} samples, {good} in place",
                                got.samples.len(),
                                clean.samples.len()
                            ));
                        } else {
                            kept += 1;
                        }
                    }
                }
            }
            println!("{ext}: {fails} fail, {kept} keep their time");
        }
        assert!(
            shifted.is_empty(),
            "{} shifted:\n{}",
            shifted.len(),
            shifted.join("\n")
        );
    }
}
