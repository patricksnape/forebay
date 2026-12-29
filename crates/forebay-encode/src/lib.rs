//! Video encoding for forebay's ingest and prime: an H.264 re-encode with keyframes on a fixed time grid (each
//! GOP starts at a known time, so a clip's first frame is a short decode away), the short side scaled, the
//! audio copied.
//!
//! - [`Encoder::Nvenc`]: in-process, through FFmpeg's libraries (feature `libav`; forebay's wheels bundle an
//!   LGPL FFmpeg with NVENC): demux, decode, scale, encode with `h264_nvenc`, mux to MP4.
//! - [`Encoder::X264`]: libx264 is GPL, so forebay never links it: the encode runs in an `ffmpeg` program the
//!   caller names.
//!
//! Both produce the same stream layout: keyframes forced at `t >= n * gop` (ffmpeg's
//! `-force_key_frames expr:gte(t,n_forced*gop)`), no scene-cut keyframes, frame timestamps passed through,
//! `yuv420p`, `+faststart`.
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

#[cfg(feature = "libav")]
mod frames;
#[cfg(feature = "libav")]
mod nvenc;
#[cfg(feature = "libav")]
pub use frames::{Frame, decode_frames};

/// The H.264 encoder of a re-encode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Encoder {
    /// libx264 in an external `ffmpeg` program, at this preset (`veryfast`, ...), CRF = `crf`.
    X264 { preset: String },
    /// NVIDIA's NVENC (preset p4, constant quality `crf`, forced keyframes as IDRs), in-process.
    Nvenc,
}

/// A re-encode.
#[derive(Clone, Debug)]
pub struct VideoEncode {
    /// Seconds between forced keyframes; `None`: the encoder's own GOP structure.
    pub gop: Option<f64>,
    /// The output's short side at most this many pixels (the long side follows the aspect ratio, even; a video
    /// already that small is not scaled up); `None`: as the input.
    pub short_side: Option<u32>,
    /// x264's CRF, or NVENC's constant-quality level.
    pub crf: u32,
    pub encoder: Encoder,
}

/// Re-encode the first video stream of `src` into the MP4 `dst` (audio streams copied). `ffmpeg`: the program
/// for [`Encoder::X264`].
pub fn encode_video(
    src: &Path,
    dst: &Path,
    spec: &VideoEncode,
    ffmpeg: &OsStr,
) -> Result<(), String> {
    if spec.gop.is_some_and(|g| !(g > 0.0 && g.is_finite())) {
        return Err(format!("gop {:?}: seconds > 0", spec.gop));
    }
    if spec.short_side == Some(0) {
        return Err("short_side 0".into());
    }
    match &spec.encoder {
        Encoder::X264 { preset } => x264(src, dst, spec, preset, ffmpeg),
        #[cfg(feature = "libav")]
        Encoder::Nvenc => nvenc::transcode(src, dst, spec),
        #[cfg(not(feature = "libav"))]
        Encoder::Nvenc => Err("NVENC encoding needs forebay's CUDA build".into()),
    }
}

/// An audio codec for [`transcode_audio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioCodec {
    /// FLAC (lossless).
    Flac,
    /// AAC at 192 kb/s.
    Aac,
}

/// Remux `src` into `dst` with the first video stream, if there is one, copied and the audio re-encoded to `codec`, in the program
/// `ffmpeg` (for audio forebay cannot decode).
pub fn transcode_audio(
    src: &Path,
    dst: &Path,
    codec: AudioCodec,
    ffmpeg: &OsStr,
) -> Result<(), String> {
    let mut c = Command::new(ffmpeg);
    c.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(src);
    // (V: a cover picture is no video)
    c.args(["-map", "0:V:0?", "-map", "0:a?", "-c:v", "copy"]);
    match codec {
        AudioCodec::Flac => c.args(["-c:a", "flac"]),
        AudioCodec::Aac => c.args(["-c:a", "aac", "-b:a", "192k"]),
    };
    run(c.arg(dst), ffmpeg, src, "audio")
}

fn run(c: &mut Command, ffmpeg: &OsStr, src: &Path, what: &str) -> Result<(), String> {
    let out = c
        .output()
        .map_err(|e| format!("{}: {e}", ffmpeg.to_string_lossy()))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} ({what}) failed on {}: {}",
            ffmpeg.to_string_lossy(),
            src.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// The output size of scaling `(w, h)` to short side at most `s`: `(w, h)` when the short side is already at most `s`,
/// else as ffmpeg's
/// `scale='if(lt(iw,ih),S,-2)':'if(lt(iw,ih),-2,S)'`: the long side `round(long * S / short / 2) * 2`.
pub fn scaled_size(w: u32, h: u32, s: u32) -> (u32, u32) {
    // (ffmpeg's -2: av_rescale(S, long, short * 2) * 2, rounding half away from zero)
    let other = |long: u32, short: u32| -> u32 {
        let num = s as u64 * long as u64;
        let den = short as u64 * 2;
        (((num + den / 2) / den) * 2) as u32
    };
    if w.min(h) <= s {
        return (w, h);
    }
    if w < h {
        (s, other(h, w))
    } else {
        (other(w, h), s)
    }
}

/// The arguments of the libx264 encode from the video stream on: scaling, rate control, keyframes, pixel format.
fn x264_video_args(c: &mut Command, spec: &VideoEncode, preset: &str) {
    if let Some(s) = spec.short_side {
        c.args([
            "-vf",
            // (never up: a short side already at most s stays)
            &format!("scale='if(lt(iw,ih),min({s},iw),-2)':'if(lt(iw,ih),-2,min({s},ih))'"),
        ]);
    }
    c.args([
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        &spec.crf.to_string(),
    ]);
    if spec.gop.is_some() {
        c.args(["-sc_threshold", "0", "-bf", "0"]);
    }
    c.args(["-pix_fmt", "yuv420p"]);
    if let Some(g) = spec.gop {
        c.args(["-force_key_frames", &format!("expr:gte(t,n_forced*{g})")]);
    }
}

/// libx264 through `ffmpeg` (the arguments of forebay's original re-encode).
fn x264(
    src: &Path,
    dst: &Path,
    spec: &VideoEncode,
    preset: &str,
    ffmpeg: &OsStr,
) -> Result<(), String> {
    let mut c = Command::new(ffmpeg);
    c.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(src);
    c.args(["-map", "0:v:0", "-map", "0:a?"]);
    x264_video_args(&mut c, spec, preset);
    c.args(["-c:a", "copy", "-movflags", "+faststart"]).arg(dst);
    run(&mut c, ffmpeg, src, "libx264")
}

/// Encode RGB frames into the MP4 `dst`, with the settings of [`encode_video`]. `rgb` holds `width * height * 3`
/// bytes per frame, frames one after another, shown at `fps`. [`Encoder::X264`] runs in the program `ffmpeg`, which
/// reads the frames from its standard input; [`Encoder::Nvenc`] encodes them in-process.
pub fn encode_frames(
    rgb: &[u8],
    width: u32,
    height: u32,
    fps: f64,
    dst: &Path,
    spec: &VideoEncode,
    ffmpeg: &OsStr,
) -> Result<(), String> {
    if spec.gop.is_some_and(|g| !(g > 0.0 && g.is_finite())) {
        return Err(format!("gop {:?}: seconds > 0", spec.gop));
    }
    if spec.short_side == Some(0) {
        return Err("short_side 0".into());
    }
    if !(fps > 0.0 && fps.is_finite()) {
        return Err(format!("fps {fps}: frames per second > 0"));
    }
    let frame = width as usize * height as usize * 3;
    if frame == 0 || rgb.is_empty() || !rgb.len().is_multiple_of(frame) {
        return Err(format!(
            "{} bytes are not whole {width}x{height} RGB frames",
            rgb.len()
        ));
    }
    let preset = match &spec.encoder {
        Encoder::X264 { preset } => preset,
        #[cfg(feature = "libav")]
        Encoder::Nvenc => return nvenc::encode_frames(rgb, width, height, fps, dst, spec),
        #[cfg(not(feature = "libav"))]
        Encoder::Nvenc => return Err("NVENC encoding needs forebay's CUDA build".into()),
    };
    let mut c = Command::new(ffmpeg);
    c.args(["-hide_banner", "-loglevel", "error", "-y"]);
    c.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s"])
        .arg(format!("{width}x{height}"));
    c.args(["-framerate", &fps.to_string(), "-i", "-", "-an"]);
    x264_video_args(&mut c, spec, preset);
    c.args(["-movflags", "+faststart"]).arg(dst);
    run_stdin(&mut c, ffmpeg, rgb, "libx264")
}

/// Encode 16-bit little-endian interleaved PCM into `dst` with `codec`, in the program `ffmpeg`: FLAC is lossless,
/// AAC is not. `pcm` is read from the program's standard input.
pub fn encode_pcm(
    pcm: &[u8],
    rate: u32,
    channels: u32,
    codec: AudioCodec,
    dst: &Path,
    ffmpeg: &OsStr,
) -> Result<(), String> {
    if rate == 0 || channels == 0 {
        return Err(format!("rate {rate} and {channels} channels: both > 0"));
    }
    if pcm.is_empty() || !pcm.len().is_multiple_of(2 * channels as usize) {
        return Err(format!(
            "{} bytes are not whole {channels}-channel 16-bit samples",
            pcm.len()
        ));
    }
    let mut c = Command::new(ffmpeg);
    c.args(["-hide_banner", "-loglevel", "error", "-y", "-f", "s16le"]);
    c.args([
        "-ar",
        &rate.to_string(),
        "-ac",
        &channels.to_string(),
        "-i",
        "-",
    ]);
    match codec {
        AudioCodec::Flac => c.args(["-c:a", "flac"]),
        AudioCodec::Aac => c.args(["-c:a", "aac", "-b:a", "192k"]),
    };
    run_stdin(c.arg(dst), ffmpeg, pcm, "audio")
}

/// Run `c` with `input` on its standard input (written while the program runs, its errors read meanwhile).
fn run_stdin(c: &mut Command, ffmpeg: &OsStr, input: &[u8], what: &str) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::process::Stdio;
    let mut child = c
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{}: {e}", ffmpeg.to_string_lossy()))?;
    let mut stdin = child.stdin.take().expect("piped stdin");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let (status, err) = std::thread::scope(|s| {
        let errs = s.spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        });
        // (a program that exits early closes the pipe: its error text says why)
        let _ = stdin.write_all(input);
        drop(stdin);
        let status = child.wait();
        (status, errs.join().unwrap_or_default())
    });
    match status {
        Ok(st) if st.success() => Ok(()),
        _ => Err(format!(
            "{} ({what}) failed: {}",
            ffmpeg.to_string_lossy(),
            err.trim()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_size_matches_ffmpeg_minus_two() {
        assert_eq!(scaled_size(1920, 1080, 256), (456, 256)); // 455.1 -> 456
        assert_eq!(scaled_size(1080, 1920, 256), (256, 456));
        assert_eq!(scaled_size(720, 720, 255), (256, 255)); // square: h = S, w = -2
        assert_eq!(scaled_size(640, 480, 240), (320, 240));
        assert_eq!(scaled_size(1280, 720, 1556), (1280, 720)); // (never up)
    }

    fn ffmpeg_present() -> bool {
        Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success())
    }

    #[test]
    fn frames_and_pcm_encode_through_ffmpeg() {
        if !ffmpeg_present() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("forebay-encode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec = VideoEncode {
            gop: Some(0.5),
            short_side: None,
            crf: 20,
            encoder: Encoder::X264 {
                preset: "ultrafast".into(),
            },
        };
        let rgb = vec![128u8; 4 * 16 * 16 * 3];
        let mp4 = dir.join("a.mp4");
        encode_frames(&rgb, 16, 16, 10.0, &mp4, &spec, "ffmpeg".as_ref()).unwrap();
        assert!(std::fs::metadata(&mp4).unwrap().len() > 0);
        assert!(encode_frames(&rgb[..100], 16, 16, 10.0, &mp4, &spec, "ffmpeg".as_ref()).is_err());
        let pcm = vec![0u8; 2 * 2 * 4410];
        let flac = dir.join("a.flac");
        encode_pcm(&pcm, 44100, 2, AudioCodec::Flac, &flac, "ffmpeg".as_ref()).unwrap();
        assert!(std::fs::metadata(&flac).unwrap().len() > 0);
        assert!(
            encode_pcm(
                &pcm[..3],
                44100,
                2,
                AudioCodec::Flac,
                &flac,
                "ffmpeg".as_ref()
            )
            .is_err()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
