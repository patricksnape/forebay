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

/// Remux `src` into `dst` with the first video stream copied and the audio re-encoded to `codec`, in the program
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
    c.args(["-map", "0:v:0", "-map", "0:a?", "-c:v", "copy"]);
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
        c.args(["-sc_threshold", "0"]);
    }
    c.args(["-pix_fmt", "yuv420p"]);
    if let Some(g) = spec.gop {
        c.args(["-force_key_frames", &format!("expr:gte(t,n_forced*{g})")]);
    }
    c.args(["-c:a", "copy", "-movflags", "+faststart"]).arg(dst);
    run(&mut c, ffmpeg, src, "libx264")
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
}
