//! NVENC in-process vs x264 through ffmpeg on a generated clip: the same size, frames, keyframe grid and audio.
//! Needs FOREBAY_GPU_TESTS=1 (an NVIDIA GPU), `ffmpeg` with libx264 and `ffprobe`.
#![cfg(feature = "libav")]
use std::path::Path;
use std::process::Command;

use forebay_encode::{Encoder, VideoEncode, decode_frames, encode_video};

fn gpu() -> bool {
    std::env::var("FOREBAY_GPU_TESTS").as_deref() == Ok("1")
}

/// (width, height, frame count, keyframe frame indices, audio streams) by ffprobe.
fn probe(p: &Path) -> (u32, u32, usize, Vec<usize>, usize) {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
        ])
        .arg(p)
        .output()
        .unwrap();
    let wh = String::from_utf8(out.stdout).unwrap();
    let (w, h) = wh.trim().split_once(',').unwrap();
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=key_frame",
            "-of",
            "csv=p=0",
        ])
        .arg(p)
        .output()
        .unwrap();
    let flags: Vec<bool> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| l.split(',').next() == Some("1"))
        .collect();
    let keys = flags
        .iter()
        .enumerate()
        .filter(|(_, k)| **k)
        .map(|(i, _)| i)
        .collect();
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(p)
        .output()
        .unwrap();
    let audio = String::from_utf8(out.stdout).unwrap().lines().count();
    (
        w.parse().unwrap(),
        h.parse().unwrap(),
        flags.len(),
        keys,
        audio,
    )
}

#[test]
fn nvenc_matches_x264_layout() {
    if !gpu() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("forebay-encode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("src.mp4");
    // 3 s at 30 fps, 640x360, with a tone; mpeg4 (Part 2), as 300-VW's raw videos.
    let ok = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=3",
            "-f",
            "lavfi",
        ])
        .args([
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&src)
        .status()
        .unwrap();
    assert!(ok.success());
    let spec = |encoder| VideoEncode {
        gop: Some(0.5),
        short_side: Some(240),
        crf: 23,
        encoder,
    };
    let nv = dir.join("nvenc.mp4");
    let x = dir.join("x264.mp4");
    encode_video(&src, &nv, &spec(Encoder::Nvenc), "ffmpeg".as_ref()).unwrap();
    encode_video(
        &src,
        &x,
        &spec(Encoder::X264 {
            preset: "veryfast".into(),
        }),
        "ffmpeg".as_ref(),
    )
    .unwrap();
    let (a, b) = (probe(&nv), probe(&x));
    assert_eq!((a.0, a.1), (426, 240));
    assert_eq!(a, b, "nvenc vs x264 (w, h, frames, keyframes, audio)");
    assert_eq!(a.3, (0..90).step_by(15).collect::<Vec<_>>());
    assert_eq!(a.4, 1);

    // Frames for verification: the first 8, at the stream's size and resized.
    let data = std::fs::read(&nv).unwrap();
    let f = decode_frames(&data, 8, None).unwrap();
    assert_eq!(f.len(), 8);
    assert_eq!(
        (f[0].width, f[0].height, f[0].rgb.len()),
        (426, 240, 426 * 240 * 3)
    );
    let src_frames = decode_frames(&std::fs::read(&src).unwrap(), 8, Some((426, 240))).unwrap();
    assert_eq!(src_frames.len(), 8);
    let mse: f64 = f[0]
        .rgb
        .iter()
        .zip(&src_frames[0].rgb)
        .map(|(&p, &q)| (p as f64 - q as f64).powi(2))
        .sum::<f64>()
        / f[0].rgb.len() as f64;
    let psnr = 10.0 * (255.0f64.powi(2) / mse.max(1e-12)).log10();
    assert!(psnr > 30.0, "first frame PSNR {psnr:.1} dB");
    std::fs::remove_dir_all(&dir).unwrap();
}
