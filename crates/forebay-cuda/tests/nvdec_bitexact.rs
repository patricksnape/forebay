//! GPU test: forebay's NVDEC output must be bit-identical to FFmpeg's NVDEC output.
//! Runs only with FOREBAY_GPU_TESTS=1 (needs an NVIDIA GPU, ffmpeg with h264_nvenc and cuda hwaccel).
use forebay_cuda::{Codec, Decoder, DecoderConfig};
use md5::{Digest, Md5};
use std::process::Command;

fn enabled() -> bool {
    std::env::var("FOREBAY_GPU_TESTS").is_ok_and(|v| v == "1")
}

#[test]
fn h264_matches_ffmpeg_nvdec() {
    if !enabled() {
        eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
        return;
    }
    let dir = std::env::temp_dir().join(format!("forebay-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let es = dir.join("clip.h264");
    // 3 s, 2 s GOP, odd height to exercise cropping, B-frames on to exercise reordering.
    let ok = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x362:rate=30",
            "-t",
            "3",
        ])
        .args([
            "-c:v",
            "h264_nvenc",
            "-g",
            "60",
            "-bf",
            "2",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "h264",
        ])
        .arg(&es)
        .status()
        .unwrap();
    assert!(ok.success(), "ffmpeg encode failed");
    let want: Vec<String> = String::from_utf8(
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
                "-i",
            ])
            .arg(&es)
            .args(["-vf", "hwdownload,format=nv12", "-f", "framemd5", "-"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap()
    .lines()
    .filter(|l| !l.starts_with('#'))
    .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
    .collect();

    let data = std::fs::read(&es).unwrap();
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let mut dec = Decoder::new(ctx, Codec::H264, DecoderConfig::default()).unwrap();
    let mut got = Vec::new();
    let mut host = Vec::new();
    for chunk in data.chunks(4096) {
        dec.feed(chunk, None).unwrap();
        while let Some(f) = dec.next_frame() {
            host.resize(f.data.len(), 0);
            dec.stream()
                .memcpy_dtoh(&f.data, host.as_mut_slice())
                .unwrap();
            got.push(format!("{:x}", Md5::digest(&host[..])));
        }
    }
    dec.finish().unwrap();
    while let Some(f) = dec.next_frame() {
        host.resize(f.data.len(), 0);
        dec.stream()
            .memcpy_dtoh(&f.data, host.as_mut_slice())
            .unwrap();
        got.push(format!("{:x}", Md5::digest(&host[..])));
    }
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(got.len(), 90);
    assert_eq!(got, want);
}
