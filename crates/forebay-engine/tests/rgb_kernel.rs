//! GPU test: fused NV12->RGB(+resize) kernel output == CPU reference applied to the decoder's NV12
//! (|diff| <= 1 for float rounding differences between GPU and CPU). FOREBAY_GPU_TESTS=1 only.
use forebay_engine::video_color::nv12_to_rgb_reference;
use forebay_gpu::{Codec, ColorParams, Decoder, DecoderConfig, Matrix, Output};
use std::process::Command;

fn decode_all(es: &[u8], cfg: DecoderConfig) -> Vec<(u32, u32, Vec<u8>)> {
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let mut dec = Decoder::new(ctx, Codec::H264, cfg).unwrap();
    let mut out = Vec::new();
    dec.feed(es, None).unwrap();
    dec.finish().unwrap();
    while let Some(f) = dec.next_frame() {
        let mut host = vec![0u8; f.data.len()];
        dec.stream()
            .memcpy_dtoh(&f.data, host.as_mut_slice())
            .unwrap();
        out.push((f.width, f.height, host));
    }
    out
}

#[test]
fn rgb_kernel_matches_reference() {
    if std::env::var("FOREBAY_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
        return;
    }
    let es = std::env::temp_dir().join(format!("forebay-rgb-{}.h264", std::process::id()));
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
            "1",
        ])
        .args([
            "-c:v",
            "h264_nvenc",
            "-color_primaries",
            "bt709",
            "-colorspace",
            "bt709",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "h264",
        ])
        .arg(&es)
        .status()
        .unwrap();
    assert!(ok.success());
    let data = std::fs::read(&es).unwrap();
    std::fs::remove_file(&es).ok();
    let nv12 = decode_all(&data, DecoderConfig::default());
    let cp = ColorParams::new(Matrix::Bt709, false);
    for (size, planar) in [
        (None, false),
        (Some((224u32, 224u32)), true),
        (Some((1280, 720)), false),
    ] {
        let cfg = DecoderConfig {
            output: Output::Rgb { size, planar },
            ..Default::default()
        };
        let rgb = decode_all(&data, cfg);
        assert_eq!(rgb.len(), nv12.len());
        let mut max = 0u8;
        let mut off = 0usize;
        for ((sw, sh, n), (dw, dh, got)) in nv12.iter().zip(&rgb) {
            let want = nv12_to_rgb_reference(
                n,
                *sw as usize,
                *sh as usize,
                *dw as usize,
                *dh as usize,
                planar,
                cp,
            );
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                let d = a.abs_diff(*b);
                max = max.max(d);
                off += (d > 0) as usize;
            }
        }
        let total: usize = rgb.iter().map(|r| r.2.len()).sum();
        eprintln!("size={size:?} planar={planar}: max |diff| {max}, {off}/{total} values differ");
        assert!(max <= 1, "kernel vs reference max diff {max}");
    }
}
