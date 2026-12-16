//! GPU test: random clips decoded from MP4 and MKV container bytes via the index are bit-identical
//! to FFmpeg's decode of the whole file. FOREBAY_GPU_TESTS=1 only.
use forebay_gpu::{Codec, Decoder, DecoderConfig};
use md5::{Digest, Md5};
use std::process::Command;

fn reference(path: &std::path::Path) -> Vec<String> {
    let out = Command::new("ffmpeg")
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
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-vf",
            "hwdownload,format=nv12",
            "-f",
            "framemd5",
            "-",
        ])
        .output()
        .unwrap();
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
        .collect()
}

#[test]
fn clips_from_containers_match_ffmpeg() {
    if std::env::var("FOREBAY_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
        return;
    }
    let dir = std::env::temp_dir().join(format!("forebay-ix-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for ext in ["mp4", "mkv"] {
        let path = dir.join(format!("av.{ext}"));
        // 6 s, 30 fps, 1 s GOP, B-frames, stereo AAC interleaved.
        let ok = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=480x270:rate=30",
            ])
            .args([
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000",
                "-t",
                "6",
                "-ac",
                "2",
            ])
            .args(["-c:v", "h264_nvenc", "-g", "30", "-bf", "2", "-c:a", "aac"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(ok.success());
        let ix = forebay_index::ingest(&path).unwrap();
        let v = ix.video.as_ref().unwrap();
        assert_eq!(ix.audio.len(), 1);
        let want = reference(&path);
        let mut sorted = v.packets.pts.clone();
        sorted.sort_unstable();
        assert_eq!(want.len(), sorted.len());
        let data = std::fs::read(&path).unwrap();
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        let mut dec = Decoder::new(ctx, Codec::H264, DecoderConfig::default()).unwrap();
        let mut checked = 0;
        for k in 0..20 {
            let t0 = 0.05 + k as f64 * 0.25;
            let plan = forebay_index::plan_clip(&ix, t0, t0 + 0.7).unwrap();
            let mut buf = data[plan.range.start as usize..plan.range.end as usize].to_vec();
            for f in forebay_engine::video_clip::decode_clip(&mut dec, v, &plan, &mut buf).unwrap()
            {
                let mut host = vec![0u8; f.data.len()];
                dec.stream()
                    .memcpy_dtoh(&f.data, host.as_mut_slice())
                    .unwrap();
                let r = sorted.binary_search(&f.pts.unwrap()).unwrap();
                assert_eq!(
                    format!("{:x}", Md5::digest(&host)),
                    want[r],
                    "{ext}: clip {k} frame pts {:?}",
                    f.pts
                );
                checked += 1;
            }
        }
        assert!(checked >= 20 * 20, "{ext}: only {checked} frames checked");
    }
    std::fs::remove_dir_all(&dir).ok();
}
