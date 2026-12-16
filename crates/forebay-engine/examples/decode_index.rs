//! Decode random clips straight from a container file (MP4/MKV) using only the forebay index:
//! one ranged read per clip, in-place AVCC -> Annex-B, NVDEC. Optionally verify every output frame
//! against FFmpeg's decode of the whole file (NV12 MD5, matched by display order).
//!
//!   decode_index <file> --n 200 --clip 1.0 [--verify] [--aligned] [--seed 1]
use forebay_gpu::{Codec, Decoder, DecoderConfig};
use forebay_index::{VideoCodec, plan_clip};
use md5::{Digest, Md5};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let n: usize = opt("--n").map(|s| s.parse().unwrap()).unwrap_or(200);
    let clip: f64 = opt("--clip").map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let verify = a.iter().any(|x| x == "--verify");
    let aligned = a.iter().any(|x| x == "--aligned");
    let mut seed: u64 = opt("--seed").map(|s| s.parse().unwrap()).unwrap_or(1) | 1;
    let mut rng = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };

    let t = Instant::now();
    let ix = forebay_index::ingest(&a[1])?;
    let v = ix.video.as_ref().ok_or("no video")?;
    println!(
        "indexed in {:.2}s: {} video packets, {} audio tracks",
        t.elapsed().as_secs_f64(),
        v.packets.len(),
        ix.audio.len()
    );
    let codec = match v.codec {
        VideoCodec::H264 => Codec::H264,
        VideoCodec::Hevc => Codec::Hevc,
        c => return Err(format!("codec {c:?} not wired up yet").into()),
    };
    // Display-order rank of each pts (to match FFmpeg's framemd5 order).
    let mut sorted = v.packets.pts.clone();
    sorted.sort_unstable();
    let rank: HashMap<i64, usize> = sorted.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let reference: Vec<String> = if verify {
        let out = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
                "-i",
                &a[1],
            ])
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
            .output()?;
        String::from_utf8(out.stdout)?
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
            .collect()
    } else {
        Vec::new()
    };
    if verify && reference.len() != sorted.len() {
        return Err(format!(
            "ffmpeg produced {} frames, index has {}",
            reference.len(),
            sorted.len()
        )
        .into());
    }

    let ctx = cudarc::driver::CudaContext::new(0)?;
    let mut dec = Decoder::new(ctx, codec, DecoderConfig::default())?;
    let mut f = std::fs::File::open(&a[1])?;
    let tb = v.time_base;
    let first = tb.seconds(sorted[0]);
    let dur = tb.seconds(*sorted.last().unwrap()) - first;
    let keys: Vec<f64> = (0..v.packets.len())
        .filter(|&i| v.packets.key[i])
        .map(|i| tb.seconds(v.packets.pts[i]))
        .collect();
    let (mut buf, mut host) = (Vec::new(), Vec::new());
    let (mut frames, mut checked, mut bytes, mut fed, mut bad) =
        (0usize, 0usize, 0u64, 0usize, 0usize);
    let t = Instant::now();
    for _ in 0..n {
        let t0 = if aligned {
            let ok: Vec<f64> = keys
                .iter()
                .copied()
                .filter(|&k| k + clip <= first + dur)
                .collect();
            ok[(rng() * ok.len() as f64) as usize]
        } else {
            first + rng() * (dur - clip)
        };
        let plan = plan_clip(&ix, t0, t0 + clip)?;
        // One ranged read (stands in for one object-store GET).
        buf.resize((plan.range.end - plan.range.start) as usize, 0);
        f.seek(SeekFrom::Start(plan.range.start))?;
        f.read_exact(&mut buf)?;
        bytes += buf.len() as u64;
        let kept = forebay_engine::video_clip::decode_clip(&mut dec, v, &plan, &mut buf)?;
        fed += plan.video.len();
        let got = kept.len();
        for fr in kept {
            if verify {
                host.resize(fr.data.len(), 0);
                dec.stream().memcpy_dtoh(&fr.data, host.as_mut_slice())?;
                if format!("{:x}", Md5::digest(&host[..])) != reference[rank[&fr.pts.unwrap()]] {
                    bad += 1;
                }
                checked += 1;
            }
            dec.recycle(fr);
        }
        frames += got;
    }
    let dt = t.elapsed().as_secs_f64();
    let s = dec.stats();
    println!(
        "{n} {} clips of {clip}s: {:.1} ms/clip, {frames} frames kept, {} pre-roll skipped, {fed} packets fed, {:.0} KiB read/clip{}",
        if aligned { "aligned" } else { "random" },
        dt * 1e3 / n as f64,
        s.frames_skipped,
        bytes as f64 / n as f64 / 1024.0,
        if verify {
            format!(", verified {checked} frames vs ffmpeg: {bad} mismatches")
        } else {
            String::new()
        }
    );
    if bad > 0 {
        return Err("mismatches".into());
    }
    Ok(())
}
