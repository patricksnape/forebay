//! A/V sync conformance on the bench/sync corpus (flash frame + beep at every whole second).
//! For clips around each flash, checks
//!   (1) sample accuracy: forebay's audio cut vs FFmpeg's decode of the whole track at the same
//!       time; reports the best-matching lag (must be 0) and the max abs difference at that lag;
//!   (2) sync: beep onset in forebay's audio vs the flash frame's pts in forebay's video.
//!
//!   sync_check <files...>
use forebay_gpu::{Codec, Decoder, DecoderConfig};
use forebay_index::{VideoCodec, plan_clip};
use std::process::Command;

fn ffmpeg_audio_ch0(path: &str) -> (Vec<f32>, f64) {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "pan=mono|c0=c0",
            "-f",
            "f32le",
            "-",
        ])
        .output()
        .unwrap();
    let pcm = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let st = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=start_time",
            "-of",
            "csv=p=0",
            path,
        ])
        .output()
        .unwrap();
    (
        pcm,
        String::from_utf8(st.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap_or(0.0),
    )
}

#[allow(dead_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if !run(&files)? {
        return Err("sync conformance failed".into());
    }
    Ok(())
}

/// Run the conformance checks on `files`; prints a table, returns whether every file passed.
pub fn run(files: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    let ctx = cudarc::driver::CudaContext::new(0)?;
    println!(
        "{:22} {:>5} {:>10} {:>10} {:>12} {:>12}",
        "file", "clips", "lag(smp)", "maxdiff", "sync(ms)min", "sync(ms)max"
    );
    let mut fail = false;
    for path in files {
        let mut ix = forebay_index::ingest(path)?;
        let file = std::fs::read(path)?;
        let refined = forebay_index::audio::refine_timeline(&mut ix, &mut |pos, len| {
            Ok(file[pos as usize..pos as usize + len].to_vec())
        })?;
        let v = ix.video.as_ref().unwrap();
        let a = &ix.audio[0];
        if !forebay_codec::audio::supported(&a.codec) {
            println!(
                "{:22} audio codec {} unsupported",
                path.rsplit('/').next().unwrap(),
                a.codec
            );
            continue;
        }
        let (ref_pcm, ref_start) = ffmpeg_audio_ch0(path);
        let data = std::fs::read(path)?;
        let codec = if v.codec == VideoCodec::Hevc {
            Codec::Hevc
        } else {
            Codec::H264
        };
        let mut vd = Decoder::new(ctx.clone(), codec, DecoderConfig::default())?;
        let mut ad = forebay_index::audio::TrackDecoder::new(a)?;
        let base = v.time_base.seconds(*v.packets.pts.iter().min().unwrap());
        let (mut lags, mut maxdiff, mut syncs) = (Vec::new(), 0f32, Vec::new());
        for k in 1..=5 {
            let (t0, t1) = (base + k as f64 - 0.4, base + k as f64 + 0.4);
            let plan = plan_clip(&ix, t0, t1)?;
            let mut buf = data[plan.range.start as usize..plan.range.end as usize].to_vec();
            let cut = &plan.audio[0];
            let au = ad.decode_cut(a, cut, &buf)?;
            let ch = au.channels as usize;
            let ours: Vec<f32> = au.samples.iter().step_by(ch).copied().collect();
            // (1) lag vs ffmpeg
            let sr = a.sample_rate as f64;
            let r0 = ((t0 - ref_start) * sr).round() as i64;
            // Compare a window around the beep (silence alone cannot pin the lag).
            let on_i = ours.iter().position(|x| x.abs() > 0.4).unwrap_or(0);
            let w0 = on_i.saturating_sub(600);
            let n = 3000.min(ours.len() - w0);
            let (mut best, mut best_e) = (0i64, f64::MAX);
            for lag in -2048..=2048i64 {
                let s = r0 + w0 as i64 + lag;
                if s < 0 || (s as usize + n) > ref_pcm.len() {
                    continue;
                }
                let e: f64 = (0..n)
                    .map(|i| (ours[w0 + i] - ref_pcm[s as usize + i]) as f64)
                    .map(|d| d * d)
                    .sum();
                if e < best_e {
                    (best, best_e) = (lag, e);
                }
            }
            let s = (r0 + w0 as i64 + best) as usize;
            maxdiff = maxdiff.max(
                (0..n)
                    .map(|i| (ours[w0 + i] - ref_pcm[s + i]).abs())
                    .fold(0.0, f32::max),
            );
            lags.push(best);
            // (2) sync: beep onset vs flash frame
            // Threshold 0.4 on a 0.8-amplitude 1 kHz sine is crossed asin(0.5)/(2*pi*1000) s after onset.
            let bias = (0.5f64).asin() / (2.0 * std::f64::consts::PI * 1000.0);
            let onset = ours
                .iter()
                .position(|x| x.abs() > 0.4)
                .map(|i| t0 + i as f64 / sr - bias);
            let frames = forebay_engine::video_clip::decode_clip(&mut vd, v, &plan, &mut buf)?;
            let mut flash = None;
            for f in &frames {
                let mut y = vec![0u8; (f.width * f.height) as usize];
                vd.stream()
                    .memcpy_dtoh(&f.data.slice(0..y.len()), y.as_mut_slice())?;
                let mean = y.iter().map(|&b| b as u64).sum::<u64>() / y.len() as u64;
                if mean > 128 && flash.is_none() {
                    flash = Some(v.time_base.seconds(f.pts.unwrap()));
                }
            }
            if let (Some(o), Some(fl)) = (onset, flash) {
                syncs.push((o - fl) * 1e3);
            } else {
                syncs.push(f64::NAN);
            }
            for f in frames {
                vd.recycle(f);
            }
        }
        let (lmin, lmax) = (lags.iter().min().unwrap(), lags.iter().max().unwrap());
        let smin = syncs.iter().copied().fold(f64::INFINITY, f64::min);
        let smax = syncs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ok = *lmin == 0 && *lmax == 0 && smin.abs() < 1.0 && smax.abs() < 1.0;
        fail |= !ok;
        println!(
            "{:22} {:>5} {:>10} {:>10.2e} {:>12.3} {:>12.3}  {}",
            path.rsplit('/').next().unwrap(),
            lags.len(),
            if lmin == lmax {
                format!("{lmin}")
            } else {
                format!("{lmin}..{lmax}")
            },
            maxdiff,
            smin,
            smax,
            if ok { "ok" } else { "FAIL" }
        );
        let _ = refined;
    }
    Ok(!fail)
}
