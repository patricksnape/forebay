//! T1 read path through the read scheduler, overlapped with decode (compare with the sequential
//! `t1_clips`): a tokio task keeps `--lookahead` clips in flight (index GET -> clip plan -> media GET
//! into the pinned arena) while the main thread decodes with NVDEC.
//!
//!   t1_pipeline <manifest dir> [--endpoint http://localhost:9000] [--bucket bench] [--n 200]
//!               [--clip 1.0] [--lookahead 8] [--arena-mb 256] [--seed 1] [--verify-dir <dir>]
use arrow::array::AsArray;
use forebay_core::BufMut;
use forebay_gpu::{Codec, Decoder, DecoderConfig};
use forebay_index::{ClipPlan, MediaIndex, VideoCodec, plan_clip};
use forebay_io::{ObjectStoreTransport, Read, Scheduler, s3_store};
use futures::StreamExt;
use md5::{Digest, Md5};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Fetched {
    row: u64,
    ix: MediaIndex,
    plan: ClipPlan,
    buf: BufMut,
    t_index: Duration,
    t_media: Duration,
}

/// FFmpeg NVDEC reference frame hashes for one source file, keyed by sorted pts index.
fn reference(dir: &str, src: &str) -> Vec<String> {
    let out = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-hwaccel", "cuda"])
        .args(["-hwaccel_output_format", "cuda", "-i"])
        .arg(format!("{dir}/{src}"))
        .args(["-map", "0:v:0", "-fps_mode", "passthrough"])
        .args(["-vf", "hwdownload,format=nv12", "-f", "framemd5", "-"])
        .output()
        .expect("ffmpeg");
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
        .collect()
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let n: usize = opt("--n").map_or(200, |s| s.parse().unwrap());
    let clip: f64 = opt("--clip").map_or(1.0, |s| s.parse().unwrap());
    let lookahead: usize = opt("--lookahead").map_or(8, |s| s.parse().unwrap());
    let arena_mb: usize = opt("--arena-mb").map_or(256, |s| s.parse().unwrap());
    let verify_dir = opt("--verify-dir");
    let mut seed: u64 = opt("--seed").map_or(1, |s| s.parse().unwrap()) | 1;
    if std::env::var("AWS_ACCESS_KEY_ID").is_err() {
        // SAFETY: single-threaded here.
        unsafe {
            std::env::set_var("AWS_ACCESS_KEY_ID", "spike");
            std::env::set_var("AWS_SECRET_ACCESS_KEY", "spikespike");
        }
    }
    let endpoint = opt("--endpoint").unwrap_or("http://localhost:9000".into());
    let store = s3_store(
        Some(&endpoint),
        &opt("--bucket").unwrap_or("bench".into()),
        "us-east-1",
    )?;
    let m = Arc::new(forebay_manifest::Manifest::open(&a[1])?);
    let (mb, ib) = (
        m.blob("media").ok_or("no media blob")?,
        m.blob("media_index").ok_or("no media_index blob")?,
    );
    let ctx = cudarc::driver::CudaContext::new(0)?;
    let arena = forebay_gpu::pinned::local_pinned_arena(&ctx, arena_mb << 20)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let sched = Scheduler::new(
        Arc::new(ObjectStoreTransport::new(store)),
        arena,
        Default::default(),
    );
    // Clip choices up front (deterministic for a seed), as a planner would.
    let mut rng = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let picks: Vec<(u64, f64)> = (0..n)
        .map(|_| ((rng() * m.len() as f64) as u64, rng()))
        .collect();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<R<Fetched>>(lookahead);
    let t_all = Instant::now();
    let producer = {
        let (m, sched) = (m.clone(), sched.clone());
        rt.spawn(async move {
            let mut s = futures::stream::iter(picks.into_iter().enumerate())
                .map(|(i, (row, u))| {
                    let (m, sched) = (m.clone(), sched.clone());
                    // Deadline: when the decoder will want it at ~50 ms/clip.
                    let deadline = t_all + Duration::from_millis(50 * i as u64);
                    async move {
                        let t = Instant::now();
                        let l = m.location(row, ib);
                        let ixb = sched
                            .read(
                                Read::new(l.object, l.offset..l.offset + l.len as u64)
                                    .deadline(deadline),
                            )
                            .await?;
                        let ix = MediaIndex::from_bytes(&ixb)?;
                        drop(ixb);
                        let t_index = t.elapsed();
                        let v = ix.video.as_ref().ok_or("no video")?;
                        let mut pts = v.packets.pts.clone();
                        pts.sort_unstable();
                        let (first, last) = (
                            v.time_base.seconds(pts[0]),
                            v.time_base.seconds(*pts.last().unwrap()),
                        );
                        let t0 = first + u * (last - first - clip).max(0.0);
                        let plan = plan_clip(&ix, t0, t0 + clip)?;
                        let t = Instant::now();
                        let ml = m.location(row, mb);
                        let buf = sched
                            .read_mut(
                                Read::new(
                                    ml.object,
                                    ml.offset + plan.range.start..ml.offset + plan.range.end,
                                )
                                .deadline(deadline),
                            )
                            .await?;
                        Ok(Fetched {
                            row,
                            ix,
                            plan,
                            buf,
                            t_index,
                            t_media: t.elapsed(),
                        })
                    }
                })
                .buffered(lookahead);
            while let Some(f) = s.next().await {
                if tx.send(f).await.is_err() {
                    break;
                }
            }
        })
    };
    let mut decoders: HashMap<&'static str, Decoder> = HashMap::new();
    let mut refs: HashMap<u64, (Vec<i64>, Vec<String>)> = HashMap::new();
    let (mut t_wait, mut t_dec, mut t_audio) = (0f64, 0f64, 0f64);
    let (mut t_idx, mut t_media, mut bytes, mut frames, mut audio_frames) =
        (0f64, 0f64, 0u64, 0usize, 0usize);
    let (mut checked, mut bad) = (0usize, 0usize);
    let mut t_first = None;
    loop {
        let tw = Instant::now();
        let Some(f) = rx.blocking_recv() else { break };
        t_wait += tw.elapsed().as_secs_f64();
        t_first.get_or_insert_with(|| t_all.elapsed());
        let Fetched {
            row,
            ix,
            plan,
            mut buf,
            t_index,
            t_media: tm,
        } = f?;
        t_idx += t_index.as_secs_f64();
        t_media += tm.as_secs_f64();
        bytes += buf.len() as u64;
        let v = ix.video.as_ref().ok_or("no video")?;
        let (codec, name) = match v.codec {
            VideoCodec::H264 => (Codec::H264, "h264"),
            VideoCodec::Hevc => (Codec::Hevc, "hevc"),
            c => return Err(format!("{c:?}").into()),
        };
        let t = Instant::now();
        for cut in &plan.audio {
            let track = &ix.audio[cut.track];
            if forebay_codec::audio::supported(&track.codec) {
                let mut ad = forebay_index::audio::TrackDecoder::new(track)?;
                audio_frames += ad.decode_cut(track, cut, &buf)?.frames();
            }
        }
        t_audio += t.elapsed().as_secs_f64();
        let dec = match decoders.entry(name) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(Decoder::new(ctx.clone(), codec, DecoderConfig::default())?)
            }
        };
        let kept = forebay_engine::video_clip::decode_clip(dec, v, &plan, &mut buf)?;
        drop(buf); // back to the arena
        t_dec += t.elapsed().as_secs_f64();
        frames += kept.len();
        if let Some(dir) = &verify_dir {
            let src = m
                .value(row, "source")
                .ok_or("manifest lacks `source` column")?;
            let src = src.as_string::<i32>().value(0).to_string();
            let (sorted, want) = refs.entry(row).or_insert_with(|| {
                let mut pts = v.packets.pts.clone();
                pts.sort_unstable();
                (pts, reference(dir, &src))
            });
            for f in &kept {
                let mut host = vec![0u8; f.data.len()];
                dec.stream().memcpy_dtoh(&f.data, host.as_mut_slice())?;
                let r = sorted.binary_search(&f.pts.unwrap()).unwrap();
                bad += (format!("{:x}", Md5::digest(&host)) != want[r]) as usize;
                checked += 1;
            }
        }
        for f in kept {
            dec.recycle(f);
        }
    }
    rt.block_on(producer)?;
    let dt = t_all.elapsed().as_secs_f64();
    let nn = n as f64;
    println!(
        "{n} clips of {clip}s, lookahead {lookahead}: {:.1} ms/clip wall = decode {:.1} (audio CPU {:.2}) + waiting for IO {:.1}; first clip after {:.0} ms; IO per clip (overlapped): index {:.1} + media {:.1} ms; {:.0} KiB/clip; {frames} frames, {audio_frames} audio samples{}",
        dt * 1e3 / nn,
        t_dec * 1e3 / nn,
        t_audio * 1e3 / nn,
        t_wait * 1e3 / nn,
        t_first.unwrap_or_default().as_secs_f64() * 1e3,
        t_idx * 1e3 / nn,
        t_media * 1e3 / nn,
        bytes as f64 / nn / 1024.0,
        if verify_dir.is_some() {
            format!("; verified {checked} frames vs ffmpeg: {bad} mismatches")
        } else {
            String::new()
        }
    );
    println!("scheduler: {}", sched.stats());
    println!("arena: {:?} {:?}", sched.arena(), sched.arena().stats());
    if bad > 0 {
        return Err("mismatches".into());
    }
    Ok(())
}
