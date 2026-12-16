//! End-to-end T1 read path over an object store, sequentially (no lookahead yet):
//! manifest row -> GET media_index blob -> plan clip -> one ranged GET of the media blob -> NVDEC.
//!
//!   t1_clips <manifest dir> --endpoint http://localhost:9000 --bucket bench --n 100 --clip 1.0
//!            [--verify-dir <local dir with the source files>] [--seed 1]
use arrow::array::AsArray;
use forebay_gpu::{Codec, Decoder, DecoderConfig};
use forebay_index::{MediaIndex, VideoCodec, plan_clip};
use md5::{Digest, Md5};
use object_store::{ObjectStoreExt, aws::AmazonS3Builder, path::Path};
use std::collections::HashMap;
use std::time::Instant;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let n: usize = opt("--n").map(|s| s.parse().unwrap()).unwrap_or(100);
    let clip: f64 = opt("--clip").map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let verify_dir = opt("--verify-dir");
    let mut seed: u64 = opt("--seed").map(|s| s.parse().unwrap()).unwrap_or(1) | 1;
    let mut rng = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let store = AmazonS3Builder::new()
        .with_endpoint(opt("--endpoint").unwrap_or("http://localhost:9000".into()))
        .with_allow_http(true)
        .with_bucket_name(opt("--bucket").unwrap_or("bench".into()))
        .with_region("us-east-1")
        .with_access_key_id(std::env::var("AWS_ACCESS_KEY_ID").unwrap_or("spike".into()))
        .with_secret_access_key(
            std::env::var("AWS_SECRET_ACCESS_KEY").unwrap_or("spikespike".into()),
        )
        .build()?;
    let m = forebay_manifest::Manifest::open(&a[1])?;
    let (mb, ib) = (
        m.blob("media").ok_or("no media blob")?,
        m.blob("media_index").ok_or("no media_index blob")?,
    );
    println!(
        "manifest: {} rows over {} objects (dataset {} v{})",
        m.len(),
        m.objects().len(),
        m.meta.dataset_uri,
        m.meta.dataset_version
    );
    let ctx = cudarc::driver::CudaContext::new(0)?;
    let mut decoders: HashMap<&'static str, Decoder> = HashMap::new();
    let mut refs: HashMap<u64, (Vec<i64>, Vec<String>)> = HashMap::new();
    let (mut t_idx, mut t_media, mut t_dec, mut bytes, mut frames, mut checked, mut bad) =
        (0f64, 0f64, 0f64, 0u64, 0usize, 0usize, 0usize);
    let (mut t_audio, mut audio_frames) = (0f64, 0usize);
    let t_all = Instant::now();
    for _ in 0..n {
        let row = (rng() * m.len() as f64) as u64;
        // 1. index blob
        let t = Instant::now();
        let l = m.location(row, ib);
        let ixb = store
            .get_range(&Path::from(l.object), l.offset..l.offset + l.len as u64)
            .await?;
        let ix = MediaIndex::from_bytes(&ixb)?;
        t_idx += t.elapsed().as_secs_f64();
        let v = ix.video.as_ref().ok_or("no video")?;
        let (codec, name) = match v.codec {
            VideoCodec::H264 => (Codec::H264, "h264"),
            VideoCodec::Hevc => (Codec::Hevc, "hevc"),
            c => return Err(format!("{c:?}").into()),
        };
        // 2. plan + one ranged GET of the media blob
        let mut pts: Vec<i64> = v.packets.pts.clone();
        pts.sort_unstable();
        let (first, last) = (
            v.time_base.seconds(pts[0]),
            v.time_base.seconds(*pts.last().unwrap()),
        );
        let t0 = first + rng() * (last - first - clip).max(0.0);
        let plan = plan_clip(&ix, t0, t0 + clip)?;
        let t = Instant::now();
        let ml = m.location(row, mb);
        let start = ml.offset + plan.range.start;
        let mut buf = store
            .get_range(&Path::from(ml.object), start..ml.offset + plan.range.end)
            .await?
            .to_vec();
        t_media += t.elapsed().as_secs_f64();
        bytes += buf.len() as u64 + ixb.len() as u64;
        // 3. decode
        let t = Instant::now();
        let dec = match decoders.entry(name) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(Decoder::new(ctx.clone(), codec, DecoderConfig::default())?)
            }
        };
        // Audio first: it reads the fetched bytes before video packets are rewritten in place.
        let ta = Instant::now();
        for cut in &plan.audio {
            let track = &ix.audio[cut.track];
            if forebay_codec::audio::supported(&track.codec) {
                let mut ad = forebay_index::audio::TrackDecoder::new(track)?;
                let au = ad.decode_cut(track, cut, &buf)?;
                audio_frames += au.frames();
            }
        }
        t_audio += ta.elapsed().as_secs_f64();
        let kept = forebay_engine::video_clip::decode_clip(dec, v, &plan, &mut buf)?;
        t_dec += t.elapsed().as_secs_f64();
        frames += kept.len();
        if let Some(dir) = &verify_dir {
            let src = m
                .value(row, "source")
                .ok_or("manifest lacks `source` column")?;
            let src = src.as_string::<i32>().value(0).to_string();
            let (sorted, want) = refs.entry(row).or_insert_with(|| {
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
                    ])
                    .arg(format!("{dir}/{src}"))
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
                let md5s = String::from_utf8(out.stdout)
                    .unwrap()
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                    .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
                    .collect();
                (pts.clone(), md5s)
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
    let dt = t_all.elapsed().as_secs_f64();
    println!(
        "{n} clips of {clip}s: {:.1} ms/clip = index GET {:.1} + media GET {:.1} + decode {:.1} (of which audio CPU {:.2}); {:.0} KiB/clip; {frames} frames, {audio_frames} audio samples{}",
        dt * 1e3 / n as f64,
        t_idx * 1e3 / n as f64,
        t_media * 1e3 / n as f64,
        t_dec * 1e3 / n as f64,
        t_audio * 1e3 / n as f64,
        bytes as f64 / n as f64 / 1024.0,
        if verify_dir.is_some() {
            format!("; verified {checked} frames vs ffmpeg: {bad} mismatches")
        } else {
            String::new()
        }
    );
    if bad > 0 {
        return Err("mismatches".into());
    }
    Ok(())
}
