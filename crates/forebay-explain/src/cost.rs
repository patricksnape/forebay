//! What one planned item costs to execute, from its real index: bytes fetched, GETs, frames decoded
//! vs frames used — computed with the same resolver ([`Selection::resolve`]) and the same clip/frame
//! planners ([`plan_clip`], [`plan_frames`]) the engine runs, so the estimate cannot drift from
//! execution. Then aggregated over a sample of items and extrapolated to an epoch.
use forebay_index::{MediaIndex, plan_clip, plan_frames};
use forebay_plan::{Align, Pick, Resolved, Selection};
use serde::Serialize;

/// Throughput assumptions for time estimates (override per machine; the defaults are this project's
/// RTX 2060 SUPER measurements and a 10 Gb/s node link).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Calib {
    /// NVDEC decode rate in pixels/s (2060S: ~1.1 ms per 1080p frame = 1.9 Gpix/s).
    pub nvdec_pix_per_s: f64,
    /// Network bytes/s per node.
    pub net_bytes_per_s: f64,
    /// Price per 1000 GET requests (S3 standard: $0.0004).
    pub usd_per_1000_get: f64,
}

impl Default for Calib {
    fn default() -> Self {
        Calib {
            nvdec_pix_per_s: 1920.0 * 1080.0 / 1.1e-3,
            net_bytes_per_s: 1.25e9,
            usd_per_1000_get: 0.0004,
        }
    }
}

/// The measured cost of one item.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ItemCost {
    pub sample: u64,
    /// Media bytes fetched, and the GETs to fetch them.
    pub bytes: u64,
    pub gets: u32,
    /// Bytes of the item's index blob (one more GET unless cached).
    pub index_bytes: u64,
    /// Frames decoded (from the keyframe each run starts at).
    pub decoded: u64,
    /// Source frames inside the selection, and the bytes of their packets.
    pub kept: u64,
    pub kept_bytes: u64,
    /// Frames delivered (kept, subsampled to the target fps for clips).
    pub used: f64,
    /// Pixels per frame.
    pub pixels: u64,
    /// Seconds of video the selection spans (clips; 0 for frame sets).
    pub seconds: f64,
    /// The sample was shorter than the requested clip.
    pub short: bool,
    /// Keyframe-aligned clip actually starting on a keyframe.
    pub on_keyframe: bool,
}

/// Presentation times (seconds) of the video keyframes, ascending.
pub fn keyframes(ix: &MediaIndex) -> Vec<f64> {
    let Some(v) = &ix.video else { return vec![] };
    let p = &v.packets;
    let mut k: Vec<f64> = (0..p.len())
        .filter(|&i| p.key[i] && !p.discard[i])
        .map(|i| v.time_base.seconds(p.pts[i]))
        .collect();
    k.sort_by(f64::total_cmp);
    k
}

/// Mean keyframe spacing (seconds), if the video has at least two keyframes.
pub fn mean_gop_s(ix: &MediaIndex) -> Option<f64> {
    let k = keyframes(ix);
    (k.len() >= 2).then(|| (k[k.len() - 1] - k[0]) / (k.len() - 1) as f64)
}

/// Cost of `sel` on the video described by `ix`. `fps`: frames used per second of clip (None = every
/// source frame).
pub fn item_cost(
    ix: &MediaIndex,
    sel: &Selection,
    fps: Option<f64>,
    sample: u64,
    index_bytes: u64,
) -> Result<ItemCost, String> {
    let v = ix.video.as_ref().ok_or("no video track")?;
    let p = &v.packets;
    let kf = keyframes(ix);
    let resolved = sel
        .resolve(ix.duration_s, Some(&kf))
        .map_err(|_| "needs keyframes")?;
    let mut c = ItemCost {
        sample,
        index_bytes,
        pixels: v.width as u64 * v.height as u64,
        ..Default::default()
    };
    match resolved {
        Resolved::Span {
            start,
            end,
            short,
            aligned,
        } => {
            let plan = plan_clip(ix, start, end).map_err(|e| e.to_string())?;
            c.bytes = plan.range.end - plan.range.start;
            c.gets = 1;
            c.decoded = plan.video.len() as u64;
            let kept: Vec<usize> = plan
                .video
                .iter()
                .map(|&(i, _)| i)
                .filter(|&i| !p.discard[i] && plan.keep.contains(&p.pts[i]))
                .collect();
            c.kept = kept.len() as u64;
            c.kept_bytes = kept.iter().map(|&i| p.size[i] as u64).sum();
            c.seconds = end - start;
            c.used = fps.map_or(c.kept as f64, |f| (c.seconds * f).min(c.kept as f64));
            c.short = short;
            c.on_keyframe = aligned;
        }
        Resolved::Frames(times) => {
            let groups = plan_frames(ix, &times).map_err(|e| e.to_string())?;
            c.gets = groups.len() as u32;
            for g in &groups {
                c.bytes += g.range.end - g.range.start;
                c.decoded += g.video.len() as u64;
                c.kept += g.keep.len() as u64;
                c.kept_bytes += g
                    .video
                    .iter()
                    .filter(|&&(i, _)| g.keep.binary_search(&p.pts[i]).is_ok())
                    .map(|&(i, _)| p.size[i] as u64)
                    .sum::<u64>();
            }
            c.used = c.kept as f64;
        }
    }
    Ok(c)
}

/// The same draws with keyframe-aligned clips (for random clips), or frames snapped to the keyframe
/// at or before each time (for frame sets): the cheapest decode for the same items.
pub fn keyframe_variant(sel: &Selection, ix: &MediaIndex) -> Option<Selection> {
    match &sel.pick {
        Pick::Clip {
            len,
            align: Align::Random,
            u,
        } => Some(Selection {
            pick: Pick::Clip {
                len: *len,
                align: Align::Keyframe,
                u: *u,
            },
            ..sel.clone()
        }),
        Pick::Frames(_) => {
            let Ok(Resolved::Frames(t)) = sel.resolve(ix.duration_s, None) else {
                return None;
            };
            let kf = keyframes(ix);
            let (lo, hi) = (sel.lo.max(0.0), sel.hi.min(ix.duration_s));
            let span = (hi - lo).max(1e-9);
            let snapped: Vec<f64> = t
                .iter()
                .map(|&x| {
                    let k = kf.partition_point(|&k| k <= x);
                    let s = if k == 0 {
                        kf.first().copied().unwrap_or(x)
                    } else {
                        kf[k - 1]
                    };
                    ((s - lo) / span).clamp(0.0, 1.0)
                })
                .collect();
            Some(Selection {
                pick: Pick::Frames(snapped),
                ..sel.clone()
            })
        }
        _ => None,
    }
}

/// Aggregate over sampled items, extrapolated to an epoch.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub items: usize,
    pub bytes_mean: f64,
    pub bytes_p50: u64,
    pub bytes_p95: u64,
    pub gets_mean: f64,
    pub index_bytes_mean: f64,
    pub decoded_mean: f64,
    pub used_mean: f64,
    /// Bytes fetched / bytes of the frames kept.
    pub read_amp: f64,
    /// Frames decoded / frames used.
    pub decode_amp: f64,
    pub short_frac: f64,
    pub on_keyframe_frac: f64,
    pub epoch: EpochCost,
}

#[derive(Debug, Clone, Serialize)]
pub struct EpochCost {
    pub items: u64,
    pub bytes: f64,
    /// Media + index GETs.
    pub gets: f64,
    pub usd: f64,
    /// NVDEC seconds (whole epoch, one decoder at `Calib::nvdec_pix_per_s`).
    pub nvdec_s: f64,
    /// Network seconds at `Calib::net_bytes_per_s`.
    pub io_s: f64,
    /// Which of the two binds: "nvdec" or "io".
    pub bound: &'static str,
    /// Seconds of video spanned by clips (overlaps counted twice), and that / dataset seconds.
    pub seconds: f64,
    pub coverage: f64,
}

fn pct(v: &mut [u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p).round() as usize]
}

pub fn summarize(
    costs: &[ItemCost],
    items_per_epoch: u64,
    dataset_seconds: f64,
    k: &Calib,
) -> Summary {
    let n = costs.len().max(1) as f64;
    let sum = |f: &dyn Fn(&ItemCost) -> f64| costs.iter().map(f).sum::<f64>();
    let bytes = sum(&|c| c.bytes as f64);
    let index = sum(&|c| c.index_bytes as f64);
    let gets = sum(&|c| c.gets as f64);
    let decoded = sum(&|c| c.decoded as f64);
    let used = sum(&|c| c.used);
    let kept_bytes = sum(&|c| c.kept_bytes as f64);
    let pixels_decoded = sum(&|c| c.decoded as f64 * c.pixels as f64);
    let seconds = sum(&|c| c.seconds);
    let scale = items_per_epoch as f64 / n;
    let e_bytes = (bytes + index) * scale;
    let e_gets = (gets + costs.len() as f64) * scale;
    let nvdec_s = pixels_decoded * scale / k.nvdec_pix_per_s;
    let io_s = e_bytes / k.net_bytes_per_s;
    let mut b: Vec<u64> = costs.iter().map(|c| c.bytes).collect();
    Summary {
        items: costs.len(),
        bytes_mean: bytes / n,
        bytes_p50: pct(&mut b, 0.5),
        bytes_p95: pct(&mut b, 0.95),
        gets_mean: gets / n,
        index_bytes_mean: index / n,
        decoded_mean: decoded / n,
        used_mean: used / n,
        read_amp: bytes / kept_bytes.max(1.0),
        decode_amp: decoded / used.max(1e-9),
        short_frac: costs.iter().filter(|c| c.short).count() as f64 / n,
        on_keyframe_frac: costs.iter().filter(|c| c.on_keyframe).count() as f64 / n,
        epoch: EpochCost {
            items: items_per_epoch,
            bytes: e_bytes,
            gets: e_gets,
            usd: e_gets / 1000.0 * k.usd_per_1000_get,
            nvdec_s,
            io_s,
            bound: if nvdec_s >= io_s { "nvdec" } else { "io" },
            seconds: seconds * scale,
            coverage: seconds * scale / dataset_seconds.max(1e-9),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_index::{Packets, TimeBase, VideoCodec, VideoTrack};
    use forebay_plan::{ItemKeys, Sampler, Unit};

    /// 10 s at 10 fps, GOP of 20 frames (2 s), IPPP..., 1000 B per frame, keyframes 5000 B.
    fn video() -> MediaIndex {
        let n = 100;
        let key: Vec<bool> = (0..n).map(|i| i % 20 == 0).collect();
        let size: Vec<u32> = key.iter().map(|&k| if k { 5000 } else { 1000 }).collect();
        let mut pos = vec![0u64; n];
        for i in 1..n {
            pos[i] = pos[i - 1] + size[i - 1] as u64;
        }
        MediaIndex {
            format: "t".into(),
            size: pos[n - 1] + size[n - 1] as u64,
            duration_s: 10.0,
            video: Some(VideoTrack {
                stream_index: 0,
                codec: VideoCodec::H264,
                width: 640,
                height: 360,
                time_base: TimeBase { num: 1, den: 10 },
                extradata: vec![],
                nal_length_size: 4,
                param_sets: vec![],
                packets: Packets {
                    pts: (0..n as i64).collect(),
                    dts: (0..n as i64).collect(),
                    duration: vec![1; n],
                    pos,
                    size,
                    key,
                    discard: vec![false; n],
                    skip_start: vec![0; n],
                    sample_start: vec![],
                },
            }),
            audio: vec![],
        }
    }

    fn sel(s: Sampler, unit: u64) -> Selection {
        let keys = ItemKeys {
            seed: 1,
            unit,
            copy: 0,
            epoch: 0,
            aug_epoch: 0,
        };
        s.select(
            &Unit {
                sample: 0,
                start: 0.0,
                end: f64::INFINITY,
            },
            &keys,
        )
    }

    #[test]
    fn aligned_clips_decode_only_what_they_use() {
        let ix = video();
        let s = Sampler::Clip {
            len: 2.0,
            align: Align::Keyframe,
        };
        for u in 0..50 {
            let c = item_cost(&ix, &sel(s, u), None, 0, 100).unwrap();
            assert!(c.on_keyframe);
            // A 2 s clip on a keyframe = exactly one GOP: decoded == kept == 20, read amp 1.
            assert_eq!((c.decoded, c.kept), (20, 20), "{c:?}");
            assert_eq!(c.bytes, c.kept_bytes);
        }
    }

    #[test]
    fn random_clips_pay_for_the_gop_before_them() {
        let ix = video();
        let s = Sampler::Clip {
            len: 2.0,
            align: Align::Random,
        };
        let costs: Vec<_> = (0..400)
            .map(|u| item_cost(&ix, &sel(s, u), Some(5.0), 0, 100).unwrap())
            .collect();
        let sm = summarize(&costs, 1000, 10_000.0, &Calib::default());
        // Starts uniform in a 2 s GOP: on average 1 s (10 frames) of pre-roll for 20 kept.
        assert!(
            (sm.decode_amp - 30.0 / 10.0).abs() < 0.3,
            "{}",
            sm.decode_amp
        ); // used = 2 s x 5 fps
        assert!(sm.read_amp > 1.2 && sm.read_amp < 1.8, "{}", sm.read_amp);
        // The keyframe variant of the same items is cheaper.
        let alt: Vec<_> = (0..400)
            .map(|u| {
                let k = keyframe_variant(&sel(s, u), &ix).unwrap();
                item_cost(&ix, &k, Some(5.0), 0, 100).unwrap()
            })
            .collect();
        let sa = summarize(&alt, 1000, 10_000.0, &Calib::default());
        assert!((sa.decode_amp - 2.0).abs() < 1e-9, "{}", sa.decode_amp);
        assert!(sa.epoch.nvdec_s < sm.epoch.nvdec_s);
    }

    #[test]
    fn sparse_frames_cost_half_a_gop_each_unless_snapped() {
        let ix = video();
        let s = Sampler::Spread { n: 4, jitter: true };
        let costs: Vec<_> = (0..300)
            .map(|u| item_cost(&ix, &sel(s, u), None, 0, 0).unwrap())
            .collect();
        let sm = summarize(&costs, 1, 1.0, &Calib::default());
        assert!(sm.decode_amp > 6.0, "{}", sm.decode_amp); // ~ half a 20-frame GOP per frame
        let snapped: Vec<_> = (0..300)
            .map(|u| {
                item_cost(&ix, &keyframe_variant(&sel(s, u), &ix).unwrap(), None, 0, 0).unwrap()
            })
            .collect();
        let ss = summarize(&snapped, 1, 1.0, &Calib::default());
        assert!((ss.decode_amp - 1.0).abs() < 1e-9, "{}", ss.decode_amp);
    }
}
