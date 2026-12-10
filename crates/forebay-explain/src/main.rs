//! forebay-explain: what a sampling configuration costs on a real dataset, and cheaper alternatives.
//!
//!   forebay-explain <manifest dir> [--endpoint http://localhost:9000 --bucket bench | --root DIR]
//!       [--units sample | segments:LEN[:STRIDE] | table:PATH.arrow]
//!       [--sampler clip:LEN[:keyframe] | spread:N[:centred] | frames:N | whole] [--fps F]
//!       [--global-batch 256] [--sample 400] [--seed 0]
//!       [--nvdec-gpix 1.9] [--net-gbps 10] [--usd-per-1000-get 0.0004] [--json]
//!
//! Runs the real planner on the first `--sample` items of epoch 0, fetches their index blobs, and
//! measures each item with the engine's own resolver and clip/frame planners. S3 credentials come from
//! the environment (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY).
use arrow::array::{Array, AsArray};
use arrow::datatypes::Float64Type;
use forebay_core::Arena;
use forebay_explain::cost::{
    Calib, ItemCost, Summary, item_cost, keyframe_variant, mean_gop_s, summarize,
};
use forebay_index::MediaIndex;
use forebay_io::{FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store};
use forebay_plan::{
    Align, Config, Item, PerSample, Pick, Plan, Repeats, Resolved, Sampler, Segments, Shuffle,
    Table, Units,
};
use futures::StreamExt;
use std::collections::HashMap;
use std::sync::Arc;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn parse_sampler(s: &str) -> R<Sampler> {
    let p: Vec<&str> = s.split(':').collect();
    Ok(match p[0] {
        "whole" => Sampler::Whole,
        "clip" => Sampler::Clip {
            len: p.get(1).ok_or("clip:LEN")?.parse()?,
            align: if p.get(2) == Some(&"keyframe") {
                Align::Keyframe
            } else {
                Align::Random
            },
        },
        "spread" => Sampler::Spread {
            n: p.get(1).ok_or("spread:N")?.parse()?,
            jitter: p.get(2) != Some(&"centred"),
        },
        "frames" => Sampler::RandomFrames {
            n: p.get(1).ok_or("frames:N")?.parse()?,
        },
        o => return Err(format!("unknown sampler {o}").into()),
    })
}

fn human_bytes(b: f64) -> String {
    let (v, u) = if b >= 1e12 {
        (b / 1e12, "TB")
    } else if b >= 1e9 {
        (b / 1e9, "GB")
    } else if b >= 1e6 {
        (b / 1e6, "MB")
    } else if b >= 1e3 {
        (b / 1e3, "KB")
    } else {
        (b, "B")
    };
    format!("{v:.1} {u}")
}

fn usd(x: f64) -> String {
    if x >= 0.01 {
        format!("${x:.2}")
    } else {
        format!("${x:.1e}")
    }
}

fn human_s(s: f64) -> String {
    if s >= 3600.0 {
        format!("{:.1} h", s / 3600.0)
    } else if s >= 60.0 {
        format!("{:.1} min", s / 60.0)
    } else {
        format!("{s:.1} s")
    }
}

/// Per-item costs of `items` with selections from `select` (None = skip the item).
fn costs(
    items: &[Item],
    ix: &HashMap<u64, (MediaIndex, u64)>,
    fps: Option<f64>,
    select: &dyn Fn(&Item, &MediaIndex) -> Option<forebay_plan::Selection>,
) -> Vec<ItemCost> {
    items
        .iter()
        .filter_map(|it| {
            let (m, nbytes) = ix.get(&it.span.sample)?;
            let sel = select(it, m)?;
            item_cost(m, &sel, fps, it.span.sample, *nbytes).ok()
        })
        .collect()
}

#[tokio::main]
async fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let num = |k: &str, d: f64| -> f64 { opt(k).map_or(d, |v| v.parse().unwrap()) };
    let dir = a
        .get(1)
        .filter(|d| !d.starts_with("--"))
        .ok_or("usage: forebay-explain <manifest dir> ...")?;
    let json = a.iter().any(|x| x == "--json");
    let m = forebay_manifest::Manifest::open(dir)?;
    let (media, index) = (
        m.blob("media").ok_or("manifest has no `media` blob")?,
        m.blob("media_index")
            .ok_or("manifest has no `media_index` blob")?,
    );
    let n = m.len();
    // Per-sample durations from the manifest (needed for segments and coverage).
    let mut durations: Vec<f64> = Vec::with_capacity(n as usize);
    for b in m.batches() {
        if let Some(c) = b.column_by_name("duration_s") {
            let c = arrow::compute::cast(c, &arrow::datatypes::DataType::Float64)?;
            let c = c.as_primitive::<Float64Type>();
            durations.extend((0..c.len()).map(|i| if c.is_null(i) { 0.0 } else { c.value(i) }));
        }
    }
    let have_durations = durations.len() as u64 == n;

    let sampler = parse_sampler(&opt("--sampler").unwrap_or("clip:2".into()))?;
    let fps = opt("--fps").map(|v| v.parse::<f64>()).transpose()?;
    let cfg = Config {
        seed: num("--seed", 0.0) as u64,
        global_batch: num("--global-batch", 256.0) as u64,
        shuffle: Shuffle::GLOBAL,
        sampler,
        aug_epoch_offset: 0,
        draws: Default::default(),
    };
    let units_spec = opt("--units").unwrap_or("sample".into());
    let (units, repeats, units_desc): (Box<dyn Units>, Repeats, String) = {
        let p: Vec<&str> = units_spec.split(':').collect();
        match p[0] {
            "sample" => (
                Box::new(PerSample(n)),
                Repeats::once(n),
                "one per sample".into(),
            ),
            "segments" => {
                if !have_durations {
                    return Err("segments need a `duration_s` manifest column".into());
                }
                let len: f64 = p.get(1).ok_or("segments:LEN")?.parse()?;
                let stride: f64 = p.get(2).map_or(Ok(len), |s| s.parse())?;
                let s = Segments::new(durations.clone(), len, stride, len / 2.0);
                let k = s.len();
                (
                    Box::new(s),
                    Repeats::once(k),
                    format!("{len} s segments every {stride} s"),
                )
            }
            "table" => {
                let path = units_spec.split_once(':').ok_or("table:PATH")?.1;
                let (t, w): (Table, _) = forebay_plan::trace::read_table(path)?;
                let k = t.len();
                let r = match &w {
                    Some(w) => Repeats::weighted(w),
                    None => Repeats::once(k),
                };
                (
                    Box::new(t),
                    r,
                    format!(
                        "table {path}{}",
                        if w.is_some() { " (weighted)" } else { "" }
                    ),
                )
            }
            o => return Err(format!("unknown units {o}").into()),
        }
    };
    struct Dyn(Box<dyn Units>);
    impl Units for Dyn {
        fn len(&self) -> u64 {
            self.0.len()
        }
        fn unit(&self, u: u64) -> forebay_plan::Unit {
            self.0.unit(u)
        }
        fn bucket(&self, u: u64) -> u32 {
            self.0.bucket(u)
        }
    }
    let plan = Plan::new(Dyn(units), repeats, cfg.clone());
    let per_epoch = plan.epoch_len(0);
    let k = (num("--sample", 400.0) as u64).min(per_epoch);
    let items: Vec<Item> = (0..k).map(|p| plan.item(p)).collect();

    // Fetch the index blobs of the sampled items' samples.
    let transport: Arc<dyn Transport> = match opt("--root") {
        Some(root) => Arc::new(FileTransport::new(root)),
        None => Arc::new(ObjectStoreTransport::new(s3_store(
            Some(&opt("--endpoint").unwrap_or("http://localhost:9000".into())),
            &opt("--bucket").unwrap_or("bench".into()),
            "us-east-1",
        )?)),
    };
    let sched = Scheduler::new(transport, Arena::heap(256 << 20), Default::default());
    let mut samples: Vec<u64> = items.iter().map(|i| i.span.sample).collect();
    samples.sort_unstable();
    samples.dedup();
    let fetched: Vec<R<(u64, MediaIndex, u64)>> = futures::stream::iter(samples.iter().copied())
        .map(|s| {
            let (sched, l) = (sched.clone(), m.location(s, index));
            let read = Read::new(l.object, l.offset..l.offset + l.len as u64);
            async move {
                let b = sched.read(read).await?;
                Ok((s, MediaIndex::from_bytes(&b)?, b.len() as u64))
            }
        })
        .buffer_unordered(32)
        .collect()
        .await;
    let mut ix = HashMap::new();
    for f in fetched {
        let (s, i, nb) = f?;
        ix.insert(s, (i, nb));
    }
    let _ = media; // media bytes are measured from the index (ranges), not fetched

    let dataset_s: f64 = if have_durations {
        durations.iter().sum()
    } else {
        ix.values().map(|(i, _)| i.duration_s).sum::<f64>() * n as f64 / ix.len().max(1) as f64
    };
    let k_cal = Calib {
        nvdec_pix_per_s: num("--nvdec-gpix", Calib::default().nvdec_pix_per_s / 1e9) * 1e9,
        net_bytes_per_s: num("--net-gbps", 10.0) * 1e9 / 8.0,
        usd_per_1000_get: num("--usd-per-1000-get", 0.0004),
    };
    let base = costs(&items, &ix, fps, &|it, _| Some(it.selection.clone()));
    let s = summarize(&base, per_epoch, dataset_s, &k_cal);
    let alt_items: Vec<_> = items
        .iter()
        .filter(|i| ix.contains_key(&i.span.sample))
        .collect();
    let alt = costs(&items, &ix, fps, &|it, m| {
        keyframe_variant(&it.selection, m)
    });
    let alt_s = (!alt.is_empty()).then(|| summarize(&alt, per_epoch, dataset_s, &k_cal));
    let gops: Vec<f64> = ix.values().filter_map(|(i, _)| mean_gop_s(i)).collect();
    let gop = gops.iter().sum::<f64>() / gops.len().max(1) as f64;
    // How far snapping moves frames (frame samplers).
    let shift = {
        let mut d = Vec::new();
        for it in &alt_items {
            let (mi, _) = &ix[&it.span.sample];
            if let (Some(v), Pick::Frames(_)) =
                (keyframe_variant(&it.selection, mi), &it.selection.pick)
                && let (Ok(Resolved::Frames(a)), Ok(Resolved::Frames(b))) = (
                    it.selection.resolve(mi.duration_s, None),
                    v.resolve(mi.duration_s, None),
                )
            {
                d.extend(a.iter().zip(&b).map(|(x, y)| (x - y).abs()));
            }
        }
        (!d.is_empty()).then(|| d.iter().sum::<f64>() / d.len() as f64)
    };

    if json {
        #[derive(serde::Serialize)]
        struct Out<'a> {
            manifest: &'a str,
            samples: u64,
            dataset_seconds: f64,
            units: &'a str,
            sampler: String,
            fps: Option<f64>,
            calib: Calib,
            mean_gop_s: f64,
            plan: &'a Summary,
            keyframe_variant: Option<&'a Summary>,
            keyframe_frame_shift_s: Option<f64>,
        }
        let o = Out {
            manifest: dir,
            samples: n,
            dataset_seconds: dataset_s,
            units: &units_desc,
            sampler: format!("{sampler:?}"),
            fps,
            calib: k_cal,
            mean_gop_s: gop,
            plan: &s,
            keyframe_variant: alt_s.as_ref(),
            keyframe_frame_shift_s: shift,
        };
        println!("{}", serde_json::to_string_pretty(&o)?);
        return Ok(());
    }

    println!("forebay plan explain — {dir}");
    println!(
        "dataset: {n} samples, {} of video{}; mean GOP {gop:.2} s",
        human_s(dataset_s),
        if have_durations {
            ""
        } else {
            " (estimated from the sample)"
        }
    );
    println!(
        "plan: units {units_desc} -> {per_epoch} items/epoch; sampler {sampler:?}{}",
        fps.map_or(String::new(), |f| format!(", {f} fps used"))
    );
    println!("measured {} items ({} index blobs)\n", s.items, ix.len());
    let line = |name: &str, s: &Summary| {
        println!("{name}");
        println!(
            "  per item: read {} (p50 {}, p95 {}) in {:.1} GET + index {}; decode {:.0} frames for {:.1} used",
            human_bytes(s.bytes_mean),
            human_bytes(s.bytes_p50 as f64),
            human_bytes(s.bytes_p95 as f64),
            s.gets_mean,
            human_bytes(s.index_bytes_mean),
            s.decoded_mean,
            s.used_mean
        );
        println!(
            "  amplification: read {:.2}x (bytes fetched, incl. interleaved audio / video bytes of kept frames), decode {:.2}x (decoded / used)",
            s.read_amp, s.decode_amp
        );
        let e = &s.epoch;
        println!(
            "  per epoch: {} in {:.0} GETs ({}); NVDEC {} at {:.1} Gpix/s, network {} at {:.0} Gb/s -> {}-bound",
            human_bytes(e.bytes),
            e.gets,
            usd(e.usd),
            human_s(e.nvdec_s),
            k_cal.nvdec_pix_per_s / 1e9,
            human_s(e.io_s),
            k_cal.net_bytes_per_s * 8.0 / 1e9,
            e.bound
        );
        if e.seconds > 0.0 {
            println!(
                "  coverage: {} of video sampled per epoch = {:.0}% of the dataset",
                human_s(e.seconds),
                100.0 * e.coverage
            );
        }
        if s.short_frac > 0.0 {
            println!(
                "  {:.0}% of items are shorter than the clip (whole sample used)",
                100.0 * s.short_frac
            );
        }
    };
    line("this plan", &s);
    println!("\nalternatives (same items, same draws):");
    match (&alt_s, &sampler) {
        (
            Some(alt),
            Sampler::Clip {
                align: Align::Random,
                ..
            },
        ) => {
            line("- keyframe-aligned clip starts", alt);
            println!(
                "  changes sampling: starts snap to keyframes (mean GOP {gop:.2} s), {:.0}% of clips found a keyframe with room",
                100.0 * alt.on_keyframe_frac
            );
            println!(
                "  saves: decode {:.1}x less, read {:.1}x less",
                s.epoch.nvdec_s / alt.epoch.nvdec_s.max(1e-9),
                s.epoch.bytes / alt.epoch.bytes.max(1.0)
            );
        }
        (Some(alt), Sampler::Spread { .. } | Sampler::RandomFrames { .. }) => {
            line("- frames snapped to the keyframe at or before them", alt);
            println!(
                "  changes sampling: frames move by {:.2} s on average, only keyframes are used, and frames \
                 that snap to the same keyframe merge ({:.1} -> {:.1} distinct frames per item)",
                shift.unwrap_or(0.0),
                s.used_mean,
                alt.used_mean
            );
            println!(
                "  saves: decode {:.1}x less",
                s.epoch.nvdec_s / alt.epoch.nvdec_s.max(1e-9)
            );
        }
        _ => println!("- keyframe alignment: already keyframe-aligned or whole spans"),
    }
    let best = alt_s
        .as_ref()
        .filter(|a| a.epoch.nvdec_s < s.epoch.nvdec_s)
        .unwrap_or(&s);
    if best.decode_amp > 1.05 {
        println!(
            "- prime (estimate): transcode with GOPs aligned to the clips{} -> decode ~ used frames, NVDEC {} -> ~{} per epoch",
            fps.map_or(String::new(), |f| format!(" at {f} fps")),
            human_s(best.epoch.nvdec_s),
            human_s(best.epoch.nvdec_s / best.decode_amp)
        );
    }
    Ok(())
}
