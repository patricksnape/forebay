//! Audio lane: datasets of audio clips (ASR utterances, sound events) as GPU batches of waveforms.
//!
//! Each row's `audio` blob is a whole audio file (FLAC, MP3, Ogg, ...). IO reads a batch's blobs in
//! one `read_many` (byte budget reserved in step order, as in the image lane); decode threads decode
//! each file (Symphonia), downmix and resample it (windowed sinc) and write float32 samples into the
//! batch's pinned staging; `next_batch` uploads each clip into its row of a pooled [B, T] device
//! buffer (T = the batch's longest clip, or the fixed window), zero-padded. Lengths come with the
//! batch.
//!
//! Duration buckets (bucketed plan: every batch from one duration range) cut padding: LibriSpeech
//! train-clean-100 with batches of 32 pads ~45% of samples unbucketed, a few % with 10 buckets.
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DevicePtr, sys};
use forebay_core::Buf;
use forebay_core::arena::Region;
use forebay_cuda::pinned::PinnedRegion;
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store,
};
use forebay_plan::{BySample, Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::device::{BufferPool, DType, DeviceTensor};
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub uri: String,
    pub endpoint: Option<String>,
    pub region: String,
    /// Blob column holding each row's audio file.
    pub blob: String,
    pub batch: usize,
    pub seed: u64,
    pub start_step: u64,
    pub rank: crate::Rank,
    pub shuffle: Shuffle,
    /// Output sample rate and channel count (1 = mono downmix, 2 = stereo).
    pub rate: u32,
    pub channels: u32,
    /// Longer clips are cut to this many seconds (also sizes the buffers).
    pub max_seconds: f64,
    /// A random window of exactly this many seconds per clip (shorter clips zero-padded); None =
    /// whole clips, batch length = its longest.
    pub window: Option<f64>,
    /// Duration bucket edges in seconds (needs a `duration` column): every batch from one bucket.
    pub bucket_edges: Vec<f64>,
    pub threads: usize,
    /// Batches read ahead.
    pub lookahead: usize,
    pub device: usize,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Window plan (block reads + batches composed in memory with reuse and rules). With duration
    /// bucket edges and no rule, batches are Homogeneous over the buckets.
    pub plan_window: Option<crate::window_io::WindowSpec>,
    /// Expected uses per epoch of each row (0 = excluded); None: every row once.
    pub weights: Option<Vec<f64>>,
}

impl AudioConfig {
    pub fn new(uri: impl Into<String>, batch: usize) -> Self {
        AudioConfig {
            uri: uri.into(),
            endpoint: None,
            region: "us-east-1".into(),
            blob: "audio".into(),
            batch,
            seed: 0,
            start_step: 0,
            rank: crate::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            rate: 16000,
            channels: 1,
            max_seconds: 30.0,
            window: None,
            bucket_edges: Vec::new(),
            threads: 6,
            lookahead: 4,
            device: 0,
            max_batches_out: 4,
            io_limit: 32,
            plan_window: None,
            weights: None,
        }
    }
}

pub struct AudioBatch {
    pub step: u64,
    /// float32 [B, C, T] (C = channels; T = samples).
    pub audio: DeviceTensor,
    /// Valid samples per clip (the rest of its row is zero).
    pub lengths: Vec<u32>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub bucket: u32,
    pub failures: usize,
}

/// Audio lane counters (monotonic).
#[derive(Default)]
pub struct AudioStats {
    pub clips: std::sync::atomic::AtomicU64,
    pub bytes: std::sync::atomic::AtomicU64,
    pub decode_ns: std::sync::atomic::AtomicU64,
    pub samples: std::sync::atomic::AtomicU64,
    pub padded: std::sync::atomic::AtomicU64,
    pub failed: std::sync::atomic::AtomicU64,
}

struct Batch {
    step: u64,
    bucket: u32,
    rows: Vec<u64>,
    positions: Vec<u64>,
    staging: Arc<PinnedRegion>,
    /// Samples per channel each slot may hold (staging stride / 4 / channels).
    slot_samples: usize,
    lengths: Mutex<Vec<u32>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    budget: Mutex<Option<tokio::sync::OwnedSemaphorePermit>>,
}

struct Job {
    batch: Arc<Batch>,
    slot: usize,
    file: Option<Buf>,
    position: u64,
}

/// splitmix64 keyed by (seed, position): the clip's window draw.
fn draw(seed: u64, position: u64) -> f64 {
    let mut z =
        (seed ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

#[derive(Clone, Copy)]
struct Shape {
    rate: u32,
    channels: u32,
    window: Option<usize>,
    /// Clips are cut to this many samples (max_seconds).
    max_samples: usize,
    seed: u64,
}

fn decode_worker(
    jobs: Arc<Mutex<Receiver<Job>>>,
    done: SyncSender<Arc<Batch>>,
    shape: Shape,
    stats: Arc<AudioStats>,
) {
    let mut planes = Vec::new();
    loop {
        let job = match jobs.lock().unwrap().recv() {
            Ok(j) => j,
            Err(_) => return,
        };
        let b = &job.batch;
        let t0 = std::time::Instant::now();
        let _s = crate::trace::span(c"audio.decode");
        let n = (|| {
            let file = job.file.as_ref()?;
            stats.bytes.fetch_add(file.len() as u64, Relaxed);
            let a = forebay_audio::decode_file(file).ok()?;
            let frames = a.frames() as f64 * shape.rate as f64 / a.sample_rate.max(1) as f64;
            let total = (frames.round() as usize).min(shape.max_samples);
            let ch = shape.channels as usize;
            planes.resize(ch * total, 0.0f32);
            forebay_audio::resample_into(&a, shape.rate, shape.channels, &mut planes);
            // The clip's samples: a random window, or its start (cut to the slot).
            let (start, len) = match shape.window {
                Some(w) if total > w => {
                    let s = (draw(shape.seed, job.position) * (total - w + 1) as f64) as usize;
                    (s.min(total - w), w)
                }
                _ => (0, total.min(b.slot_samples)),
            };
            for c in 0..ch {
                // SAFETY: slot `job.slot` owns channel planes [slot, c] of slot_samples floats in the
                // staging region (laid out [B, C, slot_samples]); only this job writes them.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (b.staging.as_ptr() as *mut f32).add((job.slot * ch + c) * b.slot_samples),
                        len,
                    )
                };
                dst.copy_from_slice(&planes[c * total + start..c * total + start + len]);
            }
            Some(len)
        })();
        match n {
            Some(n) => {
                b.lengths.lock().unwrap()[job.slot] = n as u32;
                stats.clips.fetch_add(1, Relaxed);
            }
            None => {
                b.fails.fetch_add(1, Relaxed);
                stats.failed.fetch_add(1, Relaxed);
            }
        }
        drop(job.file);
        stats
            .decode_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if b.left.fetch_sub(1, Relaxed) == 1 {
            b.budget.lock().unwrap().take();
            if done.send(job.batch.clone()).is_err() {
                return;
            }
        }
    }
}

pub struct AudioLane {
    cfg: AudioConfig,
    stats: Arc<AudioStats>,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    pool: BufferPool,
    done_rx: Receiver<Arc<Batch>>,
    free_tx: SyncSender<Arc<PinnedRegion>>,
    inflight: VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    len: u64,
    slot_samples: usize,
    fatal: Arc<Mutex<Option<String>>>,
}

const BUDGET_UNIT: u64 = 64 << 10;

/// What an audio pipeline reads: per row, (object index, offset, length) of its audio blob; the
/// manifest `duration` (seconds; NaN without the column, or when not loaded); the plan.
struct AudioModel {
    /// Window plan (cfg.plan_window) and each row's duration bucket (0 without buckets).
    window: Option<Arc<forebay_plan::WindowPlan>>,
    buckets: Arc<Vec<u32>>,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<Vec<(u32, u64, u32)>>,
    durations: Vec<f64>,
    plan: Arc<Plan<Box<dyn forebay_plan::Units>>>,
    bucketed: bool,
    n: u64,
}

/// Open the audio source: its transport and model. `durations`: load the `duration` column (always
/// for buckets).
fn open_audio(
    cfg: &AudioConfig,
    rt: &tokio::runtime::Runtime,
    durations: bool,
) -> Result<(Arc<dyn Transport>, AudioModel)> {
    let (transport, dir): (Arc<dyn Transport>, PathBuf) = match cfg.uri.strip_prefix("s3://") {
        Some(rest) => {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            let store = s3_store(cfg.endpoint.as_deref(), bucket, &cfg.region)
                .map_err(|e| Error::Read(e.to_string()))?;
            let dir =
                crate::video::fetch_manifest(rt, &store, bucket, prefix.trim_end_matches('/'))?;
            (Arc::new(ObjectStoreTransport::new(store)), dir)
        }
        None => (
            Arc::new(FileTransport::new("/")),
            PathBuf::from(&cfg.uri).join("_forebay"),
        ),
    };
    let m = forebay_manifest::Manifest::open(&dir)
        .map_err(|e| Error::Other(format!("manifest {}: {e}", dir.display())))?;
    let bl = m
        .blob(&cfg.blob)
        .ok_or_else(|| Error::Other(format!("manifest has no `{}` blob column", cfg.blob)))?;
    let objects: Vec<Arc<str>> = m
        .objects_at(&cfg.uri)
        .iter()
        .map(|o| Arc::from(o.as_str()))
        .collect();
    let index: std::collections::HashMap<&str, u32> = m
        .objects()
        .iter()
        .enumerate()
        .map(|(i, o)| (o.as_str(), i as u32))
        .collect();
    let n = m.len();
    let bucketed = !cfg.bucket_edges.is_empty();
    let has_duration = n > 0 && m.value(0, "duration").is_some();
    if bucketed && !has_duration {
        return Err(Error::Other(
            "duration buckets need a `duration` column".into(),
        ));
    }
    let mut locs = Vec::with_capacity(n as usize);
    let mut durs = Vec::new();
    for row in 0..n {
        let l = m.location(row, bl);
        locs.push((index[l.object], l.offset, l.len));
        if (durations || bucketed) && has_duration {
            use arrow::array::AsArray;
            let d = m.value(row, "duration").unwrap();
            durs.push(d.as_primitive::<arrow::datatypes::Float64Type>().value(0));
        }
    }
    let plan = audio_plan(cfg, cfg.shuffle, n, &durs)?;
    let buckets: Arc<Vec<u32>> = Arc::new(if bucketed {
        forebay_plan::buckets_by_edges(&durs, &cfg.bucket_edges)
    } else {
        vec![0; n as usize]
    });
    let window = match &cfg.plan_window {
        None => None,
        Some(spec) => {
            let mut spec = spec.clone();
            if bucketed && spec.rule == crate::window_io::RuleSpec::None {
                spec.rule = crate::window_io::RuleSpec::Homogeneous(forebay_plan::Policy::Carry);
                spec.groups = Some(buckets.clone());
            }
            let lens: Vec<u64> = locs.iter().map(|l| l.2 as u64).collect();
            Some(Arc::new(crate::window_io::build_plan(
                cfg.seed,
                cfg.batch as u64 * cfg.rank.size,
                &spec,
                &lens,
                repeats_of(cfg, n)?,
                || buckets.clone(),
            )?))
        }
    };
    if durs.is_empty() {
        durs = vec![f64::NAN; n as usize];
    }
    Ok((
        transport,
        AudioModel {
            objects: Arc::new(objects),
            locs: Arc::new(locs),
            durations: durs,
            plan,
            bucketed,
            n,
            window,
            buckets,
        },
    ))
}

/// Repeats of the rows: cfg.weights (expected uses per epoch) or once each.
fn repeats_of(cfg: &AudioConfig, n: u64) -> Result<Repeats> {
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(w)),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} rows",
            w.len()
        ))),
        None => Ok(Repeats::once(n)),
    }
}

/// The audio plan over `n` clips with `shuffle` (bucketed by `durations` when the config has edges).
fn audio_plan(
    cfg: &AudioConfig,
    shuffle: Shuffle,
    n: u64,
    durations: &[f64],
) -> Result<Arc<Plan<Box<dyn forebay_plan::Units>>>> {
    let pcfg = PlanConfig {
        seed: cfg.seed,
        global_batch: cfg.batch as u64 * cfg.rank.size,
        shuffle,
        sampler: Sampler::Whole,
        aug_epoch_offset: 0,
    };
    let units: Box<dyn forebay_plan::Units> = if cfg.bucket_edges.is_empty() {
        Box::new(PerSample(n))
    } else {
        Box::new(BySample::new(
            PerSample(n),
            forebay_plan::buckets_by_edges(durations, &cfg.bucket_edges),
        ))
    };
    Ok(Arc::new(Plan::new(units, repeats_of(cfg, n)?, pcfg)))
}

/// The rank's steps from `start`: each step's (row, stream position, bucket) per item. Bucketed:
/// every batch one duration bucket, scanned in stream order.
fn step_items(
    plan: Arc<Plan<Box<dyn forebay_plan::Units>>>,
    bucketed: bool,
    rank: crate::Rank,
    start: u64,
) -> impl Iterator<Item = (u64, Vec<(u64, u64, u32)>)> + Send + 'static {
    let mut cursor = bucketed.then(|| plan.bucket_cursor_at(start, 4));
    (start..).map(move |s| {
        let items = match &mut cursor {
            Some(cur) => {
                let bb = plan.next_bucket_batch(cur);
                let local = bb.positions.len() / rank.size as usize;
                bb.positions[rank.rank as usize * local..(rank.rank as usize + 1) * local]
                    .iter()
                    .map(|&p| (plan.item(p).unit, p, bb.bucket))
                    .collect()
            }
            None => plan
                .rank_batch(s, rank.size, rank.rank)
                .iter()
                .map(|it| (it.unit, it.position, 0))
                .collect(),
        };
        (s, items)
    })
}

/// Per planned clip, in step order.
#[derive(Debug, Clone, Default)]
pub struct AudioSampleTable {
    pub step: Vec<u64>,
    pub slot: Vec<u32>,
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub row: Vec<u64>,
    pub bucket: Vec<u32>,
    /// Manifest duration (s; NaN without a `duration` column) and the seconds delivered (cut to
    /// max_seconds, or the window).
    pub duration: Vec<f64>,
    pub seconds: Vec<f64>,
    pub bytes: Vec<u64>,
}

/// Per step: reads, GETs (as the lane merges them) and padding: the batch is [B, C, T] with T its
/// longest clip (or the window), so padded = B x T - the clips' seconds.
#[derive(Debug, Clone, Default)]
pub struct AudioStepTable {
    pub step: Vec<u64>,
    pub bucket: Vec<u32>,
    pub samples: Vec<u32>,
    pub reads: Vec<u32>,
    pub bytes: Vec<u64>,
    pub gets: Vec<f64>,
    pub fetched: Vec<f64>,
    pub batch_seconds: Vec<f64>,
    pub audio_seconds: Vec<f64>,
    pub padded_seconds: Vec<f64>,
}

/// What an audio lane will read, step by step, without reading or a GPU.
pub struct AudioPlanner {
    cfg: AudioConfig,
    model: AudioModel,
}

impl AudioPlanner {
    /// First global step of epoch `e` (see crate::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        crate::epoch_first_step(
            self.model.window.as_deref(),
            |e| self.model.plan.epoch_start(e),
            self.cfg.batch as u64 * self.cfg.rank.size,
            e,
        )
    }

    pub fn new(cfg: AudioConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (_, model) = open_audio(&cfg, &rt, true)?;
        Ok(AudioPlanner { cfg, model })
    }

    /// Clips per epoch.
    pub fn len(&self) -> u64 {
        self.model.n
    }

    pub fn is_empty(&self) -> bool {
        self.model.n == 0
    }

    pub fn batch(&self) -> usize {
        self.cfg.batch
    }

    /// tables() for a window plan: the composed batches; a window's GETs at its first viewed step.
    fn window_tables(
        &self,
        wp: &forebay_plan::WindowPlan,
        start: Option<u64>,
        steps: u64,
    ) -> (AudioSampleTable, AudioStepTable) {
        let (m, cfg) = (&self.model, &self.cfg);
        let io = IoConfig::default();
        let s0 = start.unwrap_or(cfg.start_step);
        let g = cfg.batch as u64 * cfg.rank.size;
        let (mut st, mut tt) = (AudioSampleTable::default(), AudioStepTable::default());
        let mut seen: std::collections::BTreeSet<(u32, u32)> = Default::default();
        let read = |u: u64| {
            let (o, off, len) = m.locs[u as usize];
            Read::new(m.objects[o as usize].clone(), off..off + len as u64)
        };
        for s in s0..s0 + steps {
            let b = wp.rank_batch(s, cfg.rank.size, cfg.rank.rank);
            let pos0 = s * g + cfg.rank.rank * cfg.batch as u64;
            let mut secs = Vec::with_capacity(b.uses.len());
            let mut bytes = 0u64;
            for (i, x) in b.uses.iter().enumerate() {
                let d = m.durations[x.unit as usize];
                let sec = match cfg.window {
                    Some(w) => d.min(w),
                    None => d.min(cfg.max_seconds),
                };
                secs.push(sec);
                st.step.push(s);
                st.slot.push(i as u32);
                st.position.push(pos0 + i as u64);
                st.epoch.push(b.epoch);
                st.row.push(x.unit);
                st.bucket.push(m.buckets[x.unit as usize]);
                st.duration.push(d);
                st.seconds.push(sec);
                let len = m.locs[x.unit as usize].2 as u64;
                st.bytes.push(len);
                bytes += len;
            }
            let (mut gets, mut fetched) = (0f64, 0f64);
            if seen.insert((b.epoch, b.window)) {
                let mut reqs = Vec::new();
                for (blk, _) in wp.window_reads(b.epoch, b.window) {
                    reqs.extend(wp.read_units(blk as usize).map(read));
                }
                for (gr, _) in forebay_io::coalesce(&reqs, io.coalesce_gap, io.max_coalesced) {
                    gets += 1.0;
                    fetched += (gr.range.end - gr.range.start) as f64;
                }
            }
            let t = cfg
                .window
                .unwrap_or_else(|| secs.iter().cloned().fold(0.0, f64::max));
            let valid: f64 = secs.iter().sum();
            tt.step.push(s);
            tt.bucket
                .push(b.uses.first().map_or(0, |x| m.buckets[x.unit as usize]));
            tt.samples.push(b.uses.len() as u32);
            tt.reads.push(b.uses.len() as u32);
            tt.bytes.push(bytes);
            tt.gets.push(gets);
            tt.fetched.push(fetched);
            tt.batch_seconds.push(t);
            tt.audio_seconds.push(valid);
            tt.padded_seconds.push(b.uses.len() as f64 * t - valid);
        }
        (st, tt)
    }

    /// Steps [start, start + steps) (`start`: the configured start step if None), with `shuffle`
    /// (default: the configured one) to compare plans.
    pub fn tables(
        &self,
        start: Option<u64>,
        steps: u64,
        shuffle: Option<Shuffle>,
    ) -> (AudioSampleTable, AudioStepTable) {
        let (m, cfg) = (&self.model, &self.cfg);
        if let (Some(wp), None) = (&m.window, shuffle) {
            return self.window_tables(wp, start, steps);
        }
        let plan = match shuffle {
            Some(sh) => audio_plan(cfg, sh, m.n, &m.durations).expect("checked when built"),
            None => m.plan.clone(),
        };
        let io = IoConfig::default();
        let s0 = start.unwrap_or(cfg.start_step);
        let (mut st, mut tt) = (AudioSampleTable::default(), AudioStepTable::default());
        for (s, items) in step_items(plan.clone(), m.bucketed, cfg.rank, s0).take(steps as usize) {
            let reqs: Vec<Read> = items
                .iter()
                .map(|&(row, _, _)| {
                    let (o, off, len) = m.locs[row as usize];
                    Read::new(m.objects[o as usize].clone(), off..off + len as u64)
                })
                .collect();
            let mut secs = Vec::with_capacity(items.len());
            for (i, &(row, pos, bucket)) in items.iter().enumerate() {
                let d = m.durations[row as usize];
                let sec = match cfg.window {
                    Some(w) => d.min(w),
                    None => d.min(cfg.max_seconds),
                };
                secs.push(sec);
                st.step.push(s);
                st.slot.push(i as u32);
                st.position.push(pos);
                st.epoch.push(plan.item(pos).epoch);
                st.row.push(row);
                st.bucket.push(bucket);
                st.duration.push(d);
                st.seconds.push(sec);
                st.bytes.push(reqs[i].len() as u64);
            }
            let t = cfg
                .window
                .unwrap_or_else(|| secs.iter().cloned().fold(0.0, f64::max));
            let valid: f64 = secs.iter().sum();
            let groups = forebay_io::coalesce(&reqs, io.coalesce_gap, io.max_coalesced);
            tt.step.push(s);
            tt.bucket.push(items.first().map_or(0, |i| i.2));
            tt.samples.push(items.len() as u32);
            tt.reads.push(reqs.len() as u32);
            tt.bytes.push(reqs.iter().map(|q| q.len() as u64).sum());
            tt.gets.push(groups.len() as f64);
            tt.fetched.push(
                groups
                    .iter()
                    .map(|(g, _)| (g.range.end - g.range.start) as f64)
                    .sum(),
            );
            tt.batch_seconds.push(t);
            tt.audio_seconds.push(valid);
            tt.padded_seconds.push(items.len() as f64 * t - valid);
        }
        (st, tt)
    }
}

impl AudioLane {
    pub fn new(cfg: AudioConfig) -> Result<Self> {
        if cfg.batch == 0 || cfg.rate == 0 || !(1..=2).contains(&cfg.channels) {
            return Err(Error::Other(
                "audio: batch > 0, rate > 0, channels 1 or 2".into(),
            ));
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let ctx = CudaContext::new(cfg.device)?;
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        let (transport, model) = open_audio(&cfg, &rt, !cfg.bucket_edges.is_empty())?;
        let AudioModel {
            objects,
            locs,
            plan,
            bucketed,
            n,
            window,
            buckets,
            ..
        } = model;
        let io_cfg = IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        };
        const ARENA: usize = 256 << 20;
        let arena = cfg
            .plan_window
            .as_ref()
            .map_or(ARENA, |w| crate::window_io::arena_bytes(w, ARENA));
        let sched = Scheduler::new(transport, forebay_core::arena::Arena::heap(arena), io_cfg);
        let budget_units = ((ARENA as u64 * 3 / 4) / BUDGET_UNIT).max(1) as u32;

        // Staging: [B, C, slot_samples] float32 per batch.
        let ch = cfg.channels as usize;
        let max_samples = (cfg.max_seconds * cfg.rate as f64).ceil() as usize;
        let slot_samples = cfg
            .window
            .map_or(max_samples, |w| (w * cfg.rate as f64).round() as usize)
            .max(1);
        let staging_bytes = cfg.batch * ch * slot_samples * 4;
        let regions = cfg.lookahead.max(1) + 2;
        let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(regions);
        for _ in 0..regions {
            free_tx
                .send(Arc::new(PinnedRegion::alloc(&ctx, staging_bytes)?))
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let pool = BufferPool::new(ctx.clone(), staging_bytes, cfg.max_batches_out);

        let (job_tx, job_rx) = sync_channel::<Job>(cfg.batch * 2);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(regions);
        let stats = Arc::new(AudioStats::default());
        let shape = Shape {
            rate: cfg.rate,
            channels: cfg.channels,
            window: cfg.window.map(|_| slot_samples),
            max_samples,
            seed: cfg.seed,
        };
        for _ in 0..cfg.threads.max(1) {
            let (j, d, st) = (job_rx.clone(), done_tx.clone(), stats.clone());
            std::thread::Builder::new()
                .name("forebay-audio".into())
                .spawn(move || decode_worker(j, d, shape, st))?;
        }
        drop(done_tx);

        let fatal: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let (fatal_io, sched2, rank) = (fatal.clone(), sched.clone(), cfg.rank);
        let (start, lookahead) = (cfg.start_step, cfg.lookahead.max(1));
        let cfg_batch = cfg.batch;
        let io = rt.spawn(async move {
            // Stage 1 (sequential): plan each step (bucketed: scan in stream order) and reserve its
            // read bytes in step order; stage 2: the reads, `lookahead` batches at once.
            type Step = (
                u64,
                Vec<(u64, u64, u32)>,
                Vec<Option<Buf>>,
                Option<String>,
                Option<tokio::sync::OwnedSemaphorePermit>,
            );
            let reads: futures::stream::BoxStream<'static, Step> = if let Some(wp) = window {
                // Window plan: blocks read whole into the pool, uses composed by the plan.
                let (locs2, objects2) = (locs.clone(), objects.clone());
                let reads: crate::window_io::UnitReads = Arc::new(move |u| {
                    let (o, off, len) = locs2[u as usize];
                    vec![Read::new(
                        objects2[o as usize].clone(),
                        off..off + len as u64,
                    )]
                });
                let reader = crate::window_io::WindowReader::new(sched2.clone(), wp.clone(), reads);
                let g = cfg_batch as u64 * rank.size;
                futures::stream::unfold((reader, start), move |(mut reader, s)| {
                    let (wp, buckets) = (wp.clone(), buckets.clone());
                    async move {
                        let b = wp.rank_batch(s, rank.size, rank.rank);
                        let parts = reader.batch(&b).await?;
                        let pos0 = s * g + rank.rank * cfg_batch as u64;
                        let items: Vec<(u64, u64, u32)> = b
                            .uses
                            .iter()
                            .enumerate()
                            .map(|(i, x)| (x.unit, pos0 + i as u64, buckets[x.unit as usize]))
                            .collect();
                        let bufs: Vec<Option<Buf>> =
                            parts.into_iter().map(|mut p| p.pop().flatten()).collect();
                        let err = bufs
                            .iter()
                            .all(|b| b.is_none())
                            .then(|| "unreadable".to_string());
                        Some(((s, items, bufs, err, None), (reader, s + 1)))
                    }
                })
                .boxed()
            } else {
                let sched3 = sched2.clone();
                let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
                let planned = futures::stream::iter(step_items(plan, bucketed, rank, start)).then(
                    move |(s, items)| {
                        let (locs, objects, budget) =
                            (locs.clone(), objects.clone(), budget.clone());
                        async move {
                            let reqs: Vec<Read> = items
                                .iter()
                                .map(|&(row, _, _)| {
                                    let (o, off, len) = locs[row as usize];
                                    Read::new(objects[o as usize].clone(), off..off + len as u64)
                                })
                                .collect();
                            let need: u64 = reqs.iter().map(|r| r.len() as u64).sum();
                            let units = (need.div_ceil(BUDGET_UNIT) as u32).clamp(1, budget_units);
                            let permit = budget.acquire_many_owned(units).await.ok();
                            (s, items, reqs, permit)
                        }
                    },
                );
                let reads = planned
                    .map(move |(s, items, reqs, permit)| {
                        let sched = sched3.clone();
                        async move {
                            let got = sched.read_many(reqs).await;
                            let err = got
                                .iter()
                                .find_map(|b| b.as_ref().err().map(|e| e.to_string()));
                            let bufs: Vec<Option<Buf>> = got.into_iter().map(|b| b.ok()).collect();
                            (s, items, bufs, err, permit)
                        }
                    })
                    .buffered(lookahead);
                reads.boxed()
            };
            futures::pin_mut!(reads);
            while let Some((s, items, bufs, err, permit)) = reads.next().await {
                if !bufs.is_empty() && bufs.iter().all(|b| b.is_none()) {
                    *fatal_io.lock().unwrap() = Some(format!(
                        "every read of step {s} failed ({} reads), e.g. {}",
                        bufs.len(),
                        err.unwrap_or_default()
                    ));
                    return;
                }
                let Ok(staging) = tokio::task::block_in_place(|| free_rx.recv()) else {
                    return;
                };
                let k = items.len();
                let b = Arc::new(Batch {
                    step: s,
                    bucket: items.first().map_or(0, |i| i.2),
                    rows: items.iter().map(|i| i.0).collect(),
                    positions: items.iter().map(|i| i.1).collect(),
                    staging,
                    slot_samples,
                    lengths: Mutex::new(vec![0; k]),
                    left: AtomicUsize::new(k),
                    fails: AtomicUsize::new(0),
                    budget: Mutex::new(permit),
                });
                for (slot, buf) in bufs.into_iter().enumerate() {
                    let job = Job {
                        batch: b.clone(),
                        slot,
                        file: buf,
                        position: b.positions[slot],
                    };
                    if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                        return;
                    }
                }
            }
        });
        let len = n / cfg.batch.max(1) as u64;
        Ok(AudioLane {
            next: cfg.start_step,
            cfg,
            stats,
            rt,
            io,
            sched,
            stream,
            ctx,
            pool,
            done_rx,
            free_tx,
            inflight: VecDeque::new(),
            pending: BTreeMap::new(),
            len,
            slot_samples,
            fatal,
        })
    }

    /// Steps per epoch (rows / batch; bucketed epochs vary slightly).
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    pub fn counters(&self) -> Vec<(&'static str, u64)> {
        let s = &self.stats;
        vec![
            ("clips", s.clips.load(Relaxed)),
            ("bytes", s.bytes.load(Relaxed)),
            ("decode_ns", s.decode_ns.load(Relaxed)),
            ("samples", s.samples.load(Relaxed)),
            ("padded", s.padded.load(Relaxed)),
            ("failed", s.failed.load(Relaxed)),
        ]
    }

    fn retire(&mut self) {
        while let Some((ev, _)) = self.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, s) = self.inflight.pop_front().unwrap();
            let _ = self.free_tx.send(s);
        }
    }

    /// The next batch in step order (blocks until its clips are decoded; GPU work is queued, not
    /// waited for: consumers wait on the tensor's ready event).
    pub fn next_batch(&mut self) -> Result<AudioBatch> {
        self.ctx.bind_to_thread()?;
        let wait = crate::trace::span(c"audio.wait");
        let b = loop {
            self.retire();
            if let Some(b) = self.pending.remove(&self.next) {
                break b;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(e) = self.fatal.lock().unwrap().clone() {
                        return Err(Error::Read(e));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("lane stopped".into()));
                }
            }
        };
        drop(wait);
        let _up = crate::trace::span(c"audio.upload").arg("step", b.step);
        let lengths = b.lengths.lock().unwrap().clone();
        let ch = self.cfg.channels as usize;
        let t = match self.cfg.window {
            Some(_) => self.slot_samples,
            None => lengths.iter().copied().max().unwrap_or(1).max(1) as usize,
        };
        let rows = lengths.len();
        let out = self.pool.get(&self.stream)?;
        let base = out.device_ptr(&self.stream).0;
        // Zero the [B, C, T] batch, then each clip's samples into its rows (async from pinned).
        // SAFETY: the pooled buffer holds batch * C * slot_samples >= rows * C * t floats.
        unsafe { sys::cuMemsetD8Async(base, 0, rows * ch * t * 4, self.stream.cu_stream()) };
        for (slot, &n) in lengths.iter().enumerate() {
            for c in 0..ch {
                if n == 0 {
                    continue;
                }
                // SAFETY: n floats of channel c of the slot in staging (written by its decode job,
                // which finished) to row (slot, c) of the [B, C, T] output; staging stays alive
                // (inflight) until the upload's event completes.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        base + (((slot * ch + c) * t) * 4) as u64,
                        b.staging
                            .as_ptr()
                            .add((slot * ch + c) * self.slot_samples * 4)
                            as *const std::ffi::c_void,
                        n as usize * 4,
                        self.stream.cu_stream(),
                    )
                };
            }
        }
        let valid: u64 = lengths.iter().map(|&n| n as u64).sum();
        self.stats.samples.fetch_add(valid, Relaxed);
        self.stats
            .padded
            .fetch_add((rows * t) as u64 - valid, Relaxed);
        let ready = self.ctx.new_event(None)?;
        ready.record(&self.stream)?;
        let done = self.ctx.new_event(None)?;
        done.record(&self.stream)?;
        self.inflight.push_back((done, b.staging.clone()));
        self.next += 1;
        let audio = DeviceTensor::new(
            out,
            self.pool.clone(),
            self.stream.clone(),
            vec![rows as i64, ch as i64, t as i64],
            DType::F32,
            Arc::new(ready),
            self.cfg.device as i32,
        );
        Ok(AudioBatch {
            step: b.step,
            audio,
            lengths,
            rows: b.rows.clone(),
            positions: b.positions.clone(),
            bucket: b.bucket,
            failures: b.fails.load(Relaxed),
        })
    }
}

impl Drop for AudioLane {
    fn drop(&mut self) {
        self.io.abort();
        let _ = self.stream.synchronize();
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        );
        rt.shutdown_background();
    }
}
