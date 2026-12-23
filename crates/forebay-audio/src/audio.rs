//! Audio lane: datasets of audio clips (ASR utterances, sound events) as GPU batches of waveforms.
//!
//! Each row's `audio` blob is a whole audio file (FLAC, MP3, Ogg, ...). IO reads a batch's blobs in
//! one `read_many` (byte budget reserved in step order, as in the image lane); decode threads decode
//! each file (Symphonia), downmix and resample it (windowed sinc) straight into the batch's pinned
//! staging as float32 (a clip cut to a random window, or kept by the decoded pool, is resampled whole and
//! its samples copied into the staging); `next_batch` uploads each clip into its row of a pooled [B, T] device
//! buffer (T = the batch's longest clip, or the fixed window), zero-padded. Lengths come with the
//! batch.
//!
//! Duration buckets (bucketed plan: every batch from one duration range) cut padding: LibriSpeech
//! train-clean-100 with batches of 32 pads ~45% of samples unbucketed, a few % with 10 buckets.
//!
//! On [`Device::Cpu`] no CUDA context exists: `next_batch` lays the clips out in a host [B, C, T]
//! buffer instead of uploading them, handed out as a [`HostTensor`] that returns to the lane when the
//! consumer drops it.
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DevicePtr, sys};
use forebay_core::Buf;
use forebay_core::arena::Region;
use forebay_core::logger::Wait;
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{Config as IoConfig, Read, Scheduler};
use forebay_plan::{BySample, Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::{Error, Result};
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};
use forebay_runtime::failures::Why;

#[derive(Debug, Clone)]
pub struct AudioConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    pub uri: String,
    pub endpoint: Option<String>,
    pub region: String,
    /// Blob column holding each row's audio file.
    pub blob: String,
    pub batch: usize,
    pub seed: u64,
    pub start_step: u64,
    pub rank: forebay_runtime::Rank,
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
    /// Where batches are made: a CUDA device, or the CPU (host batches).
    pub device: Device,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Window plan (block reads + batches composed in memory with reuse and rules). With duration
    /// bucket edges and no rule, batches are Homogeneous over the buckets.
    pub plan_window: Option<forebay_runtime::window_io::WindowSpec>,
    /// Expected uses per epoch of each row (0 = excluded); None: every row once.
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// Host decoded pool (bytes; 0: off): a row's decoded, resampled samples kept so its further
    /// uses (window-plan reuse, oversampling, epochs that fit) skip the decode; the window is still
    /// drawn per use. Placement is FIFO by bytes in step order (forebay_runtime::decoded_pool), sized from the
    /// manifest `duration` (max_seconds without it), so hits are a pure function of the plan.
    pub decoded_pool_bytes: usize,
    /// Budget batching (needs a `duration` column): batches of up to `batch` clips whose costs sum
    /// to at most the budget, from one duration bucket each (with bucket edges). None: `batch` clips.
    pub budget: Option<AudioBudget>,
    /// Dataset columns delivered with every batch (`Pipeline.fields`), gathered by the batch's rows.
    pub fields: Vec<forebay_runtime::device::FieldColumn>,
    /// What a failed clip becomes (see [`forebay_source::example`]): replaced, whole, by another clip of its batch,
    /// or reported to a join (`Policy::Report`).
    pub failures: forebay_source::example::Policy,
    /// Where failed samples are recorded.
    pub failure_log: forebay_runtime::failures::FailureLog,
}

/// Lhotse DynamicBucketingSampler-style batch budget, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBudget {
    /// Most seconds per batch (max_duration).
    pub seconds: f64,
    /// Per-bucket seconds (one per bucket; empty: `seconds` for all).
    pub bucket_seconds: Vec<f64>,
    /// Lhotse quadratic_duration: a clip of d seconds costs d + d^2 / q (attention's quadratic cost).
    pub quadratic: Option<f64>,
    /// Emit each epoch's leftover queues as partial batches instead of carrying them.
    pub flush_epochs: bool,
    /// Budget the padded batch (clips x the longest, Lhotse) rather than the summed seconds.
    pub padded: bool,
}

impl AudioBudget {
    /// The budget's cost rule (seconds; padded or packed; a clip longer than the budget is a batch of its own).
    pub fn rule(&self) -> std::result::Result<forebay_plan::CostRule, String> {
        use forebay_plan::{CostRule, Fill, Oversized, Quantity};
        let fill = if self.padded {
            Fill::Padded
        } else {
            Fill::Packed
        };
        CostRule::new(Quantity::Seconds, self.seconds, fill, Oversized::Alone)?
            .with_bucket_limits(self.bucket_seconds.clone())?
            .with_quadratic(self.quadratic)
    }
}

/// A pooled row: its resampled planes [C, total] and total samples per channel.
type Planes = (Vec<f32>, usize);

/// Host pool bytes a row's planes take (from the manifest duration; max_seconds when unknown).
fn pooled_bytes(cfg: &AudioConfig, duration: f64) -> u64 {
    let max = (cfg.max_seconds * cfg.rate as f64).ceil() as u64;
    let n = if duration.is_finite() && duration > 0.0 {
        ((duration * cfg.rate as f64).round() as u64).min(max)
    } else {
        max
    };
    n.max(1) * cfg.channels as u64 * 4
}

/// The rows a rank's steps use from `start`, each with its pooled bytes, in placement order: the
/// use stream its host pool reads ahead (empty with the pool off).
#[allow(clippy::too_many_arguments)]
fn pool_uses(
    cfg: &AudioConfig,
    durations: &[f64],
    window: Option<Arc<forebay_plan::WindowPlan>>,
    plan: Arc<Plan<Box<dyn forebay_plan::Units>>>,
    bucketed: bool,
    budget: Option<Arc<forebay_plan::BatchBudget>>,
    rank: forebay_runtime::Rank,
    start: u64,
) -> forebay_runtime::decoded_pool::UseStream<u64> {
    if cfg.decoded_pool_bytes == 0 {
        return Box::new(std::iter::empty());
    }
    let sizes: Arc<Vec<u64>> = Arc::new(durations.iter().map(|&d| pooled_bytes(cfg, d)).collect());
    let size = move |r: u64| sizes.get(r as usize).copied().unwrap_or(1);
    match window {
        Some(wp) => Box::new((start..).map(move |s| {
            let b = wp.rank_batch(s, rank.size, rank.rank);
            b.uses.iter().map(|x| (x.unit, size(x.unit))).collect()
        })),
        None => Box::new(
            step_items(plan, bucketed, budget, rank, start)
                .map(move |(_, items, _)| items.iter().map(|&(r, _, _)| (r, size(r))).collect()),
        ),
    }
}

impl AudioConfig {
    pub fn new(uri: impl Into<String>, batch: usize) -> Self {
        AudioConfig {
            draws: Default::default(),
            fields: Vec::new(),
            failures: Default::default(),
            failure_log: Default::default(),
            uri: uri.into(),
            endpoint: None,
            region: "us-east-1".into(),
            blob: "audio".into(),
            batch,
            seed: 0,
            start_step: 0,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            rate: 16000,
            channels: 1,
            max_seconds: 30.0,
            window: None,
            bucket_edges: Vec::new(),
            threads: 6,
            lookahead: 4,
            device: Device::Cuda(0),
            max_batches_out: 4,
            io_limit: 32,
            plan_window: None,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            tuning: Default::default(),
            decoded_pool_bytes: 0,
            budget: None,
        }
    }
}

pub struct AudioBatch {
    pub step: u64,
    /// float32 [B, C, T] (C = channels; T = samples).
    pub audio: BatchTensor,
    /// Valid samples per clip (the rest of its row is zero).
    pub lengths: Vec<u32>,
    /// Where each clip starts in its row, in samples at the lane's rate: the plan's span start
    /// ([`forebay_plan::augment::span_start`]), else 0.
    pub starts: Vec<u64>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub bucket: u32,
    /// Real clips that failed to read or decode, each replaced, whole, by another clip of the batch (or, in a step
    /// that lost every real clip under `OnFailure::ReplaceOrZero`, delivered as zeros of length 0).
    pub failures: usize,
    /// Failed real clips replaced, as (slot, source slot) pairs.
    pub replaced: Vec<(usize, usize)>,
    /// The epoch of each item (its position's).
    pub epochs: Vec<u32>,
    /// This rank's real items in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
    /// The batch's dataset fields (`Pipeline.fields`): one tensor of its items' values per column.
    pub fields: Vec<(String, BatchTensor)>,
    /// Failed clips delivered zeroed, with their planned identity (slots; see [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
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
    /// Clips served from the decoded pool (no decode).
    pub pool_hits: std::sync::atomic::AtomicU64,
}

struct Batch {
    step: u64,
    /// This rank's real items: all of them, or 0 for a budgeted epoch's last step that has no batch left for this
    /// rank (forebay_plan::BudgetBatch::filler: the items repeat another rank's, to be cut).
    real: u64,
    bucket: u32,
    rows: Vec<u64>,
    positions: Vec<u64>,
    staging: Arc<PinnedRegion>,
    /// Per slot: its planes' start in staging (floats) and the samples per channel it may hold
    /// (packed by the clips' planned lengths: a budget batch's staging is its budget, not B x
    /// max_seconds).
    offs: Vec<usize>,
    caps: Vec<usize>,
    lengths: Mutex<Vec<u32>>,
    /// Per slot: its use's draw key and its row's manifest duration (NaN unknown), for the span start.
    draws: Vec<u64>,
    durations: Vec<f64>,
    starts: Mutex<Vec<u64>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    /// Slots whose clip failed to read or decode.
    failed: Mutex<Vec<bool>>,
    /// The first error of the step's reads (named when the step loses every clip).
    log: forebay_runtime::failures::FailureLog,
    budget: Mutex<Option<tokio::sync::OwnedSemaphorePermit>>,
}

struct Job {
    batch: Arc<Batch>,
    slot: usize,
    file: std::result::Result<Buf, Why>,
    pool: forebay_runtime::decoded_pool::HostUse<Planes>,
}

/// Decode, downmix and resample a file into `planes` ([C, total]); total samples per channel.
fn decode_planes(
    file: &[u8],
    shape: Shape,
    planes: &mut Vec<f32>,
) -> std::result::Result<usize, Why> {
    let a = forebay_codec::audio::decode_file(file).map_err(Why::decode)?;
    let total = clip_samples(&a, shape);
    planes.resize(shape.channels as usize * total, 0.0f32);
    forebay_codec::audio::resample_into(&a, shape.rate, shape.channels, planes);
    Ok(total)
}

/// The samples per channel of decoded clip `a` at the lane's rate, cut to `max_samples`.
fn clip_samples(a: &forebay_codec::audio::Audio, shape: Shape) -> usize {
    let frames = a.frames() as f64 * shape.rate as f64 / a.sample_rate.max(1) as f64;
    (frames.round() as usize).min(shape.max_samples)
}

#[derive(Clone, Copy)]
struct Shape {
    rate: u32,
    channels: u32,
    window: Option<usize>,
    /// Clips are cut to this many samples (max_seconds).
    max_samples: usize,
}

fn decode_worker(
    jobs: Arc<Mutex<Receiver<Job>>>,
    done: SyncSender<Arc<Batch>>,
    shape: Shape,
    stats: Arc<AudioStats>,
) {
    let mut planes = Vec::new();
    // A clip longer than its slot, which holds what its row's `duration` says, up to `max_seconds`.
    let note_cut = |b: &Batch, slot: usize, total: usize| {
        let cap = b.caps[slot];
        if total > cap && cap < shape.max_samples {
            let rate = shape.rate as f64;
            b.log.warn(|| {
                format!(
                    "the audio of row {} is {:.2} s long, and its `duration` column says about {:.2} s: such clips are \
                     cut to their `duration`. Correct the column, or leave it out",
                    b.rows[slot],
                    total as f64 / rate,
                    (cap as f64 - rate / 10.0) / 1.02 / rate,
                )
            });
        }
    };
    loop {
        let mut job = match jobs.lock().unwrap().recv() {
            Ok(j) => j,
            Err(_) => return,
        };
        let pool = std::mem::replace(&mut job.pool, forebay_runtime::decoded_pool::HostUse::Miss);
        let b = &job.batch;
        let t0 = std::time::Instant::now();
        let _s = forebay_core::trace::span(c"audio.decode");
        let n = forebay_core::caught(|| {
            use forebay_runtime::decoded_pool::HostUse;
            let hold: Option<Arc<Planes>>;
            // A hit whose fill failed (its read, say) decodes its own read, as a miss: the pool
            // never changes which clips fail.
            let pool = match pool {
                HostUse::Hit(c) => match c.wait() {
                    Some(p) => Ok(p),
                    None => Err(HostUse::Miss),
                },
                other => Err(other),
            };
            let (src, total): (&[f32], usize) = match pool {
                Ok(p) => {
                    hold = Some(p);
                    stats.pool_hits.fetch_add(1, Relaxed);
                    let p = hold.as_ref().unwrap();
                    (&p.0[..], p.1)
                }
                Err(HostUse::Hit(_)) => unreachable!("hits are resolved above"),
                Err(HostUse::Fill(f)) => {
                    let file = job.file.as_ref().map_err(Clone::clone)?;
                    stats.bytes.fetch_add(file.len() as u64, Relaxed);
                    let mut v = Vec::new();
                    let t = decode_planes(file, shape, &mut v)?;
                    let p = Arc::new((v, t));
                    f.put(p.clone());
                    hold = Some(p);
                    let p = hold.as_ref().unwrap();
                    (&p.0[..], p.1)
                }
                Err(HostUse::Miss) => {
                    let file = job.file.as_ref().map_err(Clone::clone)?;
                    stats.bytes.fetch_add(file.len() as u64, Relaxed);
                    let a = forebay_codec::audio::decode_file(file).map_err(Why::decode)?;
                    let total = clip_samples(&a, shape);
                    if !matches!(shape.window, Some(w) if total > w) {
                        note_cut(b, job.slot, total);
                        // No window to draw: the clip is resampled straight into its slot, cut to it.
                        let (ch, cap) = (shape.channels as usize, b.caps[job.slot]);
                        let len = total.min(cap);
                        // SAFETY: as for the copy below: slot `job.slot` owns its C planes of caps[slot] floats
                        // from offs[slot] in the staging region, and only this job writes them.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (b.staging.as_ptr() as *mut f32).add(b.offs[job.slot]),
                                ch * cap,
                            )
                        };
                        forebay_codec::audio::resample_planes(
                            &a,
                            shape.rate,
                            shape.channels,
                            len,
                            cap,
                            dst,
                        );
                        return Ok((len, 0));
                    }
                    planes.resize(shape.channels as usize * total, 0.0f32);
                    forebay_codec::audio::resample_into(
                        &a,
                        shape.rate,
                        shape.channels,
                        &mut planes,
                    );
                    (&planes[..], total)
                }
            };
            let ch = shape.channels as usize;
            // The clip's samples: a random window, or its start (cut to the slot).
            let (start, len) = match shape.window {
                Some(w) if total > w => {
                    let rate = shape.rate as f64;
                    let known = b.durations[job.slot];
                    let duration = if known.is_finite() { known } else { total as f64 / rate };
                    let planned = forebay_plan::augment::span_start(
                        b.draws[job.slot],
                        duration,
                        w as f64 / rate,
                    );
                    let s = (planned * rate).round() as usize;
                    if s > total - w {
                        b.log.warn(|| {
                            format!(
                                "the audio of row {} is {:.2} s long, and its `duration` column says {:.2} s: its span \
                                 starts {:.2} s earlier than planned. Correct the column",
                                b.rows[job.slot],
                                total as f64 / rate,
                                known,
                                (s - (total - w)) as f64 / rate
                            )
                        });
                    }
                    (s.min(total - w), w)
                }
                _ => {
                    note_cut(b, job.slot, total);
                    (0, total.min(b.caps[job.slot]))
                }
            };
            for c in 0..ch {
                // SAFETY: slot `job.slot` owns its C planes of caps[slot] floats from offs[slot] in
                // the staging region (checked to fit when the batch was laid out); only this job
                // writes them.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (b.staging.as_ptr() as *mut f32)
                            .add(b.offs[job.slot] + c * b.caps[job.slot]),
                        len,
                    )
                };
                dst.copy_from_slice(&src[c * total + start..c * total + start + len]);
            }
            Ok((len, start))
        })
        .unwrap_or_else(|m| Err(Why::decode(m)));
        match n {
            Ok((n, start)) => {
                b.lengths.lock().unwrap()[job.slot] = n as u32;
                b.starts.lock().unwrap()[job.slot] = start as u64;
                stats.clips.fetch_add(1, Relaxed);
            }
            Err(why) => {
                if (job.slot as u64) < b.real {
                    b.log.record(b.step, b.rows[job.slot], why);
                }
                b.fails.fetch_add(1, Relaxed);
                b.failed.lock().unwrap()[job.slot] = true;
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
    /// The run of the join's shared groups ([`forebay_source::Feed::generation`]; 0 outside a join): its joined
    /// parts' keys.
    generation: u64,
    cfg: AudioConfig,
    stats: Arc<AudioStats>,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    /// The lane's CUDA state (None on Device::Cpu: no context is ever created).
    cuda: Option<AudioCuda>,
    /// Device::Cpu: the host [B, C, T] output buffers (back from the consumer's HostTensors).
    host_out: Option<HostFree>,
    /// The consumer in next_batch (the output buffers grow when it holds them all).
    waiting: Waiting,
    done_rx: Receiver<Arc<Batch>>,
    free_tx: SyncSender<Arc<PinnedRegion>>,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    len: u64,
    slot_samples: usize,
    /// Bytes of each pooled device batch.
    pool_bytes: usize,
    fatal: Arc<Mutex<Option<String>>>,
    /// Each batch's epochs and real items.
    epochs: forebay_runtime::BatchEpochs<Box<dyn forebay_plan::Units>>,
}

/// An audio lane's CUDA state: context, lane stream, output pool, uploads in flight.
struct AudioCuda {
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    pool: BufferPool,
    inflight: VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
    /// The batches' fields on the GPU.
    uploads: forebay_runtime::device::Uploads,
}

const BUDGET_UNIT: u64 = 64 << 10;

/// What an audio pipeline reads: per row, (object index, offset, length) of its audio blob; the
/// manifest `duration` (seconds; NaN without the column, or when not loaded); the plan.
struct AudioModel {
    /// Window plan (cfg.plan_window) and each row's duration bucket (0 without buckets).
    window: Option<Arc<forebay_plan::WindowPlan>>,
    buckets: Arc<Vec<u32>>,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<forebay_runtime::rows::Locs>,
    durations: Vec<f64>,
    plan: Arc<Plan<Box<dyn forebay_plan::Units>>>,
    bucketed: bool,
    n: u64,
    budget: Option<Arc<forebay_plan::BatchBudget>>,
}

/// Open the audio source: its dataset and model. `durations`: load the `duration` column (always
/// for buckets).
fn open_audio(
    cfg: &AudioConfig,
    rt: &tokio::runtime::Runtime,
    durations: bool,
) -> Result<(Dataset, AudioModel)> {
    let ds = Dataset::open(&cfg.uri, cfg.endpoint.as_deref(), &cfg.region, None, rt)?;
    let m = forebay_runtime::rows::open_manifest(&ds.manifest)?;
    let bl = m
        .blob(&cfg.blob)
        .ok_or_else(|| Error::Other(format!("manifest has no `{}` blob column", cfg.blob)))?;
    let objects: Vec<Arc<str>> = m.objects_at(&cfg.uri);
    let n = m.len();
    let bucketed = !cfg.bucket_edges.is_empty();
    let has_duration = n > 0 && m.value(0, "duration").is_some();
    if bucketed && !has_duration {
        return Err(Error::Other(
            "duration buckets need a `duration` column".into(),
        ));
    }
    if cfg.budget.is_some() && !has_duration {
        return Err(Error::Other(
            "budget batching needs a `duration` column".into(),
        ));
    }
    if cfg.budget.is_some() && cfg.plan_window.is_some() {
        return Err(Error::Other(
            "budget batching with window plans is not supported".into(),
        ));
    }
    let durations = durations || cfg.budget.is_some();
    let mut durs = Vec::new();
    // (durations, when buckets or budgets need them, are a pass over every row; locations are read per row)
    for row in (0..n).filter(|_| (durations || bucketed) && has_duration) {
        {
            use arrow::array::{Array, AsArray};
            use arrow::datatypes::{DataType, Float64Type};
            let d = m.value(row, "duration").unwrap();
            // Seconds as any numeric column (int durations included); a null or non-numeric one is an error.
            let d = if d.data_type() == &DataType::Float64 {
                d
            } else if d.data_type().is_numeric() {
                arrow::compute::cast(&d, &DataType::Float64)
                    .map_err(|e| Error::Other(e.to_string()))?
            } else {
                return Err(Error::Other(format!(
                    "the `duration` column must be numeric seconds (it is {})",
                    d.data_type()
                )));
            };
            let d = d.as_primitive::<Float64Type>();
            if d.is_null(0) {
                return Err(Error::Other(format!("row {row}: `duration` is null")));
            }
            durs.push(d.value(0));
        }
    }
    let locs = Arc::new(forebay_runtime::rows::Locs::of(Arc::new(m), vec![bl]));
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
            if bucketed && spec.rule == forebay_runtime::window_io::RuleSpec::None {
                spec.rule =
                    forebay_runtime::window_io::RuleSpec::Homogeneous(forebay_plan::Policy::Carry);
                spec.groups = Some(buckets.clone());
            }
            let lens: Vec<u64> = (0..n).map(|r| locs.at(r, 0).2 as u64).collect();
            Some(Arc::new(
                forebay_runtime::window_io::build_plan(
                    cfg.seed,
                    cfg.batch as u64 * cfg.rank.size,
                    &spec,
                    &lens,
                    repeats_of(cfg, n)?,
                    || buckets.clone(),
                )?
                .with_last(cfg.last),
            ))
        }
    };
    let budget = match &cfg.budget {
        Some(b) => {
            let rule = b
                .rule()
                .map_err(|e| Error::Other(format!("audio budget: {e}")))?;
            // (a clip longer than max_seconds is cut to it; the quadratic term counts its stored length)
            let cost: Vec<f64> = durs
                .iter()
                .map(|&d| rule.cost_capped(d, cfg.max_seconds))
                .collect();
            Some(Arc::new(forebay_plan::BatchBudget {
                rule,
                max_items: cfg.batch,
                cost: Arc::new(cost),
                flush_epochs: b.flush_epochs,
            }))
        }
        None => None,
    };
    if durs.is_empty() {
        durs = vec![f64::NAN; n as usize];
    }
    Ok((
        ds,
        AudioModel {
            objects: Arc::new(objects),
            locs,
            durations: durs,
            plan,
            bucketed,
            n,
            window,
            buckets,
            budget,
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
        draws: cfg.draws,
    };
    let units: Box<dyn forebay_plan::Units> = if cfg.bucket_edges.is_empty() {
        Box::new(PerSample(n))
    } else {
        Box::new(BySample::new(
            PerSample(n),
            forebay_plan::buckets_by_edges(durations, &cfg.bucket_edges),
        ))
    };
    Ok(Arc::new(
        Plan::new(units, repeats_of(cfg, n)?, pcfg)
            .with_last(cfg.last)
            .with_order(cfg.order.clone())
            .with_groups(cfg.mixture.clone()),
    ))
}

/// The steps the lane reads: (step, (row, stream position, bucket) per item, real items).
type Steps = Box<dyn Iterator<Item = (u64, Vec<(u64, u64, u32)>, u64)> + Send>;

/// The plan of a joined lane's rows: the rows plan every rows engine of a join builds from the same options.
fn row_plan(cfg: &AudioConfig, n: u64) -> Result<Plan<PerSample>> {
    Ok(Plan::new(
        PerSample(n),
        repeats_of(cfg, n)?,
        PlanConfig {
            seed: cfg.seed,
            global_batch: cfg.batch as u64 * cfg.rank.size,
            shuffle: cfg.shuffle,
            sampler: Sampler::Whole,
            aug_epoch_offset: 0,
            draws: cfg.draws,
        },
    )
    .with_last(cfg.last)
    .with_order(cfg.order.clone())
    .with_groups(cfg.mixture.clone()))
}

/// The steps of a join's shared row groups (a feed error is recorded in `failed` and ends the steps).
fn joined_steps(
    mut tap: forebay_source::Tap<
        forebay_runtime::group::PlanFeed<forebay_runtime::group::RowGroups>,
    >,
    failed: Arc<Mutex<Option<String>>>,
) -> Steps {
    use forebay_source::Feed as _;
    Box::new(std::iter::from_fn(move || match tap.take_group() {
        Ok(g) => Some((
            g.step,
            g.selection
                .uses
                .iter()
                .map(|u| (u.row, u.position, 0))
                .collect(),
            g.valid_prefix as u64,
        )),
        Err(e) => {
            failed
                .lock()
                .unwrap()
                .get_or_insert_with(|| format!("audio join: {e}"));
            None
        }
    }))
}

/// The rank's steps from `start`: each step's (row, stream position, bucket) per item. Bucketed:
/// every batch one duration bucket, scanned in stream order.
fn step_items(
    plan: Arc<Plan<Box<dyn forebay_plan::Units>>>,
    bucketed: bool,
    budget: Option<Arc<forebay_plan::BatchBudget>>,
    rank: forebay_runtime::Rank,
    start: u64,
) -> impl Iterator<Item = (u64, Vec<(u64, u64, u32)>, u64)> + Send + 'static {
    let mut bcur = budget
        .as_ref()
        .map(|b| plan.budget_cursor_at(start, b, rank.size));
    let mut cursor = (bucketed && budget.is_none()).then(|| plan.bucket_cursor_at(start, 4));
    (start..).map(move |s| {
        if let (Some(cur), Some(bg)) = (&mut bcur, &budget) {
            let (bb, items) = plan.rank_budget_batch(cur, bg, rank.size, rank.rank);
            let real = if bb.filler { 0 } else { items.len() as u64 };
            return (
                s,
                items
                    .iter()
                    .map(|it| (it.unit, it.position, bb.bucket))
                    .collect(),
                real,
            );
        }
        let items: Vec<(u64, u64, u32)> = match &mut cursor {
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
        let real = items.len() as u64;
        (s, items, real)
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
    /// Served from the decoded pool (cfg.decoded_pool_bytes): no decode.
    pub pool_hit: Vec<bool>,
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
    /// Decoded-pool hits, and the seconds of audio the step decodes (whole files of the misses:
    /// the lane decodes a file whole before cutting its window).
    pub pool_hits: Vec<u32>,
    pub decoded_seconds: Vec<f64>,
}

/// What an audio lane will read, step by step, without reading or a GPU.
/// The audio lane's host and device sizes, from its configuration and the manifest.
struct Sizes {
    /// The read arena.
    arena: usize,
    /// Staging regions and their size.
    regions: usize,
    staging_bytes: usize,
    /// One output batch [B, C, T].
    pool_bytes: usize,
}

/// Host batches on the CPU: the device pool's count, plus the batches the consumer may hold as
/// HostTensors.
fn host_outputs(cfg: &AudioConfig) -> usize {
    2 * cfg.max_batches_out.max(1)
}

impl Sizes {
    /// `mean_bytes`: the mean row's bytes; `durations`: the rows' (empty when not loaded).
    fn of(cfg: &AudioConfig, mean_bytes: f64, durations: &[f64]) -> Sizes {
        const ARENA: usize = 256 << 20;
        // The read arena (resident: its pages are faulted in up front): twice the bytes of the
        // batches in flight (a budget batch holds budget / mean duration clips), 32 to 256 MiB.
        let arena = match (cfg.tuning.read_arena, &cfg.plan_window) {
            (Some(b), _) => b,
            (None, Some(w)) => forebay_runtime::window_io::arena_bytes(w, ARENA),
            (None, None) => {
                let known: Vec<f64> = durations
                    .iter()
                    .copied()
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .collect();
                let mean_s = known.iter().sum::<f64>() / (known.len().max(1) as f64);
                let clips = match &cfg.budget {
                    Some(b) if mean_s > 0.0 => (b.seconds / mean_s).ceil().min(cfg.batch as f64),
                    _ => cfg.batch as f64,
                };
                let in_flight = (cfg.lookahead + 2) as f64 * clips * mean_bytes;
                ((2.0 * in_flight) as usize).clamp(32 << 20, ARENA)
            }
        };
        // Staging per batch: each clip's C planes packed at its planned length (a slot cap: the
        // window, or the manifest duration + 2% + 0.1 s, at most max_seconds). A budget bounds a
        // batch's planned seconds, so its staging is the budget's (LibriSpeech, 200 s: 13 MB, not
        // 256 x 30 s = 491 MB); without one, batch x the largest slot.
        let ch = cfg.channels as usize;
        let rate = cfg.rate as f64;
        let max_samples = (cfg.max_seconds * rate).ceil() as usize;
        let slot_samples = cfg
            .window
            .map_or(max_samples, |w| (w * rate).round() as usize)
            .max(1);
        let margin = (rate / 10.0) as usize; // (0.1 s)
        let full = cfg.batch * ch * slot_samples;
        let budget_floats = cfg.budget.as_ref().map(|b| {
            let secs = b.bucket_seconds.iter().copied().fold(b.seconds, f64::max);
            // (a clip longer than the budget is a step alone)
            let secs = durations.iter().copied().fold(secs, f64::max);
            (((secs * rate * 1.02).ceil() as usize + cfg.batch * margin) * ch).min(full)
        });
        let staging_bytes = budget_floats.unwrap_or(full) * 4;
        // The device batch [B, C, T]: a padded budget bounds B x T as well.
        let pool_bytes = match &cfg.budget {
            Some(b) if b.padded && cfg.window.is_none() => staging_bytes,
            _ => full * 4,
        };
        Sizes {
            arena,
            regions: cfg.lookahead.max(1) + 2,
            staging_bytes,
            pool_bytes,
        }
    }

    fn footprint(&self, cfg: &AudioConfig) -> Vec<forebay_runtime::footprint::Use> {
        use forebay_runtime::footprint::{Place, Use, staging_place};
        let gpu = cfg.device != Device::Cpu;
        let mut v = vec![
            Use::new(
                "read arena",
                Place::Host,
                self.arena as u64,
                true,
                "io.read_arena_mb",
            ),
            Use::new(
                "staging regions",
                staging_place(gpu),
                (self.regions * self.staging_bytes) as u64,
                true,
                "loader.lookahead",
            ),
        ];
        v.push(if gpu {
            Use::new(
                "output batches",
                Place::Gpu,
                (self.pool_bytes * cfg.max_batches_out) as u64,
                false,
                "loader.max_batches_out",
            )
        } else {
            Use::new(
                "output batches",
                Place::Host,
                (self.pool_bytes * host_outputs(cfg)) as u64,
                true,
                "loader.max_batches_out",
            )
        });
        if cfg.decoded_pool_bytes > 0 {
            v.push(Use::new(
                "decoded pool",
                Place::Host,
                cfg.decoded_pool_bytes as u64,
                false,
                "pools.decoded_pool_mb",
            ));
        }
        v
    }
}

pub struct AudioPlanner {
    cfg: AudioConfig,
    model: AudioModel,
    /// First step of each epoch walked so far (buckets and budgets: see epoch_first_step).
    epoch_starts: std::sync::Mutex<Vec<u64>>,
    /// A budget plan's scan, at the start of the step after the last one [`AudioPlanner::valid`] looked at: in-order
    /// calls (a view's steps) each scan one step, not the plan from its start.
    budget_cursor: std::sync::Mutex<Option<(u64, forebay_plan::BucketCursor)>>,
    /// The coalescing gap of the lane's reads.
    gap: u64,
}

impl AudioPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: this lane makes its batches its own way (window plans, buckets, budgets).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        let m = &self.model;
        if m.window.is_some() || m.bucketed || m.budget.is_some() {
            return None;
        }
        forebay_runtime::row_positions(&m.plan, row, epochs)
    }

    /// What the lane holds while it runs (see forebay_runtime::footprint).
    pub fn footprint(&self) -> Vec<forebay_runtime::footprint::Use> {
        let m = &self.model;
        Sizes::of(&self.cfg, m.locs.mean_len(0), &m.durations).footprint(&self.cfg)
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step). Duration buckets and budgets
    /// pack each batch from the clips ahead, so their epochs hold as many steps as the batches
    /// emitted: those are walked (from the last epoch start known), not counted from the plan.
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        let m = &self.model;
        if m.window.is_some() || !(m.bucketed || m.budget.is_some()) {
            return forebay_runtime::epoch_first_step(
                m.window.as_deref(),
                |e| m.plan.epoch_first_step(e),
                e,
            );
        }
        let mut starts = self.epoch_starts.lock().unwrap();
        while starts.len() <= e as usize {
            let (k, s0) = (starts.len() as u32 - 1, *starts.last().expect("epoch 0"));
            // The epoch of a step is its first item's (rank 0's slice: every rank's step starts
            // together). A step past MAX_STEPS of an epoch that never ends stops the walk.
            const MAX_STEPS: u64 = 1 << 32;
            let rank0 = forebay_runtime::Rank {
                size: self.cfg.rank.size,
                rank: 0,
            };
            let next = step_items(m.plan.clone(), m.bucketed, m.budget.clone(), rank0, s0)
                .take_while(|(s, _, _)| s - s0 < MAX_STEPS)
                .find(|(_, items, _)| {
                    items
                        .first()
                        .is_some_and(|&(_, p, _)| m.plan.epoch_of(p) > k)
                })
                .map_or(u64::MAX, |(s, _, _)| s);
            starts.push(next);
        }
        starts[e as usize]
    }

    /// The samples epoch `e` delivers over every rank: a budget plan's real items in the epoch's steps (filler
    /// batches left out), else the plan's (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        let m = &self.model;
        if m.window.is_some() || m.budget.is_none() {
            return forebay_runtime::epoch_samples(
                m.window.as_deref(),
                |e| m.plan.epoch_samples(e),
                e,
            );
        }
        let (a, b) = (self.epoch_first_step(e), self.epoch_first_step(e + 1));
        (0..self.cfg.rank.size)
            .map(|rank| {
                let r = forebay_runtime::Rank {
                    size: self.cfg.rank.size,
                    rank,
                };
                step_items(m.plan.clone(), m.bucketed, m.budget.clone(), r, a)
                    .take((b - a) as usize)
                    .map(|(_, _, real)| real)
                    .sum::<u64>()
            })
            .sum()
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items). A budget plan: the rank's batch, or 0
    /// for a filler batch (the epoch ran out of batches before this rank's), as the lane delivers it.
    pub fn valid(&self, s: u64) -> u64 {
        if let (None, Some(bg)) = (&self.model.window, &self.model.budget) {
            let plan = &self.model.plan;
            let rank = self.cfg.rank;
            let mut held = self.budget_cursor.lock().unwrap();
            let mut cur = match held.take() {
                Some((at, cur)) if at <= s => {
                    let mut cur = cur;
                    for _ in at..s {
                        plan.rank_budget_batch(&mut cur, bg, rank.size, 0);
                    }
                    cur
                }
                _ => plan.budget_cursor_at(s, bg, rank.size),
            };
            let (bb, items) = plan.rank_budget_batch(&mut cur, bg, rank.size, rank.rank);
            *held = Some((s + 1, cur));
            return if bb.filler { 0 } else { items.len() as u64 };
        }
        forebay_runtime::valid_items(
            self.model.window.as_deref(),
            |s, d, r| self.model.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see forebay_runtime::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.model.plan;
        forebay_runtime::epochs_of(
            self.model.window.as_deref(),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    pub fn new(cfg: AudioConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (ds, model) = open_audio(&cfg, &rt, true)?;
        Ok(AudioPlanner {
            gap: cfg.tuning.gap(&*ds.transport),
            cfg,
            model,
            epoch_starts: std::sync::Mutex::new(vec![0]),
            budget_cursor: std::sync::Mutex::new(None),
        })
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
        wp: &Arc<forebay_plan::WindowPlan>,
        start: Option<u64>,
        steps: u64,
    ) -> (AudioSampleTable, AudioStepTable) {
        let (m, cfg) = (&self.model, &self.cfg);
        let io = IoConfig::default();
        let s0 = start.unwrap_or(cfg.start_step);
        let g = cfg.batch as u64 * cfg.rank.size;
        let (mut st, mut tt) = (AudioSampleTable::default(), AudioStepTable::default());
        let mut seen: std::collections::BTreeSet<(u32, u32)> = Default::default();
        let uses = pool_uses(
            cfg,
            &m.durations,
            Some(wp.clone()),
            m.plan.clone(),
            m.bucketed,
            m.budget.clone(),
            cfg.rank,
            s0,
        );
        let mut pl = forebay_runtime::decoded_pool::HostPlacement::<u64, ()>::new(
            cfg.decoded_pool_bytes as u64,
            Some(uses),
        );
        let read = |u: u64| {
            let (o, off, len) = m.locs.at(u, 0);
            Read::new(m.objects[o as usize].clone(), off..off + len as u64)
        };
        for s in s0..s0 + steps {
            let b = wp.rank_batch(s, cfg.rank.size, cfg.rank.rank);
            let pos0 = s * g + cfg.rank.rank * cfg.batch as u64;
            let mut secs = Vec::with_capacity(b.uses.len());
            let mut bytes = 0u64;
            let (mut hits, mut dsec) = (0u32, 0f64);
            for (i, x) in b.uses.iter().enumerate() {
                let d = m.durations[x.unit as usize];
                let hit = pl.place_planned(x.unit, pooled_bytes(cfg, d));
                st.pool_hit.push(hit);
                hits += hit as u32;
                if !hit {
                    dsec += if d.is_finite() {
                        d.min(cfg.max_seconds)
                    } else {
                        0.0
                    };
                }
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
                let len = m.locs.at(x.unit, 0).2 as u64;
                st.bytes.push(len);
                bytes += len;
            }
            let (mut gets, mut fetched) = (0f64, 0f64);
            if seen.insert((b.epoch, b.window)) {
                let mut reqs = Vec::new();
                for (blk, _) in wp.window_reads(b.epoch, b.window) {
                    reqs.extend(wp.read_units(blk as usize).map(read));
                }
                for (gr, _) in forebay_io::coalesce(&reqs, self.gap, io.max_coalesced) {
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
            tt.pool_hits.push(hits);
            tt.decoded_seconds.push(dsec);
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
        let uses = pool_uses(
            cfg,
            &m.durations,
            None,
            plan.clone(),
            m.bucketed,
            m.budget.clone(),
            cfg.rank,
            s0,
        );
        let mut pl = forebay_runtime::decoded_pool::HostPlacement::<u64, ()>::new(
            cfg.decoded_pool_bytes as u64,
            Some(uses),
        );
        for (s, items, _) in step_items(plan.clone(), m.bucketed, m.budget.clone(), cfg.rank, s0)
            .take(steps as usize)
        {
            let reqs: Vec<Read> = items
                .iter()
                .map(|&(row, _, _)| {
                    let (o, off, len) = m.locs.at(row, 0);
                    Read::new(m.objects[o as usize].clone(), off..off + len as u64)
                })
                .collect();
            let mut secs = Vec::with_capacity(items.len());
            let (mut hits, mut dsec) = (0u32, 0f64);
            for (i, &(row, pos, bucket)) in items.iter().enumerate() {
                let d = m.durations[row as usize];
                let hit = pl.place_planned(row, pooled_bytes(cfg, d));
                st.pool_hit.push(hit);
                hits += hit as u32;
                if !hit {
                    dsec += if d.is_finite() {
                        d.min(cfg.max_seconds)
                    } else {
                        0.0
                    };
                }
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
            let groups = forebay_io::coalesce(&reqs, self.gap, io.max_coalesced);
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
            tt.pool_hits.push(hits);
            tt.decoded_seconds.push(dsec);
        }
        (st, tt)
    }
}

/// A device batch of `need` bytes fits the pooled buffers.
fn check_pool(need: usize, have: usize) -> Result<()> {
    if need > have {
        return Err(Error::Other(format!(
            "audio: a batch of {need} bytes exceeds the device buffers ({have}): its clips are longer \
             than their manifest durations"
        )));
    }
    Ok(())
}

impl AudioLane {
    pub fn new(cfg: AudioConfig) -> Result<Self> {
        Self::new_in(cfg, None)
    }

    /// A lane opened in a join (`join`): it takes its rows from the join's shared row groups and reports its failed
    /// clips ([`forebay_source::Reports`]; `cfg.failures` must be `Policy::Report`). A joined lane batches a fixed
    /// number of clips per step: no duration buckets, budgets or window plans.
    pub fn new_in(
        cfg: AudioConfig,
        join: Option<&dyn forebay_runtime::decode::Joining>,
    ) -> Result<Self> {
        if join.is_some() {
            if cfg.failures != forebay_source::example::Policy::Report {
                return Err(Error::Other(
                    "audio engine: an engine in a join reports its failures".into(),
                ));
            }
            if !cfg.bucket_edges.is_empty() || cfg.budget.is_some() || cfg.plan_window.is_some() {
                return Err(Error::Other(
                    "audio: beside other sources, audio batches a fixed number of clips per step (no duration \
                     buckets, budget or storage window)"
                        .into(),
                ));
            }
        }
        if let Some(w) = &cfg.plan_window {
            forebay_runtime::window_io::check_arena(w, cfg.tuning.read_arena)?;
        }
        if cfg.batch == 0 || cfg.rate == 0 || !(1..=2).contains(&cfg.channels) {
            return Err(Error::Other(
                "audio: batch > 0, rate > 0, channels 1 or 2".into(),
            ));
        }
        let rt = cfg.tuning.runtime(2)?;
        let cuda0 = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                let stream = ctx.new_stream()?;
                Some((ctx, stream))
            }
        };
        let ctx = cuda0.as_ref().map(|c| c.0.clone());
        let (ds, model) = open_audio(
            &cfg,
            &rt,
            !cfg.bucket_edges.is_empty() || cfg.decoded_pool_bytes > 0 || cfg.window.is_some(),
        )?;
        let AudioModel {
            objects,
            locs,
            plan,
            bucketed,
            n,
            window,
            buckets,
            durations,
            budget: batch_budget,
            ..
        } = model;
        let epochs = forebay_runtime::BatchEpochs {
            plan: plan.clone(),
            window: window.clone(),
            global_batch: cfg.batch as u64 * cfg.rank.size,
            rank: cfg.rank,
        };
        let pool_sizes: Vec<u64> = (0..n as usize)
            .map(|r| pooled_bytes(&cfg, durations.get(r).copied().unwrap_or(f64::NAN)))
            .collect();
        let uses = pool_uses(
            &cfg,
            &durations,
            window.clone(),
            plan.clone(),
            bucketed,
            batch_budget.clone(),
            cfg.rank,
            cfg.start_step,
        );
        let mut placement = forebay_runtime::decoded_pool::HostPlacement::<u64, Planes>::new(
            cfg.decoded_pool_bytes as u64,
            Some(uses),
        );
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sizes = Sizes::of(&cfg, locs.mean_len(0), &durations);
        let arena = sizes.arena;
        let sched = Scheduler::new(
            ds.transport.clone(),
            forebay_core::arena::Arena::heap(arena),
            io_cfg,
        );
        let budget_units = ((arena as u64 * 3 / 4) / BUDGET_UNIT).max(1) as u32;

        // Staging per batch: each clip's C planes packed at its planned length (a slot cap: the
        // window, or the manifest duration + 2% + 0.1 s, at most max_seconds). A budget bounds a
        // batch's planned seconds, so its staging is the budget's (LibriSpeech, 200 s: 13 MB, not
        // 256 x 30 s = 491 MB); without one, batch x the largest slot.
        let ch = cfg.channels as usize;
        let max_samples = (cfg.max_seconds * cfg.rate as f64).ceil() as usize;
        let slot_samples = cfg
            .window
            .map_or(max_samples, |w| (w * cfg.rate as f64).round() as usize)
            .max(1);
        let rate = cfg.rate as f64;
        let margin = (rate / 10.0) as usize; // (0.1 s)
        let caps: Arc<Vec<usize>> = Arc::new(
            (0..n as usize)
                .map(|r| match (cfg.window, durations.get(r).copied()) {
                    (Some(_), _) => slot_samples,
                    (None, Some(d)) if d.is_finite() && d > 0.0 => {
                        ((d * rate * 1.02).ceil() as usize + margin).min(max_samples)
                    }
                    _ => max_samples,
                })
                .collect(),
        );
        let (staging_bytes, pool_bytes, regions) =
            (sizes.staging_bytes, sizes.pool_bytes, sizes.regions);
        let staging_floats = staging_bytes / 4;
        let (free_tx, free_rx) = sync_channel::<Arc<PinnedRegion>>(regions);
        for _ in 0..regions {
            free_tx
                .send(Arc::new(PinnedRegion::new(ctx.as_ref(), staging_bytes)?))
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let waiting = Waiting::default();
        let cuda = cuda0.map(|(ctx, stream)| AudioCuda {
            pool: BufferPool::new(ctx.clone(), pool_bytes, cfg.max_batches_out, &waiting),
            ctx,
            stream,
            inflight: VecDeque::new(),
            uploads: Default::default(),
        });
        // On the CPU: the [B, C, T] batches the consumer may hold, as host buffers.
        let host_out = match cuda {
            // (The device pool's count, plus the batches the consumer may hold as HostTensors.)
            None => Some(HostFree::new(host_outputs(&cfg), pool_bytes, &waiting)),
            Some(_) => None,
        };

        let (job_tx, job_rx) = sync_channel::<Job>(cfg.batch * 2);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(regions);
        let stats = Arc::new(AudioStats::default());
        let shape = Shape {
            rate: cfg.rate,
            channels: cfg.channels,
            window: cfg.window.map(|_| slot_samples),
            max_samples,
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
        // (each clip's draw key, from which its span's start is drawn, and its row's duration)
        let epochs_io = forebay_runtime::BatchEpochs {
            plan: epochs.plan.clone(),
            window: epochs.window.clone(),
            global_batch: epochs.global_batch,
            rank: epochs.rank,
        };
        let (draws_mode, seed) = (cfg.draws, cfg.seed);
        let durations_io: Arc<Vec<f64>> = Arc::new(durations.clone());
        let caps2 = caps.clone();
        let (start, lookahead) = (cfg.start_step, cfg.lookahead.max(1));
        // The steps' rows: the plan's, or in a join the groups every engine of the join shares.
        let (steps, generation): (Steps, u64) = match join {
            Some(j) => {
                let groups = || {
                    let rows = forebay_runtime::group::RowGroups::new(
                        Arc::new(row_plan(&cfg, n)?),
                        None,
                        cfg.batch as u64,
                        rank,
                        cfg.seed,
                        cfg.draws,
                    );
                    Ok::<_, Error>(forebay_runtime::group::PlanFeed::new(rows, start))
                };
                let tap = j.tap(groups()?, groups()?)?;
                let generation = forebay_source::Feed::generation(&tap);
                (joined_steps(tap, fatal.clone()), generation)
            }
            None => (
                Box::new(step_items(
                    plan.clone(),
                    bucketed,
                    batch_budget.clone(),
                    rank,
                    start,
                )),
                0,
            ),
        };
        let cfg_batch = cfg.batch;
        // A remote dataset's disk cache, evicted by this plan's next uses (steps; window plans:
        // the window reader's).
        let disk = forebay_runtime::plan_cache::for_dataset(
            &cfg.tuning,
            &ds,
            sched.arena().clone(),
            rt.handle(),
        );
        let (wdisk, disk) = match window {
            Some(_) => (disk, None),
            None => (None, disk),
        };
        if let Some(dc) = &disk {
            let (p, bk, bg, lc, ob) = (
                plan.clone(),
                bucketed,
                batch_budget.clone(),
                locs.clone(),
                objects.clone(),
            );
            let from: forebay_runtime::plan_cache::ReadsFrom = Arc::new(move |s0| {
                let (lc, ob) = (lc.clone(), ob.clone());
                Box::new(step_items(p.clone(), bk, bg.clone(), rank, s0).map(
                    move |(_, items, _)| {
                        items
                            .iter()
                            .map(|&(row, _, _)| {
                                let (o, off, len) = lc.at(row, 0);
                                Read::new(ob[o as usize].clone(), off..off + len as u64)
                            })
                            .collect()
                    },
                ))
            });
            let steps = plan.epoch_len(0) / (cfg.batch as u64 * rank.size).max(1);
            // (fetched ahead from past the steps the lane reads at once)
            let plan = forebay_runtime::plan_cache::PlanNextUse::from_stream(from, steps);
            let lead = lookahead as u64 + 1;
            forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, steps);
        }
        let log = cfg.failure_log.clone();
        let io = rt.spawn(async move {
            // Stage 1 (sequential): plan each step (bucketed: scan in stream order) and reserve its
            // read bytes in step order; stage 2: the reads, `lookahead` batches at once.
            type Step = (
                u64,
                Vec<(u64, u64, u32)>,
                u64,
                Vec<std::result::Result<Buf, Why>>,
                Option<tokio::sync::OwnedSemaphorePermit>,
            );
            let reads: futures::stream::BoxStream<'static, Step> = if let Some(wp) = window {
                // Window plan: blocks read whole into the pool, uses composed by the plan.
                let (locs2, objects2) = (locs.clone(), objects.clone());
                let reads: forebay_runtime::window_io::UnitReads = Arc::new(move |u| {
                    let (o, off, len) = locs2.at(u, 0);
                    vec![Read::new(
                        objects2[o as usize].clone(),
                        off..off + len as u64,
                    )]
                });
                let reader =
                    forebay_runtime::window_io::WindowReader::new(sched2.clone(), wp.clone(), reads, wdisk);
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
                        let bufs = parts
                            .into_iter()
                            .map(|mut p| p.pop().expect("one read per clip").map_err(Why::from))
                            .collect();
                        let real = items.len() as u64;
                        Some(((s, items, real, bufs, None), (reader, s + 1)))
                    }
                })
                .boxed()
            } else {
                let sched3 = sched2.clone();
                let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
                let planned =
                    futures::stream::iter(steps)
                        .then(move |(s, items, real)| {
                            let (locs, objects, budget) =
                                (locs.clone(), objects.clone(), budget.clone());
                            // (past the planned steps: a read's next use is one after them)
                            if let Some(dc) = &disk {
                                dc.advance(s + 1);
                            }
                            async move {
                                let reqs: Vec<Read> = items
                                    .iter()
                                    .map(|&(row, _, _)| {
                                        let (o, off, len) = locs.at(row, 0);
                                        Read::new(
                                            objects[o as usize].clone(),
                                            off..off + len as u64,
                                        )
                                    })
                                    .collect();
                                let need: u64 = reqs.iter().map(|r| r.len() as u64).sum();
                                let units =
                                    (need.div_ceil(BUDGET_UNIT) as u32).clamp(1, budget_units);
                                let permit = budget.acquire_many_owned(units).await.ok();
                                (s, items, real, reqs, permit)
                            }
                        });
                let reads = planned
                    .map(move |(s, items, real, reqs, permit)| {
                        let sched = sched3.clone();
                        async move {
                            let got = sched.read_many(reqs).await;
                            let mut bufs: Vec<std::result::Result<Buf, Why>> =
                                got.into_iter().map(|b| b.map_err(Why::from)).collect();
                            // (test hook: forebay._forebay.inject_failures(io_rows=) fails the rows' reads)
                            for (b, &(row, _, _)) in bufs.iter_mut().zip(&items) {
                                if forebay_runtime::debug::injected(forebay_runtime::debug::Fault::Io, row) {
                                    *b = Err(Why::read("injected read failure"));
                                }
                            }
                            (s, items, real, bufs, permit)
                        }
                    })
                    .buffered(lookahead);
                reads.boxed()
            };
            futures::pin_mut!(reads);
            while let Some((s, items, real, bufs, permit)) = reads.next().await {
                let Ok(staging) = tokio::task::block_in_place(|| free_rx.recv()) else {
                    return;
                };
                let k = items.len();
                let rows: Vec<u64> = items.iter().map(|i| i.0).collect();
                let slot_caps: Vec<usize> = rows.iter().map(|&r| caps2[r as usize]).collect();
                let mut offs = Vec::with_capacity(k);
                let mut at = 0usize;
                for &c in &slot_caps {
                    offs.push(at);
                    at += c * ch;
                }
                if at > staging_floats {
                    *fatal_io.lock().unwrap() = Some(format!(
                        "step {s}: its clips' planned samples ({at}) exceed the staging ({staging_floats}): \
                         the budget does not bound this batch"
                    ));
                    return;
                }
                let positions: Vec<u64> = items.iter().map(|i| i.1).collect();
                let draws = rows
                    .iter()
                    .zip(epochs_io.epochs(&positions))
                    .zip(&positions)
                    .map(|((&r, e), &p)| forebay_plan::draw_key(draws_mode, seed, r, e, p))
                    .collect();
                let slot_durations =
                    rows.iter().map(|&r| durations_io.get(r as usize).copied().unwrap_or(f64::NAN)).collect();
                let b = Arc::new(Batch {
                    step: s,
                    real,
                    bucket: items.first().map_or(0, |i| i.2),
                    rows,
                    positions,
                    staging,
                    offs,
                    caps: slot_caps,
                    lengths: Mutex::new(vec![0; k]),
                    draws,
                    durations: slot_durations,
                    starts: Mutex::new(vec![0; k]),
                    left: AtomicUsize::new(k),
                    fails: AtomicUsize::new(0),
                    failed: Mutex::new(vec![false; k]),
                    log: log.clone(),
                    budget: Mutex::new(permit),
                });
                for (slot, buf) in bufs.into_iter().enumerate() {
                    let row = b.rows[slot];
                    let job = Job {
                        batch: b.clone(),
                        slot,
                        file: buf,
                        pool: placement.place(row, pool_sizes[row as usize]),
                    };
                    if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                        return;
                    }
                }
            }
        });
        let len = n / cfg.batch.max(1) as u64;
        log::debug!(
            "audio engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(AudioLane {
            generation,
            epochs,
            next: cfg.start_step,
            cfg,
            stats,
            rt,
            io,
            sched,
            cuda,
            host_out,
            waiting,
            done_rx,
            free_tx,
            pending: BTreeMap::new(),
            len,
            slot_samples,
            pool_bytes,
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
            ("pool_hits", s.pool_hits.load(Relaxed)),
            ("samples", s.samples.load(Relaxed)),
            ("padded", s.padded.load(Relaxed)),
            ("failed", s.failed.load(Relaxed)),
        ]
    }

    fn retire(&mut self) {
        let Some(cu) = self.cuda.as_mut() else {
            return;
        };
        while let Some((ev, _)) = cu.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, s) = cu.inflight.pop_front().unwrap();
            let _ = self.free_tx.send(s);
        }
    }

    /// The next batch in step order (blocks until its clips are decoded; GPU work is queued, not
    /// waited for: consumers wait on the tensor's ready event).
    pub fn next_batch(&mut self) -> Result<AudioBatch> {
        let _waiting = self.waiting.enter();
        if let Some(cu) = &self.cuda {
            cu.ctx.bind_to_thread()?;
        }
        let mut stalled = Wait::default();
        let wait = forebay_core::trace::span(c"audio.wait");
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
                    stalled.check(|| format!("audio step {}", self.next));
                    if let Some(e) = self.fatal.lock().unwrap().clone() {
                        return Err(Error::Read(e));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(match self.fatal.lock().unwrap().clone() {
                        Some(e) => Error::Read(e),
                        None => Error::Other("audio engine stopped".into()),
                    });
                }
            }
        };
        drop(wait);
        let _up = forebay_core::trace::span(c"audio.upload").arg("step", b.step);
        self.epochs.delivered(b.step);
        let valid = if self.cfg.budget.is_some() {
            b.real
        } else {
            self.epochs.valid(b.step)
        };
        // A failed clip is replaced, whole, by another clip of the batch (forebay_source::example): its samples are
        // copied from the substitute's staging, and its length, row, position, epoch and fields are the substitute's.
        let mut zeroed = Vec::new();
        let (failures, src) = {
            use forebay_source::example::{Resolution, failed_examples, settle};
            let failed = b.failed.lock().unwrap().clone();
            match settle(
                &failed,
                valid as usize,
                self.cfg.failures,
                "audio engine",
                b.step,
            ) {
                Ok(Resolution::Substituted(src)) => {
                    (failed_examples(&failed, valid as usize), Some(src))
                }
                Ok(Resolution::Zeroed) => {
                    // (a failed clip delivered zeroed: no samples, length 0)
                    let mut lengths = b.lengths.lock().unwrap();
                    let mut starts = b.starts.lock().unwrap();
                    for (i, &f) in failed.iter().enumerate() {
                        if f {
                            lengths[i] = 0;
                            starts[i] = 0;
                            zeroed.push(i);
                        }
                    }
                    (failed_examples(&failed, valid as usize), None)
                }
                Ok(_) => (failed_examples(&failed, valid as usize), None),
                Err(e) => {
                    // (no upload reads this staging: it goes back to the IO task)
                    let _ = self.free_tx.send(b.staging.clone());
                    return Err(e.into());
                }
            }
        };
        let src = src.as_deref();
        let from = |slot: usize| src.map_or(slot, |s| s[slot]);
        let lengths = forebay_source::example::gather(&b.lengths.lock().unwrap(), src);
        let starts = forebay_source::example::gather(&b.starts.lock().unwrap(), src);
        let rows_b = forebay_source::example::gather(&b.rows, src);
        let positions = forebay_source::example::gather(&b.positions, src);
        let replaced: Vec<(usize, usize)> = src.map_or_else(Vec::new, |s| {
            s.iter()
                .enumerate()
                .filter(|&(i, &j)| i != j && (i as u64) < valid)
                .map(|(i, &j)| (i, j))
                .collect()
        });
        let ch = self.cfg.channels as usize;
        let t = match self.cfg.window {
            Some(_) => self.slot_samples,
            None => lengths.iter().copied().max().unwrap_or(1).max(1) as usize,
        };
        let rows = lengths.len();
        check_pool(rows * ch * t * 4, self.pool_bytes)?;
        let total: u64 = lengths.iter().map(|&n| n as u64).sum();
        self.stats.samples.fetch_add(total, Relaxed);
        self.stats
            .padded
            .fetch_add((rows * t) as u64 - total, Relaxed);
        let shape = vec![rows as i64, ch as i64, t as i64];
        // (staging float offset, samples) of each (slot, channel) row of the [B, C, T] batch: a replaced slot's
        // samples are its substitute's.
        let src = |slot: usize, c: usize| {
            let j = from(slot);
            (b.offs[j] + c * b.caps[j], lengths[slot] as usize)
        };
        let (audio, fields) = match (&mut self.cuda, &self.host_out) {
            (Some(cu), _) => {
                let out = cu.pool.get(&cu.stream)?;
                let base = out.device_ptr(&cu.stream).0;
                // Zero the [B, C, T] batch, then each clip's samples into its rows (async from
                // pinned).
                // SAFETY: the pooled buffer holds pool_bytes >= rows * C * t floats (checked above).
                unsafe { sys::cuMemsetD8Async(base, 0, rows * ch * t * 4, cu.stream.cu_stream()) };
                for slot in 0..rows {
                    for c in 0..ch {
                        let (off, n) = src(slot, c);
                        if n == 0 {
                            continue;
                        }
                        // SAFETY: n floats of channel c of the slot in staging (written by its
                        // decode job, which finished) to row (slot, c) of the [B, C, T] output;
                        // staging stays alive (inflight) until the upload's event completes.
                        unsafe {
                            sys::cuMemcpyHtoDAsync_v2(
                                base + (((slot * ch + c) * t) * 4) as u64,
                                b.staging.as_ptr().add(off * 4) as *const std::ffi::c_void,
                                n * 4,
                                cu.stream.cu_stream(),
                            )
                        };
                    }
                }
                let fields = forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    &rows_b,
                    valid as usize,
                    &[rows as i64],
                    Some((&cu.ctx, &cu.stream, &mut cu.uploads)),
                )?;
                let ready = Arc::new(cu.ctx.new_event(None)?);
                ready.record(&cu.stream)?;
                let done = cu.ctx.new_event(None)?;
                done.record(&cu.stream)?;
                cu.inflight.push_back((done, b.staging.clone()));
                let fields = forebay_runtime::device::field_batch(
                    fields,
                    Some((&cu.ctx, &cu.stream, &ready)),
                )?;
                let audio = BatchTensor::Cuda(DeviceTensor::new(
                    out,
                    cu.pool.clone(),
                    cu.stream.clone(),
                    shape,
                    DType::F32,
                    ready,
                    cu.ctx.ordinal() as i32,
                ));
                (audio, fields)
            }
            (None, Some(free)) => {
                // The consumer hands buffers back by dropping its HostTensors.
                let out = free.take()?;
                // SAFETY: the buffer holds pool_bytes >= rows * C * t floats (checked above), ours
                // alone until handed out; the staging rows were written by finished decode jobs.
                unsafe {
                    let dst = out.as_ptr() as *mut f32;
                    std::ptr::write_bytes(dst, 0, rows * ch * t);
                    let stg = b.staging.as_ptr() as *const f32;
                    for slot in 0..rows {
                        for c in 0..ch {
                            let (off, n) = src(slot, c);
                            std::ptr::copy_nonoverlapping(
                                stg.add(off),
                                dst.add((slot * ch + c) * t),
                                n,
                            );
                        }
                    }
                }
                let _ = self.free_tx.send(b.staging.clone());
                let fields = forebay_runtime::device::field_batch(
                    forebay_runtime::device::field_tensors(
                        &self.cfg.fields,
                        &rows_b,
                        valid as usize,
                        &[rows as i64],
                        None,
                    )?,
                    None,
                )?;
                let audio = BatchTensor::Host(HostTensor::lane(out, 0, free, shape, DType::F32)?);
                (audio, fields)
            }
            (None, None) => return Err(Error::Other("audio engine: no output buffers".into())),
        };
        self.next += 1;
        Ok(AudioBatch {
            step: b.step,
            audio,
            fields,
            lengths,
            starts,
            epochs: self.epochs.epochs(&positions),
            rows: rows_b,
            valid,
            positions,
            bucket: b.bucket,
            failures,
            replaced,
            zeroed,
        })
    }
}

impl forebay_source::Batch for AudioBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid as usize
    }
}

impl forebay_source::Engine for AudioLane {
    type Batch = AudioBatch;
    type Error = Error;

    fn next_batch(&mut self) -> Result<AudioBatch> {
        AudioLane::next_batch(self)
    }

    /// The lane's threads and buffers go when it drops.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }

    /// The audio lane has nothing to signal: a pending `next_batch` returns once its batch is complete.
    fn stop_handle(&self) -> forebay_source::Stop {
        forebay_source::Stop::new()
    }
}

/// A batch of an audio lane opened in a join ([`AudioLane::new_in`]): each failed clip keeps its slot, zeroed with
/// length 0, and is reported to the join, which resolves it in every source at once.
pub struct ReportedAudio {
    key: forebay_source::GroupKey,
    batch: AudioBatch,
}

impl forebay_source::Batch for ReportedAudio {
    fn step(&self) -> u64 {
        self.batch.step
    }

    fn valid(&self) -> usize {
        self.batch.valid as usize
    }
}

impl forebay_source::JoinPart for ReportedAudio {
    type Delivered = AudioBatch;
    type Error = Error;

    fn key(&self) -> forebay_source::GroupKey {
        self.key
    }

    fn slots(&self) -> usize {
        self.batch.positions.len()
    }

    fn positions(&self) -> &[u64] {
        &self.batch.positions
    }

    fn failed_slots(&self) -> &[usize] {
        &self.batch.zeroed
    }

    /// `Gather` copies each failed slot's samples and fields from its donor (on the lane's stream; host: in place)
    /// with its length and identity (a donor's samples fit: the batch is as long as its longest clip); `Zero`
    /// zeroes the clips of its slots.
    fn resolve(
        self,
        d: forebay_source::Decision<'_>,
        _cx: &mut forebay_source::Recovery,
    ) -> Result<AudioBatch> {
        use forebay_source::Decision;
        use forebay_source::example::gather;
        let mut b = self.batch;
        let valid = b.valid as usize;
        b.failures = 0;
        b.zeroed.clear();
        b.replaced.clear();
        match d {
            Decision::Keep => {}
            Decision::Gather(src) => {
                let moves: Vec<(usize, usize)> = (0..src.len())
                    .filter(|&i| src[i] != i)
                    .map(|i| (i, src[i]))
                    .collect();
                for t in std::iter::once(&mut b.audio).chain(b.fields.iter_mut().map(|(_, t)| t)) {
                    t.copy_slots(&moves)?;
                }
                b.lengths = gather(&b.lengths, Some(src));
                b.starts = gather(&b.starts, Some(src));
                b.rows = gather(&b.rows, Some(src));
                b.positions = gather(&b.positions, Some(src));
                b.epochs = gather(&b.epochs, Some(src));
                b.replaced = moves.into_iter().filter(|&(i, _)| i < valid).collect();
            }
            Decision::Zero(slots) => {
                b.audio.zero_slots(slots)?;
                for &s in slots {
                    b.lengths[s] = 0;
                    b.starts[s] = 0;
                }
                b.zeroed = slots.to_vec();
            }
        }
        Ok(b)
    }
}

impl forebay_source::Reports for AudioLane {
    type Part = ReportedAudio;

    /// The next batch as a join's part: only for a lane opened in a join ([`AudioLane::new_in`]).
    fn next_part(&mut self) -> Result<ReportedAudio> {
        if self.cfg.failures != forebay_source::example::Policy::Report {
            return Err(Error::Other(
                "audio engine: a join takes an engine that reports its failures".into(),
            ));
        }
        let batch = self.next_batch()?;
        Ok(ReportedAudio {
            key: forebay_source::GroupKey {
                generation: self.generation,
                rank: self.cfg.rank.rank,
                step: batch.step,
                attempt: 0,
            },
            batch,
        })
    }
}

impl Drop for AudioLane {
    fn drop(&mut self) {
        log::debug!("audio engine stopped before step {}", self.next);
        if let Some(cu) = &self.cuda {
            cu.pool.close();
        }
        if let Some(f) = &self.host_out {
            f.close();
        }
        self.io.abort();
        if let Some(cu) = &self.cuda {
            let _ = cu.stream.synchronize();
        }
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        );
        rt.shutdown_background();
    }
}
