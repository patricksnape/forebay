//! Video lane: clips of T frames as uint8 [B, T, 3, H, W] on one GPU (NVDEC).
//!
//! IO (tokio) works item by item, `lookahead` items ahead: read the item's media index (tiny; a
//! parsed-index cache keeps hot ones), draw its frame times from the planner's seed, plan the decode
//! runs that produce exactly those frames (`plan_frames`: keyframe to last needed frame, shared
//! within a GOP) and read only those byte ranges. NVDEC session threads (one per session; one
//! session saturates a consumer GPU's single engine, datacenter GPUs have several) feed the packets,
//! convert + resize on the GPU and copy each wanted frame into the item's slot of a pooled batch
//! buffer. The batch is handed out with a ready event (no host sync).
//!
//! On [`Device::Cpu`] no CUDA context exists: libavcodec / dav1d workers (video_cpu) decode,
//! convert and resize on their threads into a host batch, handed out as a [`HostTensor`] that
//! returns to the lane when the consumer drops it (NVDEC sessions and the decoded pool are GPU-only).
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::BufMut;
use forebay_core::arena::Region;
use forebay_core::logger::Wait;
use forebay_gpu::{Codec, Decoder, DecoderConfig, Output};
use forebay_index::{FrameGroup, MediaIndex, VideoCodec, VideoTrack, plan_frames};
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport,
};
use forebay_plan::{
    Align, BySample, Config as PlanConfig, Item as PlanItem, PerSample, Pick, Plan, Repeats,
    Resolved, Sampler, Segments, Selection, Shuffle, Table, Units,
};
use futures::StreamExt;

use crate::video_source::{IndexStats, Indexes, VideoRows, folder_rows, s3_folder_rows};
use crate::{Error, Result};
use forebay_gpu::pinned::PinnedRegion;
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};
use forebay_runtime::failures::Why;

/// How the T frames of a clip are spaced.
#[derive(Debug, Clone, PartialEq)]
pub enum Spacing {
    /// Every `n`th source frame (clip length depends on the video's frame rate).
    Stride(u32),
    /// At this many frames per second, whatever the source rate (fixed clip duration).
    Fps(f64),
    /// Frames at these offsets (seconds, ascending) from an anchor time (LeRobot-style
    /// delta_timestamps, e.g. [-0.1, 0.0, 0.033]). The anchor is drawn so the whole span fits
    /// the unit where it can; frames outside the video show its first / last frame and are
    /// reported as padded (frame index -1).
    Offsets(Arc<[f64]>),
    /// The T frames spread over a window of this many seconds from the clip start, as
    /// `torch.linspace(0, n - 1, T).long()` picks among the window's n source frames (frames past
    /// the last repeat it when n < T): SPDL's video classification example.
    Spread(f64),
    /// Every frame of the unit from its start, in display order, up to `frames`; the rest of the
    /// clip repeats the last frame and is reported padded (frame index -1): whole-video decode
    /// (SPDL's video_dataloading example) with a fixed-shape batch.
    All,
}

/// `torch.linspace(0, n - 1, t).long()`: float32, computed from both ends as torch does, truncated
/// (checked against torch in bench/spdl/check_spread.py).
pub fn linspace_indices(n: usize, t: usize) -> Vec<usize> {
    if t == 0 || n == 0 {
        return vec![0; t];
    }
    if t == 1 {
        return vec![0];
    }
    let end = (n - 1) as f32;
    let step = end / (t - 1) as f32;
    let half = t / 2;
    (0..t)
        .map(|i| {
            let v = if i < half {
                step * i as f32
            } else {
                end - step * (t - 1 - i) as f32
            };
            (v as usize).min(n - 1)
        })
        .collect()
}

/// A tensor column delivered with each clip (`VideoConfig::feats`): blob column `column` holds per video `[T, ...]`
/// rows of `row_bytes` bytes. With a `rate` (rows per second: precomputed audio embeddings, per-frame landmarks)
/// a clip gets rows `[round(t0 * rate), + rows)`; without one, the row's tensor from its start (a caption's text
/// embedding). Zero past the tensor's end.
#[derive(Debug, Clone)]
pub struct FeatOut {
    pub column: String,
    pub rate: Option<f64>,
    pub row_bytes: usize,
    pub rows: usize,
    /// Element type and shape of one row (the batch is `[B, rows, *shape]` of `dtype`).
    pub dtype: DType,
    pub shape: Vec<i64>,
}

/// Audio for each clip: the clip's time window, decoded on the CPU, downmixed and resampled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioOut {
    /// Output sample rate.
    pub rate: u32,
    /// 1 = mono (average of the source channels), 2 = stereo (first two; mono duplicated).
    pub channels: u32,
    /// Window length from the clip start (default for `Spacing::Fps`: frames / fps; required for
    /// `Spacing::Stride`, whose clip duration varies with the source frame rate).
    pub seconds: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct VideoConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    /// Lance dataset with `media` and `media_index` blob columns (forebay ingest), local or s3://.
    pub uri: String,
    /// The video blob column (its index: `<blob>_index`); several video lanes over one plan read
    /// one camera each.
    pub blob: String,
    /// Another camera's video column, whose videos the clips' starts are drawn on (None: `blob`'s own): cameras of
    /// different lengths or keyframes then show the same moment.
    pub clock: Option<String>,
    /// Manifest directory (default `<uri>/_forebay`; for s3:// datasets fetched to a local cache).
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    pub batch: usize,
    pub frames: u32,
    pub spacing: Spacing,
    /// Output (height, width).
    pub size: (u32, u32),
    pub seed: u64,
    pub start_step: u64,
    /// Data-parallel slice of every global step this lane reads.
    pub rank: forebay_runtime::Rank,
    pub shuffle: Shuffle,
    /// NVDEC sessions (decode threads). One session is latency-bound per clip (feed, flush, copy);
    /// a few overlap that even on a GPU with a single NVDEC engine.
    pub sessions: usize,
    /// Items read ahead of the decoder.
    pub lookahead: usize,
    /// Where batches are made: a CUDA device, or the CPU (host batches; CPU decoders only: no
    /// NVDEC sessions, no decoded pool).
    pub device: Device,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Pinned arena for compressed media in flight.
    pub arena_bytes: usize,
    pub audio: Option<AudioOut>,
    /// Tensor columns per clip (see [`FeatOut`]).
    pub feats: Vec<FeatOut>,
    /// `uri` is a Lance dataset with a forebay manifest, or a plain folder of media files.
    pub source: SourceKind,
    /// What an epoch is made of: one unit per video, fixed segments, or an explicit table.
    pub units: VideoUnits,
    /// Expected repeats per epoch (fractional allowed): per video, or per unit for a unit table
    /// (one value per table entry; a table may still take one value per video).
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// Where clips start: anywhere (decode from the preceding keyframe) or on a keyframe.
    pub align: Align,
    /// Videos shorter than the clip.
    pub short: Short,
    /// Batch shapes (frames, height, width). More than one: bucketed batching, every batch one
    /// shape; videos go to the bucket nearest their aspect ratio (or `sample_buckets`). Empty: the
    /// single shape (`frames`, `size`).
    pub buckets: Vec<(u32, u32, u32)>,
    /// Explicit bucket per video (index into `buckets`).
    pub sample_buckets: Option<Vec<u32>>,
    /// Per bucket: its batch size per rank (a media plan's per-key table; at most `batch`, which sizes the
    /// stream's slot numbering). Empty: every batch holds `batch` clips.
    pub bucket_batch: Vec<usize>,
    /// Crop boxes [x0, y0, x1, y1] (source pixels): output that region of each frame (expanded to
    /// the output's aspect ratio) instead of the whole frame. Per video, or per unit (unit tables).
    pub crops: Option<Crops>,
    /// Per unit, a span [lo, hi) in seconds (from the video's start) that offset frames are
    /// clamped to: frames outside it repeat its first / last frame and are padded (frame -1).
    /// LeRobot's delta_timestamps over episodes concatenated in one video.
    pub unit_clamp: Option<Arc<Vec<(f64, f64)>>>,
    /// Box jitter: (relative size, relative shift) ranges, drawn per item from the planner's keys
    /// (size x U(1 - s, 1 + s), centre + U(-t, t) x size).
    pub crop_jitter: (f32, f32),
    /// How a whole frame (no crop box) maps to the output size.
    pub fit: Fit,
    /// Crops and fit="contain": samples outside the frame get this colour instead of the nearest
    /// edge pixel.
    pub pad: Option<[u8; 3]>,
    /// CPU (libavcodec) decode workers next to the NVDEC sessions; with `sessions = 0`, CPU only.
    /// Both pull from one queue (hybrid: whichever is free takes the next clip, but a clip of a codec the GPU's
    /// NVDEC lacks waits for a CPU worker; outputs are byte-identical either way).
    pub cpu_decoders: usize,
    /// Folder source: keep built indexes in ~/.cache/forebay/index.
    pub index_cache: bool,
    /// Folder source: videos indexed at once, one thread each (0 = half the cores, at least 4).
    pub index_builders: usize,
    /// Window plan (manifest sources): blocks of adjacent videos are read whole into a resident
    /// pool and clips are composed from it (several clips of a video per read). With aspect
    /// buckets and no rule, batches are Homogeneous over the buckets.
    pub plan_window: Option<forebay_runtime::window_io::WindowSpec>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// GPU decoded pool (bytes; 0: off; see crate::video_pool): a clip's shown frames, decoded
    /// once at full resolution, serve every later use of the same frames of the same video (its own
    /// crop / flip), skipping reads and decode. Keyframe-aligned clips of oversampled videos repeat
    /// often; random starts almost never. Not with audio.
    pub gpu_pool_bytes: usize,
    /// Dataset columns delivered with every batch (`Pipeline.fields`), gathered by the clips' rows, or by their
    /// units when `fields_by_unit` (values per unit: intervals, windows).
    pub fields: Vec<forebay_runtime::device::FieldColumn>,
    pub fields_by_unit: bool,
    /// What a failed clip becomes (see [`forebay_source::example`]).
    pub failures: forebay_source::example::Policy,
    /// Where failed samples are recorded.
    pub failure_log: forebay_runtime::failures::FailureLog,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Manifest,
    Folder,
}

#[derive(Debug, Clone, PartialEq)]
pub enum VideoUnits {
    PerVideo,
    /// `len`-second segments every `stride` seconds (long videos contribute more clips per epoch).
    Segments {
        len: f64,
        stride: f64,
        min_tail: f64,
    },
    /// Explicit (video, start, end) units.
    Table {
        sample: Vec<u64>,
        start: Vec<f64>,
        end: Vec<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Crops {
    PerVideo(Vec<[f32; 4]>),
    PerUnit(Vec<[f32; 4]>),
}

/// The source rectangle [x, y, w, h] for box [x0, y0, x1, y1]: jittered (planner keys), expanded
/// around its centre to the output aspect ratio (h, w). None for an empty box.
fn crop_rect(
    b: [f32; 4],
    (oh, ow): (u32, u32),
    (js, jt): (f32, f32),
    keys: &forebay_plan::ItemKeys,
) -> Option<[f32; 4]> {
    use forebay_plan::Op;
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    if !(w > 0.0 && h > 0.0) {
        return None;
    }
    let u = |i: u32| keys.uniform(Op::Aug(7), i) as f32 * 2.0 - 1.0;
    let sc = 1.0 + js * u(0);
    let (bw, bh) = (w * sc, h * sc);
    let m = bw.max(bh);
    let (cx, cy) = (
        (b[0] + b[2]) / 2.0 + jt * m * u(1),
        (b[1] + b[3]) / 2.0 + jt * m * u(2),
    );
    // Expand the box minimally to the output aspect ratio.
    let a = ow as f32 / oh as f32;
    // (A box that already has the output's aspect is kept exactly: no resampling for a
    // full-frame box at the frame's own size.)
    let (rw, rh) = if ((bw / bh) / a - 1.0).abs() < 1e-5 {
        (bw, bh)
    } else if bw / bh < a {
        (bh * a, bh)
    } else {
        (bw, bw / a)
    };
    Some([cx - rw / 2.0, cy - rh / 2.0, rw, rh])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Short {
    /// Repeat the last frame (the clip covers the whole video).
    Pad,
    /// Skip the video (the batch is filled from the following items).
    Skip,
}

impl VideoConfig {
    pub fn new(uri: impl Into<String>, batch: usize, frames: u32) -> Self {
        VideoConfig {
            draws: Default::default(),
            clock: None,
            fields: Vec::new(),
            fields_by_unit: false,
            failures: Default::default(),
            failure_log: Default::default(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            batch,
            frames,
            spacing: Spacing::Stride(1),
            size: (224, 224),
            seed: 0,
            start_step: 0,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            sessions: 3,
            lookahead: 32,
            device: Device::Cuda(0),
            max_batches_out: 3,
            io_limit: 16,
            arena_bytes: 256 << 20,
            audio: None,
            feats: Vec::new(),
            source: SourceKind::Manifest,
            units: VideoUnits::PerVideo,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            align: Align::Random,
            short: Short::Pad,
            buckets: Vec::new(),
            sample_buckets: None,
            bucket_batch: Vec::new(),
            index_cache: true,
            index_builders: 4,
            cpu_decoders: 0,
            crops: None,
            unit_clamp: None,
            blob: "media".into(),
            crop_jitter: (0.0, 0.0),
            fit: Fit::Squash,
            pad: None,
            plan_window: None,
            gpu_pool_bytes: 0,
            tuning: Default::default(),
        }
    }
}

/// One batch of clips (on the lane's GPU, or in host memory on the CPU).
pub struct VideoBatch {
    pub step: u64,
    /// uint8 [B, T, 3, H, W].
    pub frames: BatchTensor,
    pub rows: Vec<u64>,
    /// The epoch of each clip (its position's).
    pub epochs: Vec<u32>,
    /// This rank's real clips in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
    /// Plan unit of each clip (index into the unit table / segments; the row for one unit per video).
    pub units: Vec<u64>,
    pub positions: Vec<u64>,
    /// Clip start times (seconds; NaN for failed items).
    pub starts: Vec<f64>,
    /// float32 [B, C, S] when audio is configured (zeros where the clip had no decodable audio).
    pub audio: Option<BatchTensor>,
    /// Per `VideoConfig::feats` column: `[B, rows, *shape]` (zero past the tensor) and each slot's real rows.
    pub feats: Vec<(BatchTensor, Vec<i64>)>,
    /// (slot, source slot): slots whose decode failed, filled with a copy of another item.
    pub replaced: Vec<(usize, usize)>,
    /// Failed clips delivered zeroed, with their planned identity (slots; see [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
    pub failures: usize,
    /// Bucket of this batch (0 unless bucketing) and its (frames, height, width).
    pub bucket: u32,
    pub shape: (u32, u32, u32),
    /// Clips that were shorter than requested (padded with their last frame).
    pub short: usize,
    /// Display-order frame number of each output frame, [B * T] row-major (-1: failed slot).
    pub frame_index: Vec<i64>,
    /// Source rectangle [x, y, w, h] each clip was cropped from (NaN: whole frame).
    pub crops: Vec<[f32; 4]>,
    /// The batch's dataset fields (`Pipeline.fields`): one tensor of its clips' values per column.
    pub fields: Vec<(String, BatchTensor)>,
}

/// Lane counters (monotonic), for `stats()` / `explain()`.
#[derive(Default)]
pub struct LaneStats {
    pub items: AtomicU64,
    /// Clips served from the decoded pool (no read, no decode).
    pub pool_hits: AtomicU64,
    /// Clips that could not be read or decoded.
    pub failed: AtomicU64,
    pub short: AtomicU64,
    pub media_reads: AtomicU64,
    pub media_bytes: AtomicU64,
    /// Packets fed to NVDEC, output frames, distinct frames, and fed frames before a run's first
    /// kept frame (lead-in; on a clip's first run it is what keyframe-aligned starts save).
    pub packets_fed: AtomicU64,
    /// Non-reference pictures skipped (not output, nothing depends on them).
    pub packets_dropped: AtomicU64,
    pub frames_out: AtomicU64,
    pub frames_distinct: AtomicU64,
    pub lead_in: AtomicU64,
    pub lead_in_first: AtomicU64,
    /// Sum over items of the mean GOP (seconds * 1e6) and clip span (seconds * 1e6).
    pub gop_us: AtomicU64,
    pub clip_us: AtomicU64,
    pub keyframe_aligned: AtomicU64,
    /// Sum over items of the source frame size (pixels): NVDEC decodes at full size.
    pub src_pixels: AtomicU64,
    /// NVDEC session busy time; time `next_batch` waited for a batch.
    pub decode_ns: AtomicU64,
    /// Items decoded by CPU workers and their busy time.
    pub cpu_items: AtomicU64,
    pub cpu_decode_ns: AtomicU64,
    /// Of which: inside cuvidDecodePicture (waiting for a free decode surface) and in frame output
    /// (map, colour convert + resize, wait, unmap).
    pub nvdec_call_ns: AtomicU64,
    pub frame_output_ns: AtomicU64,
    pub wait_ns: AtomicU64,
    pub batches: AtomicU64,
    /// One-off setup: listing + indexing every video up front (units / weights / buckets need them).
    pub setup_ns: AtomicU64,
}

fn manifest_rows(
    dir: &std::path::Path,
    uri: &str,
    blob: &str,
    feats: &[&str],
) -> Result<(Vec<Arc<str>>, VideoRows)> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{DataType, Int32Type, Int64Type};
    let m = forebay_runtime::rows::open_manifest(dir)?;
    let index_col = format!("{blob}_index");
    let mb = m.file_column(blob).map_err(Error::Other)?;
    let ib = m
        .blob(&index_col)
        .ok_or_else(|| Error::Other(format!("manifest has no `{index_col}` blob")))?;
    let objects: Vec<Arc<str>> = m.objects_at(uri);
    let num = |r: u64, c: &str| -> Option<f64> {
        use arrow::datatypes::{Float32Type, Float64Type};
        let a = m.value(r, c)?;
        if a.is_null(0) {
            return None;
        }
        Some(match a.data_type() {
            DataType::Float64 => a.as_primitive::<Float64Type>().value(0),
            DataType::Float32 => a.as_primitive::<Float32Type>().value(0) as f64,
            DataType::Int32 => a.as_primitive::<Int32Type>().value(0) as f64,
            DataType::Int64 => a.as_primitive::<Int64Type>().value(0) as f64,
            _ => return None,
        })
    };
    let fb: Vec<usize> = feats
        .iter()
        .map(|c| m.file_column(c).map_err(Error::Other))
        .collect::<Result<_>>()?;
    // (planning needs every video's duration and frame size; locations are read per row)
    let sizes =
        forebay_runtime::size_columns(blob, |c| m.meta.scalar_columns.iter().any(|x| x == c));
    let size = |r: u64, i: usize| -> u32 {
        sizes
            .as_ref()
            .and_then(|s| num(r, if i == 0 { &s.0 } else { &s.1 }))
            .unwrap_or(0.0) as u32
    };
    let meta = (0..m.len())
        .map(|r| {
            (
                num(r, "duration_s").unwrap_or(f64::NAN),
                size(r, 0),
                size(r, 1),
            )
        })
        .collect();
    Ok((
        objects,
        VideoRows::Manifest {
            m: Arc::new(m),
            media: mb,
            index: ib,
            feats: fb,
            meta,
        },
    ))
}

const BUDGET_UNIT: u64 = 64 << 10;

/// Test hook: rows listed in env var `name` (comma-separated) fail on purpose.
fn injected(fault: forebay_runtime::debug::Fault, row: u64) -> bool {
    forebay_runtime::debug::injected(fault, row)
}

/// Display-order pts, and the frame period in seconds (median gap).
/// The item's T frame times: a random start (keyed by seed + position) leaving room for the clip.
/// One clip's frames, resolved from the planner's draws.
struct ClipTimes {
    /// Sample time of each output frame, and the pts it shows.
    times: Vec<f64>,
    shown: Vec<i64>,
    /// Output frames outside the video (Spacing::Offsets): reported with frame index -1.
    padded: Vec<bool>,
    /// Clip start (seconds, stream time).
    t0: f64,
    /// The unit was shorter than the clip (frames past its end repeat the last one).
    short: bool,
    aligned: bool,
    /// The video has too few frames for the clip wherever it starts.
    too_short: bool,
    /// Mean GOP of the video and the clip's span (seconds).
    gop: f64,
    span: f64,
}

/// A clip on one video's time, from the video's first frame.
struct Drawn {
    start: f64,
    /// Seconds the clip covers, and those the video has.
    len: f64,
    duration: f64,
    short: bool,
    aligned: bool,
    /// Frame k's time from the clip start.
    rel: Vec<f64>,
}

/// Where the planner's clip draw (`sel`: the unit's span and a uniform draw) resolves against a video's duration and
/// keyframes (`align`), for `frames` frames `spacing` apart.
fn draw_clip(
    v: &VideoTrack,
    tl: &forebay_index::Timeline,
    frames: u32,
    spacing: &Spacing,
    sel: &Selection,
) -> Drawn {
    let (pts, period) = (&tl.pts, tl.period);
    let sec = |t: i64| v.time_base.seconds(t);
    let first = sec(pts[0]);
    let last = sec(*pts.last().unwrap());
    // Frame k's time from the clip start.
    let rel: Vec<f64> = match spacing {
        Spacing::Stride(n) => (0..frames)
            .map(|k| k as f64 * period * (*n).max(1) as f64)
            .collect(),
        Spacing::Fps(f) => (0..frames).map(|k| k as f64 / f).collect(),
        Spacing::Offsets(o) => o.iter().map(|x| x - o[0]).collect(),
        // Known once the start is (the window's own frames).
        Spacing::Spread(_) | Spacing::All => vec![0.0; frames as usize],
    };
    let span = rel.last().copied().unwrap_or(0.0);
    // The clip covers its last frame's display period; the video its last frame's.
    let duration = last - first + period;
    let len = match spacing {
        Spacing::Spread(window) => *window,
        // The whole unit (its span within the video).
        Spacing::All => (sel.hi.min(duration) - sel.lo).max(period),
        _ => span + period,
    };
    let keyframes = &tl.keyframes;
    let pick = match &sel.pick {
        Pick::Clip { align, u, .. } => Pick::Clip {
            len,
            align: *align,
            u: *u,
        },
        p => p.clone(),
    };
    let sel = Selection {
        lo: sel.lo,
        hi: sel.hi,
        pick,
    };
    let (start, short, aligned) = match sel.resolve(duration, Some(keyframes)) {
        Ok(Resolved::Span {
            start,
            short,
            aligned,
            ..
        }) => (start, short, aligned),
        Ok(Resolved::Frames(t)) => (t.first().copied().unwrap_or(0.0), false, false),
        Err(_) => (0.0, false, false),
    };
    Drawn {
        start,
        len,
        duration,
        short,
        aligned,
        rel,
    }
}

/// The clip's frames of this video: `frames` frames `spacing` apart, starting where its draw resolves on this video,
/// or on `clock`, the video of another camera.
fn clip_times(
    v: &VideoTrack,
    tl: &forebay_index::Timeline,
    clock: Option<(&VideoTrack, &forebay_index::Timeline)>,
    frames: u32,
    spacing: Spacing,
    sel: &Selection,
    clamp: Option<(f64, f64)>,
) -> ClipTimes {
    let (pts, period) = (&tl.pts, tl.period);
    let sec = |t: i64| v.time_base.seconds(t);
    let first = sec(pts[0]);
    let last = sec(*pts.last().unwrap());
    let mut own = draw_clip(v, tl, frames, &spacing, sel);
    let too_short = own.short;
    if let Some((cv, ct)) = clock {
        let c = draw_clip(cv, ct, frames, &spacing, sel);
        let eps = period * 1e-3;
        own.short = c.start + own.len > own.duration + eps;
        own.aligned = tl.keyframes.iter().any(|k| (k - c.start).abs() < eps);
        own.start = c.start;
    }
    let Drawn {
        start,
        len,
        duration,
        short,
        aligned,
        rel,
    } = own;
    // A clip of offsets kept inside an episode starts at its unit's start, even before the video's first frame or
    // with its last frame on the video's last: the clamp keeps every frame inside the episode, so it is never short.
    let (start, short) = match (clamp, &spacing) {
        (Some(_), Spacing::Offsets(_)) => (sel.lo, false),
        _ => (start, short),
    };
    let t0 = first + start;
    let mut short = short;
    // Spacing::All: frames of the unit actually shown (the rest are padding).
    let mut all_valid = usize::MAX;
    let rel = match spacing {
        Spacing::Spread(window) => {
            // The window's frames [t0, t0 + window) in display order, picked as linspace indices.
            let eps = period * 1e-3;
            let mut win: Vec<f64> = pts
                .iter()
                .map(|&p| sec(p))
                .filter(|&t| t >= t0 - eps && t < t0 + window - eps)
                .collect();
            if win.is_empty() {
                win.push(
                    pts.iter()
                        .map(|&p| sec(p))
                        .find(|&t| t >= t0 - eps)
                        .unwrap_or(last),
                );
            }
            let (n, t) = (win.len(), frames as usize);
            short |= n < t;
            let idx: Vec<usize> = if n >= t {
                linspace_indices(n, t)
            } else {
                (0..t).map(|i| i.min(n - 1)).collect()
            };
            idx.iter().map(|&i| win[i] - t0).collect()
        }
        Spacing::All => {
            let eps = period * 1e-3;
            let end = t0 + len;
            let win: Vec<f64> = pts
                .iter()
                .map(|&p| sec(p))
                .filter(|&t| t >= t0 - eps && t < end - eps)
                .take(frames as usize)
                .collect();
            let n = win.len().max(1);
            let lastf = win.last().copied().unwrap_or(t0);
            all_valid = n.min(win.len());
            (0..frames as usize)
                .map(|i| win.get(i).copied().unwrap_or(lastf) - t0)
                .collect()
        }
        _ => rel,
    };
    // Offsets clamped to the unit's span (an episode inside a longer video): outside, the span's
    // first / last frame, padded.
    let mut clamped = vec![false; rel.len()];
    let rel: Vec<f64> = match (clamp, &spacing) {
        (Some((lo, hi)), Spacing::Offsets(_)) => {
            let eps = period * 1e-3;
            rel.iter()
                .enumerate()
                .map(|(i, &r)| {
                    let t = start + r;
                    if t < lo - eps {
                        clamped[i] = true;
                        lo - start
                    } else if t > hi - period + eps {
                        clamped[i] = true;
                        (hi - period).max(lo) - start
                    } else {
                        r
                    }
                })
                .collect()
        }
        _ => rel,
    };
    // Half a frame period in: the frame shown at each time is the last one with pts <= t.
    let times: Vec<f64> = rel.iter().map(|r| t0 + r + period * 0.5).collect();
    // Offsets past either end of the video are padded (shown_at clamps to the first / last frame);
    // Spacing::All pads past the unit's frames.
    let padded: Vec<bool> = rel
        .iter()
        .enumerate()
        .map(|(i, r)| {
            clamped[i] || i >= all_valid || t0 + r < first - 1e-9 || t0 + r > last + period - 1e-9
        })
        .collect();
    if all_valid != usize::MAX && all_valid < frames as usize {
        short = true;
    }
    // Which pts each time shows (duplicates allowed: a short video or fps above the source); the
    // same rule plan_frames uses, so every one is in some group's `keep`.
    let shown = times
        .iter()
        .map(|&t| v.packets.pts[forebay_index::shown_at(v, &tl.order, t)])
        .collect();
    ClipTimes {
        times,
        shown,
        padded,
        t0,
        short,
        aligned,
        too_short,
        gop: duration / tl.keyframes.len().max(1) as f64,
        span: len,
    }
}

/// The decoded audio cut for one clip (first decodable track), with its bytes.
struct AudioItem {
    track: usize,
    cut: forebay_index::AudioCut,
    range: std::ops::Range<u64>,
    buf: Option<BufMut>,
}

/// A read item: its index, decode runs, their bytes, the pts each output frame shows, clip start.
type Item = (Arc<MediaIndex>, Vec<FrameGroup>, Vec<BufMut>, Vec<i64>, f64);

/// Whether an access unit is a picture no other picture references (H.264 nal_ref_idc 0; HEVC
/// sub-layer non-reference in the top temporal layer `hevc_tid`, None = unknown: keep everything).
/// Non-reference pictures that are not output are never needed: the lane skips them (a stride > 1
/// clip drops most B-frames this way). `pkt` is the packet's bytes (Annex B when `nls` is 0).
fn skippable(
    g: &FrameGroup,
    v: &VideoTrack,
    pi: usize,
    pkt: &[u8],
    nls: u8,
    hevc_tid: Option<u8>,
) -> bool {
    !forebay_runtime::debug::no_skip()
        && g.keep.binary_search(&v.packets.pts[pi]).is_err()
        && non_reference(v.codec, pkt, nls, hevc_tid)
}

/// Packets of a clip's groups the lane feeds the decoder (the rest are skippable), from the media
/// bytes of each group (`bufs`, as read; converted to Annex B in place like the lane does).
fn fed_packets(ix: &MediaIndex, groups: &[FrameGroup], bufs: &mut [BufMut]) -> Option<u32> {
    let v = ix.video.as_ref()?;
    let tid = forebay_index::annexb::hevc_max_temporal_id(&v.param_sets);
    let mut fed = 0u32;
    for (g, buf) in groups.iter().zip(bufs.iter_mut()) {
        for &(pi, off) in &g.video {
            let pkt = buf.get_mut(off as usize..off as usize + v.packets.size[pi] as usize)?;
            let mut nls = v.nal_length_size;
            if nls == 4 {
                forebay_index::annexb::convert_in_place(pkt).ok()?;
                nls = 0;
            }
            if !skippable(g, v, pi, pkt, nls, tid) {
                fed += 1;
            }
        }
    }
    Some(fed)
}

fn non_reference(codec: VideoCodec, au: &[u8], nls: u8, hevc_tid: Option<u8>) -> bool {
    match codec {
        VideoCodec::H264 => forebay_index::annexb::h264_non_reference(au, nls),
        VideoCodec::Hevc => {
            hevc_tid.is_some_and(|t| forebay_index::annexb::hevc_non_reference(au, nls, t))
        }
        _ => false,
    }
}

/// Decode work between the IO stage and the decoders, at most `cap` items. Hybrid lanes measure
/// each decoder kind's time per item (EWMA): the faster kind takes the oldest item (its batch is
/// needed soonest); the slower kind takes the oldest item whose batch is far enough ahead that its
/// decode finishes before the consumer reaches it (earliest feasible deadline), so a slow item
/// never holds up the in-order batch the consumer waits for. Large frames: NVDEC is faster and works
/// at the front, CPU further back; tiny clips (112p: CPU 2.4 ms vs NVDEC 5.4 ms per clip) the
/// reverse - with NVDEC always at the front, hybrid was slower than CPU alone. Until both times are
/// measured NVDEC takes the oldest and CPU tests slack optimistically. Single-kind lanes take the
/// oldest.
struct JobQueue {
    q: Mutex<(VecDeque<Fetched>, bool)>,
    cv: Condvar,
    cap: usize,
    /// The consumer's next step (set by next_batch).
    next: AtomicU64,
    /// EWMA of the time between delivered batches, ns (0 = not yet known).
    batch_ns: AtomicU64,
    /// EWMA of one CPU item's decode time, ns (0 = not yet known).
    cpu_ns: AtomicU64,
    /// EWMA of one NVDEC item's decode time (per session), ns (0 = not yet known).
    nvdec_ns: AtomicU64,
    /// Items taken by NVDEC sessions under the slack rule (CPU the faster kind).
    nvdec_deferred: AtomicU64,
    /// NVDEC sessions' time waiting for an item / decoding items (sum over sessions, ns).
    nvdec_wait_ns: AtomicU64,
    nvdec_run_ns: AtomicU64,
    /// When each kind last recorded a time (ns since `t0`): an estimate older than STALE_NS counts
    /// as unknown, so a kind priced out by one slow sample (a decoder being created) gets an item to
    /// measure again instead of idling for the rest of the run.
    t0: std::time::Instant,
    cpu_seen: AtomicU64,
    nvdec_seen: AtomicU64,
    /// Sum of the queue depth seen at each pop, and pops (mean depth = depth_sum / pops).
    depth_sum: AtomicU64,
    pops: AtomicU64,
    /// Items taken by CPU workers.
    cpu_taken: AtomicU64,
}

impl JobQueue {
    fn new(cap: usize) -> Self {
        JobQueue {
            q: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            cap: cap.max(1),
            next: AtomicU64::new(0),
            batch_ns: AtomicU64::new(0),
            cpu_ns: AtomicU64::new(0),
            nvdec_ns: AtomicU64::new(0),
            nvdec_deferred: AtomicU64::new(0),
            nvdec_wait_ns: AtomicU64::new(0),
            nvdec_run_ns: AtomicU64::new(0),
            t0: std::time::Instant::now(),
            cpu_seen: AtomicU64::new(0),
            nvdec_seen: AtomicU64::new(0),
            depth_sum: AtomicU64::new(0),
            pops: AtomicU64::new(0),
            cpu_taken: AtomicU64::new(0),
        }
    }

    /// Queue an item (blocks while full); false once closed.
    fn push(&self, f: Fetched) -> bool {
        let mut g = self.q.lock().unwrap();
        while g.0.len() >= self.cap && !g.1 {
            g = self.cv.wait(g).unwrap();
        }
        if g.1 {
            return false;
        }
        g.0.push_back(f);
        self.cv.notify_all();
        true
    }

    fn close(&self) {
        self.q.lock().unwrap().1 = true;
        self.cv.notify_all();
    }

    /// The oldest item an NVDEC session (`nvdec`) or a CPU worker decodes (NVDEC leaves the items only the CPU
    /// decodes); None once closed with none left.
    fn pop_oldest(&self, nvdec: bool) -> Option<Fetched> {
        let mut g = self.q.lock().unwrap();
        loop {
            let depth = g.0.len() as u64;
            if let Some(f) =
                g.0.iter()
                    .position(|f| !(nvdec && f.cpu_only))
                    .and_then(|i| g.0.remove(i))
            {
                self.depth_sum.fetch_add(depth, Relaxed);
                self.pops.fetch_add(1, Relaxed);
                self.cv.notify_all();
                return Some(f);
            }
            if g.1 {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    fn now_ns(&self) -> u64 {
        self.t0.elapsed().as_nanos() as u64
    }

    /// A kind's per-item estimate, or 0 (unknown) when it is older than STALE_NS.
    fn fresh(&self, ewma: &AtomicU64, seen: &AtomicU64) -> u64 {
        const STALE_NS: u64 = 100_000_000;
        if self.now_ns().saturating_sub(seen.load(Relaxed)) > STALE_NS {
            0
        } else {
            ewma.load(Relaxed)
        }
    }

    /// Record a kind's item time.
    fn note_kind(&self, nvdec: bool, ns: u64) {
        let (e, s) = if nvdec {
            (&self.nvdec_ns, &self.nvdec_seen)
        } else {
            (&self.cpu_ns, &self.cpu_seen)
        };
        Self::note(e, ns);
        s.store(self.now_ns(), Relaxed);
    }

    /// Whether CPU workers are measurably faster per item than NVDEC sessions.
    fn cpu_faster(&self) -> bool {
        let (c, n) = (
            self.fresh(&self.cpu_ns, &self.cpu_seen),
            self.fresh(&self.nvdec_ns, &self.nvdec_seen),
        );
        c > 0 && n > 0 && c < n
    }

    /// For a CPU worker next to NVDEC sessions.
    fn pop_for_cpu(&self) -> Option<Fetched> {
        if self.cpu_faster() {
            return self.pop_oldest(false);
        }
        let r = self.pop_slack(false);
        if r.is_some() {
            self.cpu_taken.fetch_add(1, Relaxed);
        }
        r
    }

    /// For an NVDEC session next to CPU workers.
    fn pop_for_nvdec(&self) -> Option<Fetched> {
        if !self.cpu_faster() {
            return self.pop_oldest(true);
        }
        let r = self.pop_slack(true);
        if r.is_some() {
            self.nvdec_deferred.fetch_add(1, Relaxed);
        }
        r
    }

    /// The oldest item whose batch has enough slack for a decode by this kind (its fresh estimate). NVDEC leaves
    /// the items only the CPU decodes, and a CPU worker takes those whatever their slack (no one else will).
    fn pop_slack(&self, nvdec: bool) -> Option<Fetched> {
        let (own, seen) = if nvdec {
            (&self.nvdec_ns, &self.nvdec_seen)
        } else {
            (&self.cpu_ns, &self.cpu_seen)
        };
        let mut g = self.q.lock().unwrap();
        loop {
            // Steps only grow along the queue, so the first feasible step is the earliest one.
            let mut i = 0;
            let mut last = None;
            while i < g.0.len() {
                let f = &g.0[i];
                if f.cpu_only {
                    if !nvdec {
                        break;
                    }
                } else if last == Some(f.batch.step) {
                    // (this step was found infeasible)
                } else if self.may_take(f.batch.step, self.fresh(own, seen)) {
                    break;
                } else {
                    last = Some(f.batch.step);
                }
                i += 1;
            }
            if i < g.0.len() {
                let f = g.0.remove(i);
                self.cv.notify_all();
                return f;
            }
            if g.1 {
                // Closed (the lane is going away, or IO ended): no deadlines left to protect; drain
                // oldest-first. Waiting for a feasible item here never returned once the consumer
                // stopped, keeping the lane's decoder threads (decoders, rings, VRAM) alive.
                let f =
                    g.0.iter()
                        .position(|f| !(nvdec && f.cpu_only))
                        .and_then(|i| g.0.remove(i));
                self.cv.notify_all();
                return f;
            }
            // Slack grows as the consumer advances; re-check on any change or after a moment.
            g = self.cv.wait_timeout(g, Duration::from_millis(2)).unwrap().0;
        }
    }

    /// Whether a decode of `own` ns of an item of `step` would finish (with a 1.5x margin) before
    /// the consumer needs that batch. Optimistic until both times are measured.
    fn may_take(&self, step: u64, own: u64) -> bool {
        let batch = self.batch_ns.load(Relaxed);
        if own == 0 || batch == 0 {
            return true;
        }
        let lead = step.saturating_sub(self.next.load(Relaxed)) as f64;
        lead * batch as f64 > 1.5 * own as f64
    }

    fn note(ewma: &AtomicU64, ns: u64) {
        let old = ewma.load(Relaxed);
        ewma.store(if old == 0 { ns } else { (old * 7 + ns) / 8 }, Relaxed);
    }
}

/// Closes the job queue when the IO stage ends (finished, failed or aborted with the lane).
struct CloseOnDrop(Arc<JobQueue>);
impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

struct Fetched {
    slot: usize,
    /// Only the CPU workers decode this item's codec (NVDEC sessions leave it).
    cpu_only: bool,
    batch: Arc<Batch>,
    /// The item's share of the media byte budget, returned when the item is dropped (decoded).
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
    item: Option<Item>,
    audio: Option<AudioItem>,
    /// Source rectangle [x, y, w, h] to output (crop + resize) instead of the whole frame.
    crop: Option<[f32; 4]>,
    /// Decoded pool: Fill (decode raw, convert from it, pool it) or Miss (hits never reach the
    /// decoders: the IO task completes them, next_batch serves them).
    pool: forebay_runtime::decoded_pool::HostUse<crate::video_pool::PooledClip>,
}

/// A batch's frames buffer: a pooled device buffer, or a host region (Device::Cpu).
enum BatchOut {
    Cuda(CudaSlice<u8>),
    Host(Arc<PinnedRegion>),
}

/// A pooled clip a batch slot is served from (slot, the clip's cell, the use's crop).
type PoolHit = (
    usize,
    Arc<forebay_runtime::decoded_pool::HostCell<crate::video_pool::PooledClip>>,
    Option<[f32; 4]>,
);

struct Batch {
    step: u64,
    /// Where its failed clips are recorded.
    log: forebay_runtime::failures::FailureLog,
    bucket: u32,
    /// (frames, height, width) of every slot.
    shape: (u32, u32, u32),
    short: AtomicUsize,
    /// Display-order frame number of every output frame, [B * frames] (-1 for failed slots).
    frame_index: Mutex<Vec<i64>>,
    /// Crop rectangle per slot (NaN when the whole frame is output).
    crops: Mutex<Vec<[f32; 4]>>,
    out: Mutex<Option<BatchOut>>,
    /// Address of `out`'s first byte (device, or host on the CPU).
    out_ptr: u64,
    /// Recorded on the lane stream once `out` may be written (its previous consumer is done;
    /// None: host output, free when handed out).
    writable: Option<CudaEvent>,
    /// Events recorded on decoder streams after this batch's copies.
    copies: Mutex<Vec<CudaEvent>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    rows: Mutex<Vec<u64>>,
    units: Mutex<Vec<u64>>,
    positions: Mutex<Vec<u64>>,
    starts: Mutex<Vec<f64>>,
    failed: Mutex<Vec<bool>>,
    /// Pinned float32 [B, C, S] audio for the batch (when configured).
    audio: Option<Arc<forebay_gpu::pinned::PinnedRegion>>,
    /// The feature windows, [B, rows, row_bytes], and the rows each slot really holds (when configured).
    feats: Vec<Arc<forebay_gpu::pinned::PinnedRegion>>,
    feat_len: Mutex<Vec<Vec<i64>>>,
    /// Slots served from the decoded pool (by next_batch, on the lane stream).
    hits: Mutex<Vec<PoolHit>>,
}

impl Drop for Batch {
    /// A batch that was never handed out: its buffer is freed after the decoders' writes to it, which are on streams
    /// of their own.
    fn drop(&mut self) {
        if let Some(BatchOut::Cuda(buf)) = self.out.get_mut().unwrap().take() {
            forebay_runtime::device::free_after(buf, self.copies.get_mut().unwrap().drain(..));
        }
    }
}

struct Session {
    ctx: Arc<CudaContext>,
    /// Padding colour outside the frame (crops / contain).
    pad: Option<[u8; 3]>,
    /// Decoders by (codec, output height, width): reused across clips.
    decoders: HashMap<(VideoCodec, (u32, u32)), Decoder>,
    stats: Arc<LaneStats>,
    /// Decoded pool fills: the conversion kernels (created on first use).
    kernels: Option<Arc<crate::video_pool::Kernels>>,
}

impl Session {
    /// The decoder for `codec` at output `size`; size (0, 0): raw output (decoded pool fills).
    fn decoder(&mut self, codec: VideoCodec, size: (u32, u32)) -> Option<&mut Decoder> {
        let c = match codec {
            VideoCodec::H264 => Codec::H264,
            VideoCodec::Hevc => Codec::Hevc,
            VideoCodec::Av1 => Codec::Av1,
            _ => return None,
        };
        if !self.decoders.contains_key(&(codec, size)) {
            let output = if size == (0, 0) {
                Output::Raw
            } else {
                Output::Rgb {
                    size: Some((size.1, size.0)),
                    planar: true,
                }
            };
            let cfg = DecoderConfig {
                output,
                pad: self.pad,
                ..Default::default()
            };
            let d = Decoder::new(self.ctx.clone(), c, cfg).ok()?;
            self.decoders.insert((codec, size), d);
        }
        self.decoders.get_mut(&(codec, size))
    }

    /// Decode one item into its slot; false on failure (the slot is zeroed).
    fn run(&mut self, f: &mut Fetched) -> bool {
        let b = f.batch.clone();
        let (frames, h, w) = b.shape;
        let size = (h, w);
        let frame_bytes = 3 * (h * w) as usize;
        let slot_off = f.slot * frames as usize * frame_bytes;
        let t_start = std::time::Instant::now();
        let row = b.rows.lock().unwrap()[f.slot];
        let pool = std::mem::replace(&mut f.pool, forebay_runtime::decoded_pool::HostUse::Miss);
        let filler = match pool {
            forebay_runtime::decoded_pool::HostUse::Fill(x) => Some(x),
            _ => None,
        };
        let kernels = match (&filler, &self.kernels) {
            (Some(_), None) => match crate::video_pool::Kernels::new(&self.ctx) {
                Ok(k) => {
                    self.kernels = Some(Arc::new(k));
                    self.kernels.clone()
                }
                Err(_) => None,
            },
            (Some(_), Some(k)) => Some(k.clone()),
            _ => None,
        };
        let mut filler = filler;
        let ok = (|| -> std::result::Result<(), String> {
            if injected(forebay_runtime::debug::Fault::Decode, row) {
                return Err(format!("injected decode failure (row {row})"));
            }
            let (ix, groups, bufs, shown, _) = f.item.as_mut().ok_or("no item")?;
            let v = ix.video.as_ref().ok_or("no video track")?;
            let codec = v.codec;
            let hevc_tid = forebay_index::annexb::hevc_max_temporal_id(&v.param_sets);
            let ctx = self.ctx.clone();
            let stats = self.stats.clone();
            let filling = filler.is_some();
            if filling && kernels.is_none() {
                return Err("decoded pool: conversion kernels unavailable".into());
            }
            let dec = self
                .decoder(codec, if filling { (0, 0) } else { size })
                .ok_or_else(|| format!("no decoder for {codec:?}"))?;
            dec.set_crop(if filling { None } else { f.crop });
            dec.set_turn(v.turn);
            let stream = dec.stream().clone();
            let st0 = dec.stats();
            if let Some(ev) = &b.writable {
                stream.wait(ev).map_err(|e| e.to_string())?;
            }
            // Frames by pts as they come out (display order within each run).
            let mut got: HashMap<i64, forebay_gpu::Frame> = HashMap::new();
            for (g, buf) in groups.iter().zip(bufs.iter_mut()) {
                let lo = *g.keep.first().ok_or("empty group")?;
                let hi = *g.keep.last().ok_or("empty group")? + 1;
                dec.set_keep(Some(lo..hi));
                dec.feed(&v.param_sets, None)
                    .map_err(|e| format!("decode: {e}"))?;
                let mut tmp = Vec::new();
                let (mut fed, mut lead) = (0u64, 0u64);
                let first_group = std::ptr::eq(g, groups.iter().min_by_key(|g| g.keep[0]).unwrap());
                for &(pi, off) in &g.video {
                    let pkt = &mut buf[off as usize..off as usize + v.packets.size[pi] as usize];
                    let pts = Some(v.packets.pts[pi]);
                    // 4-byte length prefixes become start codes in place (every packet, so the
                    // buffer is uniformly Annex-B for verify).
                    let mut nls = v.nal_length_size;
                    if nls == 4 {
                        forebay_index::annexb::convert_in_place(pkt).map_err(|e| e.to_string())?;
                        nls = 0;
                    }
                    if skippable(g, v, pi, pkt, nls, hevc_tid) {
                        stats.packets_dropped.fetch_add(1, Relaxed);
                        continue;
                    }
                    fed += 1;
                    lead += (v.packets.pts[pi] < g.keep[0]) as u64;
                    match nls {
                        0 => dec.feed(pkt, pts).map_err(|e| format!("decode: {e}"))?,
                        n => {
                            tmp.clear();
                            forebay_index::annexb::append(&mut tmp, pkt, n)
                                .map_err(|e| e.to_string())?;
                            dec.feed(&tmp, pts).map_err(|e| format!("decode: {e}"))?
                        }
                    }
                }
                stats.packets_fed.fetch_add(fed, Relaxed);
                stats.lead_in.fetch_add(lead, Relaxed);
                if first_group {
                    stats.lead_in_first.fetch_add(lead, Relaxed);
                }
                dec.finish().map_err(|e| format!("decode: {e}"))?;
                while let Some(fr) = dec.next_frame() {
                    match fr.pts {
                        Some(p) if g.keep.binary_search(&p).is_ok() && !got.contains_key(&p) => {
                            got.insert(p, fr);
                        }
                        _ => dec.recycle(fr),
                    }
                }
            }
            if let (Some(fl), Some(kn)) = (filler.take(), &kernels) {
                // Pool fill: the raw frames become the clip; the slot is converted from them with
                // this use's crop (the kernel the unpooled path runs, on the same samples).
                let color = dec.color();
                let mut raw: HashMap<i64, Arc<crate::video_pool::PooledFrame>> = HashMap::new();
                let mut frames = Vec::with_capacity(shown.len());
                for (k, p) in shown.iter().enumerate() {
                    if !raw.contains_key(p) {
                        let fr = got.remove(p).ok_or_else(|| {
                            format!("frame pts {p} not decoded (got {} frames)", got.len())
                        })?;
                        raw.insert(
                            *p,
                            Arc::new(crate::video_pool::PooledFrame {
                                data: fr.data,
                                width: fr.width,
                                height: fr.height,
                                format: fr.format,
                                color,
                            }),
                        );
                    }
                    let pf = raw[p].clone();
                    let dst = b.out_ptr + (slot_off + k * frame_bytes) as u64;
                    kn.convert(&stream, &pf, f.crop, dst, (h, w))?;
                    frames.push(pf);
                }
                let ready = stream.record_event(None).map_err(|e| e.to_string())?;
                fl.put(Arc::new(crate::video_pool::PooledClip::new(frames, ready)));
            }
            for (k, p) in shown.iter().enumerate() {
                if filling {
                    break;
                }
                let fr = got.get(p).ok_or_else(|| {
                    format!(
                        "frame pts {p} not decoded (got {} frames, groups {})",
                        got.len(),
                        groups.len()
                    )
                })?;
                let (src, _s) = fr.data.device_ptr(&stream);
                let dst = b.out_ptr + (slot_off + k * frame_bytes) as u64;
                // SAFETY: both ranges are frame_bytes long device memory (the frame is planar RGB at
                // the output size; the slot lies inside the batch buffer); ordered on the decoder
                // stream after the frame was written and after the buffer became writable.
                let r =
                    unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, frame_bytes, stream.cu_stream()) };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(format!("copy: {r:?}"));
                }
            }
            if f.slot == 0 && !filling && forebay_runtime::debug::verify_enabled() {
                verify(&ctx, size, v, ix, groups, bufs, shown, &got, &stream)?;
            }
            for (_, fr) in got.drain() {
                dec.recycle(fr);
            }
            let st1 = dec.stats();
            stats
                .nvdec_call_ns
                .fetch_add(st1.decode_call_ns - st0.decode_call_ns, Relaxed);
            stats
                .frame_output_ns
                .fetch_add(st1.output_ns - st0.output_ns, Relaxed);
            let ev = self.ctx.new_event(None).map_err(|e| e.to_string())?;
            ev.record(&stream).map_err(|e| e.to_string())?;
            b.copies.lock().unwrap().push(ev);
            Ok(())
        })();
        if let Err(e) = &ok {
            b.log.record(b.step, row, Why::decode(e));
        }
        self.stats
            .decode_ns
            .fetch_add(t_start.elapsed().as_nanos() as u64, Relaxed);
        if ok.is_err() {
            // A clip that failed part-way leaves its decoder mid-stream: pictures still queued in
            // the parser would be displayed by the next clip's flush against a decoder that may
            // since have been reconfigured or rebuilt for another size (a segfault in libnvcuvid).
            // Drop this session's decoders; the next clip creates fresh ones. The slot's frames are
            // zeroed on a stream of the lane's own below (never the default stream: work there is a
            // global sync point for every other stream, the training loop's included), so wait for the
            // decoders' streams first.
            for d in self.decoders.values() {
                let _ = d.stream().synchronize();
            }
            self.decoders.clear();
            let n = frames as usize * frame_bytes;
            if let Ok(stream) = self.ctx.new_stream() {
                if let Some(ev) = &b.writable {
                    let _ = stream.wait(ev);
                }
                // SAFETY: the slot is n bytes inside the batch buffer.
                let _ = unsafe {
                    sys::cuMemsetD8Async(b.out_ptr + slot_off as u64, 0, n, stream.cu_stream())
                };
                if let Ok(ev) = self.ctx.new_event(None) {
                    let _ = ev.record(&stream);
                    b.copies.lock().unwrap().push(ev);
                }
            }
        }
        ok.is_ok()
    }
}

/// Debug check (forebay.debug(verify=True)): every output frame equals that frame decoded on its own with a
/// fresh decoder from a single-frame plan. Validates grouping, keep lists and frame selection.
#[allow(clippy::too_many_arguments)]
fn verify(
    ctx: &Arc<CudaContext>,
    size: (u32, u32),
    v: &VideoTrack,
    ix: &MediaIndex,
    groups: &[FrameGroup],
    bufs: &[BufMut],
    shown: &[i64],
    got: &HashMap<i64, forebay_gpu::Frame>,
    stream: &Arc<CudaStream>,
) -> std::result::Result<(), String> {
    stream.synchronize().map_err(|e| e.to_string())?;
    let codec = match v.codec {
        VideoCodec::H264 => Codec::H264,
        VideoCodec::Av1 => Codec::Av1,
        _ => Codec::Hevc,
    };
    let cfg = DecoderConfig {
        output: Output::Rgb {
            size: Some((size.1, size.0)),
            planar: true,
        },
        ..Default::default()
    };
    // The decoded frame `p` of run `g1` (fresh decoder, every packet fed), from the item's bytes.
    let decode_ref = |g1: &FrameGroup, p: i64| -> std::result::Result<Option<Vec<u8>>, String> {
        // The bytes: inside the item group that covers this run (already converted to Annex-B in
        // place when the track uses 4-byte lengths). None: the item did not read them.
        let Some((gi, g)) = groups
            .iter()
            .enumerate()
            .find(|(_, g)| g.range.start <= g1.range.start && g1.range.end <= g.range.end)
        else {
            return Ok(None);
        };
        let buf = &bufs[gi];
        let mut d = Decoder::new(ctx.clone(), codec, cfg).map_err(|e| e.to_string())?;
        d.set_keep(Some(p..p + 1));
        d.feed(&v.param_sets, None).map_err(|e| e.to_string())?;
        let mut tmp = Vec::new();
        for &(pi, off) in &g1.video {
            let at = (g1.range.start - g.range.start + off) as usize;
            let pkt = &buf[at..at + v.packets.size[pi] as usize];
            let pts = Some(v.packets.pts[pi]);
            match v.nal_length_size {
                0 | 4 => d.feed(pkt, pts).map_err(|e| e.to_string())?,
                n => {
                    tmp.clear();
                    forebay_index::annexb::append(&mut tmp, pkt, n).map_err(|e| e.to_string())?;
                    d.feed(&tmp, pts).map_err(|e| e.to_string())?
                }
            }
        }
        d.finish().map_err(|e| e.to_string())?;
        let fr = d.next_frame().ok_or("verify: no frame")?;
        let mut want = vec![0u8; fr.data.len()];
        d.stream()
            .memcpy_dtoh(&fr.data, want.as_mut_slice())
            .map_err(|e| e.to_string())?;
        Ok(Some(want))
    };
    let (mut bad, mut unverifiable) = (0, 0);
    for p in shown {
        let one = plan_frames(ix, &[v.time_base.seconds(*p)]).map_err(|e| e.to_string())?;
        let g1 = one[0].clone();
        if g1.keep != [*p] {
            return Err(format!(
                "verify: single plan keeps {:?}, wanted {p}",
                g1.keep
            ));
        }
        let mut have = vec![0u8; got[p].data.len()];
        stream
            .memcpy_dtoh(&got[p].data, have.as_mut_slice())
            .map_err(|e| e.to_string())?;
        let want = decode_ref(&g1, *p)?.ok_or("verify: no covering group")?;
        if want == have {
            continue;
        }
        // A run starting at a mid-stream keyframe may be an open GOP's CRA: decoded fresh from
        // there, pictures after it can differ from a decode with the preceding GOP (encoders do not
        // all keep trailing pictures off leading ones). Retry from one keyframe earlier when the item
        // read those bytes; otherwise the frame cannot be verified on its own.
        let first = g1.video[0].0;
        let wider = (first > 0)
            .then(|| (0..first).rev().find(|&j| v.packets.key[j]))
            .flatten()
            .map(|j| {
                let last = g1.video.last().unwrap().0;
                let lo = (j..=last).map(|i| v.packets.pos[i]).min().unwrap();
                let hi = (j..=last).map(|i| v.packets.end(i)).max().unwrap();
                FrameGroup {
                    range: lo..hi,
                    video: (j..=last).map(|i| (i, v.packets.pos[i] - lo)).collect(),
                    keep: g1.keep.clone(),
                }
            });
        match wider.map(|w| decode_ref(&w, *p)).transpose()?.flatten() {
            Some(w) if w == have => {}
            Some(w) => {
                let diff = w.iter().zip(&have).filter(|(a, b)| a != b).count();
                log::error!(
                    "verify: pts {p} mismatches in {diff} of {} bytes (also decoded from the \
                     previous keyframe)",
                    w.len()
                );
                bad += 1;
            }
            None if first > 0 => unverifiable += 1,
            None => {
                log::error!("verify: pts {p} mismatches (run from the first keyframe)");
                bad += 1;
            }
        }
    }
    log::debug!(
        "verify: {} frames, {bad} mismatches, {unverifiable} unverifiable on their own (open GOP)",
        shown.len()
    );
    if bad > 0 {
        Err(format!("verify: {bad} mismatching frames"))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn session_thread(
    ctx: Arc<CudaContext>,
    jobs: Arc<JobQueue>,
    hybrid: bool,
    pad: Option<[u8; 3]>,
    done: SyncSender<Arc<Batch>>,
    audio: Option<(u32, u32, usize)>,
    stats: Arc<LaneStats>,
) -> std::result::Result<(), String> {
    ctx.bind_to_thread()
        .map_err(|e| format!("binding the CUDA context: {e}"))?;
    let mut s = Session {
        ctx,
        pad,
        decoders: HashMap::new(),
        stats,
        kernels: None,
    };
    loop {
        let tw = std::time::Instant::now();
        let job = if hybrid {
            jobs.pop_for_nvdec()
        } else {
            jobs.pop_oldest(true)
        };
        jobs.nvdec_wait_ns
            .fetch_add(tw.elapsed().as_nanos() as u64, Relaxed);
        let Some(mut f) = job else {
            return Ok(());
        };
        let t0 = std::time::Instant::now();
        let ok = f.item.is_some() && {
            let _s = forebay_core::trace::span(c"video.nvdec.clip").arg("step", f.batch.step);
            s.run(&mut f)
        };
        let run = t0.elapsed().as_nanos() as u64;
        jobs.nvdec_run_ns.fetch_add(run, Relaxed);
        if ok && hybrid {
            jobs.note_kind(true, run);
        }
        if !complete(f, ok, audio, &s.stats, &done) {
            return Ok(());
        }
    }
}

/// A pool hit's item: planned (its start time is reported); a failed plan fails the slot.
fn item_ok(f: &Fetched) -> bool {
    f.item.is_some()
}

/// After an item was decoded (or failed): its audio, start time / failure flags, and the batch
/// handed on once its last item is done. False once the lane is gone.
fn complete(
    f: Fetched,
    ok: bool,
    audio: Option<(u32, u32, usize)>,
    stats: &LaneStats,
    done: &SyncSender<Arc<Batch>>,
) -> bool {
    let b = f.batch.clone();
    if let (Some((rate, ch, n)), Some(region)) = (audio, &b.audio) {
        // SAFETY: slot `f.slot` owns floats [slot * ch * n, + ch * n) of the batch's pinned audio
        // buffer (sized B * ch * n); no other item writes there.
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                (region.as_ptr() as *mut f32).add(f.slot * ch as usize * n),
                ch as usize * n,
            )
        };
        let decoded = (|| {
            let a = f.audio.as_ref()?;
            let (ix, ..) = f.item.as_ref()?;
            let track = &ix.audio[a.track];
            let mut dec = forebay_index::audio::TrackDecoder::new(track).ok()?;
            dec.decode_cut(track, &a.cut, a.buf.as_ref()?).ok()
        })();
        match decoded {
            Some(pcm) if ok => forebay_codec::audio::resample_into(&pcm, rate, ch, out),
            _ => out.fill(0.0),
        }
    }
    if !ok {
        stats.failed.fetch_add(1, Relaxed);
        b.fails.fetch_add(1, Relaxed);
        b.failed.lock().unwrap()[f.slot] = true;
        b.starts.lock().unwrap()[f.slot] = f64::NAN;
    } else if let Some((.., t0)) = &f.item {
        b.starts.lock().unwrap()[f.slot] = *t0;
    }
    drop(f);
    !(b.left.fetch_sub(1, Relaxed) == 1 && done.send(b).is_err())
}

/// CPU decode worker thread (libavcodec; see video_cpu).
#[allow(clippy::too_many_arguments)]
fn cpu_thread(
    ctx: Option<Arc<CudaContext>>,
    jobs: Arc<JobQueue>,
    hybrid: bool,
    nice: i32,
    threads: usize,
    pad: Option<[u8; 3]>,
    done: SyncSender<Arc<Batch>>,
    audio: Option<(u32, u32, usize)>,
    stats: Arc<LaneStats>,
) -> std::result::Result<(), String> {
    if let Some(c) = &ctx {
        c.bind_to_thread()
            .map_err(|e| format!("binding the CUDA context: {e}"))?;
    }
    if hybrid && nice != 0 {
        lower_priority(nice);
    }
    let mut w = crate::video_cpu::CpuWorker::new(ctx, pad, threads)?;
    loop {
        let job = if hybrid {
            jobs.pop_for_cpu()
        } else {
            jobs.pop_oldest(false)
        };
        let Some(mut f) = job else {
            return Ok(());
        };
        let t0 = std::time::Instant::now();
        let ok = f.item.is_some() && cpu_run(&mut w, &mut f, &stats);
        if ok {
            jobs.note_kind(false, t0.elapsed().as_nanos() as u64);
        }
        if !complete(f, ok, audio, &stats, &done) {
            return Ok(());
        }
    }
}

fn cpu_run(w: &mut crate::video_cpu::CpuWorker, f: &mut Fetched, stats: &LaneStats) -> bool {
    use crate::video_cpu::Target;
    use std::borrow::Cow;
    let t = std::time::Instant::now();
    let b = f.batch.clone();
    let (frames, h, wd) = b.shape;
    let frame_bytes = 3 * (h * wd) as usize;
    let slot_off = f.slot * frames as usize * frame_bytes;
    let row = b.rows.lock().unwrap()[f.slot];
    let r = (|| -> std::result::Result<(), String> {
        if injected(forebay_runtime::debug::Fault::Decode, row) {
            return Err(format!("injected decode failure (row {row})"));
        }
        let (ix, groups, bufs, shown, _) = f.item.as_mut().ok_or("no item")?;
        let v = ix.video.as_ref().ok_or("no video track")?;
        let hevc_tid = forebay_index::annexb::hevc_max_temporal_id(&v.param_sets);
        if let (Some(st), Some(ev)) = (w.stream(), &b.writable) {
            st.wait(ev).map_err(|e| e.to_string())?;
        }
        let mut targets: HashMap<i64, Target> = HashMap::new();
        for (k, p) in shown.iter().enumerate() {
            targets
                .entry(*p)
                .or_insert_with(|| Target { dst: Vec::new() })
                .dst
                .push(b.out_ptr + (slot_off + k * frame_bytes) as u64);
        }
        let nls = v.nal_length_size;
        for (g, buf) in groups.iter().zip(bufs.iter_mut()) {
            if nls == 4 {
                for &(pi, off) in &g.video {
                    let pkt = &mut buf[off as usize..off as usize + v.packets.size[pi] as usize];
                    forebay_index::annexb::convert_in_place(pkt).map_err(|e| e.to_string())?;
                }
            }
        }
        let fed_nls = if nls == 4 { 0 } else { nls };
        let mut runs = Vec::with_capacity(groups.len());
        let (mut fed, mut dropped) = (0u64, 0u64);
        for (g, buf) in groups.iter().zip(bufs.iter()) {
            let mut aus = Vec::with_capacity(g.video.len());
            for &(pi, off) in &g.video {
                let pkt = &buf[off as usize..off as usize + v.packets.size[pi] as usize];
                let pts = v.packets.pts[pi];
                if g.keep.binary_search(&pts).is_err()
                    && non_reference(v.codec, pkt, fed_nls, hevc_tid)
                {
                    dropped += 1;
                    continue;
                }
                fed += 1;
                let au = if fed_nls == 0 {
                    Cow::Borrowed(pkt)
                } else {
                    let mut tmp = Vec::new();
                    forebay_index::annexb::append(&mut tmp, pkt, fed_nls)
                        .map_err(|e| e.to_string())?;
                    Cow::Owned(tmp)
                };
                aus.push((au, pts));
            }
            runs.push((v.param_sets.clone(), aus));
        }
        stats.packets_fed.fetch_add(fed, Relaxed);
        stats.packets_dropped.fetch_add(dropped, Relaxed);
        let filler =
            match std::mem::replace(&mut f.pool, forebay_runtime::decoded_pool::HostUse::Miss) {
                forebay_runtime::decoded_pool::HostUse::Fill(x) => Some(x),
                _ => None,
            };
        let n = {
            let _s = forebay_core::trace::span(c"video.cpu.clip").arg("frames", frames as u64);
            w.decode(
                v.codec,
                &v.extradata,
                runs,
                &targets,
                (h, wd),
                f.crop,
                v.turn,
                filler.is_some(),
            )?
        };
        if n != frames as usize {
            return Err(format!("CPU decode produced {n} of {frames} frames"));
        }
        if let Some(fl) = filler {
            // Pool fill: the uploaded raw frames (the layout NVDEC fills use) become the clip.
            let mut kept = w.take_kept();
            let mut raw: HashMap<i64, Arc<crate::video_pool::PooledFrame>> = HashMap::new();
            let mut clip = Vec::with_capacity(shown.len());
            for p in shown.iter() {
                if !raw.contains_key(p) {
                    let pf = kept
                        .remove(p)
                        .ok_or_else(|| format!("frame pts {p} not kept"))?;
                    raw.insert(*p, Arc::new(pf));
                }
                clip.push(raw[p].clone());
            }
            let st = w.stream().ok_or("the decoded pool needs a CUDA device")?;
            let ready = st.record_event(None).map_err(|e| e.to_string())?;
            fl.put(Arc::new(crate::video_pool::PooledClip::new(clip, ready)));
        }
        if let Some(st) = w.stream() {
            let ev = st.record_event(None).map_err(|e| e.to_string())?;
            b.copies.lock().unwrap().push(ev);
        }
        Ok(())
    })();
    stats.cpu_items.fetch_add(1, Relaxed);
    stats
        .cpu_decode_ns
        .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    if let Err(e) = &r {
        b.log.record(b.step, row, Why::decode(e));
        // Zero the slot (replaced by another item's frames at hand-out).
        let n = frames as usize * frame_bytes;
        match (w.stream(), &b.writable) {
            (Some(st), Some(wr)) => {
                // SAFETY: the slot is n bytes inside the batch buffer; ordered after `writable`.
                unsafe {
                    let _ = st.wait(wr);
                    cudarc::driver::sys::cuMemsetD8Async(
                        b.out_ptr + slot_off as u64,
                        0,
                        n,
                        st.cu_stream(),
                    );
                }
                if let Ok(ev) = st.record_event(None) {
                    b.copies.lock().unwrap().push(ev);
                }
            }
            // SAFETY: host output: the slot is n bytes of the batch's region, this item's alone.
            _ => unsafe { std::ptr::write_bytes((b.out_ptr as *mut u8).add(slot_off), 0, n) },
        }
    }
    r.is_ok()
}

pub struct VideoLane {
    /// The run of the join's shared groups ([`forebay_source::Feed::generation`]; 0 outside a join): its joined
    /// parts' keys.
    generation: u64,
    /// Fed by a media plan ([`VideoLane::new_media`]): every slot of a batch is planned.
    media: bool,
    jobs: Arc<JobQueue>,
    last_batch: Option<std::time::Instant>,
    cfg: VideoConfig,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    /// Window plans: the scheduler of the window reads (a range cache under `sched`).
    window_sched: Option<Scheduler>,
    /// Set by a decode thread that panicked (next_batch reports it).
    panicked: Arc<Mutex<Option<String>>>,
    /// The lane's CUDA state (None on Device::Cpu: no context is ever created).
    cuda: Option<VideoCuda>,
    /// Device::Cpu: the host frame regions back to the IO stage (from the consumer's HostTensor).
    frames_free: Option<HostFree>,
    done_rx: Receiver<Arc<Batch>>,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    n: u64,
    /// Host free list (pinned for an upload; plain host memory on the CPU) and shape (C, S) for
    /// audio.
    audio_free: Option<HostFree>,
    audio_shape: Option<(u32, usize)>,
    /// Host free list of the feature windows' batch buffers (`VideoConfig::feats`).
    feat_free: Vec<HostFree>,
    /// The consumer in next_batch (the output buffers grow when it holds them all).
    waiting: Waiting,
    stats: Arc<LaneStats>,
    index_stats: Arc<IndexStats>,
    facts: Facts,
    /// Each batch's epochs and real items.
    epochs: forebay_runtime::BatchEpochs<Box<dyn Units>>,
}

/// A video lane's CUDA state: context, lane stream, output pools, audio uploads, decoded pool.
struct VideoCuda {
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    pool: BufferPool,
    /// Device pool for audio.
    audio_pool: Option<BufferPool>,
    /// Pinned audio buffers whose upload is in flight.
    inflight: std::collections::VecDeque<(CudaEvent, Arc<PinnedRegion>)>,
    /// Device pool and uploads in flight of the feature windows.
    feat_pool: Vec<BufferPool>,
    feat_inflight: std::collections::VecDeque<(CudaEvent, usize, Arc<PinnedRegion>)>,
    /// Decoded pool: the kernels hits are converted with (on the lane stream).
    pool_kernels: Option<crate::video_pool::Kernels>,
    /// The batches' fields on the GPU.
    uploads: forebay_runtime::device::Uploads,
}

/// What the lane is reading (for `explain`).
#[derive(Debug, Clone)]
pub struct Facts {
    pub source: SourceKind,
    pub videos: u64,
    pub units: u64,
    pub objects: u64,
    pub media_bytes: u64,
    pub classes: Vec<String>,
    pub shapes: Vec<(u32, u32, u32)>,
    /// Videos per bucket.
    pub bucket_videos: Vec<u64>,
    pub remote: bool,
}

/// One item between the planning and decoding stages.
struct Planned {
    ix: Arc<MediaIndex>,
    groups: Vec<FrameGroup>,
    shown: Vec<i64>,
    t0: f64,
    short: bool,
    aud: Option<AudioItem>,
    crop: Option<[f32; 4]>,
    frame_index: Vec<i64>,
    /// The clip starts on a keyframe; its span (s).
    aligned: bool,
    span: f64,
}

/// A rank's clip stream: (index in the stream, planner item, bucket), in step order. A lane fed from outside
/// ([`VideoLane::new_media`]) numbers its steps' slots `step * batch + slot`.
pub type ClipFeed = Box<dyn Iterator<Item = (u64, PlanItem, u32)> + Send>;
type Feed = ClipFeed;

/// Bytes of the pieces clips are read in through the disk cache: each piece is an entry, found again
/// by later clips of its video (their byte ranges differ from epoch to epoch).
const DISK_CHUNK: u64 = 1 << 20;

/// `ranges` of `obj` (inside its video's `media`), read as the [`DISK_CHUNK`] pieces of the media
/// that cover them (forebay_runtime::plan_cache::chunk_cover) and copied out, one buffer per range.
async fn read_chunked(
    sched: &Scheduler,
    obj: &Arc<str>,
    media: std::ops::Range<u64>,
    ranges: &[std::ops::Range<u64>],
) -> Vec<std::result::Result<BufMut, forebay_io::Error>> {
    let mut pieces: Vec<std::ops::Range<u64>> = ranges
        .iter()
        .flat_map(|r| {
            forebay_runtime::plan_cache::chunk_cover(media.clone(), r.clone(), DISK_CHUNK)
        })
        .collect();
    pieces.sort_by_key(|p| p.start);
    pieces.dedup();
    let got = sched
        .read_many(
            pieces
                .iter()
                .map(|p| Read::new(obj.clone(), p.clone()))
                .collect(),
        )
        .await;
    let mut out = Vec::with_capacity(ranges.len());
    for r in ranges {
        let fatal = |e: String| forebay_io::Error::new(forebay_io::ErrorKind::Fatal, e);
        let mut b = match sched.arena().alloc((r.end - r.start) as usize).await {
            Ok(b) => b,
            Err(e) => {
                out.push(Err(fatal(e.to_string())));
                continue;
            }
        };
        let i0 = pieces.partition_point(|p| p.end <= r.start);
        let (mut res, mut at) = (Ok(()), r.start);
        for (p, g) in pieces[i0..].iter().zip(&got[i0..]) {
            if p.start >= r.end {
                break;
            }
            match g {
                Ok(g) => {
                    let (a, e) = (r.start.max(p.start), r.end.min(p.end));
                    b[(a - r.start) as usize..(e - r.start) as usize]
                        .copy_from_slice(&g[(a - p.start) as usize..(e - p.start) as usize]);
                    at = e;
                }
                Err(e) => {
                    res = Err(e.clone());
                    break;
                }
            }
        }
        if res.is_ok() && at < r.end {
            // (a range outside its video's media: never filled)
            res = Err(fatal(format!("{obj}: {r:?} outside the video's bytes")));
        }
        out.push(res.map(|()| b));
    }
    out
}

/// The codecs a lane's decoders take: its CPU workers every codec libavcodec decodes here, its NVDEC sessions
/// the codecs the lane feeds NVDEC (H.264, HEVC, AV1) that this GPU's NVDEC decodes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Decoders {
    cpu: bool,
    /// The codecs NVDEC takes, 4:4:4 or not, at which frame sizes.
    nvdec: Vec<(VideoCodec, bool, forebay_gpu::FrameSizes)>,
}

impl Decoders {
    /// A lane's decoders: CPU workers (`cpu`), and NVDEC sessions on `ctx`'s GPU.
    fn new(cpu: bool, nvdec: Option<&Arc<CudaContext>>) -> Result<Self> {
        let mut out = Decoders {
            cpu,
            nvdec: Vec::new(),
        };
        if let Some(ctx) = nvdec {
            for (v, c) in [
                (VideoCodec::H264, Codec::H264),
                (VideoCodec::Hevc, Codec::Hevc),
                (VideoCodec::Av1, Codec::Av1),
            ] {
                for c444 in [false, true] {
                    let sizes = c
                        .supported(ctx, c444)
                        .map_err(|e| Error::Other(format!("NVDEC's {} support: {e}", v.name())))?;
                    out.nvdec.extend(sizes.map(|s| (v, c444, s)));
                }
            }
        }
        Ok(out)
    }

    fn takes(&self, v: &VideoTrack) -> bool {
        !self.cpu_only(v) || (self.cpu && crate::video_cpu::cpu_codec(v.codec).is_some())
    }

    /// Whether only the CPU workers decode `v`: NVDEC takes neither its codec, its chroma nor its frame size.
    fn cpu_only(&self, v: &VideoTrack) -> bool {
        let c444 = v.chroma == forebay_index::Chroma::Yuv444;
        let (w, h) = v.stored_size();
        !self
            .nvdec
            .iter()
            .any(|(c, c4, s)| (*c, *c4) == (v.codec, c444) && s.hold(w, h))
    }

    /// Why no decoder of the lane takes the video `v` of `row`.
    fn refusal(&self, row: u64, v: &VideoTrack) -> String {
        let (w, h) = v.stored_size();
        format!(
            "video lane: row {row} is {w}x{h} {} video, which this GPU's NVDEC does not decode; decode it on the CPU \
             (decode=forebay.VideoDecode.CPU or AUTO), or transcode it to H.264 when priming \
             (forebay.prime(..., transcode={{column: forebay.writer.Video()}}))",
            v.codec.name()
        )
    }
}

/// A video's index and timeline.
type Indexed = (Arc<MediaIndex>, Arc<forebay_index::Timeline>);

/// The index of `row`'s video in the camera that sets the clips' starts (None: the lane's own).
async fn on_clock(
    clock: &Option<Arc<Indexes>>,
    row: u64,
) -> Option<std::result::Result<Indexed, Why>> {
    let c = clock.as_ref()?;
    Some(c.get(row).await.and_then(|ix| {
        let tl = c
            .timeline(row, &ix)
            .filter(|t| !t.pts.is_empty())
            .ok_or_else(|| Why::decode("its video track holds no frames"))?;
        Ok((ix, tl))
    }))
}

/// Plan one item's clip from its media index: the frames to show, the packet groups to read and
/// decode, the crop and the audio cut (an error: unplannable). Counts into `stats`; a video no decoder of
/// the lane takes is reported into `refused` (the lane's error).
#[allow(clippy::too_many_arguments)]
fn plan_clip(
    decoders: &Decoders,
    refused: &Mutex<Option<String>>,
    ix: std::result::Result<Arc<MediaIndex>, Why>,
    tl: Option<Arc<forebay_index::Timeline>>,
    clock: Option<std::result::Result<Indexed, Why>>,
    it: &PlanItem,
    frames: u32,
    shape_hw: (u32, u32),
    spacing: Spacing,
    crops: Option<&Crops>,
    unit_clamp: Option<&Vec<(f64, f64)>>,
    crop_jitter: (f32, f32),
    fit: Fit,
    short_policy: Short,
    audio_secs: Option<f64>,
    stats: &LaneStats,
) -> std::result::Result<Planned, Why> {
    let row = it.span.sample;
    let ix = ix?;
    let v = ix
        .video
        .as_ref()
        .ok_or_else(|| Why::decode("no video track"))?;
    let tl = tl
        .filter(|_| !v.packets.pts.is_empty())
        .ok_or_else(|| Why::decode("its video track holds no frames"))?;
    // (a video no decoder takes is a failed sample; one the lane's own decoders lack stops the lane)
    if let Some(what) = v.undecodable() {
        return Err(Why::decode(format!(
            "{what}: convert it (ffmpeg -i in -c:v libx264 -pix_fmt yuv420p out.mp4)"
        )));
    }
    if !decoders.takes(v) {
        let why = decoders.refusal(row, v);
        refused.lock().unwrap().get_or_insert_with(|| why.clone());
        return Err(Why::decode(why));
    }
    let clamp = unit_clamp.and_then(|c| c.get(it.unit as usize).copied());
    let anchored = matches!(spacing, Spacing::Offsets(_));
    let clock = clock
        .transpose()
        .map_err(|e| e.within("the first camera's video, which sets the clip's start"))?;
    let clock = clock
        .as_ref()
        .and_then(|(ix, tl)| Some((ix.video.as_ref()?, &**tl)));
    let ct = clip_times(v, &tl, clock, frames, spacing, &it.selection, clamp);
    // The clip's time: its first output frame's presentation time, so the audio and tensor windows line up
    // with the frames shown (the drawn start falls between frames); with offsets, the anchor.
    let t0 = if anchored {
        ct.t0
    } else {
        ct.shown.first().map_or(ct.t0, |&p| v.time_base.seconds(p))
    };
    // Frame numbers (display order) of the shown pts.
    let sorted = &tl.pts;
    let frame_index: Vec<i64> = ct
        .shown
        .iter()
        .zip(&ct.padded)
        .map(|(p, &pad)| {
            if pad {
                -1
            } else {
                sorted.binary_search(p).map_or(-1, |i| i as i64)
            }
        })
        .collect();
    let crop = crops
        .and_then(|c| {
            let bx = match c {
                Crops::PerVideo(b) => *b.get(row as usize)?,
                Crops::PerUnit(b) => *b.get(it.unit as usize)?,
            };
            crop_rect(bx, (shape_hw.0, shape_hw.1), crop_jitter, &it.keys)
        })
        .or_else(|| {
            // fit="contain" without boxes: the whole frame, expanded to the output aspect (the
            // padding colour around it: letterbox / pillarbox bars).
            (fit == Fit::Contain)
                .then(|| {
                    crop_rect(
                        [0.0, 0.0, v.width as f32, v.height as f32],
                        (shape_hw.0, shape_hw.1),
                        (0.0, 0.0),
                        &it.keys,
                    )
                })
                .flatten()
        });
    if ct.too_short && short_policy == Short::Skip {
        return Err(Why::decode("shorter than the clip"));
    }
    let groups =
        forebay_index::plan_frames_ordered(&ix, &tl.order, &ct.times).map_err(Why::decode)?;
    let distinct: u64 = groups.iter().map(|g| g.keep.len() as u64).sum();
    stats.frames_distinct.fetch_add(distinct, Relaxed);
    stats.frames_out.fetch_add(frames as u64, Relaxed);
    stats.gop_us.fetch_add((ct.gop * 1e6) as u64, Relaxed);
    stats.clip_us.fetch_add((ct.span * 1e6) as u64, Relaxed);
    stats.keyframe_aligned.fetch_add(ct.aligned as u64, Relaxed);
    stats.items.fetch_add(1, Relaxed);
    stats
        .src_pixels
        .fetch_add(v.width as u64 * v.height as u64, Relaxed);
    let aud = audio_secs.and_then(|secs| {
        let cp = forebay_index::plan_clip(&ix, t0, t0 + secs).ok()?;
        let cut = cp
            .audio
            .into_iter()
            .find(|c| forebay_codec::audio::supported(&ix.audio[c.track].codec))?;
        Some(AudioItem {
            track: cut.track,
            cut,
            range: cp.range,
            buf: None,
        })
    });
    Ok(Planned {
        ix: ix.clone(),
        groups,
        shown: ct.shown,
        t0,
        short: ct.short,
        aud,
        crop,
        frame_index,
        aligned: ct.aligned,
        span: ct.span,
    })
}

/// The rank's item stream from step `start`: (index in the stream, planner item, bucket). Bucketed: every
/// batch one bucket, scanned in stream order.
/// The rank's item stream from `start` (window plans: each composed batch's uses, as planner items
/// with their clip draws; stream index q = step * b + slot). The lane, its pool's read-ahead and
/// the planner walk the same stream.
fn rank_feed(
    window: Option<Arc<forebay_plan::WindowPlan>>,
    plan: Arc<Plan<Box<dyn Units>>>,
    bucketed: bool,
    rank: forebay_runtime::Rank,
    start: u64,
    b: u64,
) -> Feed {
    match window {
        Some(wp) => Box::new((start..).flat_map(move |s| {
            let bt = wp.rank_batch(s, rank.size, rank.rank);
            let plan = plan.clone();
            bt.uses
                .into_iter()
                .enumerate()
                .map(move |(i, x)| {
                    let q = s * b + i as u64;
                    let it = plan.item_of(x.unit, x.copy, bt.epoch, q);
                    let bucket = plan.units().bucket(x.unit);
                    (q, it, bucket)
                })
                .collect::<Vec<_>>()
        })),
        None => video_feed(plan, bucketed, rank, start, b),
    }
}

/// A clip's key in the GPU decoded pool.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ClipKey {
    /// Per-use draws: its video and the frames shown (uses share a clip only by their frames, known
    /// once each clip is planned from its video's index).
    Frames(u64, Vec<i64>),
    /// Exact draws (`Plan(draws=)` per epoch or per row): its draw key. Uses with the same key show
    /// the same clip, and the plan says when each comes next.
    Draw(u64),
}

fn clip_key(draws: forebay_plan::Draws, it: &PlanItem, shown: &[i64]) -> ClipKey {
    match draws {
        forebay_plan::Draws::PerUse => ClipKey::Frames(it.span.sample, shown.to_vec()),
        _ => ClipKey::Draw(it.draw),
    }
}

/// The pool's read-ahead: with exact draws, the feed's steps as (clip key, bytes), so the pool
/// keeps the clips needed soonest; per use none (the frames are known only as clips are planned:
/// the pool drops the oldest). Bytes from the manifest's frame sizes, as the lane's clips.
fn clip_uses(
    draws: forebay_plan::Draws,
    feed: Feed,
    b: u64,
    meta: Arc<Vec<(f64, u32, u32)>>,
    shapes: Vec<(u32, u32, u32)>,
) -> Option<forebay_runtime::decoded_pool::UseStream<ClipKey>> {
    if draws == forebay_plan::Draws::PerUse {
        return None;
    }
    let mut feed = feed.peekable();
    Some(Box::new(std::iter::from_fn(move || {
        let (q0, ..) = feed.peek()?;
        let step = q0 / b;
        let mut uses = Vec::new();
        while let Some((_, it, bucket)) = feed.next_if(|(q, ..)| q / b == step) {
            let (_, w, h) = meta
                .get(it.span.sample as usize)
                .copied()
                .unwrap_or_default();
            let frames = shapes.get(bucket as usize).map_or(1, |s| s.0) as usize;
            let bytes = crate::video_pool::clip_bytes(frames, w.max(1), h.max(1)).max(1);
            uses.push((ClipKey::Draw(it.draw), bytes));
        }
        Some(uses)
    })))
}

fn video_feed(
    plan: Arc<Plan<Box<dyn Units>>>,
    bucketed: bool,
    rank: forebay_runtime::Rank,
    start: u64,
    b: u64,
) -> Feed {
    if bucketed {
        let mut cur = plan.bucket_cursor_at(start, 4);
        Box::new(
            std::iter::from_fn(move || {
                let bb = plan.next_bucket_batch(&mut cur);
                let items = plan.rank_items(&bb, rank.size, rank.rank);
                let (base, bucket) = (bb.step * b, bb.bucket);
                Some(
                    items
                        .into_iter()
                        .enumerate()
                        .map(move |(i, it)| (base + i as u64, it, bucket)),
                )
            })
            .flatten(),
        )
    } else {
        Box::new((start * b..).map(move |q| (q, plan.item(rank.position(b, q)), 0)))
    }
}

/// One step's clips of a video plan, slot by slot: (index in the rank's stream, planner item, bucket).
#[derive(Debug, Clone)]
pub struct ClipSelection(pub Vec<(u64, PlanItem, u32)>);

impl ClipSelection {
    /// Whether two selections name the same clips: stream indexes, units, rows, positions and draws.
    pub fn same(&self, other: &ClipSelection) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().zip(&other.0).all(|((q, a, _), (r, b, _))| {
                q == r
                    && a.unit == b.unit
                    && a.span.sample == b.span.sample
                    && a.position == b.position
                    && a.draw == b.draw
            })
    }
}

/// A video lane's plan as groups, one per step, every slot a planned clip: the feed the video lanes of a join share
/// (a joined lane never skips a clip; one it cannot read fails, and the join replaces it in every lane).
pub struct ClipGroups {
    items: Feed,
    batch: u64,
    rank: u64,
}

impl forebay_source::Feed for ClipGroups {
    type Selection = ClipSelection;
    type Handle = forebay_source::Group<ClipSelection>;
    type Error = Error;

    fn take_group(&mut self) -> Result<forebay_source::Group<ClipSelection>> {
        let _span = forebay_core::trace::span(c"video.clip_groups");
        let items: Vec<_> = self.items.by_ref().take(self.batch as usize).collect();
        let Some(&(q0, ..)) = items.first() else {
            return Err(Error::Other("video plan: no more clips".into()));
        };
        Ok(forebay_source::Group {
            step: q0 / self.batch,
            rank: self.rank,
            slots: items.len(),
            valid_prefix: items.len(),
            selection: ClipSelection(items),
        })
    }
}

impl forebay_source::ReadyFeed for ClipGroups {}

/// Where a video lane opened in a join takes its clips: a tap of the groups every lane of the join shares.
/// `check` is the lane's own plan, whose first group must be the first lane's; the first lane's `feed` becomes the
/// shared one.
pub trait ClipJoining {
    fn tap(
        &self,
        check: ClipGroups,
        feed: ClipGroups,
    ) -> std::result::Result<forebay_source::Tap<ClipGroups>, String>;
}

/// The clips of a join's shared groups, slot by slot (a feed error is recorded in `failed` and ends the stream).
fn tapped(mut tap: forebay_source::Tap<ClipGroups>, failed: Arc<Mutex<Option<String>>>) -> Feed {
    use forebay_source::Feed as _;
    let mut cur = std::collections::VecDeque::new();
    Box::new(std::iter::from_fn(move || {
        if cur.is_empty() {
            match tap.take_group() {
                Ok(g) => cur.extend(g.selection.0.iter().cloned()),
                Err(e) => {
                    failed
                        .lock()
                        .unwrap()
                        .get_or_insert_with(|| format!("video join: {e}"));
                    return None;
                }
            }
        }
        cur.pop_front()
    }))
}

/// How a whole frame maps to a clip's output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Stretched to the output size (aspect not kept).
    Squash,
    /// Scaled to fit inside, aspect kept, centred; the rest is padding (letterbox / pillarbox).
    Contain,
}

/// Per planned clip, in step order. Plan columns need no IO; the `resolve` columns come from the
/// videos' media indexes (read as the lane reads them; NaN / 0 when not resolved or unplannable).
#[derive(Debug, Clone, Default)]
pub struct VideoSampleTable {
    pub step: Vec<u64>,
    pub slot: Vec<u32>,
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub unit: Vec<u64>,
    /// The video (dataset row), the repeat within the epoch, the batch-shape bucket.
    pub row: Vec<u64>,
    pub copy: Vec<u32>,
    pub bucket: Vec<u32>,
    /// The unit's span in the video (s; hi may be inf: to the end) and the clip draw in [0, 1).
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub draw: Vec<f64>,
    /// The video: duration (s), width, height (manifest; NaN / 0 if unknown).
    pub duration: Vec<f64>,
    pub width: Vec<u32>,
    pub height: Vec<u32>,
    /// Resolved: plannable, clip start and span (s), frames shown / decoded, media GETs and bytes
    /// (frame groups + audio), keyframe-aligned start, shorter than the clip.
    pub ok: Vec<bool>,
    pub t0: Vec<f64>,
    pub span: Vec<f64>,
    pub frames: Vec<u32>,
    /// Frames decoded: exact for the clips whose media was sampled (decoded_exact), else their
    /// packets x the sampled share the lane feeds (it skips non-reference pictures it does not
    /// show, which only the media bytes tell); decoded_upper: every packet of the clip's groups.
    pub decoded: Vec<u32>,
    pub decoded_upper: Vec<u32>,
    pub decoded_exact: Vec<bool>,
    pub gets: Vec<u32>,
    pub bytes: Vec<u64>,
    pub aligned: Vec<bool>,
    pub short: Vec<bool>,
    /// Resolved: served from the GPU decoded pool (cfg.gpu_pool_bytes): no read, no decode.
    pub pool_hit: Vec<bool>,
}

/// Per step (resolved columns 0 without resolve).
#[derive(Debug, Clone, Default)]
pub struct VideoStepTable {
    pub step: Vec<u64>,
    pub bucket: Vec<u32>,
    pub samples: Vec<u32>,
    /// Frames decoded and decoded pixels (decode cost ~ frames x (fixed + pixels)).
    pub decoded: Vec<u64>,
    pub decoded_px: Vec<u64>,
    pub gets: Vec<f64>,
    pub bytes: Vec<u64>,
    pub fetched: Vec<f64>,
    pub pool_hits: Vec<u32>,
}

/// What a video lane will read and decode, step by step, without a GPU. Plan columns need no IO;
/// `resolve` reads the media indexes (small; the lane reads the same ones and caches them).
/// Host batches on the CPU: the device pool's count, plus the max_batches_out batches the consumer
/// may hold (they come back when its HostTensors drop).
fn host_outputs(cfg: &VideoConfig) -> usize {
    2 * cfg.max_batches_out.max(1)
}

/// The output batches that exist at once: those decoding, and those the consumer holds.
fn in_flight(cfg: &VideoConfig, hybrid_extra: usize) -> usize {
    if cfg.device == Device::Cpu {
        host_outputs(cfg)
    } else {
        cfg.max_batches_out + hybrid_extra
    }
}

/// The CPU decode workers and the threads of each one's decoder. Only the clips of the batches in flight can decode at
/// once, and the consumer holds one of those batches: with fewer clips than `cpu_decoders` (small batches of long
/// clips), each clip decodes on several threads. Hybrid decode keeps one thread a clip: its look-ahead has extra batches.
fn cpu_split(cfg: &VideoConfig, hybrid_extra: usize) -> (usize, usize) {
    let n = cfg.cpu_decoders;
    if n == 0 || cfg.sessions > 0 {
        return (n, 1);
    }
    let batches = in_flight(cfg, hybrid_extra);
    // (per-bucket batch sizes: enough workers for the largest, enough threads for the smallest)
    let sizes = || cfg.bucket_batch.iter().copied().filter(|&b| b > 0);
    let (large, small) = (
        sizes().max().unwrap_or(cfg.batch).max(1),
        sizes().min().unwrap_or(cfg.batch).max(1),
    );
    let decoding = batches.saturating_sub(1).max(1) * small;
    (n.min(batches.max(1) * large), n.div_ceil(decoding))
}

/// The video lane's host and device sizes, from its configuration and its batch shapes.
struct Sizes {
    /// A batch's output bytes (the largest shape's).
    out_bytes: usize,
    /// Hybrid decode: output batches beyond max_batches_out for the CPU workers' look-ahead.
    hybrid_extra: usize,
    /// The audio window (s), a batch's audio bytes, and the audio (and feature) staging regions.
    audio_secs: Option<f64>,
    /// The audio batch's channels and samples.
    audio_shape: Option<(u32, usize)>,
    audio_bytes: usize,
    n_audio: usize,
}

impl Sizes {
    fn of(cfg: &VideoConfig, shapes: &[(u32, u32, u32)], bucketed: bool) -> Result<Sizes> {
        let slot_bytes = shapes
            .iter()
            .map(|&(f, h, w)| f as usize * 3 * (h * w) as usize)
            .max()
            .unwrap_or(0);
        // (per-bucket batch sizes: the largest batch's bytes)
        let out_bytes = if cfg.bucket_batch.is_empty() {
            cfg.batch * slot_bytes
        } else {
            shapes
                .iter()
                .zip(&cfg.bucket_batch)
                .map(|(&(f, h, w), &n)| n * f as usize * 3 * (h * w) as usize)
                .max()
                .unwrap_or(0)
        };
        // Each batch holds an output buffer from creation (decoders write into it), so the pool bounds
        // batches in flight. Hybrid needs CPU items' batches far enough ahead to have slack: add the
        // lookahead's batches (at most 1 GiB more), else CPU workers find no item they can take.
        let hybrid_extra = if cfg.sessions > 0 && cfg.cpu_decoders > 0 {
            let cap = cfg.tuning.hybrid_extra_mb.unwrap_or(1024) << 20;
            (cfg.lookahead.div_ceil(cfg.batch.max(1))).min(cap / out_bytes.max(1))
        } else {
            0
        };
        // Audio: window length, pinned [B, C, S] host buffers, device pool.
        let audio_secs = match (cfg.audio, &cfg.spacing) {
            (None, _) => None,
            (Some(a), _) if a.seconds.is_some() => a.seconds,
            (Some(_), Spacing::Fps(f)) if !bucketed => Some(cfg.frames as f64 / *f),
            (Some(_), Spacing::Spread(w)) => Some(*w),
            (Some(_), _) => {
                return Err(Error::Other(
                    "Pipeline.audio(seconds=) is needed with .video(stride=) or video buckets: a clip's span in seconds differs per video, so the audio window must be given".into(),
                ));
            }
        };
        let audio_shape = cfg.audio.zip(audio_secs).map(|(a, secs)| {
            (
                a.channels.clamp(1, 2),
                (secs * a.rate as f64).round() as usize,
            )
        });
        let audio_bytes = audio_shape.map_or(0, |(c, n)| cfg.batch * c as usize * n * 4);
        // (One per batch in flight, which holds it from its creation: fewer would bound the batches decoding.)
        let n_audio = in_flight(cfg, hybrid_extra).max(3);
        Ok(Sizes {
            out_bytes,
            hybrid_extra,
            audio_secs,
            audio_shape,
            audio_bytes,
            n_audio,
        })
    }

    fn footprint(
        &self,
        cfg: &VideoConfig,
        remote_folder: bool,
    ) -> Vec<forebay_runtime::footprint::Use> {
        use forebay_runtime::footprint::{Place, Use, staging_place};
        let gpu = cfg.device != Device::Cpu;
        let mbo = cfg.max_batches_out as u64;
        let mut v = vec![Use::new(
            "read arena",
            Place::Host,
            cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes) as u64,
            true,
            "io.read_arena_mb",
        )];
        if remote_folder {
            v.push(Use::new(
                "whole videos read to index them",
                Place::Host,
                512 << 20,
                true,
                "a manifest (forebay.index) instead of a folder",
            ));
        }
        if let Some(w) = &cfg.plan_window {
            v.push(Use::new(
                "window arena",
                Place::Host,
                forebay_runtime::window_io::arena_bytes(w, 256 << 20) as u64,
                true,
                "Window(pool_mb=, block_mb=)",
            ));
        }
        v.push(if gpu {
            Use::new(
                "output batches",
                Place::Gpu,
                self.out_bytes as u64 * (mbo + self.hybrid_extra as u64),
                false,
                if self.hybrid_extra > 0 {
                    "loader.max_batches_out, video.hybrid_extra_mb"
                } else {
                    "loader.max_batches_out"
                },
            )
        } else {
            Use::new(
                "output batches",
                Place::Host,
                (self.out_bytes * host_outputs(cfg)) as u64,
                true,
                "loader.max_batches_out",
            )
        });
        let side: u64 = self.audio_bytes as u64
            + cfg
                .feats
                .iter()
                .map(|f| (cfg.batch * f.rows * f.row_bytes) as u64)
                .sum::<u64>();
        if side > 0 {
            v.push(Use::new(
                "audio and feature staging",
                staging_place(gpu),
                side * self.n_audio as u64,
                true,
                "batch",
            ));
            if gpu {
                v.push(Use::new(
                    "audio and feature batches",
                    Place::Gpu,
                    side * mbo,
                    false,
                    "loader.max_batches_out",
                ));
            }
        }
        if gpu && cfg.gpu_pool_bytes > 0 {
            v.push(Use::new(
                "decoded pool",
                Place::Gpu,
                cfg.gpu_pool_bytes as u64,
                false,
                "video.gpu_pool_mb",
            ));
        }
        v
    }
}

pub struct VideoPlanner {
    cfg: VideoConfig,
    model: VideoModel,
    rt: tokio::runtime::Runtime,
}

impl VideoPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: this lane makes its batches its own way (window plans, buckets).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        let m = &self.model;
        if m.window.is_some() || m.bucketed {
            return None;
        }
        forebay_runtime::row_positions(&m.plan, row, epochs)
    }

    /// What the lane holds while it runs (see forebay_runtime::footprint). NVDEC's own decode surfaces are not
    /// counted: the driver sizes them from each stream.
    pub fn footprint(&self) -> Result<Vec<forebay_runtime::footprint::Use>> {
        let m = &self.model;
        let remote_folder = m.remote && self.cfg.source == SourceKind::Folder;
        Ok(Sizes::of(&self.cfg, &m.shapes, m.bucketed)?.footprint(&self.cfg, remote_folder))
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        forebay_runtime::epoch_first_step(
            self.model.window.as_ref().map(|(w, _)| &**w),
            |e| self.model.plan.epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        forebay_runtime::epoch_samples(
            self.model.window.as_ref().map(|(w, _)| &**w),
            |e| self.model.plan.epoch_samples(e),
            e,
        )
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        forebay_runtime::valid_items(
            self.model.window.as_ref().map(|(w, _)| &**w),
            |s, d, r| self.model.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see forebay_runtime::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.model.plan;
        forebay_runtime::epochs_of(
            self.model.window.as_ref().map(|(w, _)| &**w),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    pub fn new(cfg: VideoConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(2)?;
        let model = open_video(&cfg, &rt, &|_, _| 64 << 20)?;
        Ok(VideoPlanner { cfg, model, rt })
    }

    /// Units (clips) per epoch.
    pub fn len(&self) -> u64 {
        self.model.nu
    }

    pub fn is_empty(&self) -> bool {
        self.model.nu == 0
    }

    pub fn batch(&self) -> usize {
        self.cfg.batch
    }

    /// Steps [start, start + steps) (`start`: the configured start step if None), with `shuffle`
    /// (default: the configured one) to compare plans. Unplannable clips are rows with ok = false
    /// (the lane skips them and fills the batch from the next).
    pub fn tables(
        &self,
        start: Option<u64>,
        steps: u64,
        resolve: bool,
        shuffle: Option<Shuffle>,
        media_sample: usize,
    ) -> Result<(VideoSampleTable, VideoStepTable)> {
        let (m, cfg) = (&self.model, &self.cfg);
        let plan = match shuffle {
            Some(sh) => video_plan(cfg, sh, m.n, &m.meta, &m.shapes)?.0,
            None => m.plan.clone(),
        };
        let b = cfg.batch as u64;
        let s0 = start.unwrap_or(cfg.start_step);
        // Window plans: the composed batches' uses (served from resident windows: no per-clip GETs;
        // a window's block reads count at its first viewed step).
        let wmode = m
            .window
            .as_ref()
            .filter(|_| shuffle.is_none())
            .map(|(wp, _)| wp.clone());
        let feed = || rank_feed(wmode.clone(), plan.clone(), m.bucketed, cfg.rank, s0, b);
        let items: Vec<(u64, PlanItem, u32)> = match &wmode {
            Some(_) => feed().take_while(|(q, ..)| *q < (s0 + steps) * b).collect(),
            None => feed().take((steps * b) as usize).collect(),
        };
        let mut seen_windows: std::collections::BTreeSet<(u32, u32)> = Default::default();
        let audio_secs = match (cfg.audio, &cfg.spacing) {
            (Some(a), _) if a.seconds.is_some() => a.seconds,
            (Some(_), Spacing::Fps(f)) if !m.bucketed => Some(cfg.frames as f64 / *f),
            (Some(_), Spacing::Spread(w)) => Some(*w),
            _ => None,
        };
        let stats = LaneStats::default();
        let planned: Vec<Option<Planned>> = if resolve {
            let ixs: Vec<_> = self.rt.block_on(
                futures::stream::iter(items.iter().map(|(_, it, _)| it.span.sample))
                    .map(|r| {
                        let (ix, clock) = (m.indexes.clone(), m.clock.clone());
                        async move { (ix.get(r).await, on_clock(&clock, r).await) }
                    })
                    .buffered(64)
                    .collect(),
            );
            // (the planner plans every clip a CPU decoder takes; a lane refuses the rest when it reaches them)
            let decoders = Decoders {
                cpu: true,
                ..Decoders::default()
            };
            let refused = Mutex::new(None);
            items
                .iter()
                .zip(ixs)
                .map(|((_, it, bucket), (ix, clock))| {
                    let sh = m.shapes[*bucket as usize];
                    let tl = ix
                        .as_ref()
                        .ok()
                        .and_then(|x| m.indexes.timeline(it.span.sample, x));
                    plan_clip(
                        &decoders,
                        &refused,
                        ix,
                        tl,
                        clock,
                        it,
                        sh.0,
                        (sh.1, sh.2),
                        cfg.spacing.clone(),
                        cfg.crops.as_ref(),
                        cfg.unit_clamp.as_deref(),
                        cfg.crop_jitter,
                        cfg.fit,
                        cfg.short,
                        audio_secs,
                        &stats,
                    )
                    .ok()
                })
                .collect()
        } else {
            items.iter().map(|_| None).collect()
        };
        let io = IoConfig::default();
        let gap = m.sched.coalesce_gap();
        // Frames the lane feeds, from the media of up to `media_sample` clips spread over the view.
        let upper: Vec<u32> = planned
            .iter()
            .map(|p| {
                p.as_ref()
                    .map_or(0, |p| p.groups.iter().map(|g| g.video.len() as u32).sum())
            })
            .collect();
        let okk: Vec<usize> = (0..planned.len())
            .filter(|&k| planned[k].is_some())
            .collect();
        let pick: Vec<usize> = if okk.is_empty() || media_sample == 0 {
            Vec::new()
        } else {
            let n = media_sample.min(okk.len());
            (0..n).map(|i| okk[i * okk.len() / n]).collect()
        };
        let fed: std::collections::HashMap<usize, u32> = self.rt.block_on(
            futures::stream::iter(pick.iter().copied())
                .map(|k| {
                    let p = planned[k].as_ref().unwrap();
                    let r = &m.rows.get(items[k].1.span.sample);
                    let obj = m.objects[r.media.0 as usize].clone();
                    let reqs: Vec<Read> = p
                        .groups
                        .iter()
                        .map(|g| {
                            Read::new(
                                obj.clone(),
                                r.media.1 + g.range.start..r.media.1 + g.range.end,
                            )
                        })
                        .collect();
                    let sched = m.sched.clone();
                    async move {
                        let got = sched.read_many_mut(reqs).await;
                        let mut bufs: Vec<BufMut> =
                            got.into_iter().filter_map(|b| b.ok()).collect();
                        (
                            k,
                            (bufs.len() == p.groups.len())
                                .then(|| fed_packets(&p.ix, &p.groups, &mut bufs))
                                .flatten(),
                        )
                    }
                })
                .buffered(16)
                .filter_map(|(k, f)| async move { f.map(|f| (k, f)) })
                .collect(),
        );
        let (fs, us): (u64, u64) = fed.iter().fold((0, 0), |(a, b), (&k, &f)| {
            (a + f as u64, b + upper[k] as u64)
        });
        let share = if us > 0 { fs as f64 / us as f64 } else { 1.0 };
        let (mut st, mut tt) = (VideoSampleTable::default(), VideoStepTable::default());
        // The lane's pool placement, over the same items in the same order.
        let mut pl = forebay_runtime::decoded_pool::HostPlacement::<ClipKey, ()>::new(
            cfg.gpu_pool_bytes as u64,
            (cfg.gpu_pool_bytes > 0)
                .then(|| {
                    clip_uses(
                        cfg.draws,
                        feed(),
                        b,
                        Arc::new(m.meta.clone()),
                        m.shapes.clone(),
                    )
                })
                .flatten(),
        );
        for (k, ((q, it, bucket), p)) in items.iter().zip(planned).enumerate() {
            let step = s0 + q.saturating_sub(s0 * b) / b;
            let row = it.span.sample;
            let (d, w, h) = m.meta[row as usize];
            st.step.push(step);
            st.slot.push((k as u64 % b) as u32);
            st.position.push(it.position);
            st.epoch.push(it.epoch);
            st.unit.push(it.unit);
            st.row.push(row);
            st.copy.push(it.copy);
            st.bucket.push(*bucket);
            st.lo.push(it.selection.lo);
            st.hi.push(it.selection.hi);
            st.draw.push(match &it.selection.pick {
                forebay_plan::Pick::Clip { u, .. } => *u,
                _ => f64::NAN,
            });
            st.duration.push(d);
            st.width.push(w);
            st.height.push(h);
            let (mut bytes, mut gets) = (0u64, 0u32);
            let hit = match p.as_ref().and_then(|p| Some((p, p.ix.video.as_ref()?))) {
                Some((p, v)) => pl.place_planned(
                    clip_key(cfg.draws, it, &p.shown),
                    crate::video_pool::clip_bytes(p.shown.len(), v.width, v.height),
                ),
                None => {
                    pl.skip(&clip_key(cfg.draws, it, &[]));
                    false
                }
            };
            st.pool_hit.push(hit);
            let decoded = if hit {
                0
            } else {
                fed.get(&k)
                    .copied()
                    .unwrap_or_else(|| (upper[k] as f64 * share).round() as u32)
            };
            let mut reqs = Vec::new();
            if let Some(p) = &p {
                let r = &m.rows.get(row);
                let obj = m.objects[r.media.0 as usize].clone();
                // A pool hit reads only its audio.
                for g in p.groups.iter().filter(|_| !hit) {
                    reqs.push(Read::new(
                        obj.clone(),
                        r.media.1 + g.range.start..r.media.1 + g.range.end,
                    ));
                }
                if let Some(a) = &p.aud {
                    reqs.push(Read::new(
                        obj.clone(),
                        r.media.1 + a.range.start..r.media.1 + a.range.end,
                    ));
                }
                bytes = reqs.iter().map(|q| q.len() as u64).sum();
                gets = if wmode.is_some() {
                    0 // served from the resident window
                } else {
                    forebay_io::coalesce_disjoint(&reqs, gap, io.max_coalesced).len() as u32
                };
            }
            st.ok.push(p.is_some());
            st.t0.push(p.as_ref().map_or(f64::NAN, |p| p.t0));
            st.span.push(p.as_ref().map_or(f64::NAN, |p| p.span));
            st.frames
                .push(p.as_ref().map_or(0, |p| p.shown.len() as u32));
            st.decoded.push(decoded);
            st.decoded_upper.push(upper[k]);
            st.decoded_exact.push(fed.contains_key(&k));
            st.gets.push(gets);
            st.bytes.push(bytes);
            st.aligned.push(p.as_ref().is_some_and(|p| p.aligned));
            st.short.push(p.as_ref().is_some_and(|p| p.short));
            if tt.step.last() != Some(&step) {
                tt.step.push(step);
                tt.bucket.push(*bucket);
                tt.samples.push(0);
                tt.decoded.push(0);
                tt.decoded_px.push(0);
                tt.gets.push(0.0);
                tt.bytes.push(0);
                tt.fetched.push(0.0);
                tt.pool_hits.push(0);
            }
            let i = tt.step.len() - 1;
            tt.samples[i] += 1;
            tt.pool_hits[i] += hit as u32;
            tt.decoded[i] += decoded as u64;
            tt.decoded_px[i] += decoded as u64 * w as u64 * h as u64;
            tt.bytes[i] += bytes;
            if let Some(wp) = &wmode {
                let bt = wp.rank_batch(step, cfg.rank.size, cfg.rank.rank);
                if seen_windows.insert((bt.epoch, bt.window)) {
                    let mut wr = Vec::new();
                    for (blk, _) in wp.window_reads(bt.epoch, bt.window) {
                        for u in wp.read_units(blk as usize) {
                            let r = &m.rows.get(m.plan.units().unit(u).sample);
                            wr.push(Read::new(
                                m.objects[r.media.0 as usize].clone(),
                                r.media.1..r.media.1 + r.media.2,
                            ));
                        }
                    }
                    for (g, _) in forebay_io::coalesce(&wr, gap, io.max_coalesced) {
                        tt.gets[i] += 1.0;
                        tt.fetched[i] += (g.range.end - g.range.start) as f64;
                    }
                }
            } else {
                // As the lane reads a clip: its ranges merged (read_many_mut), not across clips.
                for (g, _) in forebay_io::coalesce_disjoint(&reqs, gap, io.max_coalesced) {
                    tt.gets[i] += 1.0;
                    tt.fetched[i] += (g.range.end - g.range.start) as f64;
                }
            }
        }
        Ok((st, tt))
    }
}

/// The video plan: units (per video, segments or a table), aspect buckets, weights, with `shuffle`.
/// Returns the plan, its units per epoch and the videos per bucket.
#[allow(clippy::type_complexity)]
fn video_plan(
    cfg: &VideoConfig,
    shuffle: Shuffle,
    n: u64,
    meta: &[(f64, u32, u32)],
    shapes: &[(u32, u32, u32)],
) -> Result<(Arc<Plan<Box<dyn Units>>>, u64, Vec<u64>, Repeats)> {
    let bucketed = shapes.len() > 1;
    // Units, weights, buckets -> the plan.
    let base: Box<dyn Units> = match &cfg.units {
        VideoUnits::PerVideo => Box::new(PerSample(n)),
        VideoUnits::Segments {
            len,
            stride,
            min_tail,
        } => Box::new(Segments::new(
            meta.iter().map(|m| m.0).collect(),
            *len,
            *stride,
            *min_tail,
        )),
        VideoUnits::Table { sample, start, end } => {
            if sample.iter().any(|&s| s >= n) {
                return Err(Error::Other("unit table names a video out of range".into()));
            }
            Box::new(Table {
                sample: sample.clone(),
                start: start.clone(),
                end: end.clone(),
                bucket: Vec::new(),
            })
        }
    };
    let sample_bucket: Option<Vec<u32>> = bucketed.then(|| {
        cfg.sample_buckets.clone().unwrap_or_else(|| {
            let sizes: Vec<(u32, u32)> = meta.iter().map(|m| (m.1, m.2)).collect();
            aspect_buckets(&sizes, shapes)
        })
    });
    let mut bucket_videos = vec![0u64; shapes.len()];
    if let Some(sb) = &sample_bucket {
        if sb.len() as u64 != n || sb.iter().any(|&b| b as usize >= shapes.len()) {
            return Err(Error::Other(
                "sample_buckets: one bucket per video, < buckets".into(),
            ));
        }
        for &b in sb {
            bucket_videos[b as usize] += 1;
        }
    } else {
        bucket_videos[0] = n;
    }
    let units: Box<dyn Units> = match sample_bucket {
        Some(sb) => Box::new(BySample::new(base, sb)),
        None => base,
    };
    let nu = units.len();
    let repeats = match &cfg.weights {
        None => Repeats::once(nu),
        Some(w) => {
            let table = matches!(cfg.units, VideoUnits::Table { .. });
            if table && w.len() as u64 == nu {
                Repeats::weighted(w)
            } else if w.len() as u64 == n {
                let per_unit: Vec<f64> =
                    (0..nu).map(|u| w[units.unit(u).sample as usize]).collect();
                Repeats::weighted(&per_unit)
            } else {
                return Err(Error::Other(format!(
                    "weights: {} values for {n} videos{}",
                    w.len(),
                    if table {
                        format!(" / {nu} units")
                    } else {
                        String::new()
                    }
                )));
            }
        }
    };
    let plan = Arc::new(
        Plan::new(
            units,
            repeats.clone(),
            PlanConfig {
                seed: cfg.seed,
                global_batch: cfg.batch as u64 * cfg.rank.size,
                shuffle,
                sampler: Sampler::Clip {
                    len: 1.0,
                    align: cfg.align,
                },
                aug_epoch_offset: 0,
                draws: cfg.draws,
            },
        )
        .with_last(cfg.last)
        .with_order(cfg.order.clone())
        .with_groups(cfg.mixture.clone()),
    );
    Ok((plan, nu, bucket_videos, repeats))
}

/// A video source opened for planning: objects, rows, the media-index cache and reader, batch
/// shapes, the plan. Shared by the lane and the planner (which reads with a heap arena).
struct VideoModel {
    /// Window plan (cfg.plan_window) and the cache its reads fill.
    window: Option<(
        Arc<forebay_plan::WindowPlan>,
        Arc<forebay_runtime::window_io::RangeCache>,
    )>,
    remote: bool,
    /// A remote manifest source's dataset (its cache's key).
    dataset: Option<Dataset>,
    objects: Arc<Vec<Arc<str>>>,
    rows: Arc<VideoRows>,
    classes: Vec<String>,
    n: u64,
    nu: u64,
    unique_videos: u64,
    media_bytes: u64,
    /// Per video: (duration s, width, height); NaN / 0 when unknown.
    meta: Vec<(f64, u32, u32)>,
    sched: Scheduler,
    /// The read arena's bytes (sched's).
    arena_bytes: usize,
    indexes: Arc<Indexes>,
    /// The indexes of the camera that sets the clips' starts ([`VideoConfig::clock`]).
    clock: Option<Arc<Indexes>>,
    index_stats: Arc<crate::video_source::IndexStats>,
    shapes: Vec<(u32, u32, u32)>,
    bucketed: bool,
    plan: Arc<Plan<Box<dyn Units>>>,
    bucket_videos: Vec<u64>,
}

fn open_video(
    cfg: &VideoConfig,
    rt: &tokio::runtime::Runtime,
    arena_bytes: &dyn Fn(u64, bool) -> usize,
) -> Result<VideoModel> {
    let remote = forebay_io::remote_store(&cfg.uri, cfg.endpoint.as_deref(), &cfg.region)
        .map_err(|e| Error::Read(e.to_string()))?;
    // (manifest cache key, prefix in the store) and the store of a remote (s3:// / http(s)://) URI.
    let s3 = remote.as_ref().map(|r| (r.key.clone(), r.prefix.clone()));
    let store = remote.map(|r| r.store);
    let transport: Arc<dyn Transport> = match &store {
        Some(st) => Arc::new(forebay_io::InflateTransport::new(Arc::new(
            ObjectStoreTransport::new(st.clone()),
        ))),
        None => Arc::new(forebay_io::InflateTransport::new(Arc::new(
            match cfg.source {
                // (a file that changed since it was indexed stops the run)
                SourceKind::Manifest => {
                    let dir = cfg.manifest.clone();
                    let dir = dir.unwrap_or_else(|| PathBuf::from(&cfg.uri).join("_forebay"));
                    FileTransport::new("/")
                        .expecting(forebay_runtime::dataset::indexed_sizes(&cfg.uri, &dir))
                }
                SourceKind::Folder => FileTransport::new("/"),
            },
        ))),
    };
    // A remote manifest source's dataset, pinned at the manifest version it opened (its cache's key).
    let mut dataset: Option<Dataset> = None;
    let (objects, rows, classes) = match (cfg.source, &s3, &store) {
        (SourceKind::Manifest, Some((bucket, prefix)), Some(st)) => {
            let dir = match &cfg.manifest {
                Some(d) => d.clone(),
                None => forebay_runtime::dataset::fetch_manifest(
                    rt,
                    st,
                    bucket,
                    prefix,
                    (&cfg.uri, cfg.endpoint.as_deref(), &cfg.region),
                )?,
            };
            dataset = Some(Dataset::remote(&cfg.uri, transport.clone(), dir.clone()));
            let (o, r) = manifest_rows(
                &dir,
                &cfg.uri,
                &cfg.blob,
                &cfg.feats
                    .iter()
                    .map(|f| f.column.as_str())
                    .collect::<Vec<_>>(),
            )?;
            (o, r, Vec::new())
        }
        (SourceKind::Manifest, _, _) => {
            let dir = cfg
                .manifest
                .clone()
                .unwrap_or_else(|| PathBuf::from(&cfg.uri).join("_forebay"));
            let (o, r) = manifest_rows(
                &dir,
                &cfg.uri,
                &cfg.blob,
                &cfg.feats
                    .iter()
                    .map(|f| f.column.as_str())
                    .collect::<Vec<_>>(),
            )?;
            (o, r, Vec::new())
        }
        (SourceKind::Folder, Some((_, prefix)), Some(st)) => {
            let (o, r, _, c) = rt.block_on(s3_folder_rows(st, prefix))?;
            (o, VideoRows::Owned(r), c)
        }
        (SourceKind::Folder, _, _) => {
            let (o, r, _, c) = folder_rows(std::path::Path::new(&cfg.uri))?;
            (o, VideoRows::Owned(r), c)
        }
    };
    let n = rows.len() as u64;
    if n == 0 {
        return Err(Error::Other(format!("no videos in {}", cfg.uri)));
    }
    let (unique_videos, media_bytes) = rows.media_stats();
    let mut meta: Vec<(f64, u32, u32)> = rows.meta();
    let (objects, rows) = (Arc::new(objects), Arc::new(rows));
    let io_cfg = cfg.tuning.io(IoConfig {
        hedge: None,
        initial_limit: cfg.io_limit,
        max_limit: 1024,
        ..Default::default()
    });
    let folder_store = (cfg.source == SourceKind::Folder)
        .then(|| store.clone())
        .flatten();
    // S3 folders download whole objects to index them: keep those for the media reads.
    let whole = folder_store
        .as_ref()
        .map(|_| Arc::new(crate::video_source::WholeObjects::new(512 << 20)));
    // The read arena from the source's size (its pages are faulted in up front: resident).
    let arena_cap = arena_bytes(media_bytes, s3.is_some());
    let mut sched = Scheduler::new(
        transport.clone(),
        forebay_core::arena::Arena::heap(arena_cap),
        io_cfg,
    );
    if let Some(w) = &whole {
        sched = sched.with_cache(w.clone());
    }
    let indexes = Arc::new(Indexes::new(
        sched.clone(),
        objects.clone(),
        rows.clone(),
        folder_store,
        cfg.index_cache,
        // 0 = automatic: indexing is CPU-bound, so half the cores (at least 4).
        if cfg.index_builders == 0 {
            (std::thread::available_parallelism().map_or(8, |n| n.get()) / 2).max(4)
        } else {
            cfg.index_builders
        },
        whole,
    ));
    let index_stats = indexes.stats.clone();
    let clock = cfg
        .clock
        .as_ref()
        .map(|c| -> Result<_> {
            let rows = Arc::new(rows.camera(c)?);
            Ok(Arc::new(Indexes::new(
                sched.clone(),
                objects.clone(),
                rows,
                None,
                false,
                1,
                None,
            )))
        })
        .transpose()?;

    // Batch shapes; bucketing when there is more than one.
    let shapes: Vec<(u32, u32, u32)> = if cfg.buckets.is_empty() {
        vec![(cfg.frames, cfg.size.0, cfg.size.1)]
    } else {
        cfg.buckets.clone()
    };
    let bucketed = shapes.len() > 1;
    // Up front: durations (segments) and frame sizes (aspect buckets) the manifest lacks come
    // from the videos' indexes (a folder source builds them all now; they stay cached).
    let need_dur = matches!(cfg.units, VideoUnits::Segments { .. });
    let need_size = bucketed && cfg.sample_buckets.is_none();
    let missing: Vec<u64> = (0..n)
        .filter(|&r| {
            let (d, w, _) = meta[r as usize];
            (need_dur && d.is_nan()) || (need_size && w == 0)
        })
        .collect();
    if !missing.is_empty() {
        let (ix2, clock2) = (indexes.clone(), clock.clone().filter(|_| need_dur));
        let got: Vec<_> = rt.block_on(
            futures::stream::iter(missing)
                .map(|r| {
                    let (ix, clock) = (ix2.clone(), clock2.clone());
                    async move { (r, ix.get(r).await, on_clock(&clock, r).await) }
                })
                .buffer_unordered(64)
                .collect(),
        );
        for (r, ix, on) in got {
            if let Ok(ix) = ix {
                let m = &mut meta[r as usize];
                m.0 = match on {
                    Some(Ok((c, _))) => c.duration_s,
                    _ => ix.duration_s,
                };
                if let Some(v) = &ix.video {
                    (m.1, m.2) = (v.width, v.height);
                }
            }
        }
    }
    let (plan, nu, bucket_videos, repeats) = video_plan(cfg, cfg.shuffle, n, &meta, &shapes)?;
    // Window plan over the clip units: a unit's bytes are its video's share; a block read brings
    // the whole media of its videos into the pool (RangeCache on the scheduler).
    let (window, sched) = match &cfg.plan_window {
        None => (None, sched),
        Some(_) if cfg.source != SourceKind::Manifest => {
            return Err(Error::Other(
                "window plans need a manifest (Lance) video source".into(),
            ));
        }
        Some(spec) => {
            let mut spec = spec.clone();
            let ub: Vec<u32> = (0..nu).map(|u| plan.units().bucket(u)).collect();
            let unit_row: Vec<u64> = (0..nu).map(|u| plan.units().unit(u).sample).collect();
            if bucketed {
                // One output shape per batch: batches must never mix buckets, so leftovers that
                // cannot fill a single-bucket batch are dropped (counted), never relaxed.
                if spec.rule != forebay_runtime::window_io::RuleSpec::None {
                    return Err(Error::Other(
                        "video window plans with aspect buckets: rules over other attributes are not supported yet".into(),
                    ));
                }
                spec.rule =
                    forebay_runtime::window_io::RuleSpec::Homogeneous(forebay_plan::Policy::Strict);
                spec.groups = Some(Arc::new(ub.clone()));
            } else if let Some(g) = &spec.groups
                && g.len() as u64 == n
                && nu != n
            {
                // Groups given per video: every unit takes its video's group.
                spec.groups = Some(Arc::new(unit_row.iter().map(|&r| g[r as usize]).collect()));
            }
            let mut per_video = vec![0u64; n as usize];
            for &r in &unit_row {
                per_video[r as usize] += 1;
            }
            let lens: Vec<u64> = unit_row
                .iter()
                .map(|&r| (rows.get(r).media.2 / per_video[r as usize].max(1)).max(1))
                .collect();
            let wp = Arc::new(
                forebay_runtime::window_io::build_plan(
                    cfg.seed,
                    cfg.batch as u64 * cfg.rank.size,
                    &spec,
                    &lens,
                    repeats,
                    || Arc::new(ub.clone()),
                )?
                .with_last(cfg.last),
            );
            let (rows2, objects2) = (rows.clone(), objects.clone());
            let unit_row = Arc::new(unit_row);
            let reads: forebay_runtime::window_io::UnitReads = Arc::new(move |u| {
                let r = &rows2.get(unit_row[u as usize]);
                vec![Read::new(
                    objects2[r.media.0 as usize].clone(),
                    r.media.1..r.media.1 + r.media.2,
                )]
            });
            let wsched = Scheduler::new(
                transport.clone(),
                forebay_core::arena::Arena::heap(forebay_runtime::window_io::arena_bytes(
                    &spec,
                    256 << 20,
                )),
                cfg.tuning.io(IoConfig {
                    hedge: None,
                    initial_limit: cfg.io_limit,
                    max_limit: 1024,
                    ..Default::default()
                }),
            );
            let disk = dataset.as_ref().and_then(|ds| {
                forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    ds,
                    wsched.arena().clone(),
                    rt.handle(),
                )
            });
            let rc = forebay_runtime::window_io::RangeCache::new(wsched, wp.clone(), reads, disk);
            sched.set_cache(rc.clone());
            (Some((wp, rc)), sched)
        }
    };
    Ok(VideoModel {
        window,
        remote: s3.is_some(),
        dataset,
        objects,
        rows,
        classes,
        n,
        nu,
        unique_videos,
        media_bytes,
        meta,
        sched,
        arena_bytes: arena_cap,
        indexes,
        clock,
        index_stats,
        shapes,
        bucketed,
        plan,
        bucket_videos,
    })
}

/// Bucket of each video: the shape whose aspect ratio is nearest (log scale) its own.
fn aspect_buckets(sizes: &[(u32, u32)], shapes: &[(u32, u32, u32)]) -> Vec<u32> {
    sizes
        .iter()
        .map(|&(w, h)| {
            if w == 0 || h == 0 {
                return 0;
            }
            let a = (w as f64 / h as f64).ln();
            (0..shapes.len())
                .min_by(|&i, &j| {
                    let d = |k: usize| (a - (shapes[k].2 as f64 / shapes[k].1 as f64).ln()).abs();
                    d(i).total_cmp(&d(j))
                })
                .unwrap_or(0) as u32
        })
        .collect()
}

impl VideoLane {
    pub fn new(cfg: VideoConfig) -> Result<Self> {
        Self::new_in(cfg, None)
    }

    /// A lane opened in a join (`join`): it takes its clips from the join's shared groups, never skips one, and
    /// reports its failed clips ([`forebay_source::Reports`]; `cfg.failures` must be `Policy::Report`).
    pub fn new_in(cfg: VideoConfig, join: Option<&dyn ClipJoining>) -> Result<Self> {
        Self::open(cfg, join, None)
    }

    /// A lane whose clips come from `feed`, step by step (a media plan's clip steps of this rank): each step one
    /// bucket, of `cfg.bucket_batch[bucket]` clips. It never skips a clip; a failed one is replaced by another of
    /// its batch (`cfg.failures`).
    pub fn new_media(cfg: VideoConfig, feed: ClipFeed) -> Result<Self> {
        Self::open(cfg, None, Some(feed))
    }

    fn open(
        cfg: VideoConfig,
        join: Option<&dyn ClipJoining>,
        media: Option<ClipFeed>,
    ) -> Result<Self> {
        if media.is_some() && cfg.gpu_pool_bytes > 0 {
            return Err(Error::Other(
                "video engine: an engine fed by a media plan has no GPU decoded pool".into(),
            ));
        }
        if join.is_some() && cfg.failures != forebay_source::example::Policy::Report {
            return Err(Error::Other(
                "video engine: an engine in a join reports its failures".into(),
            ));
        }
        let t_setup = std::time::Instant::now();
        let rt = cfg.tuning.runtime(2)?;
        if cfg.device == Device::Cpu {
            // (The GPU-only parts, named: the CPU lane never creates a CUDA context.)
            let gpu_only = [
                (
                    cfg.sessions > 0,
                    "NVDEC sessions (decode on the CPU: sessions = 0)",
                ),
                (cfg.gpu_pool_bytes > 0, "the GPU decoded pool (gpu_pool_mb)"),
            ];
            if let Some((_, what)) = gpu_only.iter().find(|(on, _)| *on) {
                return Err(Error::Other(format!(
                    "{what} needs a CUDA device: the CPU video lane decodes, converts and resizes \
                     on its CPU decode threads"
                )));
            }
        }
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        // Heap, not pinned: nothing is DMA'd from it (NVDEC takes the bitstream from host memory, the
        // CPU decoders read it; GPU copies come from their own pinned rings), and pinning 256 MiB
        // took 145 ms of the lane's start-up. (Sizing it to the source - a 6.9 MB dataset holds
        // 256 MiB resident - deadlocked 3 runs in 6 at 32 MiB: some reads take arena space outside
        // the byte budget. Kept at the configured size until that is found.)
        let cap = cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes);
        let arena_for = move |_media: u64, _remote: bool| -> usize { cap };
        let VideoModel {
            remote,
            dataset,
            objects,
            rows,
            classes,
            n,
            nu,
            unique_videos,
            media_bytes,
            meta: meta_io,
            sched,
            indexes,
            clock,
            index_stats,
            shapes,
            bucketed,
            plan,
            bucket_videos,
            window,
            arena_bytes,
        } = open_video(&cfg, &rt, &arena_for)?;
        // (the batches' epochs and real items, from the plan the IO stage runs)
        let epochs = forebay_runtime::BatchEpochs {
            plan: plan.clone(),
            window: window.as_ref().map(|(w, _)| w.clone()),
            global_batch: cfg.batch as u64 * cfg.rank.size,
            rank: cfg.rank,
        };
        let stats = Arc::new(LaneStats::default());
        stats
            .setup_ns
            .store(t_setup.elapsed().as_nanos() as u64, Relaxed);

        let stream = ctx.as_ref().map(|c| c.new_stream()).transpose()?;
        let sizes = Sizes::of(&cfg, &shapes, bucketed)?;
        let (out_bytes, hybrid_extra) = (sizes.out_bytes, sizes.hybrid_extra);
        let waiting = Waiting::default();
        let pool = ctx.as_ref().map(|c| {
            BufferPool::new(
                c.clone(),
                out_bytes,
                in_flight(&cfg, hybrid_extra),
                &waiting,
            )
        });
        // On the CPU: host regions instead, one per batch in flight plus those the consumer holds
        // (they come back when its HostTensors drop).
        // (The device pool's count, plus the max_batches_out batches the consumer may hold.)
        let frames_free = match &ctx {
            None => Some(HostFree::new(host_outputs(&cfg), out_bytes, &waiting)),
            Some(_) => None,
        };

        let jobs = Arc::new(JobQueue::new(cfg.lookahead.max(1)));
        let hybrid = cfg.sessions > 0 && cfg.cpu_decoders > 0;
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(cfg.max_batches_out.max(1));
        let (audio_secs, audio_shape, audio_bytes, n_audio) = (
            sizes.audio_secs,
            sizes.audio_shape,
            sizes.audio_bytes,
            sizes.n_audio,
        );
        // Pinned host regions of a batch's audio / feature windows (the batch itself on the CPU).
        let regions = |n: usize, bytes: usize| -> Result<HostFree> {
            let r = (0..n)
                .map(|_| PinnedRegion::new(ctx.as_ref(), bytes))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(HostFree::of(r, bytes, ctx.as_ref(), &waiting))
        };
        let audio_free = (audio_bytes > 0)
            .then(|| regions(n_audio, audio_bytes))
            .transpose()?;
        let audio_pool = ctx
            .as_ref()
            .filter(|_| audio_bytes > 0)
            .map(|c| BufferPool::new(c.clone(), audio_bytes, cfg.max_batches_out, &waiting));
        let (mut feat_free, mut feat_pool) = (Vec::new(), Vec::new());
        for f in &cfg.feats {
            let bytes = cfg.batch * f.rows * f.row_bytes;
            feat_free.push(regions(n_audio, bytes)?);
            if let Some(c) = &ctx {
                feat_pool.push(BufferPool::new(
                    c.clone(),
                    bytes,
                    cfg.max_batches_out,
                    &waiting,
                ));
            }
        }
        let (audio_free2, feat_free2) = (audio_free.clone(), feat_free.clone());
        let feats_io = cfg.feats.clone();
        let feats_slot = cfg.feats.clone();
        if cfg.sessions + cfg.cpu_decoders == 0 {
            return Err(Error::Other(
                "no decoders: sessions and cpu_decoders are both 0".into(),
            ));
        }
        let decoders = Arc::new(Decoders::new(
            cfg.cpu_decoders > 0,
            ctx.as_ref().filter(|_| cfg.sessions > 0),
        )?);
        let pool_kernels = match &ctx {
            Some(c) if cfg.gpu_pool_bytes > 0 => {
                Some(crate::video_pool::Kernels::new(c).map_err(Error::Other)?)
            }
            _ => None,
        };
        let pool_cap = cfg.gpu_pool_bytes as u64;
        // A decode thread that panics or cannot start (its device memory, its decoder) is reported by next_batch
        // (else the lane would run on fewer decoders, or stop with no reason given).
        let panicked: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        type ThreadFn = Box<dyn FnOnce() -> std::result::Result<(), String> + Send>;
        let guard = |slot: Arc<Mutex<Option<String>>>, name: &'static str, f: ThreadFn| {
            move || {
                let msg = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
                    Ok(Ok(())) => return,
                    Ok(Err(m)) => {
                        log::error!("{name} thread failed: {m}");
                        format!("{name} thread failed: {m}")
                    }
                    Err(e) => {
                        let m = e
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_default();
                        format!("{name} thread panicked: {m}")
                    }
                };
                slot.lock().unwrap().get_or_insert(msg);
            }
        };
        let nice = cfg.tuning.cpu_decode_nice.unwrap_or(5);
        let pad = cfg.pad;
        let (workers, threads) = cpu_split(&cfg, hybrid_extra);
        for _ in 0..workers {
            let (c, j, d, st) = (ctx.clone(), jobs.clone(), done_tx.clone(), stats.clone());
            let aout = cfg.audio.zip(audio_shape).map(|(a, (c, n))| (a.rate, c, n));
            std::thread::Builder::new()
                .name("forebay-cpudec".into())
                .spawn(guard(
                    panicked.clone(),
                    "CPU decode",
                    Box::new(move || cpu_thread(c, j, hybrid, nice, threads, pad, d, aout, st)),
                ))?;
        }
        for _ in 0..cfg.sessions {
            let c = ctx.clone().expect("NVDEC sessions imply a CUDA device");
            let (j, d, st) = (jobs.clone(), done_tx.clone(), stats.clone());
            let aout = cfg.audio.zip(audio_shape).map(|(a, (c, n))| (a.rate, c, n));
            std::thread::Builder::new()
                .name("forebay-nvdec".into())
                .spawn(guard(
                    panicked.clone(),
                    "NVDEC",
                    Box::new(move || session_thread(c, j, hybrid, pad, d, aout, st)),
                ))?;
        }
        // The IO task completes pool hits itself (they never reach a decoder), audio included.
        let done_io = done_tx.clone();
        let aout_io = cfg.audio.zip(audio_shape).map(|(a, (c, n))| (a.rate, c, n));
        drop(done_tx);

        // IO: item by item, in planner order, `lookahead` items in flight.
        let rank = cfg.rank;
        let (b, start, spacing, short_policy) = (
            cfg.batch as u64,
            cfg.start_step,
            cfg.spacing.clone(),
            cfg.short,
        );
        // A remote dataset's disk cache (window plans: the window reader's). Clips are read as chunks
        // of their video's media, kept by when the plan next reads the video (stream positions).
        let disk = match (&window, remote, &dataset) {
            (None, true, Some(ds)) => forebay_runtime::plan_cache::for_dataset(
                &cfg.tuning,
                ds,
                sched.arena().clone(),
                rt.handle(),
            ),
            _ => None,
        };
        if let Some(dc) = &disk {
            let media = |rows: &VideoRows, objects: &[Arc<str>], r: u64| {
                let m = rows.get(r).media;
                Read::new(objects[m.0 as usize].clone(), m.1..m.1 + m.2)
            };
            let (p, rw, ob) = (plan.clone(), rows.clone(), objects.clone());
            let block = (p.epoch_len(0) / rank.size.max(1))
                .next_multiple_of(b)
                .max(b);
            let of_block: forebay_runtime::plan_cache::ReadsIn = Arc::new(move |k| {
                let q0 = k * block;
                video_feed(p.clone(), bucketed, rank, q0 / b, b)
                    .take_while(|(q, ..)| *q < q0 + block)
                    .map(|(q, it, _)| (q, vec![media(&rw, &ob, it.span.sample)]))
                    .collect()
            });
            let plan = forebay_runtime::plan_cache::Chunked::new(
                forebay_runtime::plan_cache::PlanNextUse::by_block(of_block, block),
                (0..n).map(|r| media(&rows, &objects, r)),
                DISK_CHUNK,
            );
            // (fetched ahead from past the clips the lane reads at once)
            let lead = (cfg.lookahead.max(1) as u64 + 1) * b;
            forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, block);
        }
        // The rank's item stream: (index in the stream, planner item, bucket).
        // Window plans: the uses of each composed batch, as planner items (their clip draws), with
        // stream index q = step * b + slot.
        let wp_feed = window.as_ref().map(|(wp, _)| wp.clone());
        let own = || rank_feed(wp_feed.clone(), plan.clone(), bucketed, rank, start, b);
        // (in a join, the groups every lane of the join shares)
        let media_fed = media.is_some();
        let (feed, generation) = match (join, media) {
            (_, Some(m)) => (m, 0),
            (Some(j), None) => {
                let groups = || ClipGroups {
                    items: own(),
                    batch: b,
                    rank: rank.rank,
                };
                let tap = j.tap(groups(), groups()).map_err(Error::Other)?;
                let generation = forebay_source::Feed::generation(&tap);
                (tapped(tap, panicked.clone()), generation)
            }
            (None, None) => (own(), 0),
        };
        // (the pool's read-ahead walks the same stream)
        let pool_uses = (pool_cap > 0)
            .then(|| {
                clip_uses(
                    cfg.draws,
                    rank_feed(wp_feed, plan.clone(), bucketed, rank, start, b),
                    b,
                    Arc::new(meta_io.clone()),
                    shapes.clone(),
                )
            })
            .flatten();
        let draws_mode = cfg.draws;
        let wcache = window.clone();
        let window_sched = window.as_ref().map(|(_, rc)| rc.scheduler().clone());
        let (sched2, rows2, objects2, pool2, stream2, ctx2, stats2, frames_rx) = (
            sched.clone(),
            rows.clone(),
            objects.clone(),
            pool.clone(),
            stream.clone(),
            ctx.clone(),
            stats.clone(),
            frames_free.clone(),
        );
        let shapes2 = shapes.clone();
        let bucket_batch = cfg.bucket_batch.clone();
        let crops = Arc::new(cfg.crops.clone());
        let unit_clamp_io = cfg.unit_clamp.clone();
        let crop_jitter = cfg.crop_jitter;
        let fit = cfg.fit;
        let lookahead = cfg.lookahead.max(1);
        // Media bytes in flight (read, not yet decoded): 3/4 of the arena, in BUDGET_UNIT permits.
        let budget_units = ((arena_bytes as u64 * 3 / 4) / BUDGET_UNIT).max(1) as u32;
        let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
        let jobs_io = CloseOnDrop(jobs.clone());
        let chunked = disk.is_some();
        let (decoders_io, refused_io) = (decoders.clone(), panicked.clone());
        let failure_log = cfg.failure_log.clone();
        let io = rt.spawn(async move {
            let mut current: Option<Arc<Batch>> = None;
            // Stage 1 (concurrent, in order): index (cached / built) + frame plan. Small memory.
            let planned = futures::stream::iter(feed)
                .map(|(q, it, bucket)| {
                    let (indexes, clock, shapes, stats, crops, decoders, refused) = (
                        indexes.clone(),
                        clock.clone(),
                        shapes2.clone(),
                        stats2.clone(),
                        crops.clone(),
                        decoders_io.clone(),
                        refused_io.clone(),
                    );
                    let spacing = spacing.clone();
                    let unit_clamp = unit_clamp_io.clone();
                    async move {
                        let row = it.span.sample;
                        let frames = shapes[bucket as usize].0;
                        let shape_hw = (shapes[bucket as usize].1, shapes[bucket as usize].2);
                        let ix = indexes.get(row).await;
                        let ix = match injected(forebay_runtime::debug::Fault::Io, row) {
                            true => Err(Why::read("injected read failure")),
                            false => ix,
                        };
                        let tl = ix.as_ref().ok().and_then(|x| indexes.timeline(row, x));
                        let clock = on_clock(&clock, row).await;
                        let planned = plan_clip(
                            &decoders,
                            &refused,
                            ix,
                            tl,
                            clock,
                            &it,
                            frames,
                            shape_hw,
                            spacing,
                            Option::as_ref(&*crops),
                            unit_clamp.as_deref(),
                            crop_jitter,
                            fit,
                            short_policy,
                            audio_secs,
                            &stats,
                        );
                        (q, it, bucket, planned)
                    }
                })
                .buffered(lookahead * 2);
            // Stage 2 (sequential): reserve the item's media bytes in position order, so items further
            // back can never hold the arena while the head item waits (bytes return after decode).
            let budget2 = budget.clone();
            // Decoded pool placement, in position order (the planner runs the same).
            let mut placement = forebay_runtime::decoded_pool::HostPlacement::<
                ClipKey,
                crate::video_pool::PooledClip,
            >::new(pool_cap, pool_uses);
            let reserved = planned.then(move |(q, it, bucket, planned)| {
                let budget = budget2.clone();
                let pool = match planned
                    .as_ref()
                    .ok()
                    .and_then(|p| Some((p, p.ix.video.as_ref()?)))
                {
                    Some((p, v)) if pool_cap > 0 => placement.place(
                        clip_key(draws_mode, &it, &p.shown),
                        crate::video_pool::clip_bytes(p.shown.len(), v.width, v.height),
                    ),
                    _ => {
                        placement.skip(&clip_key(draws_mode, &it, &[]));
                        forebay_runtime::decoded_pool::HostUse::Miss
                    }
                };
                let hit = pool.is_hit();
                async move {
                    let need: u64 = if hit {
                        // A hit reads only its audio (the frames come from the pool).
                        planned
                            .as_ref()
                            .ok()
                            .and_then(|p| p.aud.as_ref())
                            .map_or(0, |a| a.range.end - a.range.start)
                    } else {
                        planned.as_ref().ok().map_or(0, |p| {
                            p.groups
                                .iter()
                                .map(|g| g.range.end - g.range.start)
                                .sum::<u64>()
                                + p.aud.as_ref().map_or(0, |a| a.range.end - a.range.start)
                        })
                    };
                    // (read in chunks: the chunks, up to one more at each end, and the copies)
                    let need = if chunked && need > 0 {
                        2 * (need + DISK_CHUNK)
                    } else {
                        need
                    };
                    let permits = (need.div_ceil(BUDGET_UNIT) as u32).clamp(1, budget_units);
                    let permit = budget.acquire_many_owned(permits).await.ok();
                    (q, it, bucket, planned, permit, pool)
                }
            });
            // Stage 3 (concurrent, in order): the media reads.
            let items = reserved
                .map(|(q, it, bucket, planned, permit, pool)| {
                    let (sched, rows, objects, stats) = (
                        sched2.clone(),
                        rows2.clone(),
                        objects2.clone(),
                        stats2.clone(),
                    );
                    let wcache = wcache.clone();
                    let disk = disk.clone();
                    let feats = feats_io.clone();
                    async move {
                        // Window plans: the clip's window is resident before its ranges are read
                        // (they are then served from it).
                        if let Some((wp, rc)) = &wcache {
                            let bt = wp.rank_batch(q / b, rank.size, rank.rank);
                            rc.wait(bt.epoch, bt.window).await;
                        }
                        let row = it.span.sample;
                        let r = &rows.get(row);
                        let mut audio = None;
                        // (per tensor column: its bytes, its leading rows before the tensor's start, its rows)
                        let mut feat: Vec<(Option<BufMut>, usize, usize)> = Vec::new();
                        let short = planned.as_ref().is_ok_and(|p| p.short);
                        let crop = planned.as_ref().ok().and_then(|p| p.crop);
                        let frame_index = planned
                            .as_ref()
                            .ok()
                            .map(|p| p.frame_index.clone())
                            .unwrap_or_default();
                        let hit = pool.is_hit();
                        let item = async {
                            let Planned {
                                ix,
                                groups,
                                shown,
                                t0,
                                aud,
                                ..
                            } = planned?;
                            // One read_many_mut: a clip's frame groups (and audio) are
                            // neighbouring ranges of one object, merged into few GETs. A pool hit
                            // reads only its audio (its frames come from the pool).
                            let obj = objects[r.media.0 as usize].clone();
                            let groups = if hit { Vec::new() } else { groups };
                            let mut reqs: Vec<Read> = groups
                                .iter()
                                .map(|g| {
                                    stats.media_reads.fetch_add(1, Relaxed);
                                    stats
                                        .media_bytes
                                        .fetch_add(g.range.end - g.range.start, Relaxed);
                                    Read::new(
                                        obj.clone(),
                                        r.media.1 + g.range.start..r.media.1 + g.range.end,
                                    )
                                })
                                .collect();
                            if let Some(a) = &aud {
                                reqs.push(Read::new(
                                    obj.clone(),
                                    r.media.1 + a.range.start..r.media.1 + a.range.end,
                                ));
                            }
                            // The feature window: rows [round(t0 * rate), + rows) of the row's tensor, the
                            // part inside it read (in the same batch of reads), the rest zero.
                            // (a column without a rate: the row's tensor from its start)
                            let feat_read: Vec<(usize, usize)> = feats
                                .iter()
                                .zip(&r.feat)
                                .map(|(f, &(fo, foff, flen))| {
                                    let rb = f.row_bytes as i64;
                                    let total = flen as i64 / rb;
                                    let i0 = f.rate.map_or(0, |rate| (t0 * rate).round() as i64);
                                    let (a, e) =
                                        (i0.clamp(0, total), (i0 + f.rows as i64).clamp(0, total));
                                    if e > a {
                                        reqs.push(Read::new(
                                            objects[fo as usize].clone(),
                                            foff + (a * rb) as u64..foff + (e * rb) as u64,
                                        ));
                                    }
                                    ((a - i0).max(0) as usize, (e - a).max(0) as usize)
                                })
                                .collect();
                            let mut got = match &disk {
                                // The clip's media through the disk cache, in chunks; the columns
                                // as they are.
                                Some(dc) => {
                                    dc.advance(q);
                                    let m = groups.len() + aud.is_some() as usize;
                                    let cols = reqs.split_off(m);
                                    let ranges: Vec<_> =
                                        reqs.into_iter().map(|r| r.range).collect();
                                    let media = r.media.1..r.media.1 + r.media.2;
                                    let (mut a, b) = futures::join!(
                                        read_chunked(&sched, &obj, media, &ranges),
                                        sched.read_many_mut(cols)
                                    );
                                    a.extend(b);
                                    a
                                }
                                None => sched.read_many_mut(reqs).await,
                            };
                            // (the columns' reads came last, in order: popped from the back)
                            let mut tail: Vec<Option<BufMut>> = feat_read
                                .iter()
                                .rev()
                                .map(|&(_, n)| {
                                    if n > 0 {
                                        got.pop().and_then(|b| b.ok())
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            tail.reverse();
                            feat = feat_read
                                .iter()
                                .zip(tail)
                                .map(|(&(lead, n), buf)| {
                                    let n = if buf.is_some() { n } else { 0 };
                                    (buf, lead, n)
                                })
                                .collect();
                            if let Some(mut a) = aud {
                                a.buf = got.pop().and_then(|b| b.ok());
                                audio = a.buf.is_some().then_some(a);
                            }
                            let mut bufs = Vec::with_capacity(groups.len());
                            for b in got {
                                bufs.push(b.map_err(Why::from)?);
                            }
                            Ok::<_, Why>((ix, groups, bufs, shown, t0))
                        }
                        .await;
                        (
                            it,
                            bucket,
                            item,
                            audio,
                            permit,
                            (short, crop, frame_index, pool, feat),
                        )
                    }
                })
                .buffered(lookahead);
            futures::pin_mut!(items);
            // An item that could not be read or planned keeps its slot and fails there, as one that does not
            // decode.
            let (mut step, mut slot) = (start, 0usize);
            while let Some((
                it,
                bucket,
                item,
                audio,
                permit,
                (short, crop, frame_index, pool, feat),
            )) = items.next().await
            {
                // (this step's clips: its bucket's batch size, else the lane's)
                let bb = bucket_batch
                    .get(bucket as usize)
                    .copied()
                    .unwrap_or(b as usize);
                if slot == 0 {
                    // New batch: its buffer, writable once the previous consumer released it.
                    let got = tokio::task::block_in_place(|| match (&ctx2, &pool2, &stream2) {
                        (Some(ctx2), Some(pool2), Some(stream2)) => {
                            let _ = ctx2.bind_to_thread();
                            let out = pool2.get(stream2)?;
                            let ev = ctx2.new_event(None)?;
                            ev.record(stream2)?;
                            let p = {
                                let (p, _sync) = out.device_ptr(stream2);
                                p
                            };
                            Ok::<_, Error>((p, BatchOut::Cuda(out), Some(ev)))
                        }
                        _ => {
                            // (The consumer hands the region back by dropping its HostTensor.)
                            let r = frames_rx
                                .as_ref()
                                .expect("host frame regions on the CPU")
                                .take()?;
                            Ok((r.as_ptr() as u64, BatchOut::Host(r), None))
                        }
                    });
                    let (ptr, out, writable) = match got {
                        Ok(x) => x,
                        // (next_batch reports it: the step has nowhere to decode to)
                        Err(e) => {
                            refused_io.lock().unwrap().get_or_insert(format!(
                                "allocating a batch's {} MiB of frames: {e}",
                                out_bytes >> 20
                            ));
                            return;
                        }
                    };
                    let audio_buf = match &audio_free2 {
                        Some(rx) => {
                            let Ok(r) = tokio::task::block_in_place(|| rx.take()) else {
                                return;
                            };
                            Some(r)
                        }
                        None => None,
                    };
                    let mut feat_buf = Vec::with_capacity(feat_free2.len());
                    for rx in &feat_free2 {
                        let Ok(r) = tokio::task::block_in_place(|| rx.take()) else {
                            return;
                        };
                        feat_buf.push(r);
                    }
                    current = Some(Arc::new(Batch {
                        step,
                        log: failure_log.clone(),
                        bucket,
                        shape: shapes2[bucket as usize],
                        short: AtomicUsize::new(0),
                        frame_index: Mutex::new(vec![-1; bb * shapes2[bucket as usize].0 as usize]),
                        crops: Mutex::new(vec![[f32::NAN; 4]; bb]),
                        out_ptr: ptr,
                        out: Mutex::new(Some(out)),
                        writable,
                        copies: Mutex::new(Vec::new()),
                        left: AtomicUsize::new(bb),
                        fails: AtomicUsize::new(0),
                        rows: Mutex::new(vec![0; bb]),
                        units: Mutex::new(vec![0; bb]),
                        positions: Mutex::new(vec![0; bb]),
                        starts: Mutex::new(vec![f64::NAN; bb]),
                        failed: Mutex::new(vec![false; bb]),
                        audio: audio_buf,
                        feat_len: Mutex::new(vec![vec![0; bb]; feat_buf.len()]),
                        feats: feat_buf,
                        hits: Mutex::new(Vec::new()),
                    }));
                }
                let batch = current.clone().unwrap();
                let row = it.span.sample;
                let item = item.map_err(|why| batch.log.record(step, row, why)).ok();
                for (k, (region, f)) in batch.feats.iter().zip(&feats_slot).enumerate() {
                    // The slot's window: its rows inside the tensor, zero before and after.
                    let per = f.rows * f.row_bytes;
                    // SAFETY: slot `slot` owns bytes [slot * per, + per) of the batch's feature region; only
                    // this task writes them, before the batch is handed out.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(region.as_ptr().add(slot * per), per)
                    };
                    dst.fill(0);
                    let mut n = 0;
                    if let Some((Some(buf), lead, rows)) = feat.get(k) {
                        let at = lead * f.row_bytes;
                        let len = (rows * f.row_bytes).min(buf.len()).min(per - at.min(per));
                        dst[at..at + len].copy_from_slice(&buf[..len]);
                        n = (len / f.row_bytes) as i64;
                    }
                    batch.feat_len.lock().unwrap()[k][slot] = n;
                }
                batch.rows.lock().unwrap()[slot] = row;
                batch.units.lock().unwrap()[slot] = it.unit;
                batch.positions.lock().unwrap()[slot] = it.position;
                if short {
                    batch.short.fetch_add(1, Relaxed);
                    stats2.short.fetch_add(1, Relaxed);
                }
                {
                    let n = batch.shape.0 as usize;
                    let mut fi = batch.frame_index.lock().unwrap();
                    if frame_index.len() == n {
                        fi[slot * n..(slot + 1) * n].copy_from_slice(&frame_index);
                    }
                    if let Some(c) = crop {
                        batch.crops.lock().unwrap()[slot] = c;
                    }
                }
                let cpu_only = item
                    .as_ref()
                    .and_then(|i| i.0.video.as_ref())
                    .is_some_and(|v| decoders_io.cpu_only(v));
                let f = Fetched {
                    crop,
                    slot,
                    cpu_only,
                    batch,
                    item,
                    audio,
                    _permit: permit,
                    pool,
                };
                if let forebay_runtime::decoded_pool::HostUse::Hit(c) = &f.pool {
                    // Pool hit: next_batch converts it from the pooled clip (whose fill, at an
                    // earlier position, is done by then); the slot is complete now.
                    f.batch.hits.lock().unwrap().push((slot, c.clone(), crop));
                    let ok = item_ok(&f);
                    // (Its audio, read above, is decoded here as a decoded item's would be.)
                    if !tokio::task::block_in_place(|| complete(f, ok, aout_io, &stats2, &done_io))
                    {
                        return;
                    }
                } else if !tokio::task::block_in_place(|| jobs_io.0.push(f)) {
                    return;
                }
                slot += 1;
                if slot
                    == bucket_batch
                        .get(bucket as usize)
                        .copied()
                        .unwrap_or(b as usize)
                {
                    slot = 0;
                    step += 1;
                }
            }
        });
        let facts = Facts {
            source: cfg.source,
            videos: unique_videos,
            units: nu,
            objects: objects.len() as u64,
            media_bytes,
            classes,
            shapes,
            bucket_videos,
            remote,
        };
        let cuda = match (ctx, stream, pool) {
            (Some(ctx), Some(stream), Some(pool)) => Some(VideoCuda {
                stream,
                ctx,
                pool,
                audio_pool,
                inflight: std::collections::VecDeque::new(),
                feat_pool,
                feat_inflight: std::collections::VecDeque::new(),
                pool_kernels,
                uploads: Default::default(),
            }),
            _ => None,
        };
        log::debug!(
            "video engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(VideoLane {
            generation,
            media: media_fed,
            panicked,
            window_sched,
            jobs,
            last_batch: None,
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            cuda,
            frames_free,
            done_rx,
            pending: BTreeMap::new(),
            n,
            audio_free,
            audio_shape,
            feat_free,
            waiting,
            stats,
            index_stats,
            facts,
            epochs,
        })
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// The window reads' scheduler (window plans: a range cache serves the lane's reads).
    pub fn window_scheduler(&self) -> Option<&Scheduler> {
        self.window_sched.as_ref()
    }

    /// Pinned audio buffers whose upload completed go back to the reader.
    fn retire_audio(&mut self) {
        let Some(cu) = self.cuda.as_mut() else {
            return;
        };
        while let Some((ev, _)) = cu.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, r) = cu.inflight.pop_front().unwrap();
            if let Some(f) = &self.audio_free {
                f.put(r);
            }
        }
        while let Some((ev, _, _)) = cu.feat_inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, k, r) = cu.feat_inflight.pop_front().unwrap();
            if let Some(f) = self.feat_free.get(k) {
                f.put(r);
            }
        }
    }

    /// The next batch in step order (blocks until its clips are decoded; GPU work is not waited on).
    pub fn next_batch(&mut self) -> Result<VideoBatch> {
        let _waiting = self.waiting.enter();
        if let Some(cu) = &self.cuda {
            cu.ctx.bind_to_thread()?;
        }
        let t_wait = std::time::Instant::now();
        let mut stalled = Wait::default();
        let wait = forebay_core::trace::span(c"video.wait");
        let b = loop {
            self.retire_audio();
            if let Some(m) = self.panicked.lock().unwrap().clone() {
                return Err(Error::Other(m));
            }
            if let Some(b) = self.pending.remove(&self.next) {
                break b;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {
                    stalled.check(|| format!("video step {}", self.next));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let m = self.panicked.lock().unwrap().clone();
                    return Err(Error::Other(m.unwrap_or_else(|| "engine stopped".into())));
                }
            }
        };
        drop(wait);
        self.stats
            .wait_ns
            .fetch_add(t_wait.elapsed().as_nanos() as u64, Relaxed);
        self.stats.batches.fetch_add(1, Relaxed);
        // Consumer pace for the hybrid queue's slack test.
        let now = std::time::Instant::now();
        if let Some(t) = self.last_batch.replace(now) {
            JobQueue::note(&self.jobs.batch_ns, (now - t).as_nanos() as u64);
        }
        self.jobs.next.store(self.next + 1, Relaxed);
        self.jobs.cv.notify_all();
        if let Some(cu) = &self.cuda {
            for ev in b.copies.lock().unwrap().drain(..) {
                cu.stream.wait(&ev)?;
            }
        }
        self.next += 1;
        let (frames, h, w) = b.shape;
        let hits = std::mem::take(&mut *b.hits.lock().unwrap());
        if let (false, Some(cu)) = (hits.is_empty(), &self.cuda)
            && let Some(k) = &cu.pool_kernels
        {
            let slot_bytes = frames as u64 * 3 * (h * w) as u64;
            for (slot, cell, crop) in hits {
                let served = match cell.wait() {
                    Some(clip) if clip.frames.len() == frames as usize => k
                        .serve(
                            &cu.stream,
                            &clip,
                            crop,
                            b.out_ptr + slot as u64 * slot_bytes,
                            (h, w),
                        )
                        .is_ok(),
                    _ => false,
                };
                if served {
                    self.stats.pool_hits.fetch_add(1, Relaxed);
                } else {
                    // Its fill failed: so does this use.
                    let row = b.rows.lock().unwrap()[slot];
                    let why = Why::decode("the decode it shares with an earlier use failed");
                    b.log.record(b.step, row, why);
                    self.stats.failed.fetch_add(1, Relaxed);
                    b.fails.fetch_add(1, Relaxed);
                    b.failed.lock().unwrap()[slot] = true;
                    b.starts.lock().unwrap()[slot] = f64::NAN;
                }
            }
        }
        // A failed clip is replaced, whole, by another example of the batch (forebay_source::example): its frames on
        // the lane stream (host: a copy), audio in the pinned buffer before its upload, features, and below its
        // row, unit, position, start, frame numbers, crop and fields.
        let failed = b.failed.lock().unwrap().clone();
        // (fed by a media plan: every slot is the plan's, its fillers included)
        let valid = if self.media {
            failed.len() as u64
        } else {
            self.epochs.valid(b.step)
        };
        let failures = forebay_source::example::failed_examples(&failed, valid as usize);
        let (subs, zeroed) = match forebay_source::example::settle(
            &failed,
            valid as usize,
            self.cfg.failures,
            "video engine",
            b.step,
        )? {
            forebay_source::example::Resolution::Intact
            | forebay_source::example::Resolution::Lost => (None, Vec::new()),
            forebay_source::example::Resolution::Substituted(src) => (Some(src), Vec::new()),
            forebay_source::example::Resolution::Zeroed => {
                (None, (0..failed.len()).filter(|&i| failed[i]).collect())
            }
        };
        if !zeroed.is_empty() {
            self.zero_clips(&b, &zeroed)?;
        }
        let mut replaced = Vec::new();
        if let Some(subs) = &subs {
            let slot_bytes = frames as usize * 3 * (h * w) as usize;
            for (s, &src) in subs.iter().enumerate().filter(|&(s, &j)| s != j) {
                let (to, from) = (
                    b.out_ptr + (s * slot_bytes) as u64,
                    b.out_ptr + (src * slot_bytes) as u64,
                );
                match &self.cuda {
                    Some(cu) => {
                        // SAFETY: both slots lie inside the batch buffer; ordered on the lane
                        // stream after the sessions' copies (waited on above).
                        let r = unsafe {
                            sys::cuMemcpyDtoDAsync_v2(to, from, slot_bytes, cu.stream.cu_stream())
                        };
                        if r != sys::CUresult::CUDA_SUCCESS {
                            return Err(Error::Other(format!("replace copy: {r:?}")));
                        }
                    }
                    // SAFETY: host output: both slots lie inside the batch's region (distinct
                    // slots); the decode workers are done with this batch.
                    None => unsafe {
                        std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, slot_bytes)
                    },
                }
                if let (Some(region), Some((c, n))) = (&b.audio, self.audio_shape) {
                    let per = c as usize * n;
                    // SAFETY: the sessions are done with this batch; slots are disjoint ranges.
                    unsafe {
                        let base = region.as_ptr() as *mut f32;
                        std::ptr::copy_nonoverlapping(base.add(src * per), base.add(s * per), per);
                    }
                }
                for (k, (region, f)) in b.feats.iter().zip(&self.cfg.feats).enumerate() {
                    let per = f.rows * f.row_bytes;
                    // SAFETY: the IO task wrote every slot before handing the batch over; slots are
                    // disjoint ranges.
                    unsafe {
                        let base = region.as_ptr();
                        std::ptr::copy_nonoverlapping(base.add(src * per), base.add(s * per), per);
                    }
                    let mut fl = b.feat_len.lock().unwrap();
                    fl[k][s] = fl[k][src];
                }
                if (s as u64) < valid {
                    replaced.push((s, src));
                }
            }
        }
        let subs = subs.as_deref();
        let gather =
            |v: &Mutex<Vec<u64>>| forebay_source::example::gather(&v.lock().unwrap(), subs);
        let (rows, units, positions) = (gather(&b.rows), gather(&b.units), gather(&b.positions));
        let starts = forebay_source::example::gather(&b.starts.lock().unwrap(), subs);
        let crops = forebay_source::example::gather(&b.crops.lock().unwrap(), subs);
        let frame_index = {
            // (frames per clip: [B * frames], row-major)
            let fi = b.frame_index.lock().unwrap();
            match subs {
                Some(src) if fi.len() == src.len() * frames as usize => {
                    let t = frames as usize;
                    src.iter()
                        .flat_map(|&j| fi[j * t..(j + 1) * t].iter().copied())
                        .collect()
                }
                _ => fi.clone(),
            }
        };
        let out = b
            .out
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| Error::Other("batch taken".into()))?;
        // (the batch's clips: its bucket's batch size)
        let nb = rows.len();
        let fshape = vec![nb as i64, frames as i64, 3, h as i64, w as i64];
        let field_idx: &[u64] = if self.cfg.fields_by_unit {
            &units
        } else {
            &rows
        };
        let (frames, audio, fields) = match (&mut self.cuda, out) {
            (Some(cu), BatchOut::Cuda(out)) => {
                // Audio: one H2D of the batch's pinned [B, C, S] buffer (released once the copy is
                // done).
                let audio = match (&cu.audio_pool, &b.audio, self.audio_shape) {
                    (Some(pool), Some(region), Some((c, n))) => {
                        let bytes = nb * c as usize * n * 4;
                        let mut dst = pool.get(&cu.stream)?;
                        // SAFETY: the region holds `bytes` floats written by the sessions (every
                        // slot written or zero-filled) and stays alive in `inflight` until the
                        // event below completes.
                        let host = unsafe { std::slice::from_raw_parts(region.as_ptr(), bytes) };
                        cu.stream.memcpy_htod(host, &mut dst.slice_mut(0..bytes))?;
                        let done = cu.ctx.new_event(None)?;
                        done.record(&cu.stream)?;
                        cu.inflight.push_back((done, region.clone()));
                        Some((dst, pool.clone(), c, n))
                    }
                    _ => None,
                };
                let fields = forebay_runtime::device::field_tensors(
                    &self.cfg.fields,
                    field_idx,
                    valid as usize,
                    &[field_idx.len() as i64],
                    Some((&cu.ctx, &cu.stream, &mut cu.uploads)),
                )?;
                let ready = Arc::new(cu.ctx.new_event(None)?);
                ready.record(&cu.stream)?;
                let fields = forebay_runtime::device::field_batch(
                    fields,
                    Some((&cu.ctx, &cu.stream, &ready)),
                )?;
                let ordinal = cu.ctx.ordinal() as i32;
                let audio = audio.map(|(dst, pool, c, n)| {
                    BatchTensor::Cuda(DeviceTensor::new(
                        dst,
                        pool,
                        cu.stream.clone(),
                        vec![nb as i64, c as i64, n as i64],
                        DType::F32,
                        ready.clone(),
                        ordinal,
                    ))
                });
                let frames = BatchTensor::Cuda(DeviceTensor::new(
                    out,
                    cu.pool.clone(),
                    cu.stream.clone(),
                    fshape,
                    DType::U8,
                    ready,
                    ordinal,
                ));
                (frames, audio, fields)
            }
            (None, BatchOut::Host(region)) => {
                // The host regions themselves are the batch: back to the lane once dropped.
                let free = self
                    .frames_free
                    .as_ref()
                    .ok_or_else(|| Error::Other("video engine: no host frame regions".into()))?;
                let frames = HostTensor::lane(region, 0, free, fshape, DType::U8)?;
                let audio = match (&b.audio, self.audio_shape, &self.audio_free) {
                    (Some(region), Some((c, n)), Some(free)) => {
                        Some(BatchTensor::Host(HostTensor::lane(
                            region.clone(),
                            0,
                            free,
                            vec![nb as i64, c as i64, n as i64],
                            DType::F32,
                        )?))
                    }
                    _ => None,
                };
                let fields = forebay_runtime::device::field_batch(
                    forebay_runtime::device::field_tensors(
                        &self.cfg.fields,
                        field_idx,
                        valid as usize,
                        &[field_idx.len() as i64],
                        None,
                    )?,
                    None,
                )?;
                (BatchTensor::Host(frames), audio, fields)
            }
            _ => {
                return Err(Error::Other(
                    "video batch: output and engine device differ".into(),
                ));
            }
        };
        let lens = std::mem::take(&mut *b.feat_len.lock().unwrap());
        let mut feats = Vec::with_capacity(b.feats.len());
        for (k, ((region, f), len)) in b.feats.iter().zip(&self.cfg.feats).zip(lens).enumerate() {
            let mut shape = vec![nb as i64, f.rows as i64];
            shape.extend(&f.shape);
            let bytes = nb * f.rows * f.row_bytes;
            let t = match &mut self.cuda {
                Some(cu) => {
                    // One H2D of the batch's pinned windows (released once the copy is done).
                    let pool = cu
                        .feat_pool
                        .get(k)
                        .ok_or_else(|| Error::Other("tensor column pool".into()))?;
                    let mut dst = pool.get(&cu.stream)?;
                    // SAFETY: the region holds `bytes` written by the IO task and stays alive in
                    // `feat_inflight` until the event below completes.
                    let host = unsafe { std::slice::from_raw_parts(region.as_ptr(), bytes) };
                    cu.stream.memcpy_htod(host, &mut dst.slice_mut(0..bytes))?;
                    let done = cu.ctx.new_event(None)?;
                    done.record(&cu.stream)?;
                    cu.feat_inflight.push_back((done, k, region.clone()));
                    let ready = Arc::new(cu.ctx.new_event(None)?);
                    ready.record(&cu.stream)?;
                    BatchTensor::Cuda(DeviceTensor::new(
                        dst,
                        pool.clone(),
                        cu.stream.clone(),
                        shape,
                        f.dtype,
                        ready,
                        cu.ctx.ordinal() as i32,
                    ))
                }
                None => {
                    let free = self
                        .feat_free
                        .get(k)
                        .ok_or_else(|| Error::Other("tensor column regions".into()))?;
                    BatchTensor::Host(HostTensor::lane(region.clone(), 0, free, shape, f.dtype)?)
                }
            };
            feats.push((t, len));
        }
        let shape = b.shape;
        let epochs = self.epochs.epochs(&positions);
        self.epochs.delivered(b.step);
        Ok(VideoBatch {
            step: b.step,
            frames,
            fields,
            rows,
            units,
            positions,
            epochs,
            valid,
            starts,
            replaced,
            zeroed,
            audio,
            feats,
            failures,
            bucket: b.bucket,
            shape,
            short: b.short.load(Relaxed),
            frame_index,
            crops,
        })
    }

    /// Zero the clips in `slots` (failed, delivered with their planned identity): their frames on the lane stream
    /// (host: in place), their audio and their features, whose lengths become 0.
    fn zero_clips(&self, b: &Batch, slots: &[usize]) -> Result<()> {
        let (frames, h, w) = b.shape;
        let slot_bytes = frames as usize * 3 * (h * w) as usize;
        for &s in slots {
            let to = b.out_ptr + (s * slot_bytes) as u64;
            match &self.cuda {
                Some(cu) => {
                    // SAFETY: the slot lies inside the batch buffer; ordered on the lane stream after the sessions'
                    // copies (waited on by the caller).
                    let r =
                        unsafe { sys::cuMemsetD8Async(to, 0, slot_bytes, cu.stream.cu_stream()) };
                    if r != sys::CUresult::CUDA_SUCCESS {
                        return Err(Error::Other(format!("zero clip: {r:?}")));
                    }
                }
                // SAFETY: host output: the slot lies inside the batch's region; the decode workers are done with
                // this batch.
                None => unsafe { std::ptr::write_bytes(to as *mut u8, 0, slot_bytes) },
            }
            if let (Some(region), Some((c, n))) = (&b.audio, self.audio_shape) {
                let per = c as usize * n;
                // SAFETY: the sessions are done with this batch; the slot's audio is a range of the region.
                unsafe {
                    std::ptr::write_bytes((region.as_ptr() as *mut f32).add(s * per), 0, per)
                };
            }
            for (k, (region, f)) in b.feats.iter().zip(&self.cfg.feats).enumerate() {
                let per = f.rows * f.row_bytes;
                // SAFETY: the IO task wrote every slot before handing the batch over; the slot's window is a range
                // of the region.
                unsafe { std::ptr::write_bytes(region.as_ptr().add(s * per), 0, per) };
                b.feat_len.lock().unwrap()[k][s] = 0;
            }
        }
        Ok(())
    }

    /// What the lane reads.
    pub fn facts(&self) -> &Facts {
        &self.facts
    }

    /// Counters (monotonic since the lane started), by name.
    pub fn counters(&self) -> Vec<(&'static str, u64)> {
        let (s, x) = (&self.stats, &self.index_stats);
        vec![
            ("items", s.items.load(Relaxed)),
            ("pool_hits", s.pool_hits.load(Relaxed)),
            ("cpu_item_ns", self.jobs.cpu_ns.load(Relaxed)),
            ("cpu_items", self.jobs.cpu_taken.load(Relaxed)),
            ("queue_depth_sum", self.jobs.depth_sum.load(Relaxed)),
            ("queue_pops", self.jobs.pops.load(Relaxed)),
            ("nvdec_deferred", self.jobs.nvdec_deferred.load(Relaxed)),
            ("nvdec_wait_ns", self.jobs.nvdec_wait_ns.load(Relaxed)),
            ("nvdec_run_ns", self.jobs.nvdec_run_ns.load(Relaxed)),
            ("nvdec_item_ns", self.jobs.nvdec_ns.load(Relaxed)),
            ("batch_interval_ns", self.jobs.batch_ns.load(Relaxed)),
            ("failed", s.failed.load(Relaxed)),
            ("short", s.short.load(Relaxed)),
            ("media_reads", s.media_reads.load(Relaxed)),
            ("media_bytes", s.media_bytes.load(Relaxed)),
            ("packets_fed", s.packets_fed.load(Relaxed)),
            ("packets_dropped", s.packets_dropped.load(Relaxed)),
            ("frames_out", s.frames_out.load(Relaxed)),
            ("frames_distinct", s.frames_distinct.load(Relaxed)),
            ("lead_in", s.lead_in.load(Relaxed)),
            ("lead_in_first", s.lead_in_first.load(Relaxed)),
            ("gop_us", s.gop_us.load(Relaxed)),
            ("clip_us", s.clip_us.load(Relaxed)),
            ("keyframe_aligned", s.keyframe_aligned.load(Relaxed)),
            ("src_pixels", s.src_pixels.load(Relaxed)),
            ("decode_ns", s.decode_ns.load(Relaxed)),
            ("cpu_items", s.cpu_items.load(Relaxed)),
            ("cpu_decode_ns", s.cpu_decode_ns.load(Relaxed)),
            ("nvdec_call_ns", s.nvdec_call_ns.load(Relaxed)),
            ("frame_output_ns", s.frame_output_ns.load(Relaxed)),
            ("wait_ns", s.wait_ns.load(Relaxed)),
            ("batches", s.batches.load(Relaxed)),
            ("setup_ns", s.setup_ns.load(Relaxed)),
            ("index_blob_reads", x.blob_reads.load(Relaxed)),
            ("index_blob_bytes", x.blob_bytes.load(Relaxed)),
            ("index_built", x.built.load(Relaxed)),
            ("index_build_ns", x.build_ns.load(Relaxed)),
            ("index_download_bytes", x.download_bytes.load(Relaxed)),
            ("index_disk_hits", x.disk_hits.load(Relaxed)),
            ("index_memory_hits", x.memory_hits.load(Relaxed)),
            ("index_failed", x.failed.load(Relaxed)),
        ]
    }
}

impl forebay_source::Batch for VideoBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid as usize
    }
}

impl forebay_source::Engine for VideoLane {
    type Batch = VideoBatch;
    type Error = Error;

    fn next_batch(&mut self) -> Result<VideoBatch> {
        VideoLane::next_batch(self)
    }

    /// The lane's threads and buffers go when it drops.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }

    /// The video lane has nothing to signal: a pending `next_batch` returns once its batch is complete.
    fn stop_handle(&self) -> forebay_source::Stop {
        forebay_source::Stop::new()
    }
}

/// A batch of a video lane opened in a join ([`VideoLane::new_in`]): each failed clip keeps its slot, zeroed, and is
/// reported to the join, which resolves it in every source at once.
pub struct ReportedVideo {
    key: forebay_source::GroupKey,
    batch: VideoBatch,
}

impl forebay_source::Batch for ReportedVideo {
    fn step(&self) -> u64 {
        self.batch.step
    }

    fn valid(&self) -> usize {
        self.batch.valid as usize
    }
}

impl forebay_source::JoinPart for ReportedVideo {
    type Delivered = VideoBatch;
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

    /// `Gather` copies each failed slot's frames, audio, tensor windows and fields from its donor (on the
    /// lane's stream; host: in place) with its identity, frame numbers and crop; `Zero` zeroes its slots'
    /// frames, audio and tensor windows (their fields stay the planned clips': [`Decision::Zero`]).
    ///
    /// [`Decision::Zero`]: forebay_source::Decision::Zero
    fn resolve(
        self,
        d: forebay_source::Decision<'_>,
        _cx: &mut forebay_source::Recovery,
    ) -> Result<VideoBatch> {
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
                for t in std::iter::once(&mut b.frames)
                    .chain(b.audio.as_mut())
                    .chain(b.feats.iter_mut().map(|(t, _)| t))
                    .chain(b.fields.iter_mut().map(|(_, t)| t))
                {
                    t.copy_slots(&moves)?;
                }
                for (_, n) in &mut b.feats {
                    *n = gather(n, Some(src));
                }
                b.rows = gather(&b.rows, Some(src));
                b.units = gather(&b.units, Some(src));
                b.positions = gather(&b.positions, Some(src));
                b.epochs = gather(&b.epochs, Some(src));
                b.starts = gather(&b.starts, Some(src));
                b.crops = gather(&b.crops, Some(src));
                let t = b.shape.0 as usize;
                if b.frame_index.len() == src.len() * t {
                    let fi: Vec<Vec<i64>> = b
                        .frame_index
                        .chunks(t.max(1))
                        .map(<[i64]>::to_vec)
                        .collect();
                    b.frame_index = gather(&fi, Some(src)).concat();
                }
                b.replaced = moves.into_iter().filter(|&(i, _)| i < valid).collect();
            }
            Decision::Zero(slots) => {
                for t in std::iter::once(&mut b.frames)
                    .chain(b.audio.as_mut())
                    .chain(b.feats.iter_mut().map(|(t, _)| t))
                {
                    t.zero_slots(slots)?;
                }
                for (_, n) in &mut b.feats {
                    for &s in slots {
                        n[s] = 0;
                    }
                }
                b.zeroed = slots.to_vec();
            }
        }
        Ok(b)
    }
}

impl forebay_source::Reports for VideoLane {
    type Part = ReportedVideo;

    /// The next batch as a join's part: only for a lane opened in a join ([`VideoLane::new_in`]).
    fn next_part(&mut self) -> Result<ReportedVideo> {
        if self.cfg.failures != forebay_source::example::Policy::Report {
            return Err(Error::Other(
                "video engine: a join takes an engine that reports its failures".into(),
            ));
        }
        let batch = self.next_batch()?;
        Ok(ReportedVideo {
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

impl Drop for VideoLane {
    fn drop(&mut self) {
        log::debug!("video engine stopped before step {}", self.next);
        // Stop the decoders (they drain and exit) and any IO waiting for an output buffer, so the
        // lane's threads, decoders and device memory go with it.
        self.jobs.close();
        for f in self
            .frames_free
            .iter()
            .chain(&self.audio_free)
            .chain(&self.feat_free)
        {
            f.close();
        }
        if let Some(cu) = &self.cuda {
            cu.pool.close();
            if let Some(p) = &cu.audio_pool {
                p.close();
            }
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

/// Lower the calling thread's priority by `nice` (Linux nice steps; Windows: one priority level below
/// normal for any positive `nice`, as its levels are coarse).
fn lower_priority(nice: i32) {
    #[cfg(target_os = "linux")]
    // SAFETY: plain syscalls on the calling thread (setpriority on a thread id applies to that thread).
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        let cur = libc::getpriority(libc::PRIO_PROCESS, tid);
        libc::setpriority(libc::PRIO_PROCESS, tid, (cur + nice).clamp(-20, 19));
    }
    #[cfg(windows)]
    if nice > 0 {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: the pseudo-handle of the calling thread; no other preconditions.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = nice;
}

#[cfg(test)]
mod tests {
    use super::{Device, Sizes, VideoConfig, cpu_split, in_flight};
    use forebay_codec::audio::resample_into;

    fn tone(rate: u32, hz: f64, secs: f64) -> forebay_codec::audio::Audio {
        let n = (rate as f64 * secs) as usize;
        forebay_codec::audio::Audio {
            sample_rate: rate,
            channels: 1,
            samples: (0..n)
                .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32)
                .collect(),
        }
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    /// A batch holds its audio and feature staging while its video decodes, so there is one for each.
    #[test]
    fn every_batch_in_flight_has_its_staging() {
        for (sessions, cpu, device) in [
            (0, 8, Device::Cpu),
            (0, 8, Device::Cuda(0)),
            (3, 6, Device::Cuda(0)),
        ] {
            let mut cfg = VideoConfig::new("ds", 2, 8);
            (cfg.sessions, cfg.cpu_decoders, cfg.device) = (sessions, cpu, device);
            cfg.max_batches_out = 6;
            let s = Sizes::of(&cfg, &[(8, 64, 64)], false).unwrap();
            assert!(s.n_audio >= in_flight(&cfg, s.hybrid_extra));
        }
    }

    #[test]
    fn long_clips_in_small_batches_decode_on_several_threads() {
        let split = |batch: usize, sessions: usize, device: Device| {
            let mut cfg = VideoConfig::new("ds", batch, 8);
            (cfg.cpu_decoders, cfg.sessions, cfg.device) = (16, sessions, device);
            cfg.max_batches_out = 4;
            cpu_split(&cfg, 0)
        };
        let gpu = Device::Cuda(0);
        assert_eq!(split(30, 0, gpu), (16, 1));
        assert_eq!(split(6, 0, gpu), (16, 1));
        assert_eq!(split(1, 0, gpu), (4, 6));
        assert_eq!(split(1, 0, Device::Cpu), (8, 3));
        assert_eq!(split(1, 3, gpu), (16, 1));
    }

    #[test]
    fn passband_kept_and_aliases_removed() {
        // 1 kHz survives 48k -> 16k; 12 kHz (above the 8 kHz output Nyquist) must not alias in.
        let mut out = vec![0f32; 16000];
        resample_into(&tone(48000, 1000.0, 1.0), 16000, 1, &mut out);
        let mid = &out[2000..14000];
        assert!(
            (rms(mid) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
            "1 kHz rms {}",
            rms(mid)
        );
        resample_into(&tone(48000, 12000.0, 1.0), 16000, 1, &mut out);
        assert!(
            rms(&out[2000..14000]) < 0.02,
            "12 kHz leaked: rms {}",
            rms(&out[2000..14000])
        );
    }
}
