//! Video lane: clips of T frames as uint8 [B, T, 3, H, W] on one GPU (NVDEC).
//!
//! IO (tokio) works item by item, `lookahead` items ahead: read the item's media index (tiny; a
//! parsed-index cache keeps hot ones), draw its frame times from the planner's seed, plan the decode
//! runs that produce exactly those frames (`plan_frames`: keyframe to last needed frame, shared
//! within a GOP) and read only those byte ranges. NVDEC session threads (one per session; one
//! session saturates a consumer GPU's single engine, datacenter GPUs have several) feed the packets,
//! convert + resize on the GPU and copy each wanted frame into the item's slot of a pooled batch
//! buffer. The batch is handed out with a ready event (no host sync).
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::BufMut;
use forebay_core::arena::Region;
use forebay_cuda::{Codec, Decoder, DecoderConfig, Output};
use forebay_index::{FrameGroup, MediaIndex, VideoCodec, VideoTrack, plan_frames};
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store,
};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::device::{BufferPool, DType, DeviceTensor};
use crate::{Error, Result};

/// How the T frames of a clip are spaced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spacing {
    /// Every `n`th source frame (clip length depends on the video's frame rate).
    Stride(u32),
    /// At this many frames per second, whatever the source rate (fixed clip duration).
    Fps(f64),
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
    /// Lance dataset with `media` and `media_index` blob columns (forebay ingest), local or s3://.
    pub uri: String,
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
    pub rank: crate::Rank,
    /// Index in this rank's item stream the first batch starts at (default start_step * batch;
    /// from a saved state when items were skipped before it).
    pub start_position: Option<u64>,
    pub shuffle: Shuffle,
    /// NVDEC sessions (decode threads).
    pub sessions: usize,
    /// Items read ahead of the decoder.
    pub lookahead: usize,
    pub device: usize,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Pinned arena for compressed media in flight.
    pub arena_bytes: usize,
    pub audio: Option<AudioOut>,
}

impl VideoConfig {
    pub fn new(uri: impl Into<String>, batch: usize, frames: u32) -> Self {
        VideoConfig {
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
            rank: crate::Rank::default(),
            start_position: None,
            shuffle: Shuffle::GLOBAL,
            sessions: 1,
            lookahead: 32,
            device: 0,
            max_batches_out: 3,
            io_limit: 16,
            arena_bytes: 256 << 20,
            audio: None,
        }
    }
}

/// One batch of clips on the GPU.
pub struct VideoBatch {
    pub step: u64,
    /// uint8 [B, T, 3, H, W].
    pub frames: DeviceTensor,
    pub labels: Vec<i64>,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    /// Clip start times (seconds; NaN for failed items).
    pub starts: Vec<f64>,
    /// float32 [B, C, S] when audio is configured (zeros where the clip had no decodable audio).
    pub audio: Option<DeviceTensor>,
    /// Items skipped before/within this batch because they could not be read or planned (the
    /// batch was filled from the following items instead: later steps shift).
    pub skipped: usize,
    /// (slot, source slot): slots whose decode failed, filled with a copy of another item.
    pub replaced: Vec<(usize, usize)>,
    /// Index in this rank's item stream after the batch's last item: resume from here
    /// (`VideoConfig::start_position`).
    pub end_position: u64,
    pub failures: usize,
}

struct Row {
    media: (u32, u64, u32),
    index: (u32, u64, u32),
    label: i64,
}

fn manifest_rows(dir: &std::path::Path) -> Result<(Vec<Arc<str>>, Vec<Row>)> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{DataType, Int32Type, Int64Type};
    let m = forebay_manifest::Manifest::open(dir)
        .map_err(|e| Error::Other(format!("manifest {}: {e}", dir.display())))?;
    let mb = m
        .blob("media")
        .ok_or_else(|| Error::Other("manifest has no `media` blob".into()))?;
    let ib = m
        .blob("media_index")
        .ok_or_else(|| Error::Other("manifest has no `media_index` blob".into()))?;
    let objects: Vec<Arc<str>> = m.objects().iter().map(|o| Arc::from(o.as_str())).collect();
    let pos: HashMap<&str, u32> = m
        .objects()
        .iter()
        .enumerate()
        .map(|(i, o)| (o.as_str(), i as u32))
        .collect();
    let mut rows = Vec::with_capacity(m.len() as usize);
    for r in 0..m.len() {
        let (l, i) = (m.location(r, mb), m.location(r, ib));
        let label = match m.value(r, "label") {
            Some(a) if a.data_type() == &DataType::Int32 => {
                a.as_primitive::<Int32Type>().value(0) as i64
            }
            Some(a) if a.data_type() == &DataType::Int64 => a.as_primitive::<Int64Type>().value(0),
            _ => -1,
        };
        rows.push(Row {
            media: (pos[l.object], l.offset, l.len),
            index: (pos[i.object], i.offset, i.len),
            label,
        });
    }
    Ok((objects, rows))
}

pub(crate) fn fetch_manifest(
    rt: &tokio::runtime::Runtime,
    store: &Arc<dyn object_store::ObjectStore>,
    bucket: &str,
    prefix: &str,
) -> Result<PathBuf> {
    use object_store::ObjectStoreExt;
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let dir = PathBuf::from(home)
        .join(".cache/forebay/manifests")
        .join(format!("{bucket}/{prefix}"));
    std::fs::create_dir_all(&dir)?;
    for f in [
        "meta.json",
        "objects.arrow",
        "fragments.arrow",
        "rows.arrow",
    ] {
        let path = object_store::path::Path::from(format!("{prefix}/_forebay/{f}"));
        let b = rt
            .block_on(async { store.get(&path).await?.bytes().await })
            .map_err(|e| Error::Read(format!("{path}: {e}")))?;
        std::fs::write(dir.join(f), b)?;
    }
    Ok(dir)
}

const BUDGET_UNIT: u64 = 64 << 10;

/// Test hook: rows listed in env var `name` (comma-separated) fail on purpose.
fn injected(name: &str, row: u64) -> bool {
    std::env::var(name).is_ok_and(|v| v.split(',').any(|x| x.trim().parse() == Ok(row)))
}

fn debug(m: std::fmt::Arguments) {
    if std::env::var_os("FOREBAY_DEBUG").is_some() {
        eprintln!("forebay video: {m}");
    }
}

/// splitmix64 keyed by (seed, position).
fn uniform(seed: u64, position: u64) -> f64 {
    let mut z =
        (seed ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Display-order pts, and the frame period in seconds (median gap).
fn timeline(v: &VideoTrack) -> (Vec<i64>, f64) {
    let mut pts = v.packets.pts.clone();
    pts.sort_unstable();
    let mut gaps: Vec<i64> = pts
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&g| g > 0)
        .collect();
    gaps.sort_unstable();
    let g = gaps.get(gaps.len() / 2).copied().unwrap_or(1);
    (pts, v.time_base.seconds(g) - v.time_base.seconds(0))
}

/// The item's T frame times: a random start (keyed by seed + position) leaving room for the clip.
fn frame_times(v: &VideoTrack, frames: u32, spacing: Spacing, u: f64) -> (Vec<f64>, Vec<i64>, f64) {
    let (pts, period) = timeline(v);
    let first = v.time_base.seconds(pts[0]);
    let last = v.time_base.seconds(*pts.last().unwrap());
    let step = match spacing {
        Spacing::Stride(n) => period * n.max(1) as f64,
        Spacing::Fps(f) => 1.0 / f,
    };
    let span = step * (frames.saturating_sub(1)) as f64;
    let t0 = first + u * (last - first - span).max(0.0);
    // Half a frame period in: the frame shown at each time is the last one with pts <= t.
    let times: Vec<f64> = (0..frames)
        .map(|k| t0 + k as f64 * step + period * 0.5)
        .collect();
    // Which pts each time shows (duplicates allowed: a short video or fps above the source); the
    // same rule plan_frames uses, so every one is in some group's `keep`.
    let order = forebay_index::display_order(v);
    let shown = times
        .iter()
        .map(|&t| v.packets.pts[forebay_index::shown_at(v, &order, t)])
        .collect();
    let _ = &pts;
    (times, shown, t0)
}

/// The decoded audio cut for one clip (first decodable track), with its bytes.
struct AudioItem {
    track: usize,
    cut: forebay_index::AudioCut,
    range: std::ops::Range<u64>,
    buf: Option<BufMut>,
}

/// Interleaved PCM -> `channels` planes of `n` samples at `rate`, written into `out` [C, n]. Mono =
/// channel average, stereo = first two channels (mono duplicated). Band-limited windowed-sinc
/// interpolation (Hann window, 16 zero crossings per side; cutoff at the lower Nyquist frequency of
/// the two rates, so downsampling does not alias). Samples past the cut are zero.
fn resample_into(a: &forebay_audio::Audio, rate: u32, channels: u32, out: &mut [f32]) {
    const ZEROS: f64 = 16.0;
    let (ch_in, n) = (a.channels.max(1) as usize, out.len() / channels as usize);
    let frames = a.frames();
    let ratio = a.sample_rate as f64 / rate as f64; // input samples per output sample
    let cutoff = (1.0 / ratio).min(1.0); // relative to the input Nyquist
    let half = (ZEROS / cutoff).ceil() as isize; // kernel half-width in input samples
    for c in 0..channels as usize {
        // The source signal for this output channel.
        let src: Vec<f32> = (0..frames)
            .map(|f| {
                let row = &a.samples[f * ch_in..(f + 1) * ch_in];
                if channels == 1 {
                    row.iter().sum::<f32>() / ch_in as f32
                } else {
                    row[c.min(ch_in - 1)]
                }
            })
            .collect();
        let plane = &mut out[c * n..(c + 1) * n];
        if ratio == 1.0 {
            for (i, o) in plane.iter_mut().enumerate() {
                *o = src.get(i).copied().unwrap_or(0.0);
            }
            continue;
        }
        for (i, o) in plane.iter_mut().enumerate() {
            let x = i as f64 * ratio;
            let centre = x.floor() as isize;
            let mut acc = 0.0f64;
            for k in (centre - half + 1)..=(centre + half) {
                if k < 0 || k as usize >= frames {
                    continue;
                }
                let t = (x - k as f64) * cutoff; // in output-rate sample units
                let sinc = if t.abs() < 1e-9 {
                    1.0
                } else {
                    (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t)
                };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * t / ZEROS).cos(); // Hann over |t| <= ZEROS
                if t.abs() <= ZEROS {
                    acc += src[k as usize] as f64 * sinc * w * cutoff;
                }
            }
            *o = acc as f32;
        }
    }
}

/// A read item: its index, decode runs, their bytes, the pts each output frame shows, clip start.
type Item = (Arc<MediaIndex>, Vec<FrameGroup>, Vec<BufMut>, Vec<i64>, f64);

struct Fetched {
    slot: usize,
    batch: Arc<Batch>,
    /// The item's share of the media byte budget, returned when the item is dropped (decoded).
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
    item: Option<Item>,
    audio: Option<AudioItem>,
}

struct Batch {
    step: u64,
    out: Mutex<Option<CudaSlice<u8>>>,
    out_ptr: u64,
    /// Recorded on the lane stream once `out` may be written (its previous consumer is done).
    writable: CudaEvent,
    /// Events recorded on decoder streams after this batch's copies.
    copies: Mutex<Vec<CudaEvent>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    labels: Mutex<Vec<i64>>,
    rows: Mutex<Vec<u64>>,
    positions: Mutex<Vec<u64>>,
    starts: Mutex<Vec<f64>>,
    failed: Mutex<Vec<bool>>,
    skipped: AtomicUsize,
    end_position: std::sync::atomic::AtomicU64,
    /// Pinned float32 [B, C, S] audio for the batch (when configured).
    audio: Option<Arc<forebay_cuda::pinned::PinnedRegion>>,
}

struct Session {
    ctx: Arc<CudaContext>,
    decoders: HashMap<VideoCodec, Decoder>,
    size: (u32, u32),
    frames: u32,
    zero: CudaSlice<u8>,
}

impl Session {
    fn decoder(&mut self, codec: VideoCodec) -> Option<&mut Decoder> {
        let c = match codec {
            VideoCodec::H264 => Codec::H264,
            VideoCodec::Hevc => Codec::Hevc,
            _ => return None,
        };
        if !self.decoders.contains_key(&codec) {
            let cfg = DecoderConfig {
                output: Output::Rgb {
                    size: Some((self.size.1, self.size.0)),
                    planar: true,
                },
                ..Default::default()
            };
            let d = Decoder::new(self.ctx.clone(), c, cfg).ok()?;
            self.decoders.insert(codec, d);
        }
        self.decoders.get_mut(&codec)
    }

    /// Decode one item into its slot; false on failure (the slot is zeroed).
    fn run(&mut self, f: &mut Fetched) -> bool {
        let frame_bytes = 3 * (self.size.0 * self.size.1) as usize;
        let slot_off = f.slot * self.frames as usize * frame_bytes;
        let b = f.batch.clone();
        let row = b.rows.lock().unwrap()[f.slot];
        let ok = (|| -> std::result::Result<(), String> {
            if injected("FOREBAY_FAIL_DECODE_ROWS", row) {
                return Err(format!("injected decode failure (row {row})"));
            }
            let (ix, groups, bufs, shown, _) = f.item.as_mut().ok_or("no item")?;
            let v = ix.video.as_ref().ok_or("no video track")?;
            let codec = v.codec;
            let (ctx, size) = (self.ctx.clone(), self.size);
            let dec = self
                .decoder(codec)
                .ok_or_else(|| format!("no decoder for {codec:?}"))?;
            let stream = dec.stream().clone();
            stream.wait(&b.writable).map_err(|e| e.to_string())?;
            // Frames by pts as they come out (display order within each run).
            let mut got: HashMap<i64, forebay_cuda::Frame> = HashMap::new();
            for (g, buf) in groups.iter().zip(bufs.iter_mut()) {
                let lo = *g.keep.first().ok_or("empty group")?;
                let hi = *g.keep.last().ok_or("empty group")? + 1;
                dec.set_keep(Some(lo..hi));
                dec.feed(&v.param_sets, None)
                    .map_err(|e| format!("decode: {e}"))?;
                let mut tmp = Vec::new();
                for &(pi, off) in &g.video {
                    let pkt = &mut buf[off as usize..off as usize + v.packets.size[pi] as usize];
                    let pts = Some(v.packets.pts[pi]);
                    match v.nal_length_size {
                        0 => dec.feed(pkt, pts).map_err(|e| format!("decode: {e}"))?,
                        4 => {
                            forebay_index::annexb::convert_in_place(pkt)
                                .map_err(|e| e.to_string())?;
                            dec.feed(pkt, pts).map_err(|e| format!("decode: {e}"))?
                        }
                        n => {
                            tmp.clear();
                            forebay_index::annexb::append(&mut tmp, pkt, n)
                                .map_err(|e| e.to_string())?;
                            dec.feed(&tmp, pts).map_err(|e| format!("decode: {e}"))?
                        }
                    }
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
            for (k, p) in shown.iter().enumerate() {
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
            if f.slot == 0 && std::env::var_os("FOREBAY_VERIFY").is_some() {
                verify(&ctx, size, v, ix, groups, bufs, shown, &got, &stream)?;
            }
            for (_, fr) in got.drain() {
                dec.recycle(fr);
            }
            let ev = self.ctx.new_event(None).map_err(|e| e.to_string())?;
            ev.record(&stream).map_err(|e| e.to_string())?;
            b.copies.lock().unwrap().push(ev);
            Ok(())
        })();
        if let Err(e) = &ok
            && std::env::var_os("FOREBAY_DEBUG").is_some()
        {
            eprintln!("forebay video item failed: {e}");
        }
        if ok.is_err() {
            // Zero the slot (on the first decoder's stream, or a fresh one).
            let n = self.frames as usize * frame_bytes;
            let stream = self.ctx.default_stream();
            let _ = stream.wait(&b.writable);
            let (z, _s) = self.zero.device_ptr(&stream);
            // SAFETY: `zero` holds >= n zero bytes; the slot is n bytes inside the batch buffer.
            let _ = unsafe {
                sys::cuMemcpyDtoDAsync_v2(b.out_ptr + slot_off as u64, z, n, stream.cu_stream())
            };
            if let Ok(ev) = self.ctx.new_event(None) {
                let _ = ev.record(&stream);
                b.copies.lock().unwrap().push(ev);
            }
        }
        ok.is_ok()
    }
}

/// Debug check (FOREBAY_VERIFY): every output frame equals that frame decoded on its own with a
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
    got: &HashMap<i64, forebay_cuda::Frame>,
    stream: &Arc<CudaStream>,
) -> std::result::Result<(), String> {
    stream.synchronize().map_err(|e| e.to_string())?;
    let codec = if v.codec == VideoCodec::H264 {
        Codec::H264
    } else {
        Codec::Hevc
    };
    let cfg = DecoderConfig {
        output: Output::Rgb {
            size: Some((size.1, size.0)),
            planar: true,
        },
        ..Default::default()
    };
    let mut bad = 0;
    for p in shown {
        let one = plan_frames(ix, &[v.time_base.seconds(*p)]).map_err(|e| e.to_string())?;
        let g1 = &one[0];
        if g1.keep != [*p] {
            return Err(format!(
                "verify: single plan keeps {:?}, wanted {p}",
                g1.keep
            ));
        }
        // The bytes: inside the item group that covers this run (already converted to Annex-B in
        // place when the track uses 4-byte lengths).
        let (gi, g) = groups
            .iter()
            .enumerate()
            .find(|(_, g)| g.range.start <= g1.range.start && g1.range.end <= g.range.end)
            .ok_or("verify: no covering group")?;
        let buf = &bufs[gi];
        let mut d = Decoder::new(ctx.clone(), codec, cfg).map_err(|e| e.to_string())?;
        d.set_keep(Some(*p..*p + 1));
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
        let mut have = vec![0u8; fr.data.len()];
        d.stream()
            .memcpy_dtoh(&fr.data, want.as_mut_slice())
            .map_err(|e| e.to_string())?;
        stream
            .memcpy_dtoh(&got[p].data, have.as_mut_slice())
            .map_err(|e| e.to_string())?;
        bad += (want != have) as usize;
    }
    eprintln!("forebay verify: {} frames, {bad} mismatches", shown.len());
    if bad > 0 {
        Err(format!("verify: {bad} mismatching frames"))
    } else {
        Ok(())
    }
}

fn session_thread(
    ctx: Arc<CudaContext>,
    jobs: Arc<Mutex<Receiver<Fetched>>>,
    done: SyncSender<Arc<Batch>>,
    size: (u32, u32),
    frames: u32,
    audio: Option<(u32, u32, usize)>,
) {
    if ctx.bind_to_thread().is_err() {
        return;
    }
    let n = 3 * (size.0 * size.1) as usize * frames as usize;
    let Ok(zero) = ctx.default_stream().alloc_zeros::<u8>(n) else {
        return;
    };
    let mut s = Session {
        ctx,
        decoders: HashMap::new(),
        size,
        frames,
        zero,
    };
    loop {
        let mut f = match jobs.lock().unwrap().recv() {
            Ok(f) => f,
            Err(_) => return,
        };
        let ok = f.item.is_some() && s.run(&mut f);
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
                let mut dec = forebay_audio::TrackDecoder::new(track).ok()?;
                dec.decode_cut(track, &a.cut, a.buf.as_ref()?).ok()
            })();
            match decoded {
                Some(pcm) if ok => resample_into(&pcm, rate, ch, out),
                _ => out.fill(0.0),
            }
        }
        if !ok {
            b.fails.fetch_add(1, Relaxed);
            b.failed.lock().unwrap()[f.slot] = true;
            b.starts.lock().unwrap()[f.slot] = f64::NAN;
        } else if let Some((.., t0)) = &f.item {
            b.starts.lock().unwrap()[f.slot] = *t0;
        }
        drop(f);
        if b.left.fetch_sub(1, Relaxed) == 1 && done.send(b).is_err() {
            return;
        }
    }
}

pub struct VideoLane {
    cfg: VideoConfig,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    pool: BufferPool,
    done_rx: Receiver<Arc<Batch>>,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    n: u64,
    /// Device pool, host free list and shape (C, S) for audio.
    audio_pool: Option<BufferPool>,
    audio_free: Option<SyncSender<Arc<forebay_cuda::pinned::PinnedRegion>>>,
    audio_shape: Option<(u32, usize)>,
    /// Pinned audio buffers whose upload is in flight.
    inflight: std::collections::VecDeque<(CudaEvent, Arc<forebay_cuda::pinned::PinnedRegion>)>,
}

impl VideoLane {
    pub fn new(cfg: VideoConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let ctx = CudaContext::new(cfg.device)?;
        ctx.bind_to_thread()?;
        let (transport, manifest): (Arc<dyn Transport>, PathBuf) =
            match cfg.uri.strip_prefix("s3://") {
                Some(rest) => {
                    let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
                    let store = s3_store(cfg.endpoint.as_deref(), bucket, &cfg.region)
                        .map_err(|e| Error::Read(e.to_string()))?;
                    let dir = match &cfg.manifest {
                        Some(d) => d.clone(),
                        None => fetch_manifest(&rt, &store, bucket, prefix.trim_end_matches('/'))?,
                    };
                    (Arc::new(ObjectStoreTransport::new(store)), dir)
                }
                None => (
                    Arc::new(FileTransport::new("/")),
                    cfg.manifest
                        .clone()
                        .unwrap_or_else(|| PathBuf::from(&cfg.uri).join("_forebay")),
                ),
            };
        let (objects, rows) = manifest_rows(&manifest)?;
        let n = rows.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty dataset".into()));
        }
        let (objects, rows) = (Arc::new(objects), Arc::new(rows));
        let plan = Arc::new(Plan::new(
            PerSample(n),
            Repeats::once(n),
            PlanConfig {
                seed: cfg.seed,
                global_batch: cfg.batch as u64 * cfg.rank.size,
                shuffle: cfg.shuffle,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
            },
        ));
        let arena = forebay_cuda::pinned::local_pinned_arena(&ctx, cfg.arena_bytes)?;
        let io_cfg = IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        };
        let sched = Scheduler::new(transport, arena, io_cfg);
        let stream = ctx.new_stream()?;
        let frame_bytes = 3 * (cfg.size.0 * cfg.size.1) as usize;
        let out_bytes = cfg.batch * cfg.frames as usize * frame_bytes;
        let pool = BufferPool::new(ctx.clone(), out_bytes, cfg.max_batches_out);

        let (job_tx, job_rx) = sync_channel::<Fetched>(cfg.lookahead.max(1));
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(cfg.max_batches_out.max(1));
        // Audio: window length, pinned [B, C, S] host buffers (3), device pool.
        let audio_secs = match (cfg.audio, cfg.spacing) {
            (None, _) => None,
            (Some(a), _) if a.seconds.is_some() => a.seconds,
            (Some(_), Spacing::Fps(f)) => Some(cfg.frames as f64 / f),
            (Some(_), Spacing::Stride(_)) => {
                return Err(Error::Other(
                    "audio with stride spacing needs AudioOut::seconds".into(),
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
        let (audio_free_tx, audio_free2) = if audio_bytes > 0 {
            let (tx, rx) = sync_channel::<Arc<forebay_cuda::pinned::PinnedRegion>>(3);
            for _ in 0..3 {
                tx.send(Arc::new(forebay_cuda::pinned::PinnedRegion::alloc(
                    &ctx,
                    audio_bytes,
                )?))
                .map_err(|e| Error::Other(e.to_string()))?;
            }
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let audio_pool = (audio_bytes > 0)
            .then(|| BufferPool::new(ctx.clone(), audio_bytes, cfg.max_batches_out));
        for _ in 0..cfg.sessions.max(1) {
            let (c, j, d) = (ctx.clone(), job_rx.clone(), done_tx.clone());
            let (size, frames) = (cfg.size, cfg.frames);
            let aout = cfg.audio.zip(audio_shape).map(|(a, (c, n))| (a.rate, c, n));
            std::thread::Builder::new()
                .name("forebay-nvdec".into())
                .spawn(move || session_thread(c, j, d, size, frames, aout))?;
        }
        drop(done_tx);

        // IO: item by item, in planner order, `lookahead` items in flight.
        let rank = cfg.rank;
        let start_pos = cfg
            .start_position
            .unwrap_or(cfg.start_step * cfg.batch as u64);
        let (b, start, seed, frames, spacing) = (
            cfg.batch as u64,
            cfg.start_step,
            cfg.seed,
            cfg.frames,
            cfg.spacing,
        );
        let (sched2, plan2, rows2, objects2, pool2, stream2, ctx2) = (
            sched.clone(),
            plan.clone(),
            rows.clone(),
            objects.clone(),
            pool.clone(),
            stream.clone(),
            ctx.clone(),
        );
        let lookahead = cfg.lookahead.max(1);
        // Media bytes in flight (read, not yet decoded): 3/4 of the arena, in BUDGET_UNIT permits.
        let budget_units = ((cfg.arena_bytes as u64 * 3 / 4) / BUDGET_UNIT).max(1) as u32;
        let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
        let io = rt.spawn(async move {
            let index_cache: Arc<Mutex<HashMap<u64, Arc<MediaIndex>>>> = Arc::default();
            let mut current: Option<Arc<Batch>> = None;
            // Stage 1 (concurrent, in order): index (cached) + frame plan. Small memory.
            let planned = futures::stream::iter(start_pos..)
                .map(|q| {
                    let p = rank.position(b, q);
                    let (sched, plan, rows, objects, cache) = (
                        sched2.clone(),
                        plan2.clone(),
                        rows2.clone(),
                        objects2.clone(),
                        index_cache.clone(),
                    );
                    async move {
                        let it = plan.item(p);
                        let row = it.unit;
                        let r = &rows[row as usize];
                        let hit = cache.lock().unwrap().get(&row).cloned();
                        let ix = match hit {
                            Some(ix) => Some(ix),
                            None => {
                                let rd = Read::new(
                                    objects[r.index.0 as usize].clone(),
                                    r.index.1..r.index.1 + r.index.2 as u64,
                                );
                                match sched.read(rd).await {
                                    Err(e) => {
                                        debug(format_args!("index read row {row}: {e}"));
                                        None
                                    }
                                    Ok(bytes) => MediaIndex::from_bytes(&bytes)
                                        .map_err(|e| {
                                            debug(format_args!("index parse row {row}: {e}"))
                                        })
                                        .ok()
                                        .map(|ix| {
                                            let ix = Arc::new(ix);
                                            let mut c = cache.lock().unwrap();
                                            if c.len() > 8192 {
                                                c.clear();
                                            }
                                            c.insert(row, ix.clone());
                                            ix
                                        }),
                                }
                            }
                        };
                        let ix = ix.filter(|_| !injected("FOREBAY_FAIL_IO_ROWS", row));
                        let planned = ix.and_then(|ix| {
                            let v = ix.video.as_ref()?;
                            if v.packets.pts.is_empty() {
                                return None;
                            }
                            let (times, shown, t0) =
                                frame_times(v, frames, spacing, uniform(seed, it.position));
                            let groups = plan_frames(&ix, &times)
                                .map_err(|e| debug(format_args!("plan row {row}: {e}")))
                                .ok()?;
                            let aud = audio_secs.and_then(|secs| {
                                let cp = forebay_index::plan_clip(&ix, t0, t0 + secs).ok()?;
                                let cut = cp
                                    .audio
                                    .into_iter()
                                    .find(|c| forebay_audio::supported(&ix.audio[c.track].codec))?;
                                Some(AudioItem {
                                    track: cut.track,
                                    cut,
                                    range: cp.range,
                                    buf: None,
                                })
                            });
                            Some((ix.clone(), groups, shown, t0, aud))
                        });
                        (q, row, planned)
                    }
                })
                .buffered(lookahead * 2);
            // Stage 2 (sequential): reserve the item's media bytes in position order, so items further
            // back can never hold the arena while the head item waits (bytes return after decode).
            let budget2 = budget.clone();
            let reserved = planned.then(move |(p, row, planned)| {
                let budget = budget2.clone();
                async move {
                    let need: u64 = planned.as_ref().map_or(0, |(_, g, _, _, a)| {
                        g.iter().map(|g| g.range.end - g.range.start).sum::<u64>()
                            + a.as_ref().map_or(0, |a| a.range.end - a.range.start)
                    });
                    let permits = (need.div_ceil(BUDGET_UNIT) as u32).clamp(1, budget_units);
                    let permit = budget.acquire_many_owned(permits).await.ok();
                    (p, row, planned, permit)
                }
            });
            // Stage 3 (concurrent, in order): the media reads.
            let items = reserved
                .map(|(p, row, planned, permit)| {
                    let (sched, rows, objects) = (sched2.clone(), rows2.clone(), objects2.clone());
                    async move {
                        let r = &rows[row as usize];
                        let mut audio = None;
                        let item = async {
                            let (ix, groups, shown, t0, aud) = planned?;
                            if let Some(mut a) = aud {
                                let rd = Read::new(
                                    objects[r.media.0 as usize].clone(),
                                    r.media.1 + a.range.start..r.media.1 + a.range.end,
                                );
                                a.buf = sched.read_mut(rd).await.ok();
                                audio = a.buf.is_some().then_some(a);
                            }
                            let obj = objects[r.media.0 as usize].clone();
                            let mut bufs = Vec::with_capacity(groups.len());
                            for g in &groups {
                                let rd = Read::new(
                                    obj.clone(),
                                    r.media.1 + g.range.start..r.media.1 + g.range.end,
                                );
                                bufs.push(
                                    sched
                                        .read_mut(rd)
                                        .await
                                        .map_err(|e| {
                                            debug(format_args!("media read row {row}: {e}"))
                                        })
                                        .ok()?,
                                );
                            }
                            Some((ix, groups, bufs, shown, t0))
                        }
                        .await;
                        (p, item, audio, permit)
                    }
                })
                .buffered(lookahead);
            futures::pin_mut!(items);
            // Skip + shift: an item that could not be read or planned is skipped and the batch is
            // filled from the following items (deterministic: the same failures give the same
            // batches). Decode failures are handled at the batch (a copy of another item).
            let (mut step, mut slot, mut skipped) = (start, 0usize, 0usize);
            while let Some((p, item, audio, permit)) = items.next().await {
                if item.is_none() {
                    skipped += 1;
                    debug(format_args!("position {p}: skipped (read / plan failed)"));
                    continue;
                }
                if slot == 0 {
                    // New batch: its buffer, writable once the previous consumer released it.
                    let got = tokio::task::block_in_place(|| {
                        let _ = ctx2.bind_to_thread();
                        let out = pool2.get(&stream2)?;
                        let ev = ctx2.new_event(None)?;
                        ev.record(&stream2)?;
                        Ok::<_, Error>((out, ev))
                    });
                    let Ok((out, writable)) = got else { return };
                    let ptr = {
                        let (p, _sync) = out.device_ptr(&stream2);
                        p
                    };
                    let audio_buf = match &audio_free2 {
                        Some(rx) => {
                            let Ok(r) = tokio::task::block_in_place(|| rx.recv()) else {
                                return;
                            };
                            Some(r)
                        }
                        None => None,
                    };
                    current = Some(Arc::new(Batch {
                        step,
                        out_ptr: ptr,
                        out: Mutex::new(Some(out)),
                        writable,
                        copies: Mutex::new(Vec::new()),
                        left: AtomicUsize::new(b as usize),
                        fails: AtomicUsize::new(0),
                        labels: Mutex::new(vec![-1; b as usize]),
                        rows: Mutex::new(vec![0; b as usize]),
                        positions: Mutex::new(vec![0; b as usize]),
                        starts: Mutex::new(vec![f64::NAN; b as usize]),
                        failed: Mutex::new(vec![false; b as usize]),
                        skipped: AtomicUsize::new(std::mem::take(&mut skipped)),
                        end_position: std::sync::atomic::AtomicU64::new(0),
                        audio: audio_buf,
                    }));
                }
                let batch = current.clone().unwrap();
                let it = plan2.item(rank.position(b, p));
                batch.labels.lock().unwrap()[slot] = rows2[it.unit as usize].label;
                batch.rows.lock().unwrap()[slot] = it.unit;
                batch.positions.lock().unwrap()[slot] = it.position;
                if skipped > 0 {
                    batch
                        .skipped
                        .fetch_add(std::mem::take(&mut skipped), Relaxed);
                }
                if slot + 1 == b as usize {
                    batch.end_position.store(p + 1, Relaxed);
                }
                let f = Fetched {
                    slot,
                    batch,
                    item,
                    audio,
                    _permit: permit,
                };
                if tokio::task::block_in_place(|| job_tx.send(f).map_err(|_| ())).is_err() {
                    return;
                }
                slot += 1;
                if slot == b as usize {
                    slot = 0;
                    step += 1;
                }
            }
        });
        Ok(VideoLane {
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            stream,
            ctx,
            pool,
            done_rx,
            pending: BTreeMap::new(),
            n,
            audio_pool,
            audio_free: audio_free_tx,
            audio_shape,
            inflight: std::collections::VecDeque::new(),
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

    /// Pinned audio buffers whose upload completed go back to the reader.
    fn retire_audio(&mut self) {
        while let Some((ev, _)) = self.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            let (_, r) = self.inflight.pop_front().unwrap();
            if let Some(tx) = &self.audio_free {
                let _ = tx.send(r);
            }
        }
    }

    /// The next batch in step order (blocks until its clips are decoded; GPU work is not waited on).
    pub fn next_batch(&mut self) -> Result<VideoBatch> {
        self.ctx.bind_to_thread()?;
        let b = loop {
            self.retire_audio();
            if let Some(b) = self.pending.remove(&self.next) {
                break b;
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("lane stopped".into()));
                }
            }
        };
        for ev in b.copies.lock().unwrap().drain(..) {
            self.stream.wait(&ev)?;
        }
        self.next += 1;
        // Decode failures: fill the slot with a copy of the next decoded item (cyclically), frames on
        // the lane stream and audio in the pinned buffer before its upload.
        let failed = b.failed.lock().unwrap().clone();
        let mut replaced = Vec::new();
        if failed.iter().any(|&f| f) && failed.iter().any(|&f| !f) {
            let bsz = failed.len();
            let slot_bytes =
                self.cfg.frames as usize * 3 * (self.cfg.size.0 * self.cfg.size.1) as usize;
            for (s, _) in failed.iter().enumerate().filter(|(_, f)| **f) {
                let src = (1..bsz)
                    .map(|d| (s + d) % bsz)
                    .find(|&k| !failed[k])
                    .unwrap();
                // SAFETY: both slots lie inside the batch buffer; ordered on the lane stream after
                // the sessions' copies (waited on above).
                let r = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        b.out_ptr + (s * slot_bytes) as u64,
                        b.out_ptr + (src * slot_bytes) as u64,
                        slot_bytes,
                        self.stream.cu_stream(),
                    )
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("replace copy: {r:?}")));
                }
                if let (Some(region), Some((c, n))) = (&b.audio, self.audio_shape) {
                    let per = c as usize * n;
                    // SAFETY: the sessions are done with this batch; slots are disjoint ranges.
                    unsafe {
                        let base = region.as_ptr() as *mut f32;
                        std::ptr::copy_nonoverlapping(base.add(src * per), base.add(s * per), per);
                    }
                }
                replaced.push((s, src));
            }
        }
        // Audio: one H2D of the batch's pinned [B, C, S] buffer (released once the copy is done).
        let audio = match (&self.audio_pool, &b.audio, self.audio_shape) {
            (Some(pool), Some(region), Some((c, n))) => {
                let bytes = self.cfg.batch * c as usize * n * 4;
                let mut dst = pool.get(&self.stream)?;
                // SAFETY: the region holds `bytes` floats written by the sessions (every slot written
                // or zero-filled) and stays alive in `inflight` until the event below completes.
                let host = unsafe { std::slice::from_raw_parts(region.as_ptr(), bytes) };
                self.stream
                    .memcpy_htod(host, &mut dst.slice_mut(0..bytes))?;
                let done = self.ctx.new_event(None)?;
                done.record(&self.stream)?;
                self.inflight.push_back((done, region.clone()));
                Some((dst, pool.clone(), c, n))
            }
            _ => None,
        };
        let ready = Arc::new(self.ctx.new_event(None)?);
        ready.record(&self.stream)?;
        let audio = audio.map(|(dst, pool, c, n)| {
            DeviceTensor::new(
                dst,
                pool,
                self.stream.clone(),
                vec![self.cfg.batch as i64, c as i64, n as i64],
                DType::F32,
                ready.clone(),
                self.cfg.device as i32,
            )
        });
        let out = b
            .out
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| Error::Other("batch taken".into()))?;
        let (h, w) = (self.cfg.size.0 as i64, self.cfg.size.1 as i64);
        let frames = DeviceTensor::new(
            out,
            self.pool.clone(),
            self.stream.clone(),
            vec![self.cfg.batch as i64, self.cfg.frames as i64, 3, h, w],
            DType::U8,
            ready,
            self.cfg.device as i32,
        );
        Ok(VideoBatch {
            step: b.step,
            frames,
            labels: b.labels.lock().unwrap().clone(),
            rows: b.rows.lock().unwrap().clone(),
            positions: b.positions.lock().unwrap().clone(),
            starts: b.starts.lock().unwrap().clone(),
            skipped: b.skipped.load(Relaxed),
            replaced,
            end_position: b.end_position.load(Relaxed),
            audio,
            failures: b.fails.load(Relaxed),
        })
    }
}

impl Drop for VideoLane {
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

#[cfg(test)]
mod tests {
    use super::resample_into;

    fn tone(rate: u32, hz: f64, secs: f64) -> forebay_audio::Audio {
        let n = (rate as f64 * secs) as usize;
        forebay_audio::Audio {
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
