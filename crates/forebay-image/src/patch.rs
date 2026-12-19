//! Patch lane: 3D patches (image + label) cut from chunked volumes (forebay.tools.ingest_volumes),
//! MONAI RandCropByPosNegLabel / RandCropByLabelClasses style.
//!
//! Every volume is a grid of independently compressed chunks (FBZC) plus an index (`patch_index`,
//! "FBVI": shape, chunk offsets, the sorted voxel indices of every label value). A patch's centre is
//! a pure function of (seed, epoch, volume, copy) and the index, so the whole sampling sequence is
//! known before any read (PatchPlanner). The lane reads only the chunks a patch touches (merged
//! into ranged reads), CPU workers decompress them and copy the patch's sub-boxes into pinned
//! staging, and each batch goes to the GPU in one copy: image [B, C, D, H, W] in the stored dtype,
//! label [B, 1, D, H, W] uint8. On a window plan a volume is read whole once and serves all its
//! patches (a range cache under the patch reads).
//!
//! On [`Device::Cpu`] no CUDA context exists: the staging (plain host memory, laid out as the two
//! batch tensors) is the batch, handed out as [`HostTensor`]s that return it to the lane when the
//! consumer drops them. GPU decompression (nvCOMP + the gather kernel) needs a CUDA device.
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::arena::Arena;
use forebay_core::{Buf, Region};
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{Config as IoConfig, Read, Scheduler};
use forebay_plan::{
    Config as PlanConfig, ItemKeys, Op, PerSample, Plan, Repeats, Sampler, Shuffle,
};
use futures::StreamExt;

use crate::{Error, Result};
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};

/// Draws of the patch sampler (class, voxel, background retries).
const PATCH_OP: Op = Op::User(7);
/// Background draws tried before giving up on finding a background voxel.
const BG_TRIES: u32 = 256;

#[derive(Debug, Clone)]
pub struct PatchConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    /// Lance volume dataset (ingest_volumes) with its forebay manifest, local or s3://.
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    pub batch: usize,
    /// Patch size (D, H, W) in voxels.
    pub size: [u32; 3],
    /// Patches per volume per epoch (MONAI num_samples); weights scale it per volume.
    pub samples: u32,
    /// Foreground / background centre odds (RandCropByPosNegLabel pos, neg).
    pub pos: f64,
    pub neg: f64,
    /// Per-class centre ratios, index 0 = background (RandCropByLabelClasses); replaces pos / neg.
    pub ratios: Option<Vec<f64>>,
    /// Image value (stored units) outside the volume when a patch is larger than it.
    pub pad_value: f64,
    pub seed: u64,
    pub start_step: u64,
    pub rank: forebay_runtime::Rank,
    pub shuffle: Shuffle,
    /// CPU workers (chunk decompression + patch assembly).
    pub threads: usize,
    /// Steps read ahead.
    pub lookahead: usize,
    /// Where batches are made: a CUDA device, or the CPU (host batches; CPU decompression only).
    pub device: Device,
    pub max_batches_out: usize,
    pub io_limit: usize,
    /// Bytes of compressed chunks in flight (heap).
    pub arena_bytes: usize,
    pub plan_window: Option<forebay_runtime::window_io::WindowSpec>,
    /// Expected uses per epoch of each volume, as multiples of `samples`; None: 1 each.
    pub weights: Option<Vec<f64>>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// What a step whose every real patch failed does. A failed patch is replaced, whole, by another patch of its
    /// batch ([`forebay_source::example`]).
    pub failed_step: forebay_source::example::FailedStep,
    /// Decompress volume chunks on the GPU (nvCOMP zstd) and assemble patches there (a gather
    /// kernel); the CPU workers only copy compressed chunks into staging.
    pub gpu_decompress: bool,
    /// libnvcomp to load for GPU decompression (None: the loader's search path).
    pub nvcomp_lib: Option<PathBuf>,
    /// Host decoded pool (bytes; 0: off; CPU decompression only): decompressed chunks kept so the
    /// patches that overlap them (a volume's `samples` patches, later epochs) skip their
    /// decompression. FIFO by bytes in step order (forebay_runtime::decoded_pool): hits are a pure function of
    /// the plan, and patches never depend on them.
    pub decoded_pool_bytes: usize,
    /// Map the image to float32 in the lane (MONAI ScaleIntensityRange); None: the stored dtype.
    pub intensity: Option<Intensity>,
}

/// `(v - a_min) / (a_max - a_min) * (b_max - b_min) + b_min` in float32, clipped to the output range when `clip`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intensity {
    pub a_min: f64,
    pub a_max: f64,
    pub b_min: f64,
    pub b_max: f64,
    pub clip: bool,
}

impl Intensity {
    /// (a0, scale, b0, lo, hi) as the kernel takes them.
    fn coefficients(&self) -> (f32, f32, f32, f32, f32) {
        let scale = (self.b_max - self.b_min) / (self.a_max - self.a_min);
        let (lo, hi) = (self.b_min.min(self.b_max), self.b_min.max(self.b_max));
        (
            self.a_min as f32,
            scale as f32,
            self.b_min as f32,
            lo as f32,
            hi as f32,
        )
    }

    /// The batch's stored values `src` (`dtype`) mapped into `dst`, as the GPU kernel does.
    fn apply(&self, src: &[u8], dtype: DType, dst: &mut [f32]) {
        let (a0, scale, b0, lo, hi) = self.coefficients();
        let map = |x: f32| {
            let y = (x - a0) * scale + b0;
            if self.clip { y.clamp(lo, hi) } else { y }
        };
        let e = dtype.size();
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(e)) {
            let x = match dtype {
                DType::U8 | DType::Bool => c[0] as f32,
                DType::I16 => i16::from_le_bytes([c[0], c[1]]) as f32,
                DType::U16 => u16::from_le_bytes([c[0], c[1]]) as f32,
                DType::F16 => half_to_f32(u16::from_le_bytes([c[0], c[1]])),
                DType::BF16 => f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16),
                DType::I32 => i32::from_le_bytes(c.try_into().unwrap()) as f32,
                DType::F32 => f32::from_le_bytes(c.try_into().unwrap()),
                DType::I64 => i64::from_le_bytes(c.try_into().unwrap()) as f32,
                DType::F64 => f64::from_le_bytes(c.try_into().unwrap()) as f32,
            };
            *d = map(x);
        }
    }
}

/// The float value of IEEE half bits.
fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exp, man) = ((h >> 10) & 0x1f, (h & 0x3ff) as f32);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

impl PatchConfig {
    pub fn new(uri: impl Into<String>, batch: usize, size: [u32; 3]) -> Self {
        PatchConfig {
            draws: Default::default(),
            failed_step: Default::default(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            batch,
            size,
            samples: 1,
            pos: 1.0,
            neg: 1.0,
            ratios: None,
            pad_value: 0.0,
            seed: 0,
            start_step: 0,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            threads: 6,
            lookahead: 4,
            device: Device::Cuda(0),
            max_batches_out: 4,
            io_limit: 32,
            arena_bytes: 512 << 20,
            plan_window: None,
            weights: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            tuning: Default::default(),
            gpu_decompress: false,
            nvcomp_lib: None,
            decoded_pool_bytes: 0,
            intensity: None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The volume index (FBVI).

/// One volume's layout and label index.
#[derive(Debug, Clone)]
pub struct VolumeIndex {
    pub dtype: DType,
    pub channels: u32,
    /// (D, H, W).
    pub dims: [u32; 3],
    pub chunk: [u32; 3],
    pub grid: [u32; 3],
    img_end: Vec<u64>,
    lab_end: Vec<u64>,
    /// Sorted linear voxel indices of label value k + 1.
    pub classes: Vec<Vec<u32>>,
    /// Valid background voxels as runs (start, cumulative length through this run) of the linear
    /// index, when ingested with image_threshold (MONAI: label 0 and image > threshold); empty:
    /// every label-0 voxel is background.
    pub bg_runs: Vec<(u32, u64)>,
}

fn rd_u32(b: &[u8], at: &mut usize) -> Result<u32> {
    let v = b
        .get(*at..*at + 4)
        .ok_or_else(|| Error::Other("patch_index: truncated".into()))?;
    *at += 4;
    Ok(u32::from_le_bytes(v.try_into().unwrap()))
}

fn rd_u64(b: &[u8], at: &mut usize) -> Result<u64> {
    let v = b
        .get(*at..*at + 8)
        .ok_or_else(|| Error::Other("patch_index: truncated".into()))?;
    *at += 8;
    Ok(u64::from_le_bytes(v.try_into().unwrap()))
}

impl VolumeIndex {
    pub fn parse(b: &[u8]) -> Result<Self> {
        if b.get(..4) != Some(b"FBVI") {
            return Err(Error::Other("patch_index: not an FBVI index".into()));
        }
        let mut at = 4;
        let version = rd_u32(b, &mut at)?;
        if version != 1 {
            return Err(Error::Other(format!(
                "patch_index: version {version} (this forebay reads 1)"
            )));
        }
        let code = *b
            .get(at)
            .ok_or_else(|| Error::Other("patch_index: truncated".into()))?;
        at += 4;
        let dtype = match code {
            0 => DType::U8,
            1 => DType::I16,
            2 => DType::U16,
            3 => DType::F32,
            4 => DType::I32,
            5 => DType::F16,
            c => return Err(Error::Other(format!("patch_index: dtype code {c}"))),
        };
        let channels = rd_u32(b, &mut at)?;
        let dims = [
            rd_u32(b, &mut at)?,
            rd_u32(b, &mut at)?,
            rd_u32(b, &mut at)?,
        ];
        let chunk = [
            rd_u32(b, &mut at)?,
            rd_u32(b, &mut at)?,
            rd_u32(b, &mut at)?,
        ];
        if chunk.contains(&0) || dims.contains(&0) || channels == 0 {
            return Err(Error::Other("patch_index: empty shape or chunk".into()));
        }
        let grid = [0, 1, 2].map(|k| dims[k].div_ceil(chunk[k]));
        let n = rd_u32(b, &mut at)? as usize;
        if n != grid.iter().map(|&g| g as usize).product::<usize>() {
            return Err(Error::Other("patch_index: chunk count != grid".into()));
        }
        let img_end = (0..n).map(|_| rd_u64(b, &mut at)).collect::<Result<_>>()?;
        let lab_end = (0..n).map(|_| rd_u64(b, &mut at)).collect::<Result<_>>()?;
        let k = rd_u32(b, &mut at)? as usize;
        let mut classes = Vec::with_capacity(k);
        for _ in 0..k {
            let count = rd_u64(b, &mut at)? as usize;
            let len = rd_u64(b, &mut at)? as usize;
            let enc = b
                .get(at..at + len)
                .ok_or_else(|| Error::Other("patch_index: truncated".into()))?;
            at += len;
            let mut v = Vec::with_capacity(count);
            if count > 0 {
                let raw = forebay_codec::decode(enc)
                    .map_err(|e| Error::Other(format!("patch_index: {e}")))?;
                if raw.len() != count * 4 {
                    return Err(Error::Other("patch_index: class list size".into()));
                }
                let mut acc = 0u32;
                for d in raw.as_chunks::<4>().0 {
                    acc = acc.wrapping_add(u32::from_le_bytes(*d));
                    v.push(acc);
                }
            }
            classes.push(v);
        }
        // Optional: runs of valid background voxels (ingest image_threshold).
        let mut bg_runs = Vec::new();
        if b.get(at..at + 4) == Some(b"BGRN") {
            at += 4;
            let count = rd_u64(b, &mut at)? as usize;
            let len = rd_u64(b, &mut at)? as usize;
            let enc = b
                .get(at..at + len)
                .ok_or_else(|| Error::Other("patch_index: truncated".into()))?;
            if count > 0 {
                let raw = forebay_codec::decode(enc)
                    .map_err(|e| Error::Other(format!("patch_index: {e}")))?;
                if raw.len() != count * 8 {
                    return Err(Error::Other("patch_index: background runs size".into()));
                }
                let mut acc = 0u64;
                for p in raw.as_chunks::<8>().0 {
                    let start = u32::from_le_bytes(p[..4].try_into().unwrap());
                    let n = u32::from_le_bytes(p[4..].try_into().unwrap());
                    acc += n as u64;
                    bg_runs.push((start, acc));
                }
            }
        }
        Ok(VolumeIndex {
            dtype,
            channels,
            dims,
            chunk,
            grid,
            img_end,
            lab_end,
            classes,
            bg_runs,
        })
    }

    pub fn voxels(&self) -> u64 {
        self.dims.iter().map(|&d| d as u64).product()
    }

    fn chunk_id(&self, c: [u32; 3]) -> usize {
        ((c[0] * self.grid[1] + c[1]) * self.grid[2] + c[2]) as usize
    }

    /// (origin, size) of chunk `id` in voxels.
    fn chunk_box(&self, id: usize) -> ([u32; 3], [u32; 3]) {
        let id = id as u32;
        let c = [
            id / (self.grid[1] * self.grid[2]),
            (id / self.grid[2]) % self.grid[1],
            id % self.grid[2],
        ];
        let o = [0, 1, 2].map(|k| c[k] * self.chunk[k]);
        let s = [0, 1, 2].map(|k| self.chunk[k].min(self.dims[k] - o[k]));
        (o, s)
    }

    fn img_range(&self, id: usize) -> Range<u64> {
        (if id == 0 { 0 } else { self.img_end[id - 1] })..self.img_end[id]
    }

    fn lab_range(&self, id: usize) -> Range<u64> {
        (if id == 0 { 0 } else { self.lab_end[id - 1] })..self.lab_end[id]
    }

    fn is_fg(&self, lin: u32) -> bool {
        self.classes.iter().any(|c| c.binary_search(&lin).is_ok())
    }

    fn coords(&self, lin: u64) -> [u32; 3] {
        let (h, w) = (self.dims[1] as u64, self.dims[2] as u64);
        [
            (lin / (h * w)) as u32,
            ((lin / w) % h) as u32,
            (lin % w) as u32,
        ]
    }

    /// Chunks a box [start, start + size) touches (clipped to the volume), in storage order.
    pub fn chunks_of(&self, start: [i64; 3], size: [u32; 3]) -> Vec<usize> {
        let r = [0, 1, 2].map(|k| {
            let lo = start[k].max(0) as u32;
            let hi = ((start[k] + size[k] as i64).min(self.dims[k] as i64)) as u32;
            (lo / self.chunk[k])..hi.div_ceil(self.chunk[k])
        });
        let mut v = Vec::new();
        for z in r[0].clone() {
            for y in r[1].clone() {
                for x in r[2].clone() {
                    v.push(self.chunk_id([z, y, x]));
                }
            }
        }
        v
    }
}

// ---------------------------------------------------------------------------------------------
// Patch draws.

/// One planned patch: label value at its centre's class (0 = background), centre and box start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchDraw {
    pub class: i32,
    pub centre: [u32; 3],
    pub start: [i64; 3],
}

/// The patch of an item: a class by the configured odds (only classes present in the volume), a
/// uniform voxel of it (background: uniform voxels rejected while foreground), and the box around
/// it shifted inside the volume.
pub fn draw_patch(cfg: &PatchConfig, vi: &VolumeIndex, keys: &ItemKeys) -> PatchDraw {
    let n = vi.voxels();
    let fg: u64 = vi.classes.iter().map(|c| c.len() as u64).sum();
    let bg = vi.bg_runs.last().map_or(n - fg.min(n), |r| r.1);
    let k = vi.classes.len();
    let mut w = vec![0.0f64; k + 1];
    match &cfg.ratios {
        Some(r) => {
            for (i, wi) in w.iter_mut().enumerate() {
                let present = if i == 0 {
                    bg > 0
                } else {
                    !vi.classes[i - 1].is_empty()
                };
                if present {
                    *wi = r.get(i).copied().unwrap_or(0.0).max(0.0);
                }
            }
        }
        None => {
            if bg > 0 {
                w[0] = cfg.neg.max(0.0);
            }
            if fg > 0 {
                for (wi, c) in w[1..].iter_mut().zip(&vi.classes) {
                    *wi = cfg.pos.max(0.0) * c.len() as f64 / fg as f64;
                }
            }
        }
    }
    let total: f64 = w.iter().sum();
    let u = keys.uniform(PATCH_OP, 0);
    let class = if total > 0.0 {
        let mut acc = 0.0;
        let mut pick = k;
        for (i, wi) in w.iter().enumerate() {
            acc += wi / total;
            if u < acc && *wi > 0.0 {
                pick = i;
                break;
            }
        }
        while pick > 0 && w[pick] == 0.0 {
            pick -= 1;
        }
        pick
    } else {
        0
    };
    let lin = if class > 0 {
        let c = &vi.classes[class - 1];
        let i = ((keys.uniform(PATCH_OP, 1) * c.len() as f64) as usize).min(c.len() - 1);
        c[i] as u64
    } else if let Some(&(_, total)) = vi.bg_runs.last() {
        // Uniform over the valid background voxels (the runs' cumulative lengths).
        let t = ((keys.uniform(PATCH_OP, 1) * total as f64) as u64).min(total - 1);
        let r = vi.bg_runs.partition_point(|&(_, cum)| cum <= t);
        let (start, cum) = vi.bg_runs[r];
        let run_len = cum - if r == 0 { 0 } else { vi.bg_runs[r - 1].1 };
        start as u64 + (t - (cum - run_len))
    } else {
        let mut lin = 0;
        for t in 0..BG_TRIES {
            lin = ((keys.uniform(PATCH_OP, 1 + t) * n as f64) as u64).min(n - 1);
            if fg == 0 || !vi.is_fg(lin as u32) {
                break;
            }
        }
        lin
    };
    let centre = vi.coords(lin);
    let start = [0, 1, 2].map(|a| {
        let (c, p, d) = (centre[a] as i64, cfg.size[a] as i64, vi.dims[a] as i64);
        (c - p / 2).clamp(0, (d - p).max(0))
    });
    PatchDraw {
        class: class as i32,
        centre,
        start,
    }
}

/// Copy the parts of decoded chunks inside the patch box into the patch buffers (image [C, pd, ph,
/// pw] of `e`-byte elements, label [pd, ph, pw]); voxels outside the volume get `pad` / 0.
#[allow(clippy::too_many_arguments)]
/// A decompressed chunk: image bytes [C, d, h, w] and label bytes [d, h, w].
type DChunk = (Vec<u8>, Vec<u8>);

impl VolumeIndex {
    /// Decompressed bytes of chunk `id` (image + label): its decoded-pool size.
    fn chunk_bytes(&self, id: usize) -> u64 {
        let (_, cs) = self.chunk_box(id);
        let v = cs.iter().map(|&x| x as u64).product::<u64>();
        v * (self.channels as u64 * self.dtype.size() as u64 + 1)
    }
}

/// Whether a lane / planner with this config pools decompressed chunks.
fn pools_chunks(cfg: &PatchConfig) -> bool {
    cfg.decoded_pool_bytes > 0 && !cfg.gpu_decompress
}

#[allow(clippy::too_many_arguments)]
fn assemble(
    vi: &VolumeIndex,
    draw: &PatchDraw,
    size: [u32; 3],
    chunks: &[usize],
    img: &[Option<Buf>],
    lab: &[Option<Buf>],
    out_img: &mut [u8],
    out_lab: &mut [u8],
    pad: &[u8],
    scratch: &mut (Vec<u8>, Vec<u8>, Vec<u8>),
    pool: Vec<forebay_runtime::decoded_pool::HostUse<DChunk>>,
    hits: &AtomicUsize,
) -> Result<()> {
    use forebay_runtime::decoded_pool::HostUse;
    let mut pool = pool.into_iter();
    let e = vi.dtype.size();
    let (s, p) = (draw.start, size.map(|x| x as i64));
    let inside = (0..3).all(|k| s[k] + p[k] <= vi.dims[k] as i64);
    if !inside {
        for px in out_img.chunks_exact_mut(e) {
            px.copy_from_slice(pad);
        }
        out_lab.fill(0);
    }
    let (pd, ph, pw) = (p[0] as usize, p[1] as usize, p[2] as usize);
    let ch = vi.channels as usize;
    for (j, &id) in chunks.iter().enumerate() {
        let (o, cs) = vi.chunk_box(id);
        let (cd, chh, cw) = (cs[0] as usize, cs[1] as usize, cs[2] as usize);
        let lo = [0, 1, 2].map(|k| (o[k] as i64).max(s[k]));
        let hi = [0, 1, 2].map(|k| (o[k] as i64 + cs[k] as i64).min(s[k] + p[k]));
        let (n_img, n_lab) = (ch * cd * chh * cw * e, cd * chh * cw);
        let decode = |ib: &mut Vec<u8>, lb: &mut Vec<u8>, sc: &mut Vec<u8>| -> Result<()> {
            ib.resize(n_img, 0);
            lb.resize(n_lab, 0);
            let (Some(a), Some(b)) = (&img[j], &lab[j]) else {
                return Err(Error::Read(format!("chunk {id} not read")));
            };
            forebay_codec::decode_into(a, ib, sc)
                .map_err(|e| Error::Other(format!("chunk {id}: {e}")))?;
            forebay_codec::decode_into(b, lb, sc)
                .map_err(|e| Error::Other(format!("chunk {id}: {e}")))?;
            Ok(())
        };
        // The chunk's bytes: pooled (wait for its fill; decode our own copy if that failed),
        // decoded into a new pool entry, or decoded into scratch.
        let hold: Option<Arc<DChunk>>;
        let (ib, lb): (&[u8], &[u8]) = match pool.next().unwrap_or(HostUse::Miss) {
            HostUse::Hit(c) => match c.wait() {
                Some(v) => {
                    hits.fetch_add(1, Relaxed);
                    hold = Some(v);
                    let h = hold.as_ref().unwrap();
                    (&h.0[..], &h.1[..])
                }
                None => {
                    hold = None;
                    decode(&mut scratch.0, &mut scratch.1, &mut scratch.2)?;
                    (&scratch.0[..], &scratch.1[..])
                }
            },
            HostUse::Fill(f) => {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                decode(&mut a, &mut b, &mut scratch.2)?;
                let v = Arc::new((a, b));
                f.put(v.clone());
                hold = Some(v);
                let h = hold.as_ref().unwrap();
                (&h.0[..], &h.1[..])
            }
            HostUse::Miss => {
                hold = None;
                decode(&mut scratch.0, &mut scratch.1, &mut scratch.2)?;
                (&scratch.0[..], &scratch.1[..])
            }
        };
        let _ = &hold;
        if (0..3).any(|k| lo[k] >= hi[k]) {
            continue;
        }
        let row = (hi[2] - lo[2]) as usize;
        for z in lo[0]..hi[0] {
            for y in lo[1]..hi[1] {
                let (zc, yc, x0c) = (
                    (z - o[0] as i64) as usize,
                    (y - o[1] as i64) as usize,
                    (lo[2] - o[2] as i64) as usize,
                );
                let (zp, yp, x0p) = (
                    (z - s[0]) as usize,
                    (y - s[1]) as usize,
                    (lo[2] - s[2]) as usize,
                );
                for c in 0..ch {
                    let src = (((c * cd + zc) * chh + yc) * cw + x0c) * e;
                    let dst = (((c * pd + zp) * ph + yp) * pw + x0p) * e;
                    out_img[dst..dst + row * e].copy_from_slice(&ib[src..src + row * e]);
                }
                let src = (zc * chh + yc) * cw + x0c;
                let dst = (zp * ph + yp) * pw + x0p;
                out_lab[dst..dst + row].copy_from_slice(&lb[src..src + row]);
            }
        }
    }
    Ok(())
}

/// `v` in the stored dtype's bytes (little endian).
fn pad_bytes(dtype: DType, v: f64) -> Vec<u8> {
    match dtype {
        DType::U8 => vec![v.clamp(0.0, 255.0) as u8],
        DType::Bool => vec![(v != 0.0) as u8],
        DType::I16 => (v as i16).to_le_bytes().to_vec(),
        DType::U16 => (v as u16).to_le_bytes().to_vec(),
        DType::I32 => (v as i32).to_le_bytes().to_vec(),
        DType::F32 => (v as f32).to_le_bytes().to_vec(),
        DType::F16 => half_bits(v as f32).to_le_bytes().to_vec(),
        DType::I64 => (v as i64).to_le_bytes().to_vec(),
        DType::F64 => v.to_le_bytes().to_vec(),
        DType::BF16 => ((v as f32).to_bits() >> 16).to_le_bytes()[..2].to_vec(),
    }
}

/// IEEE half bits of `f` (round toward zero; pad values are small integers in practice).
fn half_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if f == 0.0 {
        return sign;
    }
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

// ---------------------------------------------------------------------------------------------
// The source: manifest locations, indexes, plans.

struct PatchModel {
    ds: Dataset,
    objects: Arc<Vec<Arc<str>>>,
    /// Per volume: its image, label and patch_index blobs.
    locs: Arc<forebay_runtime::rows::Locs>,
    index: Arc<Vec<VolumeIndex>>,
    plan: Arc<Plan<PerSample>>,
    window: Option<Arc<forebay_plan::WindowPlan>>,
    dtype: DType,
    channels: u32,
}

fn repeats_of(cfg: &PatchConfig, n: u64) -> Result<Repeats> {
    let s = cfg.samples.max(1) as f64;
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(
            &w.iter().map(|x| x * s).collect::<Vec<_>>(),
        )),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} volumes",
            w.len()
        ))),
        None if cfg.samples <= 1 => Ok(Repeats::once(n)),
        None => Ok(Repeats::weighted(&vec![s; n as usize])),
    }
}

fn open_patches(cfg: &PatchConfig, rt: &tokio::runtime::Runtime) -> Result<PatchModel> {
    let ds = Dataset::open(
        &cfg.uri,
        cfg.endpoint.as_deref(),
        &cfg.region,
        cfg.manifest.as_ref(),
        rt,
    )?;
    let m = forebay_runtime::rows::open_manifest(&ds.manifest)?;
    let cols: Vec<usize> = ["image", "label", "patch_index"]
        .iter()
        .map(|c| {
            m.blob(c).ok_or_else(|| {
                Error::Other(format!(
                    "manifest has no blob column `{c}` (a volume dataset: forebay.tools.ingest_volumes)"
                ))
            })
        })
        .collect::<Result<_>>()?;
    let objects: Vec<Arc<str>> = m.objects_at(&cfg.uri);
    let locs = forebay_runtime::rows::Locs::of(Arc::new(m), cols);
    let n = locs.len() as u64;
    if n == 0 {
        return Err(Error::Other(format!("no volumes in {}", cfg.uri)));
    }
    // Every volume's index (small reads; the planner needs them all).
    let sched = Scheduler::new(
        ds.transport.clone(),
        Arena::heap(256 << 20),
        cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit.max(32),
            max_limit: 1024,
            ..Default::default()
        }),
    );
    let objects = Arc::new(objects);
    let got: Vec<(usize, Result<VolumeIndex>)> = rt.block_on(
        futures::stream::iter((0..n).map(|r| {
            let l = locs.row(r);
            let r = r as usize;
            let (s, o) = (sched.clone(), objects[l[2].0 as usize].clone());
            let range = l[2].1..l[2].1 + l[2].2 as u64;
            async move {
                let b = s.read(Read::new(o, range)).await;
                (
                    r,
                    b.map_err(|e| Error::Read(e.to_string()))
                        .and_then(|b| VolumeIndex::parse(&b)),
                )
            }
        }))
        .buffer_unordered(64)
        .collect(),
    );
    let mut index: Vec<Option<VolumeIndex>> = (0..n).map(|_| None).collect();
    for (r, v) in got {
        index[r] = Some(v.map_err(|e| Error::Other(format!("volume {r}: {e}")))?);
    }
    let index: Vec<VolumeIndex> = index.into_iter().map(Option::unwrap).collect();
    let (dtype, channels) = (index[0].dtype, index[0].channels);
    if let Some(r) = index
        .iter()
        .position(|v| v.dtype != dtype || v.channels != channels)
    {
        return Err(Error::Other(format!(
            "volume {r}: dtype / channels differ from volume 0 (one batch tensor needs one of each)"
        )));
    }
    for (r, v) in index.iter().enumerate() {
        let l = locs.row(r as u64);
        let (ie, le) = (*v.img_end.last().unwrap(), *v.lab_end.last().unwrap());
        if ie != l[0].2 as u64 || le != l[1].2 as u64 {
            return Err(Error::Other(format!(
                "volume {r}: index chunk offsets do not match the blobs"
            )));
        }
    }
    let plan = Arc::new(
        Plan::new(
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
        .with_order(cfg.order.clone()),
    );
    let window = match &cfg.plan_window {
        None => None,
        Some(spec) => {
            let lens: Vec<u64> = (0..n)
                .map(|r| locs.at(r, 0).2 as u64 + locs.at(r, 1).2 as u64)
                .collect();
            Some(Arc::new(
                forebay_runtime::window_io::build_plan(
                    cfg.seed,
                    cfg.batch as u64 * cfg.rank.size,
                    spec,
                    &lens,
                    repeats_of(cfg, n)?,
                    || Arc::new(vec![0; n as usize]),
                )?
                .with_last(cfg.last),
            ))
        }
    };
    Ok(PatchModel {
        ds,
        objects,
        locs: Arc::new(locs),
        index: Arc::new(index),
        plan,
        window,
        dtype,
        channels,
    })
}

/// One slot of a step: (volume, keys, position).
#[derive(Debug, Clone, Copy)]
struct Slot {
    unit: u64,
    keys: ItemKeys,
    position: u64,
}

/// A step's slots and, on a window plan, its window (epoch, window).
fn step_slots(m: &PatchModel, cfg: &PatchConfig, step: u64) -> (Vec<Slot>, Option<(u32, u32)>) {
    let local = cfg.batch as u64;
    match &m.window {
        Some(wp) => {
            let bt = wp.rank_batch(step, cfg.rank.size, cfg.rank.rank);
            let pos0 = step * local * cfg.rank.size + cfg.rank.rank * local;
            let slots = bt
                .uses
                .iter()
                .enumerate()
                .map(|(i, u)| Slot {
                    unit: u.unit,
                    keys: ItemKeys {
                        seed: cfg.seed,
                        unit: u.unit,
                        copy: u.copy,
                        epoch: bt.epoch,
                        aug_epoch: bt.epoch,
                    },
                    position: pos0 + i as u64,
                })
                .collect();
            (slots, Some((bt.epoch, bt.window)))
        }
        None => (
            (0..local)
                .map(|i| {
                    let it = m.plan.item(cfg.rank.position(local, step * local + i));
                    Slot {
                        unit: it.unit,
                        keys: it.keys,
                        position: it.position,
                    }
                })
                .collect(),
            None,
        ),
    }
}

/// A slot's patch and reads: its draw, chunks, and the chunks' image then label ranges.
/// Each step's pooled chunks from `start`, with their bytes, in placement order: the use stream the
/// chunk pool reads ahead (empty with the pool off).
fn chunk_uses(
    m: Arc<PatchModel>,
    cfg: PatchConfig,
    start: u64,
) -> forebay_runtime::decoded_pool::UseStream<(u64, usize)> {
    if !pools_chunks(&cfg) {
        return Box::new(std::iter::empty());
    }
    Box::new((start..).map(move |step| {
        let mut uses = Vec::new();
        for s in &step_slots(&m, &cfg, step).0 {
            let vi = &m.index[s.unit as usize];
            let d = draw_patch(&cfg, vi, &s.keys);
            for c in vi.chunks_of(d.start, cfg.size) {
                uses.push(((s.unit, c), vi.chunk_bytes(c)));
            }
        }
        uses
    }))
}

fn slot_reads(m: &PatchModel, cfg: &PatchConfig, s: &Slot) -> (PatchDraw, Vec<usize>, Vec<Read>) {
    let vi = &m.index[s.unit as usize];
    let d = draw_patch(cfg, vi, &s.keys);
    let chunks = vi.chunks_of(d.start, cfg.size);
    let l = &m.locs.row(s.unit);
    let (oi, ol) = (
        m.objects[l[0].0 as usize].clone(),
        m.objects[l[1].0 as usize].clone(),
    );
    let mut reads: Vec<Read> = chunks
        .iter()
        .map(|&c| {
            let r = vi.img_range(c);
            Read::new(oi.clone(), l[0].1 + r.start..l[0].1 + r.end)
        })
        .collect();
    reads.extend(chunks.iter().map(|&c| {
        let r = vi.lab_range(c);
        Read::new(ol.clone(), l[1].1 + r.start..l[1].1 + r.end)
    }));
    (d, chunks, reads)
}

// ---------------------------------------------------------------------------------------------
// Planner: what the lane will read, without reading volumes or a GPU.

#[derive(Debug, Clone, Default)]
pub struct PatchSampleTable {
    pub step: Vec<u64>,
    pub slot: Vec<u32>,
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub row: Vec<u64>,
    pub copy: Vec<u32>,
    pub class: Vec<i32>,
    pub centre: Vec<[u32; 3]>,
    pub start: Vec<[i64; 3]>,
    pub chunks: Vec<u32>,
    pub bytes: Vec<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct PatchStepTable {
    pub step: Vec<u64>,
    pub samples: Vec<u32>,
    pub bytes: Vec<u64>,
    pub gets: Vec<f64>,
    pub fetched: Vec<f64>,
    /// Chunks the step's patches touch, and how many come from the decoded pool (no decompression).
    pub chunks: Vec<u32>,
    pub pool_hits: Vec<u32>,
}

/// The patch lane's host and device sizes, from its configuration and the volumes' indexes.
struct Sizes {
    /// One patch's image bytes (stored dtype), its float32 output with intensity (else the same),
    /// and its label bytes.
    img_slot: usize,
    out_slot: usize,
    lab_slot: usize,
    /// Window plans: the window reader's arena.
    window_arena: Option<usize>,
    /// Staging regions and their size.
    nstage: usize,
    stage_bytes: usize,
    /// GPU decompression: the compressed bytes a step can stage (0 without).
    gpu_cap: usize,
}

impl Sizes {
    fn of(cfg: &PatchConfig, m: &PatchModel) -> Sizes {
        let vox: usize = cfg.size.iter().map(|&x| x as usize).product();
        let (img_slot, lab_slot) = (m.channels as usize * vox * m.dtype.size(), vox);
        let b = cfg.batch;
        // (With intensity the image batches are float32; the stored dtype goes through a scratch buffer.)
        let out_slot = match cfg.intensity {
            Some(_) => m.channels as usize * vox * DType::F32.size(),
            None => img_slot,
        };
        // (On the CPU the consumer holds up to max_batches_out of them as its HostTensors.)
        let nstage = cfg.lookahead.max(1)
            + 2
            + if cfg.device == Device::Cpu {
                cfg.max_batches_out
            } else {
                0
            };
        // GPU mode stages compressed chunks plus their tables: bound by the chunks a patch can touch
        // (a box spans size / chunk + 2 chunks per axis), each at most its raw size (+ zstd framing).
        let gpu_cap = if cfg.gpu_decompress {
            let mut cap = 0usize;
            for vi in m.index.iter() {
                let raw = vi.chunk.iter().map(|&c| c as usize).product::<usize>()
                    * (vi.channels as usize * vi.dtype.size() + 1);
                let per: usize = (0..3)
                    .map(|k| cfg.size[k] as usize / vi.chunk[k] as usize + 2)
                    .product();
                cap = cap.max(b * per * (raw + raw / 16 + 4 * GPU_ALIGN + 4096));
            }
            cap
        } else {
            0
        };
        let gpu_tail = if cfg.gpu_decompress {
            gpu_cap / 64 + (1 << 20)
        } else {
            0
        };
        Sizes {
            img_slot,
            out_slot,
            lab_slot,
            window_arena: cfg
                .plan_window
                .as_ref()
                .map(|w| forebay_runtime::window_io::arena_bytes(w, 256 << 20)),
            nstage,
            stage_bytes: ((img_slot + lab_slot) * b).max(gpu_cap + gpu_tail),
            gpu_cap,
        }
    }

    fn footprint(&self, cfg: &PatchConfig) -> Vec<forebay_runtime::footprint::Use> {
        use forebay_runtime::footprint::{Place, Use, staging_place};
        let gpu = cfg.device != Device::Cpu;
        let (b, mbo) = (cfg.batch as u64, cfg.max_batches_out as u64);
        let mut v = vec![Use::new(
            "read arena",
            Place::Host,
            cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes) as u64,
            true,
            "io.read_arena_mb",
        )];
        if let Some(a) = self.window_arena {
            v.push(Use::new(
                "window arena",
                Place::Host,
                a as u64,
                true,
                "Window(pool_mb=, block_mb=)",
            ));
        }
        v.push(Use::new(
            "staging regions",
            staging_place(gpu),
            (self.nstage * self.stage_bytes) as u64,
            true,
            "loader.lookahead",
        ));
        if gpu {
            v.push(Use::new(
                "output batches",
                Place::Gpu,
                (self.out_slot + self.lab_slot) as u64 * b * mbo,
                false,
                "loader.max_batches_out",
            ));
            if cfg.intensity.is_some() {
                v.push(Use::new(
                    "intensity scratch",
                    Place::Gpu,
                    self.img_slot as u64 * b,
                    true,
                    "batch",
                ));
            }
            if cfg.gpu_decompress {
                v.push(Use::new(
                    "device staging",
                    Place::Gpu,
                    self.stage_bytes as u64,
                    true,
                    "loader.lookahead",
                ));
            }
        }
        if cfg.decoded_pool_bytes > 0 && pools_chunks(cfg) {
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

pub struct PatchPlanner {
    cfg: PatchConfig,
    model: Arc<PatchModel>,
}

impl PatchPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: this lane makes its batches its own way (window plans).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.model.window.is_some() {
            return None;
        }
        forebay_runtime::row_positions(&self.model.plan, row, epochs)
    }

    /// What the lane holds while it runs (see forebay_runtime::footprint).
    pub fn footprint(&self) -> Vec<forebay_runtime::footprint::Use> {
        Sizes::of(&self.cfg, &self.model).footprint(&self.cfg)
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        forebay_runtime::epoch_first_step(
            self.model.window.as_deref(),
            |e| self.model.plan.epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        forebay_runtime::epoch_samples(
            self.model.window.as_deref(),
            |e| self.model.plan.epoch_samples(e),
            e,
        )
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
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

    pub fn new(cfg: PatchConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(2)?;
        let model = open_patches(&cfg, &rt)?;
        Ok(PatchPlanner {
            cfg,
            model: Arc::new(model),
        })
    }

    /// Volumes.
    pub fn len(&self) -> u64 {
        self.model.locs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.model.locs.is_empty()
    }

    /// Patches per epoch (epoch 0).
    pub fn epoch_patches(&self) -> u64 {
        match &self.model.window {
            Some(wp) => wp.epoch_steps(0) * self.cfg.batch as u64 * self.cfg.rank.size,
            None => self.model.plan.epoch_len(0),
        }
    }

    pub fn volume(&self, r: usize) -> Option<&VolumeIndex> {
        self.model.index.get(r)
    }

    pub fn tables(&self, start: u64, steps: u64) -> (PatchSampleTable, PatchStepTable) {
        let (cfg, m) = (&self.cfg, &self.model);
        let io = IoConfig::default();
        let gap = cfg.tuning.gap(&*m.ds.transport);
        let (mut st, mut tt) = (PatchSampleTable::default(), PatchStepTable::default());
        let mut seen = std::collections::HashSet::new();
        let mut pl = forebay_runtime::decoded_pool::HostPlacement::<(u64, usize), ()>::new(
            if pools_chunks(cfg) {
                cfg.decoded_pool_bytes as u64
            } else {
                0
            },
            Some(chunk_uses(self.model.clone(), cfg.clone(), start)),
        );
        for step in start..start + steps {
            let (slots, win) = step_slots(m, cfg, step);
            let mut all = Vec::new();
            let (mut n_chunks, mut n_hits) = (0u32, 0u32);
            for (i, s) in slots.iter().enumerate() {
                let (d, chunks, reads) = slot_reads(m, cfg, s);
                for &c in &chunks {
                    let vi = &m.index[s.unit as usize];
                    n_hits += pl.place_planned((s.unit, c), vi.chunk_bytes(c)) as u32;
                }
                n_chunks += chunks.len() as u32;
                st.step.push(step);
                st.slot.push(i as u32);
                st.position.push(s.position);
                st.epoch.push(s.keys.epoch);
                st.row.push(s.unit);
                st.copy.push(s.keys.copy);
                st.class.push(d.class);
                st.centre.push(d.centre);
                st.start.push(d.start);
                st.chunks.push(chunks.len() as u32);
                st.bytes
                    .push(reads.iter().map(|r| r.range.end - r.range.start).sum());
                all.extend(reads);
            }
            tt.step.push(step);
            tt.samples.push(slots.len() as u32);
            tt.bytes
                .push(all.iter().map(|r| r.range.end - r.range.start).sum());
            let (mut gets, mut fetched) = (0.0, 0.0);
            match (win, &m.window) {
                (Some((e, w)), Some(wp)) => {
                    // A window's volumes are read whole once, when its first step comes.
                    if seen.insert((e, w)) {
                        let mut wr = Vec::new();
                        for (blk, _) in wp.window_reads(e, w) {
                            for u in wp.read_units(blk as usize) {
                                let l = &m.locs.row(u);
                                for x in &l[..2] {
                                    wr.push(Read::new(
                                        m.objects[x.0 as usize].clone(),
                                        x.1..x.1 + x.2 as u64,
                                    ));
                                }
                            }
                        }
                        for (g, _) in forebay_io::coalesce(&wr, gap, io.max_coalesced) {
                            gets += 1.0;
                            fetched += (g.range.end - g.range.start) as f64;
                        }
                    }
                }
                _ => {
                    for (g, _) in forebay_io::coalesce(&all, gap, io.max_coalesced) {
                        gets += 1.0;
                        fetched += (g.range.end - g.range.start) as f64;
                    }
                }
            }
            tt.gets.push(gets);
            tt.fetched.push(fetched);
            tt.chunks.push(n_chunks);
            tt.pool_hits.push(n_hits);
        }
        (st, tt)
    }
}

// ---------------------------------------------------------------------------------------------
// The lane.

/// Copy each replaced slot `i` (`src[i] != i`) of the image and label batches from its source slot: `(base, slot
/// bytes)` of each, device pointers ordered on `stream` after the batch's writes, or host addresses (no stream) of
/// a batch only this thread writes.
fn copy_slots(
    stream: Option<&CudaStream>,
    image: (u64, usize),
    label: (u64, usize),
    src: &[usize],
) -> Result<()> {
    for (i, &j) in src.iter().enumerate().filter(|&(i, &j)| i != j) {
        for (base, n) in [image, label] {
            let (to, from) = (base + (i * n) as u64, base + (j * n) as u64);
            match stream {
                // SAFETY: two distinct slots of the batch buffer, on the lane stream after every write to them.
                Some(st) => unsafe {
                    let r = sys::cuMemcpyDtoDAsync_v2(to, from, n, st.cu_stream());
                    if r != sys::CUresult::CUDA_SUCCESS {
                        return Err(Error::Other(format!("patch replace copy: {r:?}")));
                    }
                },
                // SAFETY: two distinct slots of the host staging, assembled and not yet handed out.
                None => unsafe {
                    std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n)
                },
            }
        }
    }
    Ok(())
}

pub struct PatchBatch {
    pub step: u64,
    /// [B, C, D, H, W], stored dtype.
    pub image: BatchTensor,
    /// [B, 1, D, H, W] uint8.
    pub label: BatchTensor,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub classes: Vec<i32>,
    pub centres: Vec<[u32; 3]>,
    pub starts: Vec<[i64; 3]>,
    /// Real patches whose chunks could not be read or decoded, each replaced, whole, by another patch of the batch
    /// (or, in a step that lost every real patch under `FailedStep::Deliver`, delivered as padding).
    pub failures: usize,
    /// Failed real patches replaced, as (slot, source slot) pairs.
    pub replaced: Vec<(usize, usize)>,
    /// The epoch of each item (its position's).
    pub epochs: Vec<u32>,
    /// This rank's real items in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
}

/// A step being assembled in its pinned staging.
struct Staged {
    step: u64,
    staging: Arc<PinnedRegion>,
    left: AtomicUsize,
    fails: AtomicUsize,
    /// Slots whose patch failed.
    failed: Mutex<Vec<bool>>,
    slots: Vec<Slot>,
    draws: Vec<PatchDraw>,
    /// GPU mode: bytes of staging taken by compressed chunks (bump-allocated by the workers) and each
    /// slot's staged chunks (None: failed).
    gpu_used: AtomicUsize,
    gpu_slots: Mutex<Vec<Option<SlotGpu>>>,
    /// Each slot's volume (dims, chunk size), for the gather.
    vols: Vec<([u32; 3], [u32; 3])>,
}

/// One compressed FBZC blob in staging: its header and its frames' (staging offset, length).
struct StagedBlob {
    header: forebay_codec::Header,
    frames: Vec<(usize, u32)>,
}

/// A chunk of a GPU-mode slot (None blobs: missing / failed chunk, gathered as pad).
struct GpuChunk {
    img: Option<StagedBlob>,
    lab: Option<StagedBlob>,
    size: [u32; 3],
}

/// A GPU-mode slot: its chunks in table order (chunks_of order: z, y, x over the box) and the
/// table's first chunk coordinate and extent.
struct SlotGpu {
    chunks: Vec<GpuChunk>,
    c0: [i32; 3],
    tn: [i32; 3],
}

/// nvCOMP input alignment for staged frames.
const GPU_ALIGN: usize = 16;

/// Copy an FBZC blob's frames into `staging` (bump allocator `used`, at most `cap` bytes).
fn stage_fbzc(
    blob: &[u8],
    staging: &PinnedRegion,
    used: &AtomicUsize,
    cap: usize,
) -> Option<StagedBlob> {
    let header = forebay_codec::parse(blob).ok()?;
    let need: usize = header
        .frames
        .iter()
        .map(|r| r.len().next_multiple_of(GPU_ALIGN))
        .sum();
    let start = used.fetch_add(need + GPU_ALIGN, Relaxed);
    if start + need + GPU_ALIGN > cap {
        return None;
    }
    let mut at = start.next_multiple_of(GPU_ALIGN);
    let mut frames = Vec::with_capacity(header.frames.len());
    for r in &header.frames {
        // SAFETY: [start, start + need + GPU_ALIGN) was reserved for this blob alone inside the
        // staging region (cap <= its length); `at` stays inside it.
        unsafe {
            std::ptr::copy_nonoverlapping(
                blob[r.clone()].as_ptr(),
                staging.as_ptr().add(at),
                r.len(),
            )
        };
        frames.push((at, r.len() as u32));
        at += r.len().next_multiple_of(GPU_ALIGN);
    }
    Some(StagedBlob { header, frames })
}

/// GPU mode: stage a slot's compressed chunks (image blobs `img`, label blobs `lab`, in `chunks`
/// order) for decompression and gather on the device.
#[allow(clippy::too_many_arguments)]
fn stage_slot(
    vi: &VolumeIndex,
    draw: &PatchDraw,
    size: [u32; 3],
    chunks: &[usize],
    img: &[Option<Buf>],
    lab: &[Option<Buf>],
    staging: &PinnedRegion,
    used: &AtomicUsize,
    cap: usize,
) -> SlotGpu {
    let s = draw.start;
    let r = [0, 1, 2].map(|k| {
        let lo = s[k].max(0) as u32;
        let hi = (s[k] + size[k] as i64).min(vi.dims[k] as i64).max(0) as u32;
        (lo / vi.chunk[k], hi.div_ceil(vi.chunk[k]))
    });
    let c0 = r.map(|(a, _)| a as i32);
    let tn = r.map(|(a, b)| b.saturating_sub(a) as i32);
    let chunks = chunks
        .iter()
        .enumerate()
        .map(|(j, &id)| {
            let (_, cs) = vi.chunk_box(id);
            let st = |b: &Option<Buf>| b.as_ref().and_then(|b| stage_fbzc(b, staging, used, cap));
            GpuChunk {
                img: st(&img[j]),
                lab: st(&lab[j]),
                size: cs,
            }
        })
        .collect();
    SlotGpu { chunks, c0, tn }
}

/// GPU-mode device state: nvCOMP, its batch decompressor, the gather kernel, the device copy of
/// staging and the decompressed-chunk region.
struct PatchGpu {
    nvcomp: Arc<forebay_gpu::nvcomp::Nvcomp>,
    zstd: Option<forebay_gpu::nvcomp::ZstdBatch>,
    gather: forebay_gpu::triton::Kernel,
    dstage: cudarc::driver::CudaSlice<u8>,
    dec: Option<cudarc::driver::CudaSlice<u8>>,
}

struct Job {
    batch: Arc<Staged>,
    slot: usize,
    chunks: Vec<usize>,
    bufs: Vec<Option<Buf>>,
    /// Decoded pool use of each chunk (empty: not pooled).
    pool: Vec<forebay_runtime::decoded_pool::HostUse<DChunk>>,
}

/// What a patch lane did (explain()): patches assembled (or staged for the GPU), chunks they read,
/// the CPU workers' busy time, and the consumer's wait in next_batch.
#[derive(Default)]
pub struct PatchCounters {
    pub patches: AtomicU64,
    pub chunks: AtomicU64,
    pub worker_ns: AtomicU64,
    pub wait_ns: AtomicU64,
}

pub struct PatchLane {
    cfg: PatchConfig,
    counters: Arc<PatchCounters>,
    /// Taken on drop (shut down without waiting for the IO task's blocking waits).
    rt: Option<tokio::runtime::Runtime>,
    /// Set on drop: the IO task's blocking waits (staging, worker queue) give up.
    stop: Arc<AtomicBool>,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    window_sched: Option<Scheduler>,
    /// The lane's CUDA context, stream and (image, label) pools (None on Device::Cpu: no context
    /// is ever created, the staging regions are the batches).
    cuda: Option<PatchCuda>,
    done_rx: Receiver<Arc<Staged>>,
    pending: BTreeMap<u64, Arc<Staged>>,
    /// Staging whose upload is in flight, back to the IO task once its event completes.
    uploading: Vec<(CudaEvent, Arc<PinnedRegion>)>,
    /// The staging regions (on the CPU the batches themselves, back when the consumer drops them).
    free: HostFree,
    /// The consumer in next_batch (the output buffers grow when it holds them all).
    waiting: Waiting,
    fatal: Arc<Mutex<Option<String>>>,
    next: u64,
    n: u64,
    dtype: DType,
    channels: u32,
    gpu: Option<PatchGpu>,
    /// GPU mode: nvCOMP statuses (staging offset, frames) of each upload in flight, checked when
    /// its staging retires (same order as `uploading`).
    statuses: Vec<Option<(usize, usize)>>,
    pad: Vec<u8>,
    /// Chunks served from the decoded pool.
    pool_hits: Arc<AtomicUsize>,
    /// Each batch's epochs and real items.
    epochs: forebay_runtime::BatchEpochs<PerSample>,
}

/// A patch lane's CUDA state: context, lane stream, the (image, label) output pools.
#[derive(Clone)]
struct PatchCuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pools: (BufferPool, BufferPool),
    /// With intensity: the batch in the stored dtype (read by the kernel into the float32 image), and the kernel.
    intensity: Option<Arc<(CudaSlice<u8>, forebay_gpu::triton::Kernel)>>,
}

impl PatchLane {
    /// The image batches' dtype: float32 with intensity, else the stored dtype.
    fn out_dtype(&self) -> DType {
        if self.cfg.intensity.is_some() {
            DType::F32
        } else {
            self.dtype
        }
    }

    /// Chunks served from the decoded pool so far (no decompression).
    pub fn pool_hits(&self) -> u64 {
        self.pool_hits.load(Relaxed) as u64
    }

    /// (patches, chunks, worker_ns, wait_ns, workers) so far.
    pub fn counters(&self) -> [u64; 5] {
        let c = &self.counters;
        [
            c.patches.load(Relaxed),
            c.chunks.load(Relaxed),
            c.worker_ns.load(Relaxed),
            c.wait_ns.load(Relaxed),
            self.cfg.threads.max(1) as u64,
        ]
    }

    pub fn new(cfg: PatchConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(2)?;
        if cfg.device == Device::Cpu && cfg.gpu_decompress {
            return Err(Error::Other(
                "GPU decompression (nvCOMP) needs a CUDA device: the CPU patch lane decompresses \
                 on its CPU workers"
                    .into(),
            ));
        }
        let ctx = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                Some(ctx)
            }
        };
        let m = open_patches(&cfg, &rt)?;
        let epochs = forebay_runtime::BatchEpochs {
            plan: m.plan.clone(),
            window: m.window.clone(),
            global_batch: cfg.batch as u64 * cfg.rank.size,
            rank: cfg.rank,
        };
        let (dtype, channels, volumes) = (m.dtype, m.channels, m.locs.len() as u64);
        let sizes = Sizes::of(&cfg, &m);
        let (img_slot, lab_slot) = (sizes.img_slot, sizes.lab_slot);
        let b = cfg.batch;
        // CPU decompression lays the staging out as the batch tensors: images [B, C, D, H, W], then
        // labels [B, 1, D, H, W] from `labels_at` (one copy each to the device, or the batch itself
        // on the CPU).
        let labels_at = img_slot * b;
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        let sched = Scheduler::new(
            m.ds.transport.clone(),
            Arena::heap(cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes)),
            io_cfg.clone(),
        );
        let rc = match (&m.window, &cfg.plan_window) {
            (Some(wp), Some(spec)) => {
                let (locs, objects) = (m.locs.clone(), m.objects.clone());
                let reads: forebay_runtime::window_io::UnitReads = Arc::new(move |u| {
                    let l = &locs.row(u);
                    (0..2)
                        .map(|k| {
                            Read::new(
                                objects[l[k].0 as usize].clone(),
                                l[k].1..l[k].1 + l[k].2 as u64,
                            )
                        })
                        .collect()
                });
                let wsched = Scheduler::new(
                    m.ds.transport.clone(),
                    Arena::heap(
                        sizes
                            .window_arena
                            .unwrap_or(forebay_runtime::window_io::arena_bytes(spec, 256 << 20)),
                    ),
                    io_cfg,
                );
                let disk = forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    &m.ds,
                    wsched.arena().clone(),
                    rt.handle(),
                );
                let rc =
                    forebay_runtime::window_io::RangeCache::new(wsched, wp.clone(), reads, disk);
                sched.set_cache(rc.clone());
                Some(rc)
            }
            _ => None,
        };
        let window_sched = rc.as_ref().map(|r| r.scheduler().clone());
        let waiting = Waiting::default();
        let cuda = match ctx {
            Some(ctx) => {
                let stream = ctx.new_stream()?;
                // (With intensity the image batches are float32; the stored dtype goes through a scratch buffer.)
                let out_slot = sizes.out_slot;
                let mbo = cfg.max_batches_out;
                let pools = (
                    BufferPool::new(ctx.clone(), out_slot * b, mbo, &waiting),
                    BufferPool::new(ctx.clone(), lab_slot * b, mbo, &waiting),
                );
                let intensity = match cfg.intensity {
                    Some(_) => {
                        let k = forebay_gpu::triton::load(
                            &ctx,
                            &format!("patch_intensity_{}", dtype.short()),
                        )?;
                        // SAFETY: written by each step's upload (or gather) before the kernel reads it.
                        let scratch = unsafe { stream.alloc::<u8>(img_slot * b) }?;
                        Some(Arc::new((scratch, k)))
                    }
                    None => None,
                };
                Some(PatchCuda {
                    ctx,
                    stream,
                    pools,
                    intensity,
                })
            }
            None => None,
        };
        let ctx = cuda.as_ref().map(|c| c.ctx.clone());
        let (nstage, stage_bytes, gpu_cap) = (sizes.nstage, sizes.stage_bytes, sizes.gpu_cap);
        let regions = (0..nstage)
            .map(|_| PinnedRegion::new(ctx.as_ref(), stage_bytes))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let free = HostFree::of(regions, stage_bytes, ctx.as_ref(), &waiting);
        let gpu = if let (true, Some(PatchCuda { ctx, stream, .. })) = (cfg.gpu_decompress, &cuda) {
            Some(PatchGpu {
                nvcomp: forebay_gpu::nvcomp::Nvcomp::load(cfg.nvcomp_lib.as_deref())
                    .map_err(Error::Other)?,
                zstd: None,
                gather: forebay_gpu::triton::load(ctx, "patch_gather")?,
                // SAFETY: written by the H2D of each step before any kernel reads it.
                dstage: unsafe { stream.alloc::<u8>(stage_bytes) }?,
                dec: None,
            })
        } else {
            None
        };
        let fatal: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));

        // Workers: decode + assemble slots; the last slot of a step sends it on.
        let (job_tx, job_rx) = sync_channel::<Job>(b * 4);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Staged>>(nstage);
        let pad = pad_bytes(dtype, cfg.pad_value);
        let cfg_pad = cfg.pad_value;
        let pool_hits = Arc::new(AtomicUsize::new(0));
        let counters = Arc::new(PatchCounters::default());
        for _ in 0..cfg.threads.max(1) {
            let (rx, tx, index, pad, hits, ctr) = (
                job_rx.clone(),
                done_tx.clone(),
                m.index.clone(),
                pad.clone(),
                pool_hits.clone(),
                counters.clone(),
            );
            let size = cfg.size;
            let gpu_mode = cfg.gpu_decompress;
            std::thread::Builder::new()
                .name("forebay-patch".into())
                .spawn(move || {
                    let mut scratch = (Vec::new(), Vec::new(), Vec::new());
                    loop {
                        let Ok(mut job) = rx.lock().unwrap().recv() else {
                            return;
                        };
                        let t0 = std::time::Instant::now();
                        // (Both CPU work on this worker: the trace shows how busy the workers are.)
                        let _span = forebay_runtime::trace::span(if gpu_mode {
                            c"patch.stage"
                        } else {
                            c"patch.assemble"
                        })
                        .arg("chunks", job.chunks.len() as u64);
                        ctr.patches.fetch_add(1, Relaxed);
                        ctr.chunks.fetch_add(job.chunks.len() as u64, Relaxed);
                        let bt = &job.batch;
                        let s = &bt.slots[job.slot];
                        let vi = &index[s.unit as usize];
                        // (test hook: forebay._forebay.inject_failures(decode_rows=) fails the volume's patches)
                        let injected = forebay_runtime::debug::injected(
                            forebay_runtime::debug::Fault::Decode,
                            s.unit,
                        );
                        if gpu_mode {
                            // Copy the compressed chunks into staging; nvCOMP and the gather kernel do
                            // the rest on the device.
                            let k = job.chunks.len();
                            let sg = stage_slot(
                                vi,
                                &bt.draws[job.slot],
                                size,
                                &job.chunks,
                                &job.bufs[..k],
                                &job.bufs[k..],
                                &bt.staging,
                                &bt.gpu_used,
                                gpu_cap,
                            );
                            if !injected {
                                bt.gpu_slots.lock().unwrap()[job.slot] = Some(sg);
                            }
                            ctr.worker_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                            let last = bt.left.fetch_sub(1, Relaxed) == 1;
                            drop(job.bufs);
                            if last && tx.send(job.batch.clone()).is_err() {
                                return;
                            }
                            continue;
                        }
                        let base = bt.staging.as_ptr();
                        // SAFETY: slot `job.slot` owns its image [slot * img_slot, + img_slot) and
                        // label [labels_at + slot * lab_slot, + lab_slot) bytes of the staging
                        // region, which outlives the batch; no other job writes them.
                        let (oi, ol) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(
                                    base.add(job.slot * img_slot),
                                    img_slot,
                                ),
                                std::slice::from_raw_parts_mut(
                                    base.add(labels_at + job.slot * lab_slot),
                                    lab_slot,
                                ),
                            )
                        };
                        let k = job.chunks.len();
                        let pool = std::mem::take(&mut job.pool);
                        let r = assemble(
                            vi,
                            &bt.draws[job.slot],
                            size,
                            &job.chunks,
                            &job.bufs[..k],
                            &job.bufs[k..],
                            oi,
                            ol,
                            &pad,
                            &mut scratch,
                            pool,
                            &hits,
                        );
                        if r.is_err() || injected {
                            for px in oi.chunks_exact_mut(pad.len()) {
                                px.copy_from_slice(&pad);
                            }
                            ol.fill(0);
                            bt.fails.fetch_add(1, Relaxed);
                            bt.failed.lock().unwrap()[job.slot] = true;
                        }
                        ctr.worker_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                        let last = bt.left.fetch_sub(1, Relaxed) == 1;
                        drop(job.bufs);
                        if last && tx.send(job.batch.clone()).is_err() {
                            return;
                        }
                    }
                })?;
        }
        drop(done_tx);

        // IO: steps in order, `lookahead` reading at once; each step's patches go to the workers.
        let m = Arc::new(m);
        let (sched2, cfg2, fatal2, stop2) =
            (sched.clone(), cfg.clone(), fatal.clone(), stop.clone());
        let mut placement = pools_chunks(&cfg).then(|| {
            forebay_runtime::decoded_pool::HostPlacement::<(u64, usize), DChunk>::new(
                cfg.decoded_pool_bytes as u64,
                Some(chunk_uses(m.clone(), cfg.clone(), cfg.start_step)),
            )
        });
        // A remote dataset's disk cache (not with window plans), evicted by this plan's next uses
        // (steps).
        let disk = m
            .window
            .is_none()
            .then(|| {
                forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    &m.ds,
                    sched.arena().clone(),
                    rt.handle(),
                )
            })
            .flatten();
        if let Some(dc) = &disk {
            let (m3, cfg3) = (m.clone(), cfg.clone());
            let at: forebay_runtime::plan_cache::ReadsAt = Arc::new(move |step| {
                step_slots(&m3, &cfg3, step)
                    .0
                    .iter()
                    .flat_map(|s| slot_reads(&m3, &cfg3, s).2)
                    .collect()
            });
            let steps = m.plan.epoch_len(0) / (cfg.batch as u64 * cfg.rank.size).max(1);
            // (fetched ahead from past the steps the lane reads at once)
            let plan = forebay_runtime::plan_cache::PlanNextUse::new(at, steps);
            let lead = cfg.lookahead.max(1) as u64 + 1;
            forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, steps);
        }
        let free_io = free.clone();
        let io = rt.spawn(async move {
            let steps = futures::stream::iter(cfg2.start_step..).map(|step| {
                let (m, cfg, sched, rc) = (m.clone(), cfg2.clone(), sched2.clone(), rc.clone());
                // (past the planned steps: a read's next use is one after them)
                if let Some(dc) = &disk {
                    dc.advance(step + 1);
                }
                async move {
                    let (slots, win) = step_slots(&m, &cfg, step);
                    if let (Some((e, w)), Some(rc)) = (win, &rc) {
                        let t = forebay_runtime::trace::now_ns();
                        rc.wait(e, w).await;
                        forebay_runtime::trace::record(
                            "patch.window.wait",
                            t,
                            forebay_runtime::trace::now_ns(),
                        );
                    }
                    let planned: Vec<_> = slots.iter().map(|s| slot_reads(&m, &cfg, s)).collect();
                    let mut reqs = Vec::new();
                    for p in &planned {
                        reqs.extend(p.2.iter().cloned());
                    }
                    // (IO latency, recorded on whichever runtime thread completes it.)
                    let t = forebay_runtime::trace::now_ns();
                    let got = sched.read_many(reqs).await;
                    forebay_runtime::trace::record(
                        "patch.read.wait",
                        t,
                        forebay_runtime::trace::now_ns(),
                    );
                    (step, slots, planned, got)
                }
            });
            let mut steps = steps.buffered(cfg2.lookahead.max(1));
            while let Some((step, slots, planned, got)) = steps.next().await {
                let staging = {
                    let fr = free_io.clone();
                    // (Regions come back when their upload + GPU work retires: a long wait here
                    // means the GPU side, not IO or the workers, holds the pipeline.)
                    let _span = forebay_runtime::trace::span(c"patch.staging.wait");
                    let got = tokio::task::block_in_place(move || fr.take().ok());
                    match got {
                        Some(s) => s,
                        None => return,
                    }
                };
                let mut got = got.into_iter();
                let n_slots = slots.len();
                let vols: Vec<([u32; 3], [u32; 3])> = slots
                    .iter()
                    .map(|s| {
                        let vi = &m.index[s.unit as usize];
                        (vi.dims, vi.chunk)
                    })
                    .collect();
                let bt = Arc::new(Staged {
                    step,
                    staging,
                    left: AtomicUsize::new(n_slots),
                    fails: AtomicUsize::new(0),
                    failed: Mutex::new(vec![false; n_slots]),
                    draws: planned.iter().map(|p| p.0).collect(),
                    slots,
                    gpu_used: AtomicUsize::new(0),
                    gpu_slots: Mutex::new((0..n_slots).map(|_| None).collect()),
                    vols,
                });
                if bt.slots.is_empty() {
                    *fatal2.lock().unwrap() = Some(format!("step {step} has no patches"));
                    return;
                }
                for (i, (_, chunks, reads)) in planned.into_iter().enumerate() {
                    let bufs: Vec<Option<Buf>> =
                        got.by_ref().take(reads.len()).map(|r| r.ok()).collect();
                    let unit = bt.slots[i].unit;
                    let pool = match &mut placement {
                        Some(pl) => chunks
                            .iter()
                            .map(|&c| pl.place((unit, c), m.index[unit as usize].chunk_bytes(c)))
                            .collect(),
                        None => Vec::new(),
                    };
                    let job = Job {
                        batch: bt.clone(),
                        slot: i,
                        chunks,
                        bufs,
                        pool,
                    };
                    let (tx, stop) = (job_tx.clone(), stop2.clone());
                    let sent = tokio::task::block_in_place(move || {
                        let mut job = job;
                        loop {
                            match tx.try_send(job) {
                                Ok(()) => return true,
                                Err(TrySendError::Full(j)) => {
                                    if stop.load(Relaxed) {
                                        return false;
                                    }
                                    job = j;
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                                Err(TrySendError::Disconnected(_)) => return false,
                            }
                        }
                    });
                    if !sent {
                        return;
                    }
                }
            }
        });
        Ok(PatchLane {
            epochs,
            n: volumes,
            cfg,
            rt: Some(rt),
            stop,
            io,
            sched,
            window_sched,
            cuda,
            done_rx,
            pending: BTreeMap::new(),
            uploading: Vec::new(),
            free,
            waiting,
            fatal,
            next: 0,
            dtype,
            channels,
            gpu,
            statuses: Vec::new(),
            pad: pad_bytes(dtype, cfg_pad),
            pool_hits,
            counters,
        }
        .started())
    }

    fn started(mut self) -> Self {
        self.next = self.cfg.start_step;
        self
    }

    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    pub fn window_scheduler(&self) -> Option<&Scheduler> {
        self.window_sched.as_ref()
    }

    fn retire(&mut self) {
        let mut i = 0;
        while i < self.uploading.len() {
            if self.uploading[i].0.is_complete() {
                let (_, s) = self.uploading.swap_remove(i);
                let st = self.statuses.swap_remove(i);
                if let Some((off, n)) = st {
                    // SAFETY: the completed work copied n i32 statuses to [off, off + 4n) of this
                    // staging region, which nothing writes until it is handed back below.
                    let v =
                        unsafe { std::slice::from_raw_parts(s.as_ptr().add(off) as *const i32, n) };
                    if let Some((k, x)) = v.iter().enumerate().find(|(_, x)| **x != 0) {
                        self.fatal.lock().unwrap().get_or_insert(format!(
                            "nvCOMP zstd: frame {k} of {n} failed (status {x}): corrupt volume chunk?"
                        ));
                    }
                }
                self.free.put(s);
            } else {
                i += 1;
            }
        }
    }

    pub fn next_batch(&mut self) -> Result<PatchBatch> {
        let _waiting = self.waiting.enter();
        if let Some(PatchCuda { ctx, .. }) = &self.cuda {
            ctx.bind_to_thread()?;
        }
        let wait = forebay_runtime::trace::span(c"patch.wait");
        let t_wait = std::time::Instant::now();
        let bt = loop {
            self.retire();
            if let Some(x) = self.pending.remove(&self.next) {
                break x;
            }
            if let Some(f) = self.fatal.lock().unwrap().clone() {
                return Err(Error::Other(f));
            }
            match self.done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(b) => {
                    self.pending.insert(b.step, b);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if self.io.is_finished() && self.pending.is_empty() {
                        return Err(Error::Other(
                            self.fatal
                                .lock()
                                .unwrap()
                                .clone()
                                .unwrap_or_else(|| "patch lane stopped".into()),
                        ));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("patch lane stopped".into()));
                }
            }
        };
        drop(wait);
        self.counters
            .wait_ns
            .fetch_add(t_wait.elapsed().as_nanos() as u64, Relaxed);
        let b = self.cfg.batch;
        let vox: usize = self.cfg.size.iter().map(|&x| x as usize).product();
        let (img_slot, lab_slot) = (self.channels as usize * vox * self.dtype.size(), vox);
        let [d, h, w] = self.cfg.size.map(|x| x as i64);
        let (ishape, lshape) = (
            vec![b as i64, self.channels as i64, d, h, w],
            vec![b as i64, 1, d, h, w],
        );
        let step = self.next;
        let valid = self.epochs.valid(step);
        // A failed patch is replaced, whole, by another patch of the batch (forebay_source::example): its image and
        // label voxels are copied from the substitute's slot once the batch is assembled, and its row, position, class,
        // centre and start are the substitute's.
        let settled: Result<Option<Vec<usize>>>;
        let (image, label) = match self.cuda.clone() {
            Some(PatchCuda {
                ctx,
                stream,
                pools,
                intensity,
            }) => {
                let (img, lab) = (pools.0.get(&stream)?, pools.1.get(&stream)?);
                // (With intensity the stored values land in the scratch buffer, and the kernel below maps them
                // into the float32 batch.)
                let pi = match &intensity {
                    Some(sk) => sk.0.device_ptr(&stream).0,
                    None => img.device_ptr(&stream).0,
                };
                let pl = lab.device_ptr(&stream).0;
                let base = bt.staging.as_ptr();
                let k = bt.slots.len().min(b);
                let gpu_status = if self.gpu.is_some() {
                    Some(self.gpu_batch(&stream, &bt, pi, pl)?)
                } else {
                    // SAFETY: the staging region holds the step's images, then its labels from
                    // b * img_slot (CPU decompression's layout), and outlives the copies (kept in
                    // `uploading` until the event after them completes); the destinations are the
                    // pooled batch buffers.
                    unsafe {
                        let r1 = sys::cuMemcpyHtoDAsync_v2(
                            pi,
                            base.cast(),
                            k * img_slot,
                            stream.cu_stream(),
                        );
                        let r2 = sys::cuMemcpyHtoDAsync_v2(
                            pl,
                            base.add(b * img_slot).cast(),
                            k * lab_slot,
                            stream.cu_stream(),
                        );
                        if r1 != sys::CUresult::CUDA_SUCCESS || r2 != sys::CUresult::CUDA_SUCCESS {
                            return Err(Error::Other(format!("H2D: {r1:?} {r2:?}")));
                        }
                    }
                    None
                };
                // (the stored values: the intensity kernel below maps the substitutes' too)
                settled = self.settle(&bt, valid);
                if let Ok(Some(src)) = &settled {
                    copy_slots(Some(&stream), (pi, img_slot), (pl, lab_slot), src)?;
                }
                if let (Some(sk), Some(it)) = (&intensity, &self.cfg.intensity) {
                    let n = (b * self.channels as usize * vox) as i64;
                    let (a0, scale, b0, lo, hi) = it.coefficients();
                    use forebay_gpu::triton::Arg::{F32, I32, I64, Ptr};
                    let k = &sk.1;
                    // SAFETY: forebay.kernels.patch.patch_intensity; the scratch holds the batch's n stored values
                    // (written above on this stream) and `img` n float32 values.
                    unsafe {
                        k.launch_raw(
                            stream.cu_stream(),
                            ((n as u64).div_ceil(k.meta.block.max(1) as u64) as u32, 1, 1),
                            &[
                                Ptr(pi),
                                Ptr(img.device_ptr(&stream).0),
                                I64(n),
                                F32(a0),
                                F32(scale),
                                F32(b0),
                                F32(lo),
                                F32(hi),
                                I32(it.clip as i32),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
                let ready = ctx.new_event(None)?;
                ready.record(&stream)?;
                let done = ctx.new_event(None)?;
                done.record(&stream)?;
                self.uploading.push((done, bt.staging.clone()));
                self.statuses.push(gpu_status);
                let ready = Arc::new(ready);
                let ordinal = ctx.ordinal() as i32;
                (
                    BatchTensor::Cuda(DeviceTensor::new(
                        img,
                        pools.0.clone(),
                        stream.clone(),
                        ishape,
                        self.out_dtype(),
                        ready.clone(),
                        ordinal,
                    )),
                    BatchTensor::Cuda(DeviceTensor::new(
                        lab,
                        pools.1.clone(),
                        stream.clone(),
                        lshape,
                        DType::U8,
                        ready,
                        ordinal,
                    )),
                )
            }
            None => {
                settled = self.settle(&bt, valid);
                if let Ok(Some(src)) = &settled {
                    let base = bt.staging.as_ptr() as u64;
                    let labels = (base + (b * img_slot) as u64, lab_slot);
                    copy_slots(None, (base, img_slot), labels, src)?;
                }
                // The staging itself: images, then labels (a view of the same region); it goes
                // back to the IO task once both are dropped.
                let stored = HostTensor::lane(
                    bt.staging.clone(),
                    0,
                    &self.free,
                    ishape.clone(),
                    self.dtype,
                )?;
                let label = stored.view(b * img_slot, lshape, DType::U8)?;
                let image = match &self.cfg.intensity {
                    None => stored,
                    Some(it) => {
                        // The float32 batch in memory of its own; the staging goes back once the label is dropped.
                        let n = b * self.channels as usize * vox;
                        let region = PinnedRegion::host(n * 4);
                        // SAFETY: the staging holds the batch's n stored values from offset 0; the new region
                        // holds n float32 values and is ours alone.
                        let (src, dst) = unsafe {
                            (
                                std::slice::from_raw_parts(
                                    bt.staging.as_ptr(),
                                    n * self.dtype.size(),
                                ),
                                std::slice::from_raw_parts_mut(region.as_ptr() as *mut f32, n),
                            )
                        };
                        it.apply(src, self.dtype, dst);
                        drop(stored);
                        HostTensor::new(Arc::new(region), 0, None, ishape, DType::F32)?
                    }
                };
                (BatchTensor::Host(image), BatchTensor::Host(label))
            }
        };
        self.next += 1;
        self.epochs.delivered(step);
        let src = settled?;
        let src = src.as_deref();
        let failures =
            forebay_source::example::failed_examples(&bt.failed.lock().unwrap(), valid as usize);
        use forebay_source::example::gather;
        let positions = gather(
            &bt.slots.iter().map(|s| s.position).collect::<Vec<_>>(),
            src,
        );
        let replaced = src.map_or_else(Vec::new, |s| {
            s.iter()
                .enumerate()
                .filter(|&(i, &j)| i != j && (i as u64) < valid)
                .map(|(i, &j)| (i, j))
                .collect()
        });
        Ok(PatchBatch {
            step,
            image,
            label,
            rows: gather(&bt.slots.iter().map(|s| s.unit).collect::<Vec<_>>(), src),
            epochs: self.epochs.epochs(&positions),
            positions,
            valid,
            classes: gather(&bt.draws.iter().map(|d| d.class).collect::<Vec<_>>(), src),
            centres: gather(&bt.draws.iter().map(|d| d.centre).collect::<Vec<_>>(), src),
            starts: gather(&bt.draws.iter().map(|d| d.start).collect::<Vec<_>>(), src),
            failures,
            replaced,
        })
    }

    /// The step's failures under the lane's policy ([`forebay_source::example::settle`]): each slot's source slot when
    /// a patch is replaced, None when the batch is delivered as assembled (no failure, or a lost step under
    /// `FailedStep::Deliver`: its failed patches stay padding).
    fn settle(&self, bt: &Staged, valid: u64) -> Result<Option<Vec<usize>>> {
        use forebay_source::example::{Policy, Resolution, settle};
        let failed = bt.failed.lock().unwrap();
        let policy = Policy::Replace(self.cfg.failed_step);
        Ok(
            match settle(&failed, valid as usize, policy, "patch lane", bt.step)? {
                Resolution::Substituted(src) => Some(src),
                _ => None,
            },
        )
    }

    /// GPU mode: upload the step's compressed chunks and tables, decompress every frame with one
    /// nvCOMP call, gather the patches into the batch buffers. Returns the statuses' (staging offset,
    /// frames), checked when the staging retires.
    fn gpu_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        bt: &Staged,
        pi: u64,
        pl: u64,
    ) -> Result<(usize, usize)> {
        use forebay_gpu::kernels::{PatchChunkDesc, PatchSlotDesc};

        let _s = forebay_runtime::trace::span(c"patch.gpu").arg("step", bt.step);
        let g = self.gpu.as_mut().unwrap();
        let slots = bt.gpu_slots.lock().unwrap();
        let elem = |h: &forebay_codec::Header| match h.filter {
            forebay_codec::Filter::None => Some(0),
            forebay_codec::Filter::Shuffle { elem } => Some(elem as i32),
            forebay_codec::Filter::Rgb8 { .. } => None,
        };
        // Decompressed layout: each blob at a 256-aligned offset, its frames at i x frame size.
        let mut cur = 0usize;
        let mut offs = Vec::new(); // per slot, per chunk: (img offset, lab offset)
        for sg in slots.iter() {
            let mut v = Vec::new();
            for c in sg.as_ref().map_or(&[][..], |s| &s.chunks[..]) {
                let mut place = |b: &Option<StagedBlob>| {
                    b.as_ref().map(|b| {
                        let o = cur;
                        cur += b.header.total.next_multiple_of(256);
                        o
                    })
                };
                let (a, l) = (place(&c.img), place(&c.lab));
                v.push((a, l));
            }
            offs.push(v);
        }
        if g.dec.as_ref().is_none_or(|d| d.len() < cur.max(1)) {
            // SAFETY: every byte the gather reads is written by the decompression first.
            g.dec = Some(unsafe { stream.alloc::<u8>(cur.max(1) + cur / 4) }?);
        }
        let dbase = g.dstage.device_ptr(stream).0;
        let decp = g.dec.as_ref().unwrap().device_ptr(stream).0;
        let mut frames = Vec::new();
        let mut max_frame = 1usize;
        let mut sdesc = Vec::with_capacity(slots.len());
        let mut cdesc: Vec<PatchChunkDesc> = Vec::new();
        let mut fails = 0usize;
        for (i, sg) in slots.iter().enumerate() {
            let Some(sg) = sg else {
                sdesc.push(PatchSlotDesc::default());
                fails += 1;
                bt.failed.lock().unwrap()[i] = true;
                continue;
            };
            let table = cdesc.len() as i32;
            let mut slot_ok = true;
            for (c, (oi, ol)) in sg.chunks.iter().zip(&offs[i]) {
                let mut d = PatchChunkDesc {
                    cs: c.size.map(|x| x as i32),
                    ..Default::default()
                };
                if let (Some(bi), Some(bl), Some(o1), Some(o2)) = (&c.img, &c.lab, oi, ol)
                    && let (Some(e1), Some(e2)) = (elem(&bi.header), elem(&bl.header))
                {
                    for (b, base) in [(bi, *o1), (bl, *o2)] {
                        max_frame = max_frame.max(b.header.chunk);
                        for (j, &(so, len)) in b.frames.iter().enumerate() {
                            frames.push((
                                dbase + so as u64,
                                len as usize,
                                decp + (base + j * b.header.chunk) as u64,
                                b.header.chunk_len(j),
                            ));
                        }
                    }
                    d.img = *o1 as u64;
                    d.lab = *o2 as u64;
                    d.img_elem = e1;
                    d.lab_elem = e2;
                    d.ok = 1;
                } else {
                    slot_ok = false;
                }
                cdesc.push(d);
            }
            if !slot_ok {
                fails += 1;
                bt.failed.lock().unwrap()[i] = true;
            }
            sdesc.push(PatchSlotDesc {
                start: bt.draws[i].start,
                dims: [0; 3],
                chunk: [0; 3],
                c0: sg.c0,
                tn: sg.tn,
                table,
                valid: 1,
            });
        }
        // Volume geometry per slot (dims, chunk grid) from the slots' volumes.
        for (i, d) in sdesc.iter_mut().enumerate() {
            if d.valid == 1 {
                let vi = &bt.vols[i];
                d.dims = vi.0.map(|x| x as i32);
                d.chunk = vi.1.map(|x| x as i32);
            }
        }
        drop(slots);
        bt.fails.fetch_add(fails, Relaxed);
        // Tables, statuses and descriptors after the staged chunks, uploaded with them.
        let words = forebay_gpu::nvcomp::table_words(&frames);
        let mut at = bt.gpu_used.load(Relaxed).next_multiple_of(64);
        let mut put = |bytes: &[u8], align: usize| -> Result<usize> {
            let o = at.next_multiple_of(align);
            if o + bytes.len() > bt.staging.len() {
                return Err(Error::Other(
                    "patch lane: GPU staging full (a bug: the bound is too small)".into(),
                ));
            }
            // SAFETY: [o, o + len) lies inside this step's staging, past every staged chunk.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    bt.staging.as_ptr().add(o),
                    bytes.len(),
                )
            };
            at = o + bytes.len();
            Ok(o)
        };
        fn raw<T>(v: &[T]) -> &[u8] {
            // SAFETY: plain-old-data descriptors / words viewed as bytes.
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
        }
        let t_off = put(raw(&words), 8)?;
        let st_off = put(&vec![0u8; 4 * frames.len()], 8)?;
        let s_off = put(raw(&sdesc), 16)?;
        let c_off = put(
            raw(&cdesc
                .iter()
                .copied()
                .chain(std::iter::once(PatchChunkDesc::default()))
                .collect::<Vec<_>>()),
            16,
        )?;
        // SAFETY: staging [0, at) is initialised (chunks, then the tail just written); the staging
        // outlives the copy (kept in `uploading`); dstage holds at least the staging's bytes.
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(dbase, bt.staging.as_ptr().cast(), at, stream.cu_stream())
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("H2D: {r:?}")));
        }
        if g.zstd
            .as_ref()
            .is_none_or(|z| z.max_chunks() < frames.len())
        {
            g.zstd = Some(
                forebay_gpu::nvcomp::ZstdBatch::new(
                    g.nvcomp.clone(),
                    stream,
                    frames.len() + frames.len() / 4 + 16,
                    max_frame,
                )
                .map_err(Error::Other)?,
            );
        }
        g.zstd
            .as_mut()
            .unwrap()
            .decompress(
                stream,
                frames.len(),
                dbase + t_off as u64,
                dbase + st_off as u64,
            )
            .map_err(Error::Other)?;
        // SAFETY: statuses back to the same offset of the (pinned) staging, on the stream after the
        // decompression; checked once this step's upload event completes.
        let r = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                bt.staging.as_ptr().add(st_off).cast(),
                dbase + st_off as u64,
                4 * frames.len(),
                stream.cu_stream(),
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("status copy: {r:?}")));
        }
        let [pd, ph, pw] = self.cfg.size.map(|x| x as i32);
        let (ch, es) = (self.channels as i32, self.dtype.size() as i32);
        let mut padv = 0u64;
        for (k, b) in self.pad.iter().enumerate().take(8) {
            padv |= (*b as u64) << (8 * k);
        }
        let (sp, cp) = (dbase + s_off as u64, dbase + c_off as u64);
        use forebay_gpu::triton::Arg::{I32, I64, Ptr};
        let grid = (
            (pw as u32).div_ceil(g.gather.meta.block.max(1)),
            ph as u32,
            (pd as u32) * sdesc.len() as u32,
        );
        // (Each descriptor array twice: read as int64 / int32 views.)
        // SAFETY: forebay.kernels.patch.patch_gather; descriptors and decompressed chunks were laid out
        // above and uploaded / decompressed on this stream; outputs are the batch buffers ([B, C, D, H,
        // W] of es bytes, [B, 1, D, H, W] u8) for sdesc.len() <= B slots.
        unsafe {
            g.gather.launch_raw(
                stream.cu_stream(),
                grid,
                &[
                    Ptr(decp),
                    Ptr(sp),
                    Ptr(sp),
                    Ptr(cp),
                    Ptr(cp),
                    Ptr(pi),
                    Ptr(pl),
                    I32(pd),
                    I32(ph),
                    I32(pw),
                    I32(ch),
                    I32(es),
                    I64(padv as i64),
                ],
            )
        }
        .map_err(Error::Other)?;
        Ok((st_off, frames.len()))
    }

    /// Volumes in the dataset.
    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

impl Drop for PatchLane {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        self.free.close();
        if let Some(PatchCuda { stream, pools, .. }) = &self.cuda {
            pools.0.close();
            pools.1.close();
            self.io.abort();
            let _ = stream.synchronize();
        } else {
            self.io.abort();
        }
        // The IO task may sit in a blocking wait (it gives up within ~20 ms of `stop`): do not
        // block the consumer on it.
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An FBVI index (as ingest_volumes writes it) of a volume with the given fg voxels (class 1).
    fn index(dims: [u32; 3], chunk: u32, fg: &[u32]) -> VolumeIndex {
        let grid = dims.map(|d| d.div_ceil(chunk));
        let n = (grid[0] * grid[1] * grid[2]) as usize;
        let mut b = b"FBVI".to_vec();
        b.extend(1u32.to_le_bytes());
        b.extend([1u8, 0, 0, 0]);
        for v in [1, dims[0], dims[1], dims[2], chunk, chunk, chunk, n as u32] {
            b.extend(v.to_le_bytes());
        }
        for i in 0..2 * n {
            b.extend(((i % n + 1) as u64 * 10).to_le_bytes());
        }
        b.extend(1u32.to_le_bytes());
        let mut d = Vec::new();
        let mut prev = 0u32;
        for &v in fg {
            d.extend((v - prev).to_le_bytes());
            prev = v;
        }
        let enc = forebay_codec::encode(&d, forebay_codec::Filter::Shuffle { elem: 4 }, 1 << 16, 3)
            .unwrap();
        b.extend((fg.len() as u64).to_le_bytes());
        b.extend((enc.len() as u64).to_le_bytes());
        b.extend(enc);
        VolumeIndex::parse(&b).unwrap()
    }

    fn keys(unit: u64, copy: u32) -> ItemKeys {
        ItemKeys {
            seed: 3,
            unit,
            copy,
            epoch: 0,
            aug_epoch: 0,
        }
    }

    #[test]
    fn parse_and_chunks() {
        let vi = index([40, 70, 33], 32, &[5, 700, 9000]);
        assert_eq!(vi.grid, [2, 3, 2]);
        assert_eq!(vi.classes[0], vec![5, 700, 9000]);
        assert_eq!(vi.chunk_box(11), ([32, 64, 32], [8, 6, 1]));
        // A 16^3 box at the origin touches chunk 0 only; one straddling every boundary, all 12.
        assert_eq!(vi.chunks_of([0, 0, 0], [16, 16, 16]), vec![0]);
        assert_eq!(vi.chunks_of([20, 20, 20], [20, 50, 13]).len(), 12);
    }

    #[test]
    fn draws_follow_odds_and_stay_inside() {
        let fg: Vec<u32> = (0..64u32).map(|i| 30_000 + i).collect();
        let vi = index([64, 64, 64], 32, &fg);
        let mut cfg = PatchConfig::new("x", 4, [16, 16, 16]);
        cfg.pos = 3.0;
        cfg.neg = 1.0;
        let draws: Vec<PatchDraw> = (0..4000)
            .map(|i| draw_patch(&cfg, &vi, &keys(0, i)))
            .collect();
        let pos = draws.iter().filter(|d| d.class == 1).count() as f64 / 4000.0;
        assert!((pos - 0.75).abs() < 0.03, "{pos}");
        for d in &draws {
            let lin = (d.centre[0] * 64 + d.centre[1]) * 64 + d.centre[2];
            assert_eq!(d.class == 1, fg.binary_search(&lin).is_ok());
            assert!((0..3).all(|k| d.start[k] >= 0 && d.start[k] + 16 <= 64));
        }
        // Deterministic.
        assert_eq!(draw_patch(&cfg, &vi, &keys(0, 7)), draws[7]);
        // Ratios: background only.
        cfg.ratios = Some(vec![1.0, 0.0]);
        assert!((0..100).all(|i| draw_patch(&cfg, &vi, &keys(0, i)).class == 0));
    }

    #[test]
    fn small_volume_pads() {
        let vi = index([8, 40, 40], 32, &[]);
        let cfg = PatchConfig::new("x", 1, [16, 16, 16]);
        let d = draw_patch(&cfg, &vi, &keys(1, 0));
        assert_eq!(d.class, 0);
        assert_eq!(d.start[0], 0);
        assert_eq!(
            pad_bytes(DType::I16, -1024.0),
            (-1024i16).to_le_bytes().to_vec()
        );
        assert_eq!(half_bits(1.0), 0x3c00);
    }
}
