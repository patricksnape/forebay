//! Image lane: ImageNet-style training batches (RandomResizedCrop + flip) on one GPU.
//!
//! IO (tokio, 2 workers) reads each step's JPEGs from a [`pack`](forebay_codec::pack) in planner order,
//! `lookahead` steps ahead, through the forebay-io scheduler (local file or S3). Decode threads draw
//! each item's crop from its header, reserve the crop's decoded size in a pinned staging buffer and
//! decode only the crop into it (forebay-codec). [`ImageLane::next_batch`] (the consumer's thread)
//! uploads the staging buffer with one H2D, runs `image_crop_resize` into a pooled device buffer and
//! returns the batch with a ready event: no host synchronisation anywhere on the path.
//!
//! On [`Device::Cpu`] no CUDA context exists: the decode threads also resize, flip and lay out the
//! planar batch in (plain host) staging, and `next_batch` hands that staging region out as a
//! [`HostTensor`] (it returns to the lane when the consumer drops it).
use std::borrow::Borrow;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::DevicePtr;
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtrMut};
use forebay_codec::image::native::{Depth, Pixels};
use forebay_codec::image::resample::{Layout, Resampler};
use forebay_codec::image::{CropPlan, Decoder, random_resized_crop};
use forebay_core::arena::Region;
use forebay_core::logger::Wait;
use forebay_core::{Arena, Buf};
use forebay_gpu::kernels::CropDesc;
use forebay_gpu::pinned::PinnedRegion;
use forebay_io::{
    Config as IoConfig, FileTransport, ObjectStoreTransport, Read, Scheduler, Transport, s3_store,
};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle};
use futures::StreamExt;

use crate::{Error, Result};
use forebay_codec::pack::{Entry, parse_index};
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::{
    BatchTensor, BufferPool, DType, Device, DeviceTensor, HostFree, HostTensor, Waiting,
};
use forebay_runtime::failures::Why;
use forebay_runtime::group::{PlanFeed, RowGroups, RowSelection};
use forebay_runtime::rows::RowUse;
use forebay_source::{
    Decision, Engine, Group, GroupKey, JoinPart, ReadyFeed, Recovery, Reports, Start, Stop,
};

/// Where the images live.
#[derive(Debug, Clone)]
pub enum Source {
    /// A dataset with a forebay manifest in `<dataset>/_forebay` (local path or `s3://bucket/prefix`): an
    /// image blob column and a `label` column.
    Manifest {
        uri: String,
        endpoint: Option<String>,
        region: String,
    },
    /// A pack directory (`images.pack` + `images.idx`): the benchmark's raw layout.
    File(PathBuf),
    /// A pack under an S3 prefix.
    S3 {
        endpoint: Option<String>,
        bucket: String,
        prefix: String,
        region: String,
    },
}

/// One image: which object, where in it, and its label.
#[derive(Debug, Clone, Copy)]
struct Item {
    object: u32,
    offset: u64,
    len: u32,
    label: i64,
}

/// The lane's rows: where each image is and its label. A manifest source reads each row from the manifest when it
/// is planned or read (the manifest's arrays are memory-mapped, shared by every process on the machine); packs
/// (`images.idx`) and tests hold their rows.
enum Items {
    Owned(Vec<Item>),
    Manifest {
        m: Arc<forebay_manifest::Manifest>,
        blob: usize,
        labels: Option<forebay_manifest::IntColumn>,
        /// The blob column's size columns ([`forebay_runtime::size_columns`]), when the manifest records them (batches
        /// report crop boxes and flips).
        sizes: Option<(forebay_manifest::IntColumn, forebay_manifest::IntColumn)>,
        mean_len: u64,
    },
}

impl Items {
    fn manifest(m: Arc<forebay_manifest::Manifest>, blob: usize, name: &str) -> Self {
        let labels = m.int_column("label");
        let sizes =
            forebay_runtime::size_columns(name, |c| m.meta.scalar_columns.iter().any(|x| x == c))
                .and_then(|(w, h)| m.int_column(&w).zip(m.int_column(&h)));
        let (sum, k) = forebay_runtime::rows::sample_rows(m.len())
            .fold((0u64, 0u64), |(s, k), r| {
                (s + m.location_index(r, blob).2 as u64, k + 1)
            });
        Items::Manifest {
            mean_len: sum / k.max(1),
            m,
            blob,
            labels,
            sizes,
        }
    }

    fn len(&self) -> usize {
        match self {
            Items::Owned(v) => v.len(),
            Items::Manifest { m, .. } => m.len() as usize,
        }
    }

    fn get(&self, row: u64) -> Item {
        match self {
            Items::Owned(v) => v[row as usize],
            Items::Manifest {
                m, blob, labels, ..
            } => {
                let (object, offset, len) = m.location_index(row, *blob);
                Item {
                    object,
                    offset,
                    len,
                    label: labels.as_ref().map_or(-1, |l| l.get(row)),
                }
            }
        }
    }

    /// Row `row`'s source image size `(width, height)`, when the manifest records it.
    fn size(&self, row: u64) -> Option<(u32, u32)> {
        match self {
            Items::Owned(_) => None,
            Items::Manifest { sizes, .. } => sizes
                .as_ref()
                .map(|(w, h)| (w.get(row).max(0) as u32, h.get(row).max(0) as u32))
                // (0 x 0: a file indexing could not read)
                .filter(|&(w, h)| w > 0 && h > 0),
        }
    }

    /// The mean item size in bytes (estimated from a sample of rows for a manifest: `rows::sample_rows`).
    fn mean_len(&self) -> u64 {
        match self {
            Items::Owned(v) => {
                v.iter().map(|e| e.len as u64).sum::<u64>() / (v.len() as u64).max(1)
            }
            Items::Manifest { mean_len, .. } => *mean_len,
        }
    }
}

/// Granularity of the clip read-byte budget.
const BUDGET_UNIT: u64 = 64 << 10;

/// Rows of a manifest with an `image` blob and a `label` column.
fn manifest_items(dir: &std::path::Path, uri: &str, blob: &str) -> Result<(Vec<Arc<str>>, Items)> {
    let m = forebay_runtime::rows::open_manifest(dir)?;
    let name = blob;
    let blob = m.file_column(name).map_err(Error::Other)?;
    let objects: Vec<Arc<str>> = m.objects_at(uri);
    Ok((objects, Items::manifest(Arc::new(m), blob, name)))
}

/// Which part of each image becomes the output (item mode; clips crop their unit's box).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CropMode {
    /// RandomResizedCrop(scale, ratio) and a random horizontal flip (training).
    RandomResized,
    /// Evaluation: resize, then a centre crop of the output size; no flip.
    Center(CenterResize),
    /// The whole image squashed to the output size; no flip.
    Whole,
    /// The whole image fitted inside the output size, aspect kept, black bars (FFmpeg scale with
    /// force_original_aspect_ratio=decrease + pad, as SPDL's load_image_batch does); no flip.
    Letterbox,
    /// Detection (detectron2 ResizeShortestEdge + ImageList padding): the short side resized to a
    /// length drawn per image from `choices`, the long side capped at `max_size`, placed top-left
    /// on a batch canvas of the largest such size in the batch rounded up to `divisibility`, zeros
    /// elsewhere; flipped with the lane's `flip` (the image stays top-left). Window plans only.
    ShortEdge(ShortEdge),
    /// The output's size cut at a uniformly random whole pixel, at the image's own resolution; no flip.
    Patch,
    /// The patches of a grid with steps of (down, across) pixels, each the output's size at the image's own
    /// resolution: use `k` of an image in an epoch is its patch `k`, row by row; no flip.
    Grid(u32, u32),
    /// [`CropMode::RandomResized`] with a box of the output's shape (`shaped`: `scale` is then of the largest such
    /// box in the image), or centred on the row's point (`at_point`: [`ImageConfig::points`]), where the box shrinks
    /// to stay inside the image.
    Area { shaped: bool, at_point: bool },
    /// [`CropMode::Patch`] centred on the row's point, moved inside the image.
    PatchAt,
}

/// A point's coordinate in a key: 22 bits, of 1/64 pixel.
const POINT_BITS: u32 = 22;
const POINT_STEP: f64 = 64.0;

impl CropMode {
    fn at_point(self) -> bool {
        matches!(
            self,
            CropMode::PatchAt | CropMode::Area { at_point: true, .. }
        )
    }

    /// The same crop, centred on the rows' points.
    pub fn at_points(self) -> Option<CropMode> {
        Some(match self {
            CropMode::RandomResized => CropMode::Area {
                shaped: false,
                at_point: true,
            },
            CropMode::Area { shaped, .. } => CropMode::Area {
                shaped,
                at_point: true,
            },
            CropMode::Patch => CropMode::PatchAt,
            _ => return None,
        })
    }

    /// The point a key holds, in pixels.
    fn point(key: u64) -> (f64, f64) {
        let mask = (1u64 << POINT_BITS) - 1;
        let of = |k: u64| (k & mask) as f64 / POINT_STEP;
        (of(key >> POINT_BITS), of(key))
    }

    /// What an item's crop is drawn from: its draw key, or for a grid the use's number among its row's uses
    /// (the low 24 bits, as `forebay_plan::MAX_COPY`; the row above them keeps the keys apart). A crop centred on a
    /// point has the row's point in the low bits, under the draw key's highest.
    fn key(self, draw: u64, row: u64, copy: u32, points: Option<&[[f32; 2]]>) -> u64 {
        match self {
            CropMode::Grid(..) => row << 24 | copy as u64,
            _ if self.at_point() => {
                let [x, y] = points
                    .and_then(|p| p.get(row as usize))
                    .copied()
                    .unwrap_or_default();
                let most = ((1u64 << POINT_BITS) - 1) as f64;
                let of = |v: f32| (v as f64 * POINT_STEP).round().clamp(0.0, most) as u64;
                let bits = 2 * POINT_BITS;
                draw >> bits << bits | of(x) << POINT_BITS | of(y)
            }
            _ => draw,
        }
    }

    /// Whether the crop lies inside the image, so that a decoder may read its part alone.
    fn inside(self) -> bool {
        matches!(
            self,
            CropMode::RandomResized
                | CropMode::Area { .. }
                | CropMode::Patch
                | CropMode::PatchAt
                | CropMode::Grid(..)
        )
    }
}

/// Patches of `patch` pixels along a side of `side`, `step` apart: how many fit (at least one).
fn grid_count(side: u32, patch: u32, step: u32) -> u64 {
    (side.saturating_sub(patch) / step.max(1)) as u64 + 1
}

/// ResizeShortestEdge settings (sample_style "choice").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortEdge {
    pub choices: [u32; 16],
    pub n: usize,
    pub max_size: u32,
    pub divisibility: u32,
}

impl ShortEdge {
    pub fn new(choices: &[u32], max_size: u32, divisibility: u32) -> Self {
        let mut c = [0u32; 16];
        let n = choices.len().clamp(1, 16);
        c[..n].copy_from_slice(&choices[..n]);
        ShortEdge {
            choices: c,
            n,
            max_size,
            divisibility: divisibility.max(1),
        }
    }

    /// The short side for a draw u in [0, 1).
    fn short(&self, u: f64) -> u32 {
        self.choices[((u * self.n as f64) as usize).min(self.n - 1)]
    }

    /// detectron2 ResizeShortestEdge.get_output_shape: (new width, new height).
    pub fn output(&self, w: u32, h: u32, short: u32) -> (u32, u32) {
        if w == 0 || h == 0 {
            // No known size: it adds nothing to the batch's canvas.
            return (0, 0);
        }
        let (wf, hf, size) = (w as f64, h as f64, short as f64);
        let scale = size / wf.min(hf);
        let (mut nh, mut nw) = if hf < wf {
            (size, scale * wf)
        } else {
            (scale * hf, size)
        };
        let mx = nh.max(nw);
        if mx > self.max_size as f64 {
            let s = self.max_size as f64 / mx;
            nh *= s;
            nw *= s;
        }
        ((nw + 0.5) as u32, (nh + 0.5) as u32)
    }

    /// An item's resized (width, height): its first draw (the lane's Rng for its draw key).
    pub fn item_size(&self, seed: u64, draw: u64, w: u32, h: u32) -> (u32, u32) {
        self.output(w, h, self.short(Rng::new(seed, draw).f()))
    }

    /// The batch canvas (height, width) for the items' resized sizes.
    pub fn canvas(&self, sizes: impl Iterator<Item = (u32, u32)>) -> (u32, u32) {
        let (mut w, mut h) = (1u32, 1u32);
        for (iw, ih) in sizes {
            w = w.max(iw);
            h = h.max(ih);
        }
        let d = self.divisibility;
        (h.div_ceil(d) * d, w.div_ceil(d) * d)
    }
}

/// The resize before a centre crop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CenterResize {
    /// Short side to this many pixels, aspect kept (torchvision Resize(n) + CenterCrop, centred exactly: torchvision
    /// rounds the resized size and the crop offset to whole pixels, up to half an output pixel apart).
    Short(u32),
    /// Squash to (height, width), aspect not kept (e.g. 256 x 256 then a 224 crop).
    Squash(u32, u32),
    /// Fit inside (height, width), aspect kept, black bars, then the centre crop (SPDL's ImageNet
    /// example: 256 x 256 letterbox, 224 crop).
    Letterbox(u32, u32),
    /// Scaled to cover the output (the larger of the two axis ratios), then the centre crop of the
    /// output size: per bucket with aspect buckets (kohya sd-scripts' resize + trim). Flips with
    /// the lane's `flip` (kohya flip_aug: p 0.5).
    Cover,
}

/// The source rectangle and descriptor flags of an item's output: the crop mode's box, or the
/// item's random resized crop and flip draws (in this order, from its `key`: [`CropMode::key`]) for training. Flags:
/// bit 0 flip, bit 1 black outside the image (letterbox boxes reach past it).
fn item_crop(aug: &Aug, w: u32, h: u32, key: u64) -> (forebay_codec::image::Rect, i32) {
    let rng = &mut aug.rng(key);
    let (oh, ow) = (aug.out.0 as f64, aug.out.1 as f64);
    let (wf, hf) = (w as f64, h as f64);
    // The centred (bw, bh) box; past the image, when the crop is larger than the resized image, is
    // black (flag 2), as torchvision's center_crop pads. (The tolerance: a crop as large as the
    // image, computed through a division.)
    let centred = |bw: f64, bh: f64| {
        let fit = |b: f64, side: f64| {
            if b > side * (1.0 + 1e-9) {
                b
            } else {
                b.min(side)
            }
        };
        let (bw, bh) = (fit(bw, wf), fit(bh, hf));
        let r = forebay_codec::image::Rect {
            x: (wf - bw) / 2.0,
            y: (hf - bh) / 2.0,
            w: bw,
            h: bh,
        };
        (r, if bw > wf || bh > hf { 2 } else { 0 })
    };
    // Fit inside (rh, rw) keeping aspect, centred on a black canvas, then the centred (oh, ow)
    // window of the canvas, in image pixels (may reach past the image: the black bars).
    let letterbox = |rh: f64, rw: f64| {
        let s = (rw / wf).min(rh / hf);
        let (bw, bh) = (ow / s, oh / s);
        forebay_codec::image::Rect {
            x: (wf - bw) / 2.0,
            y: (hf - bh) / 2.0,
            w: bw,
            h: bh,
        }
    };
    match aug.crop {
        CropMode::RandomResized => {
            let c = random_resized_crop(w, h, aug.scale, aug.ratio, || rng.f());
            (c, (aug.flip && rng.f() < 0.5) as i32)
        }
        CropMode::Area { shaped, at_point } => {
            let (mut bw, mut bh) = if shaped {
                let area = aug.scale.0 + (aug.scale.1 - aug.scale.0) * rng.f();
                let k = (wf / ow).min(hf / oh) * area.sqrt();
                (ow * k, oh * k)
            } else {
                let c = random_resized_crop(w, h, aug.scale, aug.ratio, || rng.f());
                (c.w, c.h)
            };
            let (x, y) = if at_point {
                let (cx, cy) = CropMode::point(key);
                let (cx, cy) = (cx.clamp(0.5, wf - 0.5), cy.clamp(0.5, hf - 0.5));
                let room = (cx.min(wf - cx) / bw).min(cy.min(hf - cy) / bh);
                let k = (2.0 * room).min(1.0);
                (bw, bh) = (bw * k, bh * k);
                (cx - bw / 2.0, cy - bh / 2.0)
            } else {
                (rng.f() * (wf - bw), rng.f() * (hf - bh))
            };
            let c = forebay_codec::image::Rect {
                x: x.max(0.0),
                y: y.max(0.0),
                w: bw,
                h: bh,
            };
            (c, (aug.flip && rng.f() < 0.5) as i32)
        }
        CropMode::PatchAt => {
            let (cx, cy) = CropMode::point(key);
            let at =
                |c: f64, side: f64, n: f64| (c - n / 2.0).round().clamp(0.0, (side - n).max(0.0));
            let r = forebay_codec::image::Rect {
                x: at(cx, wf, ow),
                y: at(cy, hf, oh),
                w: ow,
                h: oh,
            };
            (r, 0)
        }
        CropMode::Patch => {
            let mut at = |side: f64, n: f64| (rng.f() * ((side - n).max(0.0) + 1.0)).floor();
            let (x, y) = (at(wf, ow), at(hf, oh));
            (forebay_codec::image::Rect { x, y, w: ow, h: oh }, 0)
        }
        CropMode::Grid(dy, dx) => {
            // (the stream's state is the use's key: Aug::rng)
            let across = grid_count(w, aug.out.1, dx);
            let k = (rng.0 & 0xFF_FFFF) % (across * grid_count(h, aug.out.0, dy));
            let r = forebay_codec::image::Rect {
                x: (k % across * dx as u64) as f64,
                y: (k / across * dy as u64) as f64,
                w: ow,
                h: oh,
            };
            (r, 0)
        }
        CropMode::Whole => (
            forebay_codec::image::Rect {
                x: 0.0,
                y: 0.0,
                w: wf,
                h: hf,
            },
            0,
        ),
        CropMode::Letterbox => (letterbox(oh, ow), 2),
        CropMode::Center(CenterResize::Short(n)) => {
            let s = n as f64 / wf.min(hf);
            centred(ow / s, oh / s)
        }
        CropMode::Center(CenterResize::Squash(rh, rw)) => {
            centred(ow * wf / rw as f64, oh * hf / rh as f64)
        }
        CropMode::Center(CenterResize::Letterbox(rh, rw)) => (letterbox(rh as f64, rw as f64), 2),
        CropMode::ShortEdge(se) => {
            // Output pixels map back by the per-axis factor of the rounded new size; past the image
            // (the canvas padding) is black (flag 2). Flipped: the box ends at the image's right
            // edge, so the mirrored image stays top-left.
            let (nw, nh) = se.output(w, h, se.short(rng.f()));
            let (bw, bh) = (ow * wf / nw as f64, oh * hf / nh as f64);
            let flip = aug.flip && rng.f() < 0.5;
            let r = forebay_codec::image::Rect {
                x: if flip { wf - bw } else { 0.0 },
                y: 0.0,
                w: bw,
                h: bh,
            };
            (r, 2 | flip as i32)
        }
        CropMode::Center(CenterResize::Cover) => {
            // kohya's grid: the resized size rounded to whole pixels (int(x + 0.5)), a whole-pixel
            // centre trim ((resized - out) // 2), mapped back to source pixels.
            let s = if wf / hf > ow / oh { oh / hf } else { ow / wf };
            let (rw, rh) = (
                (wf * s + 0.5).floor().max(ow),
                (hf * s + 0.5).floor().max(oh),
            );
            let (kx, ky) = (wf / rw, hf / rh);
            let r = forebay_codec::image::Rect {
                x: ((rw - ow) / 2.0).floor() * kx,
                y: ((rh - oh) / 2.0).floor() * ky,
                w: ow * kx,
                h: oh * ky,
            };
            (r, (aug.flip && rng.f() < 0.5) as i32)
        }
    }
}

/// The resize filter.
pub use forebay_codec::image::resample::Filter as Interp;

/// Where the crop is resized to the output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resize {
    /// Decode threads write the decoded crop; the `image_crop_resize` kernel resizes, flips and lays out
    /// the batch on the lane stream (CPU does decode only).
    Gpu,
    /// Decode threads also resize (antialiased bilinear convolution, like PIL), flip and write
    /// planar pixels; the GPU only receives one copy per batch.
    Cpu,
}

/// How an image lane decodes JPEGs. The GPU paths decode whole images at full resolution (nvJPEG's
/// planes, then libjpeg-turbo's upsampling / colour conversion on the GPU; the crop is cut by the kernel
/// as for PNG): pixels within IDCT rounding (<= 3 levels) of the CPU decoder's. Both need resize="gpu",
/// not the decoded pool; an image the GPU path cannot decode is decoded on the CPU.
/// How JPEG 2000 images are decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum J2kDecode {
    /// openjp2 on the decode threads, the whole image.
    #[default]
    Cpu,
    /// nvJPEG2000 per image on the decode threads (parse on the thread, decode on the GPU), only a random resized
    /// crop's region, straight into the lane's sample layout; images it cannot write in that layout (other channel
    /// counts or depths, subsampled or signed components) are decoded on the CPU. Needs resize="gpu".
    Gpu,
}

/// How TIFF images are decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiffDecode {
    /// The tiff crate on the decode threads, the whole image.
    #[default]
    Cpu,
    /// nvTIFF per image on the decode threads (the file opened on the thread, its strips or tiles decoded on the
    /// GPU), only a random resized crop's region, straight into the lane's sample layout; images it cannot write
    /// in that layout (other channel counts or sample types, palette, CMYK, YCbCr, JPEG-compressed) are decoded on
    /// the CPU. Needs resize="gpu".
    Gpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum JpegDecode {
    /// libjpeg-turbo on the decode threads (region + DCT-scaled decode).
    #[default]
    Cpu,
    /// nvJPEG per image on the decode threads (Huffman decode on the thread, IDCT on the GPU).
    Gpu,
    /// A fixed `share` of the items (by a hash of their stream position, so every image always takes the
    /// same path and batches are exactly reproducible) decoded by batched nvJPEG workers
    /// (tuning.hw_jpeg_workers, chunks of tuning.hw_jpeg_batch) - the GPU's hardware JPEG engine, or
    /// nvJPEG's GPU-hybrid batched decode where there is none - the rest by the CPU threads (region +
    /// DCT-scaled). What the engine cannot decode (progressive, 4:1:0 / 4:1:1, 12-bit) is decoded on
    /// the CPU by its worker. `share` is part of the spec (it decides which decoder an image gets).
    Hardware { share: f32 },
}

/// A further output of an image lane ([`ImageConfig::more`]): its crops, drawn and resized its own way.
#[derive(Debug, Clone)]
pub struct Output {
    /// Its column in the batch.
    pub name: String,
    /// (height, width).
    pub size: (u32, u32),
    pub scale: (f64, f64),
    pub ratio: (f64, f64),
    pub flip: bool,
    pub crop: CropMode,
    pub interpolation: Interp,
    pub draw_salt: u64,
}

#[derive(Debug, Clone)]
pub struct ImageConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    pub source: Source,
    pub batch: usize,
    /// Output (height, width).
    pub size: (u32, u32),
    pub seed: u64,
    pub start_step: u64,
    /// Clips of consecutive images (video frames stored as JPEGs, in order): batches of `batch`
    /// clips x `frames` images, each clip cropped around its unit's box (only the box is decoded).
    pub clips: Option<ImageClips>,
    /// Container format of the image blobs (Auto: JPEG or PNG per image; Fbzc: FBZC RGB blobs).
    pub format: forebay_codec::image::Format,
    /// The output's sample layout: channels and depth (8-bit RGB by default). Any other layout decodes each
    /// image whole into it (forebay_codec::image::native) and crops and resizes it with image_crop_resize_px; it needs
    /// `JpegDecode::Cpu`, the Auto format, no clips and no decoded pool.
    pub pixels: Pixels,
    /// Decompress FBZC frames and extras on the GPU with nvCOMP (else on the CPU).
    pub gpu_decompress: bool,
    /// libnvcomp to load for GPU decompression (None: the loader's search path).
    pub nvcomp_lib: Option<PathBuf>,
    /// How JPEGs are decoded ([`JpegDecode`]).
    pub jpeg: JpegDecode,
    /// libnvjpeg to load (None: CUDA 13's, then 12's from the loader's path).
    pub nvjpeg_lib: Option<PathBuf>,
    /// How JPEG 2000 images are decoded ([`J2kDecode`]).
    pub jpeg2000: J2kDecode,
    /// libnvjpeg2k to load (None: the loader's path).
    pub nvjpeg2k_lib: Option<PathBuf>,
    /// How TIFF images are decoded ([`TiffDecode`]).
    pub tiff: TiffDecode,
    /// libnvtiff to load (None: the loader's path).
    pub nvtiff_lib: Option<PathBuf>,
    /// Data-parallel slice of every global step this lane reads.
    pub rank: forebay_runtime::Rank,
    pub shuffle: Shuffle,
    /// RandomResizedCrop scale and ratio ranges.
    pub scale: (f64, f64),
    pub ratio: (f64, f64),
    pub flip: bool,
    pub resize: Resize,
    /// Use DCT downscaling when the crop is much larger than the output.
    pub dct_scaling: bool,
    /// The resize filter.
    pub interpolation: Interp,
    pub threads: usize,
    pub lookahead: usize,
    /// Where batches are made: a CUDA device, or the CPU (host batches; needs `Resize::Cpu`,
    /// `JpegDecode::Cpu`, no GPU decompression or decoded pool).
    pub device: Device,
    /// Pinned staging bytes per batch buffer (3 buffers).
    pub staging_bytes: usize,
    /// Device batches the consumer may hold at once before the lane waits.
    pub max_batches_out: usize,
    /// Scheduler concurrency to start from (adaptive above it).
    pub io_limit: usize,
    /// Batches whose reads are merged together (0: automatic, see `merge_batches`).
    pub merge_batches: usize,
    /// Window plans: block reads plus batches composed in memory with reuse and batch rules (item
    /// mode). None: the classic plan.
    pub window: Option<WindowSpec>,
    /// Expected uses per epoch of each planned item (0 = excluded); None: every item once. Used by
    /// the classic and window plans alike.
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    /// GPU decoded pool (window plans, item mode, GPU resize): device bytes holding whole decoded
    /// images, so further uses of a read are cut from it without a decode (forebay_runtime::decoded_pool).
    /// Images then always decode whole at full resolution (no region decode / DCT scaling), so the
    /// output does not depend on which uses hit. 0: off.
    pub gpu_pool_bytes: usize,
    /// Planner only: each row's decoded (width, height), e.g. the manifest's attributes, so plan
    /// tables model the GPU decoded pool's hits (the lane places uses by the sizes it reads from
    /// the images' headers; with the true sizes the model is exact).
    pub pool_sizes: Option<Arc<Vec<(u32, u32)>>>,
    /// Each row's (width, height) (manifest attributes): ShortEdge batch canvases are computed from
    /// them before reading.
    pub item_sizes: Option<Arc<Vec<(u32, u32)>>>,
    /// Item mode: training random resized crops, or an evaluation crop.
    pub crop: CropMode,
    /// Mixed into the key of the crops' and flips' draws, so that sources of different random groups draw apart
    /// (0: the sample's own draws).
    pub draw_salt: u64,
    /// Further outputs cut from each image, which is read and decoded once. They need the CPU decoders and one
    /// `size`: no clips, decoded pool, buckets or `CropMode::ShortEdge`.
    pub more: Vec<Output>,
    /// Blob column of the manifest holding the images (default "image").
    pub blob: String,
    /// Variable-size batches: output (height, width) per bucket; every batch is one bucket (window
    /// plans with a strict Homogeneous rule over `sample_buckets`). Empty: every batch `size`.
    pub buckets: Vec<(u32, u32)>,
    /// Bucket of each row (index into `buckets`).
    pub sample_buckets: Option<Arc<Vec<u32>>>,
    /// Per bucket: its batch size per rank, for a lane fed by a media plan (its groups are its image steps, each
    /// one bucket of that many images, every slot planned; `batch` is the largest). Empty: not fed by one.
    pub bucket_batch: Vec<usize>,
    /// Steps of sets of rows, in place of the plan's: `batch` is then their most rows, and `buckets` the sizes they
    /// draw from (empty: every step `size`).
    pub sets: Option<Arc<forebay_plan::sets::SetPlan>>,
    /// The point (x, y) of each row's image, in its pixels, that [`CropMode::Area`] and [`CropMode::PatchAt`] centre
    /// their crops on.
    pub points: Option<Arc<Vec<[f32; 2]>>>,
    /// Runtime IO knobs (machine-dependent; see forebay_runtime::tuning).
    pub tuning: forebay_runtime::Tuning,
    /// Dataset columns delivered with every batch (`Pipeline.fields`), gathered by the batch's rows.
    pub fields: Vec<forebay_runtime::device::FieldColumn>,
    /// What a failed example becomes (see [`forebay_source::example`]).
    pub failures: forebay_source::example::Policy,
    /// Where failed samples are recorded.
    pub failure_log: forebay_runtime::failures::FailureLog,
}

impl ImageConfig {
    pub fn new(source: Source, batch: usize) -> Self {
        ImageConfig {
            draws: Default::default(),
            fields: Vec::new(),
            failures: Default::default(),
            failure_log: Default::default(),
            source,
            batch,
            size: (224, 224),
            seed: 0,
            start_step: 0,
            clips: None,
            format: forebay_codec::image::Format::Auto,
            pixels: Pixels::RGB8,
            gpu_decompress: false,
            nvcomp_lib: None,
            jpeg: JpegDecode::Cpu,
            nvjpeg_lib: None,
            jpeg2000: J2kDecode::Cpu,
            nvjpeg2k_lib: None,
            tiff: TiffDecode::Cpu,
            nvtiff_lib: None,
            rank: forebay_runtime::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            scale: (0.08, 1.0),
            ratio: (0.75, 4.0 / 3.0),
            flip: true,
            resize: Resize::Gpu,
            dct_scaling: true,
            interpolation: Interp::Bilinear,
            threads: 6,
            lookahead: 4,
            device: Device::Cuda(0),
            staging_bytes: 0,
            max_batches_out: 4,
            io_limit: 16,
            merge_batches: 0,
            window: None,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            gpu_pool_bytes: 0,
            pool_sizes: None,
            item_sizes: None,
            crop: CropMode::RandomResized,
            draw_salt: 0,
            more: Vec::new(),
            buckets: Vec::new(),
            sample_buckets: None,
            bucket_batch: Vec::new(),
            sets: None,
            points: None,
            blob: "image".into(),
            tuning: Default::default(),
        }
    }
}

/// Clip units over a dataset of frames stored in order: (first row, frames in the unit, box
/// [x0, y0, x1, y1] in source pixels). A clip is `frames` consecutive rows at a random start inside
/// its unit, all cropped with the unit's box (jittered per clip: relative size, relative shift).
#[derive(Debug, Clone)]
pub struct ImageClips {
    pub frames: u32,
    pub units: Vec<(u64, u32, [f32; 4])>,
    pub jitter: (f32, f32),
    /// A per-row blob delivered with each clip (the clip's first row's), e.g. the optical flow from
    /// a frame to the next: decoded on the CPU, uploaded with the batch, `bytes` per clip.
    pub extra: Option<Extra>,
    /// Per unit: the row whose extra the unit's clips carry (empty: the clip's first row), so
    /// rows can share one extra (e.g. Sintel's clean and final passes share their flow).
    pub extra_rows: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Extra {
    /// Blob column name in the manifest.
    pub blob: String,
    /// Decoded bytes per row.
    pub bytes: usize,
    pub codec: ExtraCodec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraCodec {
    Raw,
    /// zstd of the byte-shuffled array (all elements' byte 0, then byte 1, ...) of `elem`-byte
    /// elements: exact, ~1.6x on float32 optical flow (vs 1.17x unshuffled).
    ShuffleZstd {
        elem: usize,
    },
    /// An FBZC blob (forebay_codec: filter + independent zstd chunks). With GPU decompression the
    /// decode threads only copy its compressed chunks into staging (PCIe carries compressed bytes)
    /// and nvCOMP + a filter kernel decode it on the GPU; otherwise it decodes on the CPU.
    Fbzc,
}

/// Decode an extra blob into `out` (exactly `out.len()` bytes).
fn decode_extra(codec: ExtraCodec, src: &[u8], out: &mut [u8]) -> Option<()> {
    match codec {
        ExtraCodec::Raw => (src.len() == out.len()).then(|| out.copy_from_slice(src)),
        ExtraCodec::Fbzc => {
            thread_local! {
                static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            SCRATCH.with(|sc| forebay_codec::decode_into(src, out, &mut sc.borrow_mut()).ok())?;
            Some(())
        }
        ExtraCodec::ShuffleZstd { elem } => {
            thread_local! {
                static Z: std::cell::RefCell<(Option<zstd::bulk::Decompressor<'static>>, Vec<u8>)> =
                    const { std::cell::RefCell::new((None, Vec::new())) };
            }
            if elem == 0 || !out.len().is_multiple_of(elem) {
                return None;
            }
            Z.with(|z| {
                let (dz, d) = &mut *z.borrow_mut();
                if dz.is_none() {
                    *dz = Some(zstd::bulk::Decompressor::new().ok()?);
                }
                // Into reused scratch (a fresh 4 MB allocation per item costs page faults), then one
                // sequential pass over the output: the staging region is cold, and the per-byte-plane
                // strided scatter this replaces (elem passes over it) cost ~2.5x the zstd decode.
                d.resize(out.len(), 0);
                let got = dz.as_mut()?.decompress_to_buffer(src, &mut d[..]).ok()?;
                if got != out.len() {
                    return None;
                }
                let n = out.len() / elem;
                if elem == 4 {
                    let (p0, r) = d.split_at(n);
                    let (p1, r) = r.split_at(n);
                    let (p2, p3) = r.split_at(n);
                    for (i, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        o.copy_from_slice(&[p0[i], p1[i], p2[i], p3[i]]);
                    }
                } else {
                    for (i, o) in out.chunks_exact_mut(elem).enumerate() {
                        for (k, v) in o.iter_mut().enumerate() {
                            *v = d[k * n + i];
                        }
                    }
                }
                Some(())
            })
        }
    }
}

/// Image lane counters (monotonic).
#[derive(Default)]
pub struct ImageStats {
    pub images: std::sync::atomic::AtomicU64,
    pub png: std::sync::atomic::AtomicU64,
    pub fbzc: std::sync::atomic::AtomicU64,
    pub jpeg: std::sync::atomic::AtomicU64,
    pub bytes: std::sync::atomic::AtomicU64,
    pub decode_ns: std::sync::atomic::AtomicU64,
    pub extra_bytes: std::sync::atomic::AtomicU64,
    /// Items (frames, extras) that did not fit their batch's staging region and were spilled (a
    /// pageable copy at upload); regions then grow to the high-water need, so this stops rising.
    pub staging_full: std::sync::atomic::AtomicU64,
    /// Largest staging a batch needed (data + spills + tables, bytes): recycled regions grow to it.
    pub staging_high: std::sync::atomic::AtomicU64,
    /// Bytes of the lane's pinned staging regions now (they start at the output size and grow).
    pub staging_bytes: std::sync::atomic::AtomicU64,
    /// GPU decoded pool: uses cut from a pooled image, images decoded into it, uses not pooled.
    pub pool_hits: std::sync::atomic::AtomicU64,
    /// JPEGs decoded on the GPU (nvJPEG per image).
    pub gpu_jpeg: std::sync::atomic::AtomicU64,
    /// JPEGs decoded by the batched workers (JpegDecode::Hardware), and those workers' busy time (ns).
    pub hw_jpeg: std::sync::atomic::AtomicU64,
    pub hw_ns: std::sync::atomic::AtomicU64,
    /// Batched decode calls, and the padding slots they carried (short chunks padded to the batch size).
    pub hw_calls: std::sync::atomic::AtomicU64,
    pub hw_padded: std::sync::atomic::AtomicU64,
    /// The batched workers' backend: 0 none, 1 the hardware JPEG engine, 2 GPU-hybrid (no engine).
    pub hw_backend: std::sync::atomic::AtomicU64,
    pub pool_fills: std::sync::atomic::AtomicU64,
    pub pool_misses: std::sync::atomic::AtomicU64,
}

/// One training batch (on the lane's GPU, or in host memory on the CPU).
pub struct ImageBatch {
    pub step: u64,
    /// uint8 [B, 3, H, W].
    pub images: BatchTensor,
    /// Planner positions of the items (for logging / traces) and their dataset rows.
    pub positions: Vec<u64>,
    pub rows: Vec<u64>,
    /// The source rectangle [x, y, w, h] of every image: a clip's box, or an item's crop as it was drawn when the
    /// manifest records the images' sizes (NaN otherwise).
    pub crops: Vec<[f32; 4]>,
    /// Items: whether each image was flipped (empty for clips, and without recorded sizes).
    pub flips: Vec<bool>,
    /// The epoch of every item (its position's).
    pub epochs: Vec<u32>,
    /// This rank's real items in the batch: all of it but at a `Last::Partial` epoch's end.
    pub valid: u64,
    /// The plan unit of every image (clips: its clip's unit; otherwise its row).
    pub units: Vec<u64>,
    /// Clips with an extra column: uint8 [B, bytes] (zeros where it failed).
    pub extra: Option<BatchTensor>,
    /// Examples of the valid prefix that failed to read or decode, each counted once.
    pub failures: usize,
    /// Failed examples replaced, whole, by another of the batch, as (slot, source slot) pairs (images; a clip's
    /// frames are not listed).
    pub replaced: Vec<(usize, usize)>,
    /// Failed examples delivered zeroed, with their planned identity (slots of examples: images or clips; see
    /// [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
    /// The batch's dataset fields (`Pipeline.fields`): one tensor of its items' values per column.
    pub fields: Vec<(String, BatchTensor)>,
    /// `CropMode::ShortEdge`: each item's resized (height, width) inside the padded canvas, from the draw its decode
    /// used (empty otherwise).
    pub image_sizes: Vec<[i64; 2]>,
    /// The further outputs ([`ImageConfig::more`]), in their order.
    pub more: Vec<OutputBatch>,
}

/// A further output's images, with the crops and flips they drew (as `ImageBatch::crops` and `flips`).
pub struct OutputBatch {
    pub name: String,
    pub images: BatchTensor,
    pub crops: Vec<[f32; 4]>,
    pub flips: Vec<bool>,
}

/// A batch's per-slot source sizes (see `Batch::sizes`): decoded-pool hits know theirs, the rest
/// are read as they decode.
fn slot_sizes(roles: &[Option<forebay_runtime::decoded_pool::Role>], n: usize) -> Vec<AtomicU64> {
    (0..n)
        .map(|i| {
            AtomicU64::new(match roles.get(i) {
                Some(Some(forebay_runtime::decoded_pool::Role::Hit(_, w, h, _))) => {
                    (*w as u64) << 32 | *h as u64
                }
                _ => 0,
            })
        })
        .collect()
}

struct Batch {
    /// Where its failed images are recorded.
    log: forebay_runtime::failures::FailureLog,
    crops: Vec<[f32; 4]>,
    /// Each slot's source (width, height) as its decode read it from the image's header, packed
    /// `w << 32 | h` (0: not read): the batch's crops are replayed from these, so they are the ones
    /// drawn whatever sizes the manifest records (see `ImageLane::batch_of`).
    sizes: Vec<AtomicU64>,
    /// Clips: each slot's unit (empty otherwise: the rows).
    units: Vec<u64>,
    /// Staging offset of each clip's decoded extra (None: failed / none).
    extra_offs: Mutex<Vec<Option<usize>>>,
    step: u64,
    staging: Arc<PinnedRegion>,
    used: AtomicUsize,
    /// Bytes promised to the tables staged at upload time (crop descriptors, nvCOMP tables and
    /// statuses, Rgb8 image descriptors): data reservations stop short of them (see `reserve`).
    tail: AtomicUsize,
    /// Items that did not fit the region and were spilled (counted into ImageStats::staging_full
    /// at upload).
    full: AtomicUsize,
    /// Spilled reservations: past the region's end (offset len + spill offset), kept on the heap
    /// and copied to the device staging after the region at upload (see `reserve`).
    spill: Mutex<Vec<(usize, Box<[u8]>)>>,
    spill_used: AtomicUsize,
    /// Start of the tables staged at the region's end (see `stage_bytes`).
    top: AtomicUsize,
    /// End of the highest successful data reservation (`used` also counts failed ones).
    data_end: AtomicUsize,
    /// Every slot's crop, one output's slots after another's.
    descs: Mutex<Vec<CropDesc>>,
    left: AtomicUsize,
    fails: AtomicUsize,
    positions: Vec<u64>,
    /// Each slot's draw key (Job::draw).
    draws: Vec<u64>,
    /// What the items' crops are drawn from ([`CropMode::key`]).
    keys: Vec<u64>,
    rows: Vec<u64>,
    /// Slots whose decode failed (CPU resize: their bytes are copied from another slot).
    failed: Mutex<Vec<bool>>,
    /// Image slots delivered zeroed (every frame of a zeroed clip; see `ImageLane::substitutes`).
    zeroed: Mutex<Vec<usize>>,
    /// FBZC blobs staged for GPU decompression: frames per slot, extras per clip.
    gpu_frames: Mutex<Vec<Option<Staged>>>,
    gpu_extras: Mutex<Vec<Option<Staged>>>,
    /// The batch's share of the read byte budget (clips: one permit; images: one per item),
    /// returned when its last decode finishes.
    budget: Mutex<Vec<tokio::sync::OwnedSemaphorePermit>>,
    /// GPU decoded pool: each slot's role (empty without a pool).
    pool_roles: Vec<Option<forebay_runtime::decoded_pool::Role>>,
    /// Decoded images to copy into the pool after the upload: (staging offset, pool offset, bytes).
    pool_copies: Mutex<Vec<PoolCopy>>,
    /// Output (height, width) of this batch (its bucket's, else the configured size).
    out: (u32, u32),
    /// GPU JPEG: slots decoded by nvJPEG (their descriptors hold device addresses), the device
    /// buffers they were decoded into, and the decode streams' events the kernel waits on.
    jpeg_slots: Mutex<Vec<bool>>,
    jpeg_blocks: Mutex<Vec<DevBlock>>,
    jpeg_events: Mutex<Vec<Arc<CudaEvent>>>,
}

/// A decoded-pool fill: (slot, source, where the source is, pool offset, bytes).
type PoolCopy = (usize, u64, PoolSrc, u64, usize);

/// Where a decoded-pool fill's image is when the batch is uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolSrc {
    /// At this offset of the uploaded staging (CPU-decoded).
    Staging,
    /// At this device address (decoded by nvJPEG into its own buffer).
    Device,
    /// In the GPU decompression region at the slot's descriptor offset (FBZC on the GPU; placed
    /// by plan_gpu at upload).
    Region,
}

/// An upload in flight: completion event, staging region, nvCOMP status (offset, count) in it.
type Inflight = (CudaEvent, Arc<PinnedRegion>, Option<(usize, usize)>);

/// What decode_gpu produced for a batch: whether frames are in the device region, and the extras'
/// rows there (region offset, row stride, which clips decoded, their filter).
#[derive(Default)]
struct GpuOut {
    frames: bool,
    extras: Option<(usize, usize, Vec<bool>, forebay_codec::Filter)>,
    /// Staging offsets of the nvCOMP tables, statuses and frame descriptors; counts.
    tables: usize,
    statuses: usize,
    images: usize,
    chunks: usize,
    n_images: usize,
    max_width: u32,
}

/// An FBZC blob staged for GPU decompression: its header and where each compressed chunk sits in
/// the batch's staging region.
#[derive(Clone)]
struct Staged {
    header: forebay_codec::Header,
    chunks: Vec<(usize, u32)>,
}

/// GPU decompression state of a lane: nvCOMP, its batched decompressor (sized at first use), the
/// filter kernels and the device-only region blobs decompress into.
struct GpuDecode {
    nvcomp: Arc<forebay_gpu::nvcomp::Nvcomp>,
    zstd: Option<forebay_gpu::nvcomp::ZstdBatch>,
    /// (Triton kernels: forebay.kernels.blob through forebay_gpu::triton.)
    unshuffle: forebay_gpu::triton::Kernel,
    unfilter: forebay_gpu::triton::Kernel,
    /// Decompressed blobs; the first REGION_PAD bytes stay zero (failed frames sample them).
    region: CudaSlice<u8>,
}

const REGION_PAD: usize = 256;

/// Resize::Cpu: where the finished planar batch starts in a staging region (after the zero pixel,
/// aligned for the host consumers a CPU lane hands the region to).
const CPU_OUT: usize = 64;

/// The image lane's read arena (bytes).
const ARENA: usize = 256 << 20;

/// One line on a read arena for stall reports: whether memory is full, fragmented or idle.
fn arena_summary(a: &forebay_core::Arena) -> String {
    let st = a.stats();
    format!(
        "{:.1} of {:.1} MiB used ({} allocations waiting, {} free blocks, {:.1} MiB in hot lists)",
        st.used as f64 / 1048576.0,
        st.capacity as f64 / 1048576.0,
        st.waiting_now,
        st.free_blocks,
        st.hot_bytes as f64 / 1048576.0
    )
}

/// Largest merged read (bytes).
const MAX_COALESCED: usize = 8 << 20;

/// Alignment of chunks copied into staging for nvCOMP (its input alignment is at most this).
const CHUNK_ALIGN: usize = 16;

/// Slack kept below the promised tail: concurrent reservers may each check before another's tail
/// promise lands (bounded by a few blobs' tables).
const TAIL_SLACK: usize = 64 << 10;

/// Tail bytes a batch's fixed tables need: its crop descriptors (+ alignment).
fn desc_tail(slots: usize) -> usize {
    slots * std::mem::size_of::<CropDesc>() + 16 + TAIL_SLACK
}

/// Tail bytes per FBZC blob for its GPU tables: nvCOMP words (5 u64 per chunk), a status (u32)
/// per chunk, an Rgb8 image descriptor, alignment.
fn blob_tail(chunks: usize) -> usize {
    chunks * (5 * 8 + 4) + std::mem::size_of::<forebay_gpu::kernels::Rgb8Image>() + 3 * 16
}

/// A reservation of a batch's staging: `off` is its staging offset (device staging too). Inside
/// the pinned region, or spilled: past its end, in a heap buffer copied to the device staging at
/// upload, so offsets stay staging-relative for kernels, nvCOMP tables and pool copies.
struct Res {
    off: usize,
    spill: Option<Box<[u8]>>,
}

impl Res {
    /// The reservation's bytes (`len`: its size).
    fn buf<'a>(&'a mut self, b: &'a Batch, len: usize) -> &'a mut [u8] {
        match &mut self.spill {
            Some(v) => &mut v[..],
            // SAFETY: [off, off + len) was reserved for this item alone inside the staging region,
            // which the batch keeps alive.
            None => unsafe {
                std::slice::from_raw_parts_mut(b.staging.as_ptr().add(self.off), len)
            },
        }
    }

    /// Done writing: a spill is handed to the batch for upload. Returns the staging offset.
    fn done(self, b: &Batch) -> usize {
        if let Some(v) = self.spill {
            b.spill.lock().unwrap().push((self.off, v));
        }
        self.off
    }
}

/// Reserve `bytes` of decoded / staged data in the batch's staging, leaving the promised tail
/// free; past the region it spills (counted; the lane's regions grow to the high-water need).
fn reserve(b: &Batch, bytes: usize) -> Option<Res> {
    let off = b.used.fetch_add(bytes, Relaxed);
    // Headroom for the tables staged at the region's end after the decodes (crop descriptors,
    // nvCOMP tables): a blob's are only promised when it is staged, so the region keeps at least
    // 1/16 free (>= 1 MiB of the 16 MiB minimum; CLIP's 256 FBZC images need ~60 KB).
    let headroom = b.tail.load(Relaxed).max(b.staging.len() / 16);
    if off + bytes + headroom > b.staging.len() {
        b.full.fetch_add(1, Relaxed);
        let so = b.spill_used.fetch_add(bytes, Relaxed);
        log::debug!(
            "step {}: staging region full ({off} of {} bytes): an item of {bytes} spills",
            b.step,
            b.staging.len()
        );
        return Some(Res {
            off: b.staging.len() + so,
            spill: Some(vec![0u8; bytes].into_boxed_slice()),
        });
    }
    b.data_end.fetch_max(off + bytes, Relaxed);
    Some(Res { off, spill: None })
}

/// Copy small host data (tables, descriptors) into the batch's staging, `align`-aligned, so it
/// travels with the batch's single upload (no pageable copy, which would sync the stream). Called
/// once decodes are done, into the tail promised for it.
fn stage_bytes(b: &Batch, bytes: &[u8], align: usize) -> Option<usize> {
    // Tables fill the staging from its end downwards (data grows from 0; a failed data reservation
    // still advances `used`, so appending after it would fail).
    let top = b.top.load(Relaxed);
    let at = top.checked_sub(bytes.len())? / align * align;
    if at < b.data_end.load(Relaxed) {
        return None;
    }
    b.top.store(at, Relaxed);
    // SAFETY: [at, at + len) lies below every earlier table and above all data reservations, inside
    // the region; tables are staged by the lane thread alone, after the batch's decodes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.staging.as_ptr().add(at), bytes.len())
    };
    Some(at)
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data viewed as its bytes (T: Copy, no padding read: repr(C) PODs used here).
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Copy an FBZC blob's compressed chunks into the batch's staging (each CHUNK_ALIGN-aligned).
fn stage_blob(b: &Batch, blob: &[u8]) -> Option<Staged> {
    let header = forebay_codec::parse(blob).ok()?;
    let need: usize = header
        .frames
        .iter()
        .map(|r| r.len().div_ceil(CHUNK_ALIGN) * CHUNK_ALIGN)
        .sum();
    let tail = blob_tail(header.frames.len());
    b.tail.fetch_add(tail, Relaxed);
    let Some(mut res) = reserve(b, need + CHUNK_ALIGN) else {
        b.tail.fetch_sub(tail, Relaxed);
        return None;
    };
    let start = res.off;
    let mut at = start.div_ceil(CHUNK_ALIGN) * CHUNK_ALIGN;
    let mut chunks = Vec::with_capacity(header.frames.len());
    {
        let buf = res.buf(b, need + CHUNK_ALIGN);
        for r in &header.frames {
            // ([start, start + need + CHUNK_ALIGN) is this blob's; `at` stays inside it: aligned up
            // from start, sizes rounded up.)
            buf[at - start..at - start + r.len()].copy_from_slice(&blob[r.clone()]);
            chunks.push((at, r.len() as u32));
            at += r.len().div_ceil(CHUNK_ALIGN) * CHUNK_ALIGN;
        }
    }
    res.done(b);
    Some(Staged { header, chunks })
}

/// A frame for GPU decompression: stage its chunks and compute its crop as decode_png would (the
/// staging offset is set once the batch's blobs are laid out in the device region).
fn stage_frame(
    b: &Batch,
    slot: usize,
    blob: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    let st = stage_blob(b, blob)?;
    let forebay_codec::Filter::Rgb8 {
        width: w,
        height: h,
    } = st.header.filter
    else {
        return None;
    };
    b.gpu_frames.lock().unwrap()[slot] = Some(st);
    Some(lossless_desc(w, h, 0, position, fixed, aug))
}

/// A clip's crop rectangle [x, y, w, h]: the box jittered (size x (1 +/- s), centre +/- t x size)
/// and expanded around its centre to the output aspect (h, w).
/// The rows a clip batch reads (each clip's `frames` consecutive rows from a random start, clamped
/// to the unit), the clips' boxes, the items' positions and units, per frame slot.
#[allow(clippy::type_complexity)]
fn clip_rows(
    cl: &ImageClips,
    items: &[forebay_plan::Item],
    seed: u64,
    size: (u32, u32),
) -> (Vec<u64>, Vec<[f32; 4]>, Vec<u64>, Vec<u64>, Vec<u64>) {
    let t = cl.frames as u64;
    let mut rows = Vec::with_capacity(items.len() * t as usize);
    let mut crops = Vec::with_capacity(rows.capacity());
    let mut pos = Vec::with_capacity(rows.capacity());
    let mut units = Vec::with_capacity(rows.capacity());
    let mut draws = Vec::with_capacity(rows.capacity());
    for it in items {
        let (first, len, bx) = cl.units[it.unit as usize];
        let mut rng = Rng::new(seed ^ 0xC11B_5EED, it.draw);
        let room = (len as u64).saturating_sub(t) + 1;
        let s0 = first + ((rng.f() * room as f64) as u64).min(room - 1);
        let r = clip_rect(bx, size, cl.jitter, &mut rng);
        for j in 0..t {
            rows.push((s0 + j).min(first + len as u64 - 1));
            crops.push(r);
            pos.push(it.position);
            units.push(it.unit);
            draws.push(it.draw);
        }
    }
    (rows, crops, pos, units, draws)
}

/// A clip batch's reads: its frames (in slot order), then one extra per clip if there are extras.
fn clip_reads(
    cl: &ImageClips,
    items: &[forebay_plan::Item],
    rows: &[u64],
    idx: &Items,
    objects: &[Arc<str>],
    xlocs: Option<&forebay_runtime::rows::Locs>,
) -> Vec<Read> {
    let t = cl.frames as usize;
    let mut reqs: Vec<Read> = rows.iter().map(|&r| item_read(idx, objects, r)).collect();
    if let Some(l) = xlocs {
        reqs.extend((0..items.len()).map(|i| {
            let xr = cl
                .extra_rows
                .get(items[i].unit as usize)
                .copied()
                .unwrap_or(rows[i * t]);
            let (o, off, len) = l.at(xr, 0);
            Read::new(objects[o as usize].clone(), off..off + len as u64)
        }));
    }
    reqs
}

fn item_read(idx: &Items, objects: &[Arc<str>], row: u64) -> Read {
    let e = idx.get(row);
    Read::new(
        objects[e.object as usize].clone(),
        e.offset..e.offset + e.len as u64,
    )
}

/// What a plan's reads cost, computed from the manifest and the plan without reading.
#[derive(Debug, Clone, Default)]
pub struct ReadPlan {
    pub steps: u64,
    /// Planned samples (images or clips) and their blob reads (frames, extras).
    pub samples: u64,
    pub reads: u64,
    /// Bytes the samples need, and bytes fetched (merged reads also fetch the gaps between them).
    pub bytes: u64,
    pub fetched: u64,
    /// GET requests: reads merged within each group of `window` consecutive batches.
    pub gets: u64,
    /// GET requests if the dataset were primed (rows rewritten in this plan's order, so each
    /// batch is one contiguous range): about one per max-sized read.
    pub baked_gets: u64,
    /// Batches merged together.
    pub window: u64,
    /// Neighbouring rows with the same label, per million (storage sorted by class makes runs of
    /// adjacent rows single-class), and the same for a random order (chance).
    pub adjacent_same_label_ppm: u64,
    pub chance_same_label_ppm: u64,
}

fn clip_rect(b: [f32; 4], (oh, ow): (u32, u32), (js, jt): (f32, f32), rng: &mut Rng) -> [f32; 4] {
    let mut u = || rng.f() as f32 * 2.0 - 1.0;
    let sc = 1.0 + js * u();
    let (bw, bh) = (((b[2] - b[0]) * sc).max(1.0), ((b[3] - b[1]) * sc).max(1.0));
    let m = bw.max(bh);
    let cx = (b[0] + b[2]) / 2.0 + jt * m * u();
    let cy = (b[1] + b[3]) / 2.0 + jt * m * u();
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
    [cx - rw / 2.0, cy - rh / 2.0, rw, rh]
}

/// Row `row`'s bytes as read, or why it has none (test hook: `forebay._forebay.inject_failures(io_rows=)`).
fn usable<E: Into<Why>>(
    read: std::result::Result<Buf, E>,
    row: u64,
) -> std::result::Result<Buf, Why> {
    if forebay_runtime::debug::injected(forebay_runtime::debug::Fault::Io, row) {
        return Err(Why::read("injected read failure"));
    }
    read.map_err(Into::into)
}

/// Why `blob` did not decode, from decoding it again with the decoders that report their errors (a decode worker
/// tries several, and only this rare path needs the reason).
fn undecodable(blob: &[u8], aug: Aug) -> Why {
    if blob.is_empty() {
        return Why::decode("the image is empty (0 bytes)");
    }
    let retry = || -> forebay_codec::image::Result<()> {
        if aug.px != Pixels::RGB8 && !forebay_codec::image::avif::is_avif(blob) {
            let i = forebay_codec::image::native::info(blob)?;
            let mut out = vec![0; i.width as usize * i.height as usize * aug.px.bytes()];
            forebay_codec::image::native::decode(blob, aug.px, &mut out, &mut None)?;
        } else if forebay_codec::image::is_lossless(blob, aug.format) {
            let (w, h) = forebay_codec::image::lossless_size(blob, aug.format)?;
            let mut rgb = vec![0; w as usize * h as usize * 3];
            forebay_codec::image::lossless_decode_rgb(blob, aug.format, &mut rgb, &mut Vec::new())?;
        } else {
            forebay_codec::image::image_size(blob, aug.format)?;
            Decoder::new()?.decode_full(blob, &mut Vec::new())?;
        }
        Ok(())
    };
    match forebay_core::caught(retry) {
        Err(m) => Why::decode(m),
        Ok(Err(e)) => Why::decode(e),
        Ok(Ok(())) => Why::decode(format!(
            "its layout is not one this source reads as {:?}",
            aug.px
        )),
    }
}

/// `f` of the job's stored image: None when it was not read, `f` gives none, or it panics.
fn decoded<T>(job: &Job, f: impl FnOnce(&Buf) -> Option<T>) -> Option<T> {
    let j = job.jpeg.as_ref()?;
    forebay_core::caught(|| f(j)).ok().flatten()
}

/// Record that slot `slot`'s image was read and did not decode (one that was not read is recorded already).
fn record_undecodable(job: &Job, aug: Aug) {
    if let Some(blob) = &job.jpeg {
        let b = &job.batch;
        b.log
            .record(b.step, b.rows[job.slot], undecodable(blob, aug));
    }
}

/// Where an item's decode job goes: the CPU decode threads' queue, or (JpegDecode::Hardware) the batched
/// workers' queue for a fixed share of the items, chosen by a hash of the item's stream position - so every
/// image always takes the same path (batches are exactly reproducible) and the CPU threads keep their
/// region + DCT-scaled decodes.
#[derive(Clone)]
struct JobRouter {
    cpu: SyncSender<Job>,
    /// (the batched workers' queue, positions hashing below this go there)
    hw: Option<(SyncSender<Job>, u64)>,
}

impl JobRouter {
    fn send(&self, job: Job) -> std::result::Result<(), std::sync::mpsc::SendError<Job>> {
        if let Some((tx, below)) = &self.hw
            && job.jpeg.is_some()
            && route_hash(job.draw) < *below
        {
            return tx.send(job);
        }
        self.cpu.send(job)
    }
}

/// A fixed mix of an item's draw key (splitmix64 finaliser, salted so it is independent of the
/// augmentation draws, which also key on it): uses that draw the same take the same decoder.
fn route_hash(draw: u64) -> u64 {
    let mut z = draw ^ 0x6a09_e667_f3bc_c909;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct Job {
    batch: Arc<Batch>,
    slot: usize,
    jpeg: Option<Buf>,
    /// The key of its random draws (crop, flip, decoder route): its stream position, or the key its
    /// row's uses share (forebay_plan::Draws).
    draw: u64,
    /// Source rectangle [x, y, w, h] to crop instead of a random resized crop.
    crop: Option<[f32; 4]>,
    /// (clip index, encoded extra blob) carried by a clip's first frame.
    extra: Option<(usize, Buf)>,
}

#[derive(Clone, Copy)]
struct Aug {
    out: (u32, u32),
    scale: (f64, f64),
    ratio: (f64, f64),
    flip: bool,
    dct: bool,
    seed: u64,
    cpu_resize: bool,
    format: forebay_codec::image::Format,
    /// FBZC blobs decompress on the GPU (nvCOMP).
    gpu: bool,
    /// Decode whole images at full resolution (GPU decoded pool mode).
    full: bool,
    crop: CropMode,
    interp: Interp,
    /// Resize::Cpu with clip extras: where clip c's decoded extra goes in the staging region
    /// (`cpu_extra + c * bytes`, after the finished images; 0: no extras).
    cpu_extra: usize,
    /// The output's sample layout (ImageConfig::pixels).
    px: Pixels,
    /// ImageConfig::draw_salt.
    salt: u64,
    /// Resize::Cpu: where the output's planar batch starts in a staging region.
    cpu_out: usize,
}

impl Aug {
    /// The stream of an item's crop and flip draws, from its key ([`CropMode::key`]).
    fn rng(&self, draw: u64) -> Rng {
        match self.crop {
            CropMode::Grid(..) => Rng(draw),
            _ => Rng::new(self.crop_seed(), draw),
        }
    }

    fn crop_seed(&self) -> u64 {
        self.seed ^ self.salt
    }

    /// Bytes of one image of the output.
    fn slot_bytes(&self) -> usize {
        self.px.bytes() * (self.out.0 * self.out.1) as usize
    }
}

/// Whether the decode threads decode `img` for the layout `px` as they do for 8-bit RGB: a JPEG read as one 8-bit
/// channel, its crop alone and DCT-scaled. Every other image of such a layout is decoded whole.
fn grey_jpeg(img: &[u8], px: Pixels) -> bool {
    px.channels == 1 && px.depth == Depth::U8 && !px.values && img.starts_with(b"\xff\xd8")
}

/// A JPEG's decode plan for the layout `px`: RGB, or one channel ([`grey_jpeg`]).
fn plan_for(plan: CropPlan, px: Pixels) -> CropPlan {
    if px.channels == 1 { plan.grey() } else { plan }
}

/// The CPU resize's result, `out` (height, width): packed 8-bit RGB, or one channel.
fn cpu_dst(out: (u32, u32), px: Pixels) -> fast_image_resize::images::Image<'static> {
    fast_image_resize::images::Image::new(out.1, out.0, pixel_type(px))
}

fn pixel_type(px: Pixels) -> fast_image_resize::PixelType {
    match px.channels {
        1 => fast_image_resize::PixelType::U8,
        _ => fast_image_resize::PixelType::U8x3,
    }
}

/// The crop kernel for a sample layout: image_crop_resize for 8-bit RGB, image_crop_resize_px's variant by depth
/// otherwise.
fn crop_kernel(px: Pixels) -> String {
    match (px == Pixels::RGB8, px.depth) {
        (true, _) => "image_crop_resize".into(),
        (_, Depth::U8) => "image_crop_resize_px_u8".into(),
        (_, Depth::U16) => "image_crop_resize_px_u16".into(),
        (_, Depth::F32) => "image_crop_resize_px_f32".into(),
    }
}

/// Bytes at a staging region's start holding the zero pixel failed items point at: 3 for 8-bit RGB, else one
/// pixel rounded up to 16 (other layouts' decodes are 16-byte aligned).
fn zero_px(px: Pixels) -> usize {
    if px == Pixels::RGB8 {
        3
    } else {
        px.bytes().next_multiple_of(16)
    }
}

/// The output tensor's dtype for a sample layout.
fn px_dtype(px: Pixels) -> DType {
    match px.depth {
        Depth::U8 => DType::U8,
        Depth::U16 => DType::U16,
        Depth::F32 => DType::F32,
    }
}

/// Size of an image the native path decodes (AVIF from its header, the rest from forebay_codec::image::native::info).
fn px_size(img: &[u8]) -> Option<(u32, u32)> {
    if forebay_codec::image::avif::is_avif(img) {
        return forebay_codec::image::avif::size(img).ok();
    }
    forebay_codec::image::native::info(img)
        .ok()
        .map(|i| (i.width, i.height))
}

/// Decode `img` whole into `out` (`w` x `h` x px.bytes()) at the lane's sample layout.
fn px_decode(
    img: &[u8],
    px: Pixels,
    w: u32,
    h: u32,
    out: &mut [u8],
    jpeg: &mut Option<Decoder>,
) -> Option<()> {
    if forebay_codec::image::avif::is_avif(img) {
        let mut rgb = vec![0u8; w as usize * h as usize * 3];
        forebay_codec::libav::decode_avif_rgb(img, &mut rgb).ok()?;
        forebay_codec::image::native::convert_rgb8(&rgb, w, h, px, out).ok()?;
    } else {
        forebay_codec::image::native::decode(img, px, out, jpeg).ok()?;
    }
    Some(())
}

/// A layout other than 8-bit RGB, resized on the GPU: the image decoded whole into the staging region (16-byte
/// aligned), and its crop for image_crop_resize_px.
fn decode_px(
    jpeg: &mut Option<Decoder>,
    b: &Batch,
    img: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    let (w, h) = px_size(img)?;
    let bytes = w as usize * h as usize * aug.px.bytes();
    let mut res = reserve(b, bytes.next_multiple_of(16))?;
    px_decode(img, aug.px, w, h, res.buf(b, bytes), jpeg)?;
    let off = res.done(b);
    Some(lossless_desc(w, h, off as u64, position, fixed, aug))
}

/// A layout other than 8-bit RGB, resized on the CPU: the image decoded whole into `cr`'s scratch, then
/// cropped and resized into its slot's planes of the finished batch.
#[allow(clippy::too_many_arguments)]
fn decode_px_cpu(
    jpeg: &mut Option<Decoder>,
    cr: &mut CpuResize,
    b: &Batch,
    slot: usize,
    img: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<()> {
    let (w, h) = px_size(img)?;
    let bytes = w as usize * h as usize * aug.px.bytes();
    grow(&mut cr.scratch, bytes);
    px_decode(img, aug.px, w, h, &mut cr.scratch[..bytes], jpeg)?;
    let d = lossless_desc(w, h, 0, position, fixed, aug);
    let n = aug.slot_bytes();
    // SAFETY: slot `slot` owns [cpu_out + slot * n, + n) of the staging region (sized for the batch's slots).
    let out = unsafe {
        std::slice::from_raw_parts_mut(b.staging.as_ptr().add(aug.cpu_out + slot * n), n)
    };
    let crop = forebay_codec::image::Rect {
        x: d.x as f64,
        y: d.y as f64,
        w: d.w as f64,
        h: d.h as f64,
    };
    cr.exact.run(
        &cr.scratch[..bytes],
        (w as usize, h as usize),
        aug.px,
        crop,
        aug.interp,
        (d.flip & 2 != 0, d.flip & 1 != 0),
        (aug.out.0 as usize, aug.out.1 as usize),
        Layout::Planar,
        out,
    );
    Some(())
}

/// splitmix64 stream keyed by (seed, position): the item's augmentation draws.
struct Rng(u64);
impl Rng {
    fn new(seed: u64, position: u64) -> Self {
        Rng(seed ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03))
    }
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn decode_one(
    dec: &mut Decoder,
    b: &Batch,
    jpeg: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    if forebay_codec::image::is_lossless(jpeg, aug.format) {
        return decode_png(b, jpeg, position, fixed, aug);
    }
    let hd = dec.header(jpeg).ok()?;
    let mut pending_flip = 0i32;
    if aug.full {
        // Whole image, full resolution: the crop (random, or a clip's box) is cut by the kernel (as
        // for lossless images), so a use cut from the decoded pool gets exactly these pixels.
        let whole = forebay_codec::image::Rect {
            x: 0.0,
            y: 0.0,
            w: hd.width as f64,
            h: hd.height as f64,
        };
        let plan = CropPlan::for_output(
            hd,
            whole,
            (whole.w, whole.h),
            (aug.out.1, aug.out.0),
            false,
            aug.interp,
        );
        let plan = plan_for(plan, aug.px);
        let mut res = reserve(b, plan.bytes())?;
        let d = dec
            .decode_into(jpeg, &plan, res.buf(b, plan.bytes()))
            .ok()?;
        let off = res.done(b);
        return Some(lossless_desc(
            d.width, d.height, off as u64, position, fixed, aug,
        ));
    }
    // A given box may reach past the image: decode its part inside, sample the rest from the edge
    // (the kernel clamps), as a border-replicating affine crop does.
    let (crop, want) = match fixed {
        Some(r) => {
            let x0 = (r[0] as f64).clamp(0.0, hd.width as f64 - 1.0);
            let y0 = (r[1] as f64).clamp(0.0, hd.height as f64 - 1.0);
            let x1 = ((r[0] + r[2]) as f64).clamp(x0 + 1.0, hd.width as f64);
            let y1 = ((r[1] + r[3]) as f64).clamp(y0 + 1.0, hd.height as f64);
            let c = forebay_codec::image::Rect {
                x: x0,
                y: y0,
                w: x1 - x0,
                h: y1 - y0,
            };
            (c, Some(r))
        }
        None => {
            let (c, flip) = item_crop(&aug, hd.width, hd.height, position);
            pending_flip = flip;
            (c, None)
        }
    };
    let size = want.map_or((crop.w, crop.h), |r| (r[2] as f64, r[3] as f64));
    let plan = CropPlan::for_output(hd, crop, size, (aug.out.1, aug.out.0), aug.dct, aug.interp);
    let plan = plan_for(plan, aug.px);
    let mut res = reserve(b, plan.bytes())?;
    let d = dec
        .decode_into(jpeg, &plan, res.buf(b, plan.bytes()))
        .ok()?;
    let off = res.done(b);
    if let Some(r) = want {
        // The full box in decoded-region pixels.
        let (sx, sy) = (d.crop.w / crop.w, d.crop.h / crop.h);
        return Some(CropDesc {
            offset: off as u64,
            width: d.width as i32,
            height: d.height as i32,
            x: (d.crop.x + (r[0] as f64 - crop.x) * sx) as f32,
            y: (d.crop.y + (r[1] as f64 - crop.y) * sy) as f32,
            w: (r[2] as f64 * sx) as f32,
            h: (r[3] as f64 * sy) as f32,
            flip: 0,
        });
    }
    Some(CropDesc {
        offset: off as u64,
        width: d.width as i32,
        height: d.height as i32,
        x: d.crop.x as f32,
        y: d.crop.y as f32,
        w: d.crop.w as f32,
        h: d.crop.h as f32,
        flip: pending_flip,
    })
}

/// A decode thread's nvJPEG decoder, its stream and the planes -> RGB kernel (created on the first
/// GPU JPEG), the planes scratch it reuses (in its stream's order), and what it holds for each batch it decodes
/// for (the batches in flight interleave in the job queue).
struct GpuJpeg {
    ctx: Arc<CudaContext>,
    /// nvJPEG (JpegDecode::Gpu) and nvJPEG2000 (J2kDecode::Gpu), whichever the lane decodes with.
    lib: Option<Arc<forebay_gpu::nvjpeg::Nvjpeg>>,
    j2k_lib: Option<Arc<forebay_gpu::nvjpeg2k::Nvjpeg2k>>,
    tiff_lib: Option<Arc<forebay_gpu::nvtiff::Nvtiff>>,
    /// The thread's stream (created on the first GPU decode).
    stream: Option<Arc<CudaStream>>,
    dec: Option<(
        forebay_gpu::nvjpeg::JpegDecoder,
        forebay_gpu::triton::Kernel,
    )>,
    j2k: Option<forebay_gpu::nvjpeg2k::J2kDecoder>,
    tiff: Option<forebay_gpu::nvtiff::TiffDecoder>,
    planes: Option<(DevBlock, usize)>,
    outs: Vec<BatchOut>,
    evs: Vec<(std::sync::Weak<Batch>, Arc<CudaEvent>)>,
    /// Images above this many pixels decode with the Huffman stage on the GPU (`gpu`, created on the first).
    gpu_huffman_px: u64,
    gpu: Option<forebay_gpu::nvjpeg::JpegDecoder>,
}

/// What a decode thread decodes on the GPU with: its context, nvJPEG and nvJPEG2000 (each when the lane uses it),
/// and the size above which nvJPEG runs the Huffman decode on the GPU.
struct GpuLibs {
    ctx: Arc<CudaContext>,
    nvjpeg: Option<Arc<forebay_gpu::nvjpeg::Nvjpeg>>,
    nvjpeg2k: Option<Arc<forebay_gpu::nvjpeg2k::Nvjpeg2k>>,
    nvtiff: Option<Arc<forebay_gpu::nvtiff::Nvtiff>>,
    gpu_huffman_px: u64,
}

/// The device chunk a decode thread places its RGB images of one batch in (attached to the batch, freed after the
/// crop kernel). The thread's event for the batch is kept apart, by [`batch_done`].
struct BatchOut {
    /// (Held weakly, so that the batch's address is not reused while this is matched to it.)
    batch: std::sync::Weak<Batch>,
    chunk: u64,
    used: usize,
    cap: usize,
}

/// Record `stream`'s work so far on this worker's event for batch `b`, the event the lane stream waits on before the
/// batch's crop kernel (created and attached to the batch on the batch's first record). None: no event.
fn batch_done(
    evs: &mut Vec<(std::sync::Weak<Batch>, Arc<CudaEvent>)>,
    b: &Arc<Batch>,
    stream: &Arc<CudaStream>,
) -> Option<()> {
    if let Some((_, ev)) = evs
        .iter()
        .find(|(w, _)| std::ptr::eq(w.as_ptr(), Arc::as_ptr(b)))
    {
        return ev.record(stream).ok();
    }
    evs.retain(|(w, _)| w.strong_count() > 0);
    if evs.len() >= BATCH_OUTS {
        evs.remove(0);
    }
    let ev = Arc::new(stream.record_event(None).ok()?);
    b.jpeg_events.lock().unwrap().push(ev.clone());
    evs.push((Arc::downgrade(b), ev));
    Some(())
}

/// With `JpegDecode::Gpu`, images above this many pixels run the Huffman decode on the GPU (tuning.gpu_huffman_px;
/// 3 MP images, RTX 2060 SUPER, 12 threads: 1,470 -> 2,365 images/s).
const GPU_HUFFMAN_PX: u64 = 1_000_000;

/// How many batches a decode thread keeps a [`BatchOut`] and an event for (more batches in flight only means more
/// events and chunks).
const BATCH_OUTS: usize = 8;

/// The smallest device chunk a decode thread places a batch's RGB images in.
const OUT_CHUNK: usize = 8 << 20;

/// Device memory from the stream-ordered allocator without cudarc's tracking events (a `CudaSlice` creates two
/// per allocation, and creating and destroying events per image serialises the decode threads on the driver).
/// Work on other streams is ordered by the caller's events. Freed on its stream when dropped, or on another
/// stream with [`DevBlock::free_on`].
struct DevBlock {
    ptr: u64,
    stream: Arc<CudaStream>,
}

impl DevBlock {
    fn new(stream: &Arc<CudaStream>, bytes: usize) -> Option<DevBlock> {
        // SAFETY: a live stream; the memory is written before it is read (the callers' kernels and nvJPEG).
        let ptr = unsafe { cudarc::driver::result::malloc_async(stream.cu_stream(), bytes.max(1)) }
            .ok()?;
        Some(DevBlock {
            ptr,
            stream: stream.clone(),
        })
    }

    /// Free in `stream`'s order: after the work already queued on it, which must include (or wait for) every
    /// use of the block.
    fn free_on(mut self, stream: &CudaStream) {
        // SAFETY: as above; the pointer is not used again (Drop skips a zero pointer).
        let _ = unsafe { cudarc::driver::result::free_async(self.ptr, stream.cu_stream()) };
        self.ptr = 0;
    }
}

impl Drop for DevBlock {
    fn drop(&mut self) {
        if self.ptr != 0 && self.stream.context().bind_to_thread().is_ok() {
            // SAFETY: freed after the work queued on its own stream (no other stream read it: an unread block).
            let _ =
                unsafe { cudarc::driver::result::free_async(self.ptr, self.stream.cu_stream()) };
        }
    }
}

/// Device (address, pitch) of a JPEG's Y, Cb and Cr planes.
type PlaneAddrs = [(u64, usize); 3];

/// A JPEG's plane layout as the planes -> RGB kernel takes it; None for layouts it does not describe
/// (CMYK, unknown sampling).
#[derive(Clone, Copy)]
struct Planes {
    w: u32,
    h: u32,
    cw: u32,
    ch: u32,
    hs: u32,
    vs: u32,
    gray: bool,
}

impl Planes {
    fn of(info: &forebay_gpu::nvjpeg::JpegInfo) -> Option<Planes> {
        let gray = info.subsampling == 6;
        if !(gray && info.components == 1 || info.components == 3) {
            return None;
        }
        let (hs, vs) = info.chroma_factors()?;
        let (w, h) = (info.width, info.height);
        let (cw, ch) = if gray { (1, 1) } else { info.planes[1] };
        if !gray && (cw == 0 || ch == 0 || cw != w.div_ceil(hs) || ch != h.div_ceil(vs)) {
            return None; // a sampling layout the kernel's factors do not describe
        }
        Some(Planes {
            w,
            h,
            cw,
            ch,
            hs,
            vs,
            gray,
        })
    }

    /// The (address, pitch) of the planes (Y w x h, Cb / Cr cw x ch) for nvJPEG, in `scratch` (grown to fit). The
    /// scratch is reused in `stream`'s order: nvJPEG writes it and the planes -> RGB kernel reads it, both on
    /// `stream`, before the next image's decode.
    fn place(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut Option<(DevBlock, usize)>,
    ) -> Option<PlaneAddrs> {
        let (yb, cb) = ((self.w * self.h) as usize, (self.cw * self.ch) as usize);
        let need = yb + 2 * cb;
        if scratch.as_ref().is_none_or(|(_, cap)| *cap < need) {
            let cap = need.next_power_of_two();
            *scratch = Some((DevBlock::new(stream, cap)?, cap)); // (the old one freed in stream order)
        }
        let base = scratch.as_ref().unwrap().0.ptr;
        let at = [
            (base, self.w as usize),
            (base + yb as u64, self.cw as usize),
            (base + (yb + cb) as u64, self.cw as usize),
        ];
        Some(at)
    }
}

/// Launch libjpeg-turbo's upsampling and colour conversion of decoded planes (forebay.kernels.jpeg.jpeg_ycc_to_rgb)
/// into `out` (w x h x 3 bytes of device memory) on `stream`.
fn ycc_launch(
    kernel: &forebay_gpu::triton::Kernel,
    stream: &Arc<CudaStream>,
    at: PlaneAddrs,
    p: &Planes,
    out: u64,
) -> Option<()> {
    use forebay_gpu::triton::Arg::{I32, Ptr};
    let (w, h) = (p.w, p.h);
    let grid = ((w * h).div_ceil(kernel.meta.block.max(1)), 1, 1);
    // SAFETY: forebay.kernels.jpeg.jpeg_ycc_to_rgb; the planes hold w x h and 2 x cw x ch bytes at pitches
    // w / cw; `out` holds w x h x 3 (the caller's).
    unsafe {
        kernel.launch_raw(
            stream.cu_stream(),
            grid,
            &[
                Ptr(at[0].0),
                I32(w as i32),
                Ptr(at[1].0),
                Ptr(at[2].0),
                I32(p.cw as i32),
                I32(p.cw as i32),
                I32(p.ch as i32),
                I32(p.hs as i32),
                I32(p.vs as i32),
                I32(p.gray as i32),
                Ptr(out),
                I32(w as i32),
                I32(h as i32),
            ],
        )
    }
    .ok()
}

/// The batch's slot `slot` was decoded into device memory (the crop kernel reads it there).
fn mark_gpu_slot(b: &Batch, slot: usize) {
    let mut js = b.jpeg_slots.lock().unwrap();
    if js.len() <= slot {
        js.resize(slot + 1, false);
    }
    js[slot] = true;
}

/// The planes -> RGB conversion of one image into w x h x 3 bytes of this thread's chunk for the batch, then the
/// thread's event for the batch recorded after the kernel (the lane stream waits on it): the item's descriptor holds the buffer's device address
/// and the crop (a given box or a random resized crop + flip from the item's draws, as for PNG); the crop kernel
/// cuts it. (The batched workers convert a whole chunk into one buffer per batch, with one event: hw_decode_worker.)
#[allow(clippy::too_many_arguments)]
fn planes_to_rgb(
    kernel: &forebay_gpu::triton::Kernel,
    stream: &Arc<CudaStream>,
    at: PlaneAddrs,
    p: &Planes,
    b: &Arc<Batch>,
    outs: &mut Vec<BatchOut>,
    evs: &mut Vec<(std::sync::Weak<Batch>, Arc<CudaEvent>)>,
    slot: usize,
    position: u64,
    fixed: Option<[f32; 4]>,
    crop: Option<RegionCrop>,
    aug: Aug,
) -> Option<CropDesc> {
    let ptr = chunk_place(outs, b, stream, (p.w * p.h * 3) as usize)?;
    ycc_launch(kernel, stream, at, p, ptr)?;
    // The batch's item is complete only after this returns, so the lane stream's wait (at the batch's upload)
    // sees the last record.
    batch_done(evs, b, stream)?;
    mark_gpu_slot(b, slot);
    Some(match crop {
        Some(([x, y, w, h], flip)) => CropDesc {
            offset: ptr,
            width: p.w as i32,
            height: p.h as i32,
            x,
            y,
            w,
            h,
            flip,
        },
        None => lossless_desc(p.w, p.h, ptr, position, fixed, aug),
    })
}

/// A JPEG decoded whole on the GPU (nvJPEG's planes, then planes_to_rgb), so it differs from the CPU
/// decoder only by nvJPEG's IDCT (<= 3 levels on a few % of pixels). None: not decodable here (CMYK,
/// unknown sampling, nvJPEG failure): the caller decodes on the CPU.
fn decode_gpu_jpeg(
    g: &mut GpuJpeg,
    b: &Arc<Batch>,
    slot: usize,
    jpeg: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    let lib = g.lib.clone()?;
    let _in_flight = GpuDecodeGuard::enter()?;
    let stream = gpu_stream(g)?;
    if g.dec.is_none() {
        let d =
            forebay_gpu::nvjpeg::JpegDecoder::new(lib.clone(), forebay_gpu::nvjpeg::Huffman::Cpu)
                .ok()?;
        let k = forebay_gpu::triton::load(&g.ctx, "jpeg_ycc_to_rgb").ok()?;
        g.dec = Some((d, k));
    }
    let (dec, kernel) = g.dec.as_mut().unwrap();
    let stream = &stream;
    let whole = Planes::of(&dec.info(jpeg).ok()?)?;
    let (p, region, crop) = match crop_region(&whole, position, fixed, aug) {
        Some((p, region, crop)) => (p, Some(region), Some(crop)),
        None => (whole, None, None),
    };
    let at = p.place(stream, &mut g.planes)?;
    let dec = if u64::from(whole.w) * u64::from(whole.h) > g.gpu_huffman_px {
        if g.gpu.is_none() {
            let huffman = forebay_gpu::nvjpeg::Huffman::Gpu;
            g.gpu = forebay_gpu::nvjpeg::JpegDecoder::new(lib.clone(), huffman).ok();
        }
        g.gpu.as_mut().unwrap_or(dec)
    } else {
        dec
    };
    dec.decode_planes(jpeg, at, region, stream).ok()?;
    let (outs, evs) = (&mut g.outs, &mut g.evs);
    planes_to_rgb(
        kernel, stream, at, &p, b, outs, evs, slot, position, fixed, crop, aug,
    )
}

/// `bytes` (256-byte aligned) of this thread's device chunk for batch `b`, where a GPU decode writes one image: the
/// chunk is attached to the batch and freed after its crop kernel. Fully written by the decode before that kernel
/// reads it.
fn chunk_place(
    outs: &mut Vec<BatchOut>,
    b: &Arc<Batch>,
    stream: &Arc<CudaStream>,
    bytes: usize,
) -> Option<u64> {
    let i = match outs
        .iter()
        .position(|o| std::ptr::eq(o.batch.as_ptr(), Arc::as_ptr(b)))
    {
        Some(i) => i,
        None => {
            outs.retain(|o| o.batch.strong_count() > 0);
            if outs.len() >= BATCH_OUTS {
                outs.remove(0);
            }
            outs.push(BatchOut {
                batch: Arc::downgrade(b),
                chunk: 0,
                used: 0,
                cap: 0,
            });
            outs.len() - 1
        }
    };
    let o = &mut outs[i];
    if o.used + bytes > o.cap {
        let cap = bytes.max(OUT_CHUNK);
        let chunk = DevBlock::new(stream, cap)?;
        (o.chunk, o.used, o.cap) = (chunk.ptr, 0, cap);
        b.jpeg_blocks.lock().unwrap().push(chunk);
    }
    let ptr = o.chunk + o.used as u64;
    o.used = (o.used + bytes).next_multiple_of(256);
    Some(ptr)
}

/// GPU library decodes (nvJPEG, nvJPEG2000) in flight, and whether the process is exiting: a decode that is still
/// inside NVIDIA's library when the exit handlers tear it down crashes, so [`quiesce_gpu_decodes`] stops new ones
/// and waits for these.
static GPU_DECODES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GPU_STOPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A GPU library decode in flight (None once the process is exiting: the caller decodes on the CPU).
struct GpuDecodeGuard;

impl GpuDecodeGuard {
    fn enter() -> Option<GpuDecodeGuard> {
        GPU_DECODES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if GPU_STOPPED.load(std::sync::atomic::Ordering::SeqCst) {
            GPU_DECODES.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            return None;
        }
        Some(GpuDecodeGuard)
    }
}

impl Drop for GpuDecodeGuard {
    fn drop(&mut self) {
        GPU_DECODES.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// At interpreter exit: no new GPU library decodes, and wait (up to 10 s) for those in flight, so none is inside
/// nvJPEG or nvJPEG2000 when the process's exit handlers unload them.
pub fn quiesce_gpu_decodes() {
    GPU_STOPPED.store(true, std::sync::atomic::Ordering::SeqCst);
    let t0 = std::time::Instant::now();
    while GPU_DECODES.load(std::sync::atomic::Ordering::SeqCst) > 0 && t0.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The decode thread's GPU stream (created, with the context bound, on the first GPU decode).
fn gpu_stream(g: &mut GpuJpeg) -> Option<Arc<CudaStream>> {
    if g.stream.is_none() {
        g.ctx.bind_to_thread().ok()?;
        g.stream = Some(g.ctx.new_stream().ok()?);
    }
    g.stream.clone()
}

/// A JPEG 2000 image decoded on the GPU (nvJPEG2000, J2kDecode::Gpu) straight into this thread's device chunk for
/// the batch, as interleaved samples of the lane's layout: only a random resized crop's region (and the resize
/// filter's reach around it) when there is one, else the whole image. None: the image is not one nvJPEG2000 writes
/// in that layout (other channel counts or depths, subsampled or signed components, a failed decode), and the
/// caller decodes it on the CPU.
fn decode_gpu_j2k(
    g: &mut GpuJpeg,
    b: &Arc<Batch>,
    slot: usize,
    data: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    let lib = g.j2k_lib.clone()?;
    let _in_flight = GpuDecodeGuard::enter()?;
    let stream = gpu_stream(g)?;
    if g.j2k.is_none() {
        g.j2k = Some(forebay_gpu::nvjpeg2k::J2kDecoder::new(lib).ok()?);
    }
    let px = aug.px;
    let (outs, dec) = (&mut g.outs, g.j2k.as_mut().unwrap());
    let mut placed: Option<(u64, [u32; 4], Option<RegionCrop>)> = None;
    let info = dec
        .decode(data, &stream, |i| {
            let depth = if i.sixteen { Depth::U16 } else { Depth::U8 };
            if i.components != px.channels || depth != px.depth {
                return None;
            }
            let (rect, crop) = match crop_box_region(i.width, i.height, position, fixed, aug) {
                Some((r, c)) => (r, Some(c)),
                None => ([0, 0, i.width, i.height], None),
            };
            let pitch = rect[2] as usize * px.bytes();
            let ptr = chunk_place(outs, b, &stream, pitch * rect[3] as usize)?;
            placed = Some((ptr, rect, crop));
            let region = crop.map(|_| rect);
            Some((ptr, pitch, region))
        })
        .ok()??;
    let (ptr, [_, _, w, h], crop) = placed?;
    let _ = info;
    batch_done(&mut g.evs, b, &stream)?;
    mark_gpu_slot(b, slot);
    Some(match crop {
        Some(([x, y, cw, ch], flip)) => CropDesc {
            offset: ptr,
            width: w as i32,
            height: h as i32,
            x,
            y,
            w: cw,
            h: ch,
            flip,
        },
        None => lossless_desc(w, h, ptr, position, fixed, aug),
    })
}

/// A TIFF decoded on the GPU (nvTIFF, TiffDecode::Gpu) straight into this thread's device chunk for the batch, as
/// interleaved samples of the lane's layout, only a random resized crop's region when there is one. None: the
/// image is not one nvTIFF writes in that layout, or the decode failed, and the caller decodes it on the CPU.
fn decode_gpu_tiff(
    g: &mut GpuJpeg,
    b: &Arc<Batch>,
    slot: usize,
    data: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    use forebay_gpu::nvtiff::Samples;
    let lib = g.tiff_lib.clone()?;
    let _in_flight = GpuDecodeGuard::enter()?;
    let stream = gpu_stream(g)?;
    if g.tiff.is_none() {
        g.tiff = Some(forebay_gpu::nvtiff::TiffDecoder::new(lib, stream.clone()).ok()?);
    }
    let px = aug.px;
    let (outs, dec) = (&mut g.outs, g.tiff.as_mut().unwrap());
    let mut placed: Option<(u64, [u32; 4], Option<RegionCrop>)> = None;
    dec.decode(data, |i| {
        let depth = match i.samples? {
            Samples::U8 => Depth::U8,
            Samples::U16 => Depth::U16,
            Samples::F32 => Depth::F32,
        };
        if i.channels != px.channels || depth != px.depth {
            return None;
        }
        let (rect, crop) = match crop_box_region(i.width, i.height, position, fixed, aug) {
            Some((r, c)) => (r, Some(c)),
            None => ([0, 0, i.width, i.height], None),
        };
        let pitch = rect[2] as usize * px.bytes();
        let ptr = chunk_place(outs, b, &stream, pitch * rect[3] as usize)?;
        placed = Some((ptr, rect, crop));
        Some((ptr, pitch, crop.map(|_| rect)))
    })
    .ok()??;
    let (ptr, [_, _, w, h], crop) = placed?;
    batch_done(&mut g.evs, b, &stream)?;
    mark_gpu_slot(b, slot);
    Some(match crop {
        Some(([x, y, cw, ch], flip)) => CropDesc {
            offset: ptr,
            width: w as i32,
            height: h as i32,
            x,
            y,
            w: cw,
            h: ch,
            flip,
        },
        None => lossless_desc(w, h, ptr, position, fixed, aug),
    })
}

/// A JPEG 2000 or TIFF image decoded on the GPU by the library the lane loaded for it (None: neither applies, or
/// the image goes to the CPU).
fn decode_gpu_whole(
    g: &mut GpuJpeg,
    b: &Arc<Batch>,
    job: &Job,
    img: &[u8],
    aug: Aug,
) -> Option<CropDesc> {
    if g.j2k_lib.is_some() && forebay_codec::image::formats::jp2::is_jp2(img) {
        let _g = forebay_core::trace::span(c"image.decode.nvjpeg2k");
        return decode_gpu_j2k(g, b, job.slot, img, job.draw, job.crop, aug);
    }
    if g.tiff_lib.is_some() && forebay_codec::image::formats::tiff::is_tiff(img) {
        let _g = forebay_core::trace::span(c"image.decode.nvtiff");
        return decode_gpu_tiff(g, b, job.slot, img, job.draw, job.crop, aug);
    }
    None
}

/// A random resized crop's region of a `w` x `h` image for a region decode (as crop_region, without JPEG's MCU
/// alignment): the region [x, y, w, h] and the crop inside it. None: the whole image.
fn crop_box_region(
    w: u32,
    h: u32,
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<([u32; 4], RegionCrop)> {
    if fixed.is_some() || !aug.crop.inside() {
        return None;
    }
    let (c, flip) = item_crop(&aug, w, h, position);
    let reach = |box_: f64, out: u32| (2.0 * (box_ / out.max(1) as f64).max(1.0)).ceil() + 1.0;
    let (rx, ry) = (reach(c.w, aug.out.1), reach(c.h, aug.out.0));
    let x0 = ((c.x - rx).floor().max(0.0) as u32).min(w - 1);
    let y0 = ((c.y - ry).floor().max(0.0) as u32).min(h - 1);
    let x1 = ((c.x + c.w + rx).ceil() as u32).clamp(x0 + 1, w);
    let y1 = ((c.y + c.h + ry).ceil() as u32).clamp(y0 + 1, h);
    let crop = [
        (c.x - x0 as f64) as f32,
        (c.y - y0 as f64) as f32,
        c.w as f32,
        c.h as f32,
    ];
    Some(([x0, y0, x1 - x0, y1 - y0], (crop, flip)))
}

/// A crop box [x, y, w, h] inside a decoded region, and its flip flags.
type RegionCrop = ([f32; 4], i32);

/// A random resized crop's region of the image for nvJPEG to decode, so that the decode skips the rest: its planes,
/// the region [x, y, w, h] with its origin on an MCU boundary, and the crop inside it with its flip. None decodes the whole image (fixed boxes and the other crop modes, which can reach past the image).
fn crop_region(
    p: &Planes,
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<(Planes, [u32; 4], RegionCrop)> {
    if fixed.is_some() || !aug.crop.inside() {
        return None;
    }
    // (The same draws as lossless_desc makes for the whole image.)
    let (c, flip) = item_crop(&aug, p.w, p.h, position);
    // The crop kernel's taps reach past the box (antialiased bicubic: 2 x the downscale), so the region covers
    // them too and the output is the whole image's.
    let reach = |box_: f64, out: u32| (2.0 * (box_ / out.max(1) as f64).max(1.0)).ceil() + 1.0;
    let (rx, ry) = (reach(c.w, aug.out.1), reach(c.h, aug.out.0));
    let (mw, mh) = (8 * p.hs, 8 * p.vs);
    let x0 = ((c.x - rx).floor().max(0.0) as u32).min(p.w - 1) / mw * mw;
    let y0 = ((c.y - ry).floor().max(0.0) as u32).min(p.h - 1) / mh * mh;
    let x1 = ((c.x + c.w + rx).ceil() as u32).clamp(x0 + 1, p.w);
    let y1 = ((c.y + c.h + ry).ceil() as u32).clamp(y0 + 1, p.h);
    let (w, h) = (x1 - x0, y1 - y0);
    let (cw, ch) = if p.gray {
        (1, 1)
    } else {
        (w.div_ceil(p.hs), h.div_ceil(p.vs))
    };
    let region = Planes { w, h, cw, ch, ..*p };
    let crop = [
        (c.x - x0 as f64) as f32,
        (c.y - y0 as f64) as f32,
        c.w as f32,
        c.h as f32,
    ];
    Some((region, [x0, y0, w, h], (crop, flip)))
}

/// PNG or FBZC (lossless sources such as optical-flow frames): decoded whole into the staging region; the
/// crop (a given box or a random resized crop) is applied by the GPU kernel (which samples the edge
/// for boxes past the image). No region decode or DCT scaling exists for PNG.
fn decode_png(
    b: &Batch,
    png: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<CropDesc> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let (w, h) = forebay_codec::image::lossless_size(png, aug.format).ok()?;
    let bytes = (w * h * 3) as usize;
    let mut res = reserve(b, bytes)?;
    let out = res.buf(b, bytes);
    if aug.format == forebay_codec::image::Format::Auto && forebay_codec::image::avif::is_avif(png)
    {
        forebay_codec::libav::decode_avif_rgb(png, out).ok()?;
    } else {
        SCRATCH
            .with(|s| {
                forebay_codec::image::lossless_decode_rgb(png, aug.format, out, &mut s.borrow_mut())
            })
            .ok()?;
    }
    let off = res.done(b);
    Some(lossless_desc(w, h, off as u64, position, fixed, aug))
}

/// The crop of a whole decoded lossless image (w x h at staging `offset`): the given box, or a random
/// resized crop (+ flip) from the item's draws.
fn lossless_desc(
    w: u32,
    h: u32,
    offset: u64,
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> CropDesc {
    let (r, flags) = match fixed {
        Some(r) => (r, 0),
        None => {
            let (c, flags) = item_crop(&aug, w, h, position);
            ([c.x as f32, c.y as f32, c.w as f32, c.h as f32], flags)
        }
    };
    CropDesc {
        offset,
        width: w as i32,
        height: h as i32,
        x: r[0],
        y: r[1],
        w: r[2],
        h: r[3],
        flip: flags,
    }
}

forebay_core::multiversion!(
    /// Packed RGB `px` (rows of `stride` pixels) into planar `out` (R, G then B planes of `w` x `h`), mirrored when
    /// `flip`.
    pub(crate) fn to_planar[](px: &[u8], stride: usize, out: &mut [u8], size: (usize, usize), flip: bool)
        => to_planar_rows);

/// Row slices and zipped iterators: with AVX2's byte shuffles the loop vectorises, about 20 times faster.
#[inline(always)]
fn to_planar_rows(px: &[u8], stride: usize, out: &mut [u8], (w, h): (usize, usize), flip: bool) {
    let (r, rest) = out.split_at_mut(w * h);
    let (g, b) = rest.split_at_mut(w * h);
    for y in 0..h {
        let src = px[y * stride * 3..(y * stride + w) * 3].as_chunks::<3>().0;
        let dst = r[y * w..(y + 1) * w]
            .iter_mut()
            .zip(&mut g[y * w..(y + 1) * w])
            .zip(&mut b[y * w..(y + 1) * w]);
        if flip {
            for (((r, g), b), p) in dst.zip(src.iter().rev()) {
                (*r, *g, *b) = (p[0], p[1], p[2]);
            }
        } else {
            for (((r, g), b), p) in dst.zip(src) {
                (*r, *g, *b) = (p[0], p[1], p[2]);
            }
        }
    }
}

/// Grow `v` to at least `n` bytes, never shrinking it, so a buffer reused from item to item is zeroed
/// once as it grows, not again for every item after a smaller one.
fn grow(v: &mut Vec<u8>, n: usize) {
    if v.len() < n {
        v.resize(n, 0);
    }
}

struct CpuResize {
    scratch: Vec<u8>,
    /// Lossless decoders' own scratch (PNG rows, FBZC chunks).
    lossless: Vec<u8>,
    rs: fast_image_resize::Resizer,
    /// Per output: its resized image.
    dst: Vec<fast_image_resize::images::Image<'static>>,
    /// The source rows used, resized along x (packed).
    mid: Vec<u8>,
    /// Every resize but the bilinear and bicubic ones of 8-bit RGB inside the image.
    exact: Resampler,
}

/// Decode an item and lay it out at its slot: resized, flipped, planar. The box is the item's crop
/// draw (`fixed`: a clip's box). A box reaching past the image is black there where the crop mode
/// pads (letterbox bars, detection canvases: edge pixels weighted by the share of them inside the
/// image), and repeats the image's edge pixels otherwise (clip boxes past the frame), as the GPU
/// kernel does.
#[allow(clippy::too_many_arguments)]
fn decode_one_cpu(
    dec: &mut Decoder,
    cr: &mut CpuResize,
    b: &Batch,
    slot: usize,
    jpeg: &[u8],
    position: u64,
    fixed: Option<[f32; 4]>,
    aug: Aug,
) -> Option<()> {
    let rect = |r: [f32; 4]| forebay_codec::image::Rect {
        x: r[0] as f64,
        y: r[1] as f64,
        w: r[2] as f64,
        h: r[3] as f64,
    };
    // (decoded width, height, bytes, the box in them, flags): lossless images (PNG, AVIF, FBZC)
    // whole, as the GPU path decodes them (decode_png); JPEG cropped (to the box's part inside the
    // image) and DCT-scaled.
    let (dw, dh, n, crop, flags) = if forebay_codec::image::is_lossless(jpeg, aug.format) {
        let (w, h) = forebay_codec::image::lossless_size(jpeg, aug.format).ok()?;
        let (crop, flags) = match fixed {
            Some(r) => (rect(r), 0),
            None => item_crop(&aug, w, h, position),
        };
        let n = (w * h * 3) as usize;
        grow(&mut cr.scratch, n); // (grown, never shrunk: zeroed once, not per item)
        if aug.format == forebay_codec::image::Format::Auto
            && forebay_codec::image::avif::is_avif(jpeg)
        {
            forebay_codec::libav::decode_avif_rgb(jpeg, &mut cr.scratch[..n]).ok()?;
        } else {
            forebay_codec::image::lossless_decode_rgb(
                jpeg,
                aug.format,
                &mut cr.scratch[..n],
                &mut cr.lossless,
            )
            .ok()?;
        }
        (w, h, n, crop, flags)
    } else {
        let hd = dec.header(jpeg).ok()?;
        let (crop, flags) = match fixed {
            Some(r) => (rect(r), 0),
            None => item_crop(&aug, hd.width, hd.height, position),
        };
        // A clip's box: its part inside the image is decoded (as decode_one does); a crop draw
        // (letterbox, canvas boxes past the image) plans its DCT scale for the whole box, as
        // decode_one does (the decoded region is clamped to the image either way).
        let (wf, hf) = (hd.width as f64, hd.height as f64);
        let within = fixed.is_none()
            || (crop.x >= 0.0
                && crop.y >= 0.0
                && crop.x + crop.w <= wf
                && crop.y + crop.h <= hf
                && crop.w >= 1.0
                && crop.h >= 1.0);
        let inner = if within {
            crop
        } else {
            let x0 = crop.x.clamp(0.0, wf - 1.0);
            let y0 = crop.y.clamp(0.0, hf - 1.0);
            forebay_codec::image::Rect {
                x: x0,
                y: y0,
                w: (crop.x + crop.w).clamp(x0 + 1.0, wf) - x0,
                h: (crop.y + crop.h).clamp(y0 + 1.0, hf) - y0,
            }
        };
        let plan = CropPlan::for_output(
            hd,
            inner,
            (crop.w, crop.h),
            (aug.out.1, aug.out.0),
            aug.dct,
            aug.interp,
        );
        let plan = plan_for(plan, aug.px);
        grow(&mut cr.scratch, plan.bytes());
        let d = dec
            .decode_into(jpeg, &plan, &mut cr.scratch[..plan.bytes()])
            .ok()?;
        // The whole box in decoded-region pixels (= d.crop when it lies inside the image).
        let (sx, sy) = (d.crop.w / inner.w, d.crop.h / inner.h);
        let full = forebay_codec::image::Rect {
            x: d.crop.x + (crop.x - inner.x) * sx,
            y: d.crop.y + (crop.y - inner.y) * sy,
            w: crop.w * sx,
            h: crop.h * sy,
        };
        let full = if within { d.crop } else { full };
        (d.width, d.height, plan.bytes(), full, flags)
    };
    resize_cpu(cr, b, 0, slot, (dw, dh, n), (crop, flags), aug)
}

/// Resize the box `crop` of `cr`'s scratch, which holds `n` bytes of 8-bit pixels (`dw` x `dh`), into output `k`'s slot
/// `slot`: flipped, planar.
fn resize_cpu(
    cr: &mut CpuResize,
    b: &Batch,
    k: usize,
    slot: usize,
    (dw, dh, n): (u32, u32, usize),
    (crop, flags): (forebay_codec::image::Rect, i32),
    aug: Aug,
) -> Option<()> {
    use fast_image_resize::images::{Image, ImageRef};
    use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions};
    let (flip, pad) = (flags & 1 != 0, flags & 2 != 0);
    let (h, w) = (aug.out.0 as usize, aug.out.1 as usize);
    let (channels, kind) = (aug.px.channels as usize, pixel_type(aug.px));
    let item = channels * h * w;
    // SAFETY: slot `slot` owns [cpu_out + slot * item, + item) of the staging region (sized
    // for the batch in CPU mode); no other item writes there.
    let out = unsafe {
        std::slice::from_raw_parts_mut(b.staging.as_ptr().add(aug.cpu_out + slot * item), item)
    };
    let inside = crop.x >= 0.0
        && crop.y >= 0.0
        && crop.x + crop.w <= dw as f64
        && crop.y + crop.h <= dh as f64;
    let fir = match aug.interp {
        Interp::Bilinear => Some((FilterType::Bilinear, 1.0)),
        Interp::Bicubic => Some((FilterType::CatmullRom, 2.0)), // (Keys a = -0.5: PIL's bicubic)
        Interp::Lanczos => Some((FilterType::Lanczos3, 3.0)),
        Interp::Area | Interp::Nearest => None,
    };
    if let (Some((filter, support)), true) = (fir, inside) {
        // 8-bit convolutions: the fastest. As PIL and the GPU kernel do, the rows first (of the source rows the
        // columns' taps reach), then the columns: an 8-bit result between them makes the order show.
        let reach = support * (crop.h / h as f64).max(1.0) + 1.0;
        let y0 = (crop.y - reach).floor().max(0.0);
        let y1 = (crop.y + crop.h + reach).ceil().min(dh as f64);
        let mut mid = std::mem::take(&mut cr.mid);
        mid.resize(w * (y1 - y0) as usize * channels, 0);
        let mut mid = Image::from_vec_u8(w as u32, (y1 - y0) as u32, mid, kind).ok()?;
        let src = ImageRef::new(dw, dh, &cr.scratch[..n], kind).ok()?;
        let opt = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
        let rows = opt.crop(crop.x, y0, crop.w, y1 - y0);
        // (the shift by y0 rounds: a box that ends on the image's last row must not end past it)
        let top = crop.y - y0;
        let columns = opt.crop(0.0, top, w as f64, crop.h.min(y1 - y0 - top));
        let ok = cr.rs.resize(&src, &mut mid, &rows).is_ok()
            && cr.rs.resize(&mid, &mut cr.dst[k], &columns).is_ok();
        cr.mid = mid.into_vec();
        if channels == 1 {
            out.copy_from_slice(&cr.dst[k].buffer()[..item]);
            if flip {
                out.chunks_exact_mut(w).for_each(<[u8]>::reverse);
            }
        } else {
            to_planar(cr.dst[k].buffer(), w, out, (w, h), flip);
        }
        return ok.then_some(());
    }
    cr.exact.run(
        &cr.scratch[..n],
        (dw as usize, dh as usize),
        aug.px,
        crop,
        aug.interp,
        (pad, flip),
        (h, w),
        Layout::Planar,
        out,
    );
    Some(())
}

/// Where an image decoded for several outputs lies: its pixel (x, y) is pixel (s x + ox, s y + oy) of the decode, which
/// is `width` x `height` at `offset`.
#[derive(Clone, Copy)]
struct Placed {
    offset: usize,
    width: u32,
    height: u32,
    image: (u32, u32),
    s: f64,
    ox: f64,
    oy: f64,
}

impl Placed {
    fn whole(offset: usize, image: (u32, u32)) -> Self {
        Placed {
            offset,
            width: image.0,
            height: image.1,
            image,
            s: 1.0,
            ox: 0.0,
            oy: 0.0,
        }
    }

    /// `aug`'s crop of the image in decoded pixels, and its flags ([`item_crop`]).
    fn crop(&self, aug: &Aug, draw: u64) -> (forebay_codec::image::Rect, i32) {
        let (c, flags) = item_crop(aug, self.image.0, self.image.1, draw);
        let r = forebay_codec::image::Rect {
            x: c.x * self.s + self.ox,
            y: c.y * self.s + self.oy,
            w: c.w * self.s,
            h: c.h * self.s,
        };
        (r, flags)
    }

    fn desc(&self, aug: &Aug, draw: u64) -> CropDesc {
        let (c, flip) = self.crop(aug, draw);
        CropDesc {
            offset: self.offset as u64,
            width: self.width as i32,
            height: self.height as i32,
            x: c.x as f32,
            y: c.y as f32,
            w: c.w as f32,
            h: c.h as f32,
            flip,
        }
    }
}

/// How `img` is decoded for all of `augs`' outputs at once: a JPEG as [`decode_one`] does, but the region that holds
/// every output's crop, and every other image whole. Returns the decode's plan (None: whole) and its size in bytes.
fn shared_plan(
    dec: &mut Decoder,
    img: &[u8],
    draw: u64,
    augs: &[Aug],
) -> Option<(Placed, Option<CropPlan>, usize)> {
    let px = augs[0].px;
    let whole = |(w, h): (u32, u32), bytes: usize| {
        let n = w as usize * h as usize * bytes;
        Some((Placed::whole(0, (w, h)), None, n))
    };
    if px != Pixels::RGB8 && !grey_jpeg(img, px) {
        return whole(px_size(img)?, px.bytes());
    }
    if forebay_codec::image::is_lossless(img, augs[0].format) {
        return whole(
            forebay_codec::image::lossless_size(img, augs[0].format).ok()?,
            3,
        );
    }
    let hd = dec.header(img).ok()?;
    let cuts: Vec<_> = augs
        .iter()
        .map(|a| forebay_codec::image::Cut {
            crop: item_crop(a, hd.width, hd.height, draw).0,
            out: (a.out.1, a.out.0),
            scale: a.dct,
            filter: a.interp,
        })
        .collect();
    let plan = plan_for(CropPlan::for_outputs(hd, &cuts), px);
    let at = Placed {
        offset: 0,
        width: plan.width,
        height: plan.height,
        image: (hd.width, hd.height),
        s: plan.eighths as f64 / 8.0,
        ox: -plan.x as f64,
        oy: -plan.y as f64,
    };
    Some((at, Some(plan), plan.bytes()))
}

/// Decode `img` into `out` as [`shared_plan`] planned.
fn shared_decode(
    dec: &mut Decoder,
    native: &mut Option<Decoder>,
    lossless: &mut Vec<u8>,
    img: &[u8],
    (at, plan): (&Placed, Option<&CropPlan>),
    aug: &Aug,
    out: &mut [u8],
) -> Option<()> {
    if let Some(plan) = plan {
        dec.decode_into(img, plan, out).ok()?;
    } else if aug.px != Pixels::RGB8 {
        px_decode(img, aug.px, at.width, at.height, out, native)?;
    } else if aug.format == forebay_codec::image::Format::Auto
        && forebay_codec::image::avif::is_avif(img)
    {
        forebay_codec::libav::decode_avif_rgb(img, out).ok()?;
    } else {
        forebay_codec::image::lossless_decode_rgb(img, aug.format, out, lossless).ok()?;
    }
    Some(())
}

/// Decode an item once for all of `augs`' outputs, resized on the GPU: the decode in staging, and each output's crop.
fn decode_shared(
    dec: &mut Decoder,
    native: &mut Option<Decoder>,
    lossless: &mut Vec<u8>,
    job: &Job,
    img: &[u8],
    augs: &[Aug],
) -> Option<Placed> {
    let b = &job.batch;
    let (mut at, plan, n) = shared_plan(dec, img, job.draw, augs)?;
    // (image_crop_resize_px reads 16-byte aligned images)
    let held = if augs[0].px == Pixels::RGB8 {
        n
    } else {
        n.next_multiple_of(16)
    };
    let mut res = reserve(b, held)?;
    let out = &mut res.buf(b, held)[..n];
    shared_decode(
        dec,
        native,
        lossless,
        img,
        (&at, plan.as_ref()),
        &augs[0],
        out,
    )?;
    at.offset = res.done(b);
    Some(at)
}

/// Decode an item once for all of `augs`' outputs, each resized into its slot on the CPU.
fn decode_shared_cpu(
    dec: &mut Decoder,
    native: &mut Option<Decoder>,
    cr: &mut CpuResize,
    job: &Job,
    img: &[u8],
    augs: &[Aug],
) -> Option<()> {
    let b = &job.batch;
    let (at, plan, n) = shared_plan(dec, img, job.draw, augs)?;
    grow(&mut cr.scratch, n);
    shared_decode(
        dec,
        native,
        &mut cr.lossless,
        img,
        (&at, plan.as_ref()),
        &augs[0],
        &mut cr.scratch[..n],
    )?;
    let bytes = plan.is_some() || augs[0].px == Pixels::RGB8;
    for (k, aug) in augs.iter().enumerate() {
        let (crop, flags) = at.crop(aug, job.draw);
        if bytes {
            resize_cpu(
                cr,
                b,
                k,
                job.slot,
                (at.width, at.height, n),
                (crop, flags),
                *aug,
            )?;
            continue;
        }
        let item = aug.slot_bytes();
        // SAFETY: slot `job.slot` owns [cpu_out + slot * item, + item) of the staging region (sized for the slots of
        // every output).
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                b.staging.as_ptr().add(aug.cpu_out + job.slot * item),
                item,
            )
        };
        cr.exact.run(
            &cr.scratch[..n],
            (at.width as usize, at.height as usize),
            aug.px,
            crop,
            aug.interp,
            (flags & 2 != 0, flags & 1 != 0),
            (aug.out.0 as usize, aug.out.1 as usize),
            Layout::Planar,
            out,
        );
    }
    Some(())
}

/// A decode thread. `augs`: the lane's outputs, all cut from one decode of each image.
fn decode_worker(
    jobs: Arc<Mutex<Receiver<Job>>>,
    done: SyncSender<Arc<Batch>>,
    augs: Arc<[Aug]>,
    extra: Option<Extra>,
    stats: Arc<ImageStats>,
    gpu_jpeg: Option<GpuLibs>,
    chunk: usize,
) {
    let mut gj = gpu_jpeg.map(|l| GpuJpeg {
        ctx: l.ctx,
        lib: l.nvjpeg,
        j2k_lib: l.nvjpeg2k,
        tiff_lib: l.nvtiff,
        stream: None,
        dec: None,
        j2k: None,
        tiff: None,
        planes: None,
        outs: Vec::new(),
        evs: Vec::new(),
        gpu_huffman_px: l.gpu_huffman_px,
        gpu: None,
    });
    let Ok(mut dec) = Decoder::new() else { return };
    let aug = augs[0];
    let shared = augs.len() > 1;
    let mut cr = CpuResize {
        scratch: Vec::new(),
        lossless: Vec::new(),
        rs: fast_image_resize::Resizer::new(),
        dst: augs.iter().map(|a| cpu_dst(a.out, a.px)).collect(),
        mid: Vec::new(),
        exact: Resampler::default(),
    };
    // Layouts other than 8-bit RGB: their JPEG decoder (forebay_codec::image::native).
    let mut native: Option<Decoder> = None;
    // Jobs pulled but not yet decoded: one lock per pull of up to `chunk` jobs (tuning.decode_chunk).
    let mut pulled: std::collections::VecDeque<Job> =
        std::collections::VecDeque::with_capacity(chunk);
    loop {
        if pulled.is_empty() {
            let rx = jobs.lock().unwrap();
            match rx.recv() {
                Ok(j) => pulled.push_back(j),
                Err(_) => return,
            }
            while pulled.len() < chunk {
                match rx.try_recv() {
                    Ok(j) => pulled.push_back(j),
                    Err(_) => break,
                }
            }
        }
        let job = pulled.pop_front().expect("pulled holds a job");
        let b = &job.batch;
        // This batch's output shape (variable-size batches).
        let aug = Aug { out: b.out, ..aug };
        if aug.cpu_resize && (cr.dst[0].width(), cr.dst[0].height()) != (b.out.1, b.out.0) {
            cr.dst[0] = cpu_dst(b.out, aug.px);
        }
        let t0 = std::time::Instant::now();
        let _item = forebay_core::trace::span(c"image.item").arg("step", b.step);
        begin_item(&job, aug, &extra, &stats);
        if job.crop.is_none()
            && let Some(j) = job.jpeg.as_ref()
            && let Ok((w, h)) = forebay_codec::image::image_size(j, aug.format)
        {
            // (the size this item's crop is drawn from, for the batch's reported crops)
            b.sizes[job.slot].store((w as u64) << 32 | h as u64, Relaxed);
        }
        if aug.cpu_resize {
            let ok = decoded(&job, |j| {
                if shared {
                    return decode_shared_cpu(&mut dec, &mut native, &mut cr, &job, j, &augs);
                }
                if aug.px != Pixels::RGB8 && !grey_jpeg(j, aug.px) {
                    let (n, cr) = (&mut native, &mut cr);
                    return decode_px_cpu(n, cr, b, job.slot, j, job.draw, job.crop, aug);
                }
                decode_one_cpu(&mut dec, &mut cr, b, job.slot, j, job.draw, job.crop, aug)
            });
            if ok.is_none() {
                record_undecodable(&job, aug);
                b.failed.lock().unwrap()[job.slot] = true;
                b.fails.fetch_add(1, Relaxed);
                for a in std::iter::once(&aug).chain(&augs[1..]) {
                    let n = a.slot_bytes();
                    // SAFETY: as in resize_cpu: this slot's planes belong to this item alone.
                    unsafe {
                        std::ptr::write_bytes(
                            b.staging.as_ptr().add(a.cpu_out + job.slot * n),
                            0,
                            n,
                        )
                    };
                }
            }
        } else if shared {
            let at = decoded(&job, |j| {
                let _s =
                    forebay_core::trace::span(c"image.decode.shared").arg("bytes", j.len() as u64);
                decode_shared(&mut dec, &mut native, &mut cr.lossless, &job, j, &augs)
            });
            if let Some(at) = &at {
                let k = b.rows.len();
                let mut descs = b.descs.lock().unwrap();
                for (o, a) in augs.iter().enumerate().skip(1) {
                    descs[o * k + job.slot] = at.desc(a, job.draw);
                }
            }
            record_desc(&job, at.map(|at| at.desc(&aug, job.draw)), aug);
        } else if aug.px != Pixels::RGB8 {
            let d = decoded(&job, |j| {
                if let Some(d) = gj
                    .as_mut()
                    .and_then(|g| decode_gpu_whole(g, b, &job, j, aug))
                {
                    stats.gpu_jpeg.fetch_add(1, Relaxed);
                    return Some(d);
                }
                if grey_jpeg(j, aug.px) {
                    let _s = forebay_core::trace::span(c"image.decode.jpeg")
                        .arg("bytes", j.len() as u64);
                    return decode_one(&mut dec, b, j, job.draw, job.crop, aug);
                }
                let _s =
                    forebay_core::trace::span(c"image.decode.native").arg("bytes", j.len() as u64);
                decode_px(&mut native, b, j, job.draw, job.crop, aug)
            });
            record_desc(&job, d, aug);
        } else {
            let d = decoded(&job, |j| {
                let name = if aug.format == forebay_codec::image::Format::Fbzc {
                    c"image.decode.fbzc"
                } else if forebay_codec::image::is_png(j) {
                    c"image.decode.png"
                } else if forebay_codec::image::avif::is_avif(j) {
                    c"image.decode.avif"
                } else {
                    c"image.decode.jpeg"
                };
                let _s = forebay_core::trace::span(name).arg("bytes", j.len() as u64);
                if aug.gpu && aug.format == forebay_codec::image::Format::Fbzc {
                    return stage_frame(b, job.slot, j, job.draw, job.crop, aug);
                }
                if aug.format == forebay_codec::image::Format::Auto
                    && let Some(d) = gj
                        .as_mut()
                        .and_then(|g| decode_gpu_whole(g, b, &job, j, aug))
                {
                    stats.gpu_jpeg.fetch_add(1, Relaxed);
                    return Some(d);
                }
                if let Some(g) = gj.as_mut()
                    && !forebay_codec::image::is_lossless(j, aug.format)
                {
                    let _g = forebay_core::trace::span(c"image.decode.nvjpeg");
                    if let Some(d) = decode_gpu_jpeg(g, b, job.slot, j, job.draw, job.crop, aug) {
                        stats.gpu_jpeg.fetch_add(1, Relaxed);
                        return Some(d);
                    }
                }
                decode_one(&mut dec, b, j, job.draw, job.crop, aug)
            });
            record_desc(&job, d, aug);
        }
        if !end_item(job, t0, &stats, &done) {
            return;
        }
    }
}

/// How long a batched worker waits for more jobs before decoding a short chunk.
const HW_GAP: std::time::Duration = std::time::Duration::from_millis(1);

/// Batched nvJPEG decoding (JpegDecode::Hardware): chunks of up to `batch` jobs from the batched workers'
/// queue (the share of items JobRouter sends there). What the backend cannot decode (progressive, 4:1:0 /
/// 4:1:1, 12-bit, lossless, a failed batch) is decoded on this worker's CPU decoder (region + DCT-scaled,
/// as the CPU threads would: deterministic, it depends only on the image).
#[allow(clippy::too_many_arguments)]
fn hw_decode_worker(
    jobs: Arc<Mutex<Receiver<Job>>>,
    done: SyncSender<Arc<Batch>>,
    aug: Aug,
    extra: Option<Extra>,
    stats: Arc<ImageStats>,
    ctx: Arc<CudaContext>,
    lib: Arc<forebay_gpu::nvjpeg::Nvjpeg>,
    batch: usize,
) {
    if ctx.bind_to_thread().is_err() {
        return;
    }
    let (Ok(stream), Ok(mut bd), Ok(kernel), Ok(mut dec)) = (
        ctx.new_stream(),
        forebay_gpu::nvjpeg::BatchDecoder::new(lib),
        forebay_gpu::triton::load(&ctx, "jpeg_ycc_to_rgb_batch"),
        Decoder::new(),
    ) else {
        return;
    };
    // The batched conversion's table (per image: Y, Cb, Cr, out addresses as u64, then w, h, cw, ch, hs, vs, grey as
    // i32): written to pinned memory and copied asynchronously, in two halves so a chunk never overwrites the table
    // the previous chunk's kernel may still read (each half's event is waited on before reuse).
    const ROW: usize = 64;
    let half = batch * ROW;
    let (Ok(table_h), Ok(table_d)) = (
        forebay_gpu::pinned::PinnedRegion::alloc(&ctx, 2 * half),
        // SAFETY: written by the async copies below before the kernel reads it.
        unsafe { stream.alloc::<u8>(2 * half) },
    ) else {
        return;
    };
    let table_d0 = table_d.device_ptr(&stream).0;
    let mut table_ev: [Option<CudaEvent>; 2] = [None, None];
    let mut tick = 0usize;
    // The chunk's planes (reused in the stream's order, grown to fit) and this worker's event per batch it decodes
    // for (as decode_gpu_jpeg's).
    let mut planes: Option<(DevBlock, usize)> = None;
    let mut done_evs: Vec<(std::sync::Weak<Batch>, Arc<CudaEvent>)> = Vec::new();
    let mut chunk: Vec<Job> = Vec::with_capacity(batch);
    loop {
        {
            let rx = jobs.lock().unwrap();
            match rx.recv() {
                Ok(j) => chunk.push(j),
                Err(_) => return,
            }
            // A full batch for the engine (small batches cost it most: per-call overhead, and a new batch size
            // would re-initialise the decoder), unless the queue stays quiet for HW_GAP (a step's last items).
            while chunk.len() < batch {
                match rx.recv_timeout(HW_GAP) {
                    Ok(j) => chunk.push(j),
                    Err(_) => break,
                }
            }
        }
        let t0 = std::time::Instant::now();
        let _c = forebay_core::trace::span(c"image.hw.chunk").arg("items", chunk.len() as u64);
        let prep = forebay_core::trace::span(c"image.hw.prep");
        // Which items the engine takes (header + marker check, no nvJPEG parse); the rest decode on the CPU below.
        let mut hw: Vec<(usize, Planes)> = Vec::new();
        for (i, job) in chunk.iter().enumerate() {
            begin_item(
                job,
                Aug {
                    out: job.batch.out,
                    ..aug
                },
                &extra,
                &stats,
            );
            let Some(j) = job.jpeg.as_ref() else { continue };
            if aug.format == forebay_codec::image::Format::Fbzc
                || forebay_codec::image::is_lossless(j, aug.format)
            {
                continue;
            }
            if let Ok(info) = bd.info(j)
                && forebay_gpu::nvjpeg::hw_decodable(j, &info)
                && let Some(p) = Planes::of(&info)
            {
                hw.push((i, p));
            }
        }
        let mut descs: Vec<Option<CropDesc>> = vec![None; chunk.len()];
        // One plane arena for the chunk (256-byte aligned planes), freed after its kernels.
        let sizes: Vec<(usize, usize)> = hw
            .iter()
            .map(|(_, p)| ((p.w * p.h) as usize, (p.cw * p.ch) as usize))
            .collect();
        let al = |n: usize| n.next_multiple_of(256);
        // Calls always carry `batch` images (a different count re-initialises the decoder): a short chunk is
        // padded with its first image, decoded into scratch planes at the arena's end.
        let pad = if hw.is_empty() {
            0
        } else {
            batch.saturating_sub(hw.len())
        };
        let one = sizes.first().map_or(0, |&(y, c)| al(y) + 2 * al(c));
        let total: usize = sizes.iter().map(|&(y, c)| al(y) + 2 * al(c)).sum::<usize>() + pad * one;
        // (Written by nvJPEG and read by the planes -> RGB kernels after it, on `stream`, before the next chunk's
        // decode reuses it.)
        if !hw.is_empty() && planes.as_ref().is_none_or(|(_, cap)| *cap < total) {
            let cap = total.next_power_of_two();
            planes = DevBlock::new(&stream, cap).map(|b| (b, cap)); // (the old one freed in stream order)
        }
        if let Some((arena, _)) = planes.as_ref().filter(|_| !hw.is_empty()) {
            let base = arena.ptr;
            let mut off = 0u64;
            let at: Vec<PlaneAddrs> = hw
                .iter()
                .zip(&sizes)
                .map(|((_, p), &(y, c))| {
                    let a = [
                        (base + off, p.w as usize),
                        (base + off + al(y) as u64, p.cw as usize),
                        (base + off + (al(y) + al(c)) as u64, p.cw as usize),
                    ];
                    off += (al(y) + 2 * al(c)) as u64;
                    a
                })
                .collect();
            let mut jp: Vec<&[u8]> = hw
                .iter()
                .map(|h| &chunk[h.0].jpeg.as_ref().unwrap()[..])
                .collect();
            let mut at_all = at.clone();
            for _ in 0..pad {
                let p0 = &hw[0].1;
                let (y, c) = sizes[0];
                at_all.push([
                    (base + off, p0.w as usize),
                    (base + off + al(y) as u64, p0.cw as usize),
                    (base + off + (al(y) + al(c)) as u64, p0.cw as usize),
                ]);
                off += one as u64;
                jp.push(jp[0]);
            }
            stats.hw_calls.fetch_add(1, Relaxed);
            stats.hw_padded.fetch_add(pad as u64, Relaxed);
            drop(prep);
            let ok = {
                let _d =
                    forebay_core::trace::span(c"image.decode.hw").arg("items", jp.len() as u64);
                // (exiting: no decode, the chunk goes to the CPU below)
                GpuDecodeGuard::enter().is_some_and(|_g| bd.decode(&jp, &at_all, &stream).is_ok())
            };
            if ok {
                let _cv =
                    forebay_core::trace::span(c"image.hw.convert").arg("items", hw.len() as u64);
                // One RGB buffer and one event per batch the chunk touches (usually one or two), not per image:
                // the upload makes the lane stream wait on each event, and per-image events / allocations cost
                // ~1 ms per 12 images on a sandboxed driver (gVisor).
                let mut groups: Vec<(*const Batch, Vec<usize>)> = Vec::new();
                for (h_i, (i, _)) in hw.iter().enumerate() {
                    let key = Arc::as_ptr(&chunk[*i].batch);
                    match groups.iter_mut().find(|g| g.0 == key) {
                        Some(g) => g.1.push(h_i),
                        None => groups.push((key, vec![h_i])),
                    }
                }
                // RGB buffers (one per batch) and the conversion table for the whole chunk, then one launch.
                let hh = tick % 2;
                tick += 1;
                if let Some(ev) = &table_ev[hh] {
                    let _ = ev.synchronize();
                }
                let (t64, t32) = (
                    table_h.as_ptr().wrapping_add(hh * half),
                    table_h.as_ptr().wrapping_add(hh * half + batch * 32),
                );
                let mut rows = 0usize;
                let mut max_px = 0u32;
                let mut bufs: Vec<(Arc<Batch>, DevBlock)> = Vec::new();
                for (_, members) in &groups {
                    let bytes: Vec<usize> = members
                        .iter()
                        .map(|&m| ((hw[m].1.w * hw[m].1.h * 3) as usize).next_multiple_of(256))
                        .collect();
                    // (Fully written by the conversion kernel below before the crop kernel reads it.)
                    let Some(buf) = DevBlock::new(&stream, bytes.iter().sum()) else {
                        continue;
                    };
                    let base_rgb = buf.ptr;
                    let mut off_rgb = 0u64;
                    for (&m, &nb) in members.iter().zip(&bytes) {
                        let (i, p) = (hw[m].0, &hw[m].1);
                        let job = &chunk[i];
                        let out = base_rgb + off_rgb;
                        off_rgb += nb as u64;
                        let a64 = [at[m][0].0, at[m][1].0, at[m][2].0, out];
                        let a32 = [
                            p.w as i32,
                            p.h as i32,
                            p.cw as i32,
                            p.ch as i32,
                            p.hs as i32,
                            p.vs as i32,
                            p.gray as i32,
                            0,
                        ];
                        // SAFETY: row `rows` < batch lies inside this half of the pinned table (u64 / i32 aligned:
                        // the region and the halves are 64-byte multiples); no copy reads this half (event waited above).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                a64.as_ptr().cast::<u8>(),
                                t64.add(rows * 32),
                                32,
                            );
                            std::ptr::copy_nonoverlapping(
                                a32.as_ptr().cast::<u8>(),
                                t32.add(rows * 32),
                                32,
                            );
                        }
                        rows += 1;
                        max_px = max_px.max(p.w * p.h);
                        let au = Aug {
                            out: job.batch.out,
                            ..aug
                        };
                        mark_gpu_slot(&job.batch, job.slot);
                        descs[i] = Some(lossless_desc(p.w, p.h, out, job.draw, job.crop, au));
                    }
                    bufs.push((chunk[hw[members[0]].0].batch.clone(), buf));
                }
                let dev = table_d0 + (hh * half) as u64;
                let launched = rows > 0 && {
                    use forebay_gpu::triton::Arg::Ptr;
                    // SAFETY: both halves of the table (t64 rows, then t32 rows at batch * 32) are copied in one
                    // stream-ordered transfer from pinned memory before the kernel; the kernel reads `rows` rows.
                    let copied = unsafe {
                        cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                            dev,
                            table_h.as_ptr().wrapping_add(hh * half).cast(),
                            half,
                            stream.cu_stream(),
                        )
                    } == cudarc::driver::sys::CUresult::CUDA_SUCCESS;
                    let grid = (rows as u32, max_px.div_ceil(kernel.meta.block.max(1)), 1);
                    // SAFETY: forebay.kernels.jpeg.jpeg_ycc_to_rgb_batch(t64, t32): `rows` rows, each image's planes
                    // and its w x h x 3 output inside the buffers above.
                    copied
                        && unsafe {
                            kernel.launch_raw(
                                stream.cu_stream(),
                                grid,
                                &[Ptr(dev), Ptr(dev + (batch * 32) as u64)],
                            )
                        }
                        .is_ok()
                };
                let recorded = match &table_ev[hh] {
                    Some(ev) => ev.record(&stream).is_ok(),
                    None => false,
                };
                if !recorded {
                    table_ev[hh] = ctx
                        .new_event(Some(
                            cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                        ))
                        .ok()
                        .and_then(|ev| ev.record(&stream).ok().map(|_| ev));
                }
                if launched {
                    stats.hw_jpeg.fetch_add(rows as u64, Relaxed);
                    for (b0, buf) in bufs {
                        match batch_done(&mut done_evs, &b0, &stream) {
                            Some(()) => b0.jpeg_blocks.lock().unwrap().push(buf),
                            None => {
                                for (i, _) in &hw {
                                    if Arc::ptr_eq(&chunk[*i].batch, &b0) {
                                        descs[*i] = None; // (decoded on the CPU below)
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (i, _) in &hw {
                        descs[*i] = None;
                    }
                }
            }
        }
        let _fin = forebay_core::trace::span(c"image.hw.finish");
        for (i, job) in chunk.drain(..).enumerate() {
            let d = descs[i].take().or_else(|| {
                let a = Aug {
                    out: job.batch.out,
                    ..aug
                };
                decoded(&job, |j| {
                    let _s = forebay_core::trace::span(c"image.decode.jpeg")
                        .arg("bytes", j.len() as u64);
                    if aug.gpu && aug.format == forebay_codec::image::Format::Fbzc {
                        return stage_frame(&job.batch, job.slot, j, job.draw, job.crop, a);
                    }
                    decode_one(&mut dec, &job.batch, j, job.draw, job.crop, a)
                })
            });
            record_desc(&job, d, aug);
            // (the chunk's time is counted once, as hw_ns)
            if !end_item(job, std::time::Instant::now(), &stats, &done) {
                return;
            }
        }
        stats
            .hw_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// An item's counters and its clip extra (decoded or staged): what every decode worker does first.
fn begin_item(job: &Job, aug: Aug, extra: &Option<Extra>, stats: &ImageStats) {
    let b = &job.batch;
    if let Some(j) = &job.jpeg {
        stats.images.fetch_add(1, Relaxed);
        stats.bytes.fetch_add(j.len() as u64, Relaxed);
        if aug.format == forebay_codec::image::Format::Fbzc {
            stats.fbzc.fetch_add(1, Relaxed);
        } else if forebay_codec::image::is_png(j) {
            stats.png.fetch_add(1, Relaxed);
        } else {
            stats.jpeg.fetch_add(1, Relaxed);
        }
    }
    if let Some((_, buf)) = &job.extra {
        stats.extra_bytes.fetch_add(buf.len() as u64, Relaxed);
    }
    if let (Some((clip, buf)), Some(x)) = (&job.extra, &extra)
        && aug.cpu_resize
    {
        // CPU resize: the clip's row of the [B, bytes] block after the images (zeros if it fails).
        let _s = forebay_core::trace::span(c"image.extra").arg("bytes", buf.len() as u64);
        let off = aug.cpu_extra + clip * x.bytes;
        // SAFETY: [off, off + bytes) is clip `clip`'s row of the extras block, inside the region
        // (sized for it in CPU mode); only this clip's first frame writes it.
        let row = unsafe { std::slice::from_raw_parts_mut(b.staging.as_ptr().add(off), x.bytes) };
        if decode_extra(x.codec, buf, row).is_some() {
            b.extra_offs.lock().unwrap()[*clip] = Some(off);
        } else {
            row.fill(0);
        }
    } else if let (Some((clip, buf)), Some(x)) = (&job.extra, &extra)
        && x.codec == ExtraCodec::Fbzc
        && aug.gpu
    {
        let _s = forebay_core::trace::span(c"image.extra.stage").arg("bytes", buf.len() as u64);
        b.gpu_extras.lock().unwrap()[*clip] =
            stage_blob(b, buf).filter(|st| st.header.total == x.bytes);
    } else if let (Some((clip, buf)), Some(x)) = (&job.extra, &extra)
        && let Some(mut res) = reserve(b, x.bytes)
    {
        let _s = forebay_core::trace::span(c"image.extra").arg("bytes", buf.len() as u64);
        if decode_extra(x.codec, buf, res.buf(b, x.bytes)).is_some() {
            let off = res.done(b);
            b.extra_offs.lock().unwrap()[*clip] = Some(off);
        }
    }
}

/// An item's decode result on the GPU-resize path: its descriptor (and the decoded-pool copy it fills),
/// or a failure (zero image).
fn record_desc(job: &Job, d: Option<CropDesc>, aug: Aug) {
    let b = &job.batch;
    let fill = match b.pool_roles.get(job.slot) {
        Some(Some(forebay_runtime::decoded_pool::Role::Fill(off, bytes, e))) => {
            Some((*off, *bytes, e))
        }
        _ => None,
    };
    match d {
        Some(d) => {
            if let Some((off, bytes, e)) = fill {
                // Its later uses are cut from the pool: copy it there after the upload.
                if (d.width * d.height * 3) as usize == bytes {
                    let on_gpu = |v: &Mutex<Vec<bool>>| {
                        v.lock().unwrap().get(job.slot).copied().unwrap_or(false)
                    };
                    let staged = b
                        .gpu_frames
                        .lock()
                        .unwrap()
                        .get(job.slot)
                        .is_some_and(Option::is_some);
                    let src = if on_gpu(&b.jpeg_slots) {
                        PoolSrc::Device
                    } else if staged {
                        PoolSrc::Region
                    } else {
                        PoolSrc::Staging
                    };
                    b.pool_copies
                        .lock()
                        .unwrap()
                        .push((job.slot, d.offset, src, off, bytes));
                } else {
                    e.failed.store(true, Relaxed);
                }
            }
            b.descs.lock().unwrap()[job.slot] = d
        }
        None => {
            if let Some((_, _, e)) = fill {
                e.failed.store(true, Relaxed);
            }
            record_undecodable(job, aug);
            b.fails.fetch_add(1, Relaxed);
        }
    }
}

/// An item is done: its read buffer dropped, its time counted, and the batch handed on when it was
/// the last. false: the lane is closing.
fn end_item(
    job: Job,
    t0: std::time::Instant,
    stats: &ImageStats,
    done: &SyncSender<Arc<Batch>>,
) -> bool {
    let b = &job.batch;
    drop(job.jpeg);
    stats
        .decode_ns
        .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    if b.left.fetch_sub(1, Relaxed) == 1 {
        // Every read buffer of the batch has been decoded and dropped: return its bytes.
        b.budget.lock().unwrap().clear();
        if done.send(job.batch.clone()).is_err() {
            return false;
        }
    }
    true
}

/// A zero image: a 1x1 crop of the staging buffer's first byte would leak another item's pixels, so
/// failed slots point at a reserved zero pixel at offset 0.
fn zero_desc() -> CropDesc {
    CropDesc {
        offset: 0,
        width: 1,
        height: 1,
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
        flip: 0,
    }
}

pub struct ImageLane {
    cfg: ImageConfig,
    /// The items' crop / flip draws (item_crops replays them).
    aug: Aug,
    /// The outputs: `aug`, then the further ones.
    augs: Arc<[Aug]>,
    /// The lane's CUDA state (None on Device::Cpu: no context is ever created).
    cuda: Option<LaneCuda>,
    stats: Arc<ImageStats>,
    rt: tokio::runtime::Runtime,
    io: tokio::task::JoinHandle<()>,
    sched: Scheduler,
    /// Window plans in clip mode: the scheduler of the window reads (a range cache under `sched`).
    window_sched: Option<Scheduler>,
    done_rx: Receiver<Arc<Batch>>,
    /// Staging regions back to the IO stage (after their upload; on the CPU from the HostTensor).
    free: HostFree,
    /// The consumer in next_batch (the output buffers grow when it holds them all).
    waiting: Waiting,
    pending: BTreeMap<u64, Arc<Batch>>,
    next: u64,
    /// Set by the IO stage when reading cannot succeed (every read of a batch failed, or a long run
    /// of failures with no success): next_batch reports it instead of delivering zero-filled batches.
    fatal: Arc<Mutex<Option<String>>>,
    /// Steps the IO stage has fully handed to the decode threads (for the long-wait diagnostic).
    dispatched: Arc<AtomicU64>,
    n: u64,
    /// What the plan reads, without reading.
    planner: ImagePlanner,
    /// Shared with whoever may close the lane (see [`Stop`]).
    stop: Stop,
    /// `finish` has run.
    finished: bool,
    /// The run of the feed it started with ([`forebay_source::Feed::generation`]): its joined parts' keys.
    generation: u64,
}

/// An image source ready to start: options checked, the dataset opened, the plan made.
pub struct PreparedImage {
    cfg: ImageConfig,
    rt: tokio::runtime::Runtime,
    transport: Arc<dyn Transport>,
    /// A manifest source's dataset (its cache's key).
    dataset: Option<Dataset>,
    objects: Arc<Vec<Arc<str>>>,
    idx: Arc<Items>,
    xlocs: Option<XLocs>,
    clips: Option<Arc<ImageClips>>,
    plan: Arc<Plan<PerSample>>,
    planner: ImagePlanner,
}

/// An image lane's CUDA state: context, lane stream, the crop kernel, output pools, device staging
/// and the GPU decode paths' buffers.
struct LaneCuda {
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    kernel: forebay_gpu::triton::Kernel,
    pool: BufferPool,
    /// Each further output's.
    more_pools: Vec<BufferPool>,
    dstage: CudaSlice<u8>,
    /// GPU decoded pool (cfg.gpu_pool_bytes): whole decoded images, cut by the kernel.
    dpool: Option<CudaSlice<u8>>,
    /// Device buffers for clip extras ([B, bytes]).
    extra_pool: Option<BufferPool>,
    /// GPU decompression of FBZC frames and extras (cfg.gpu_decompress).
    gpu: Option<GpuDecode>,
    /// Uploads in flight: their completion event, staging region, and the (offset, count) of the
    /// nvCOMP chunk statuses copied back into that staging (checked when the event completes).
    inflight: VecDeque<Inflight>,
    /// Status location of the batch being assembled (decode_gpu -> finish).
    pending_status: Option<(usize, usize)>,
    /// The batches' fields on the GPU.
    uploads: forebay_runtime::device::Uploads,
}

struct ReadModel {
    /// Window plan (cfg.window, item mode).
    window: Option<Arc<forebay_plan::WindowPlan>>,
    idx: Arc<Items>,
    objects: Arc<Vec<Arc<str>>>,
    clips: Option<Arc<ImageClips>>,
    xlocs: Option<XLocs>,
    n_items: u64,
    /// How the lane's scheduler merges reads of one batch: whole runs with block shuffle, whole
    /// clips for frame clips (Lance pads blobs to 64-byte alignment, so neighbouring rows are
    /// often a few bytes apart). The gap is the tuning's, else the transport's.
    gap: u64,
    max_coalesced: usize,
    /// Batches the lane merges reads over.
    group: usize,
}

/// The image lane's host and device sizes, from its configuration and the manifest's mean item size.
struct Sizes {
    /// The read arena.
    arena: usize,
    /// Clips with a window plan: the window reader's arena (beside the item arena).
    clip_window_arena: Option<usize>,
    /// One batch's output bytes (every slot at the largest output size).
    out_bytes: usize,
    /// Each further output's bytes per batch.
    more_bytes: Vec<usize>,
    /// Clip extras' output bytes per batch (0: none).
    extra_bytes: usize,
    /// Staging regions and their starting size.
    n_staging: usize,
    staging_bytes: usize,
    /// Resize::Cpu with clip extras: where the extras start in a staging region (0: none).
    cpu_extra: usize,
}

/// Whether the image source is on this machine.
fn local_source(src: &Source) -> bool {
    match src {
        Source::Manifest { uri, .. } => !uri.contains("://") || uri.starts_with("file://"),
        Source::File(_) => true,
        Source::S3 { .. } => false,
    }
}

impl Sizes {
    fn of(cfg: &ImageConfig, mean_len: u64) -> Sizes {
        let clips = cfg.clips.as_ref();
        let slots = cfg.batch * clips.map_or(1, |c| c.frames as usize);
        // Window plans keep a few windows of compressed blocks resident (the current one, the one
        // before it for carried uses, the next one prefetching).
        let arena = match (&cfg.window, cfg.tuning.read_arena) {
            (_, Some(b)) => b,
            (Some(w), None) => forebay_runtime::window_io::arena_bytes(w, ARENA),
            // Local item reads: the bytes of the batches in flight, twice (the arena is resident:
            // its pages are faulted in up front). Remote stores want latency x bandwidth in flight.
            (None, None) if local_source(&cfg.source) && clips.is_none() => {
                let in_flight = (cfg.batch * (cfg.lookahead + 2)) as u64;
                ((2 * in_flight * mean_len) as usize).clamp(32 << 20, ARENA)
            }
            (None, None) => ARENA,
        };
        // Item reads stay resident until their batch decodes, so whatever the cap above the arena holds four batches
        // of them: the read budget (3/4 of it) then admits a whole batch in one group (at most half the budget),
        // with room for sizes above the mean. With less, a batch of large images (2048 px 16-bit TIFFs: 240 MB a
        // batch of 32) filled the arena and its remaining reads waited for space only its own decode would free.
        let arena = if cfg.window.is_none() && clips.is_none() {
            arena.max((4 * slots as u64 * mean_len) as usize)
        } else {
            arena
        };
        let clip_window_arena = match (clips, &cfg.window) {
            (Some(_), Some(w)) => Some(forebay_runtime::window_io::arena_bytes(w, ARENA)),
            _ => None,
        };
        // Staging: a scaled crop decode is <= ~(2 x out + iMCU) per side (~0.7 MB at 224); one
        // reserved zero pixel at offset 0 for failed items.
        let cpu = cfg.resize == Resize::Cpu;
        let max_px = cfg
            .buckets
            .iter()
            .map(|&(h, w)| (h * w) as usize)
            .max()
            .unwrap_or(0)
            .max((cfg.size.0 * cfg.size.1) as usize);
        let out_bytes = slots * cfg.pixels.bytes() * max_px;
        let more_bytes: Vec<usize> = cfg
            .more
            .iter()
            .map(|o| slots * cfg.pixels.bytes() * (o.size.0 * o.size.1) as usize)
            .collect();
        // Resize::Cpu: the outputs' planar batches, one after another.
        let all_bytes = Self::cpu_outs(out_bytes, &more_bytes).1 - CPU_OUT;
        // Resize::Cpu with clip extras: the clips' decoded extras follow the images ([B, bytes]).
        let extra_bytes = clips
            .and_then(|c| c.extra.as_ref())
            .map_or(0, |x| x.bytes * cfg.batch);
        let cpu_extra = if cpu && extra_bytes > 0 {
            (CPU_OUT + out_bytes).next_multiple_of(CPU_OUT)
        } else {
            0
        };
        let staging_bytes = if cpu {
            // zero pixel + finished planar batch (+ the extras block)
            if cpu_extra > 0 {
                cpu_extra + extra_bytes
            } else {
                CPU_OUT + all_bytes
            }
        } else if cfg.staging_bytes > 0 {
            cfg.staging_bytes
        } else {
            // The batch's output bytes to start with: decodes that need more spill (a pageable copy)
            // and recycled regions grow to the high-water need (fit_staging). Sizing for the worst
            // case (twice the output side, per slot) held ~1 GB of pinned memory for detection
            // canvases where batches need tens of MB.
            all_bytes.max(16 << 20)
        };
        // On the CPU the consumer holds up to max_batches_out regions (its HostTensors) on top of
        // those being decoded.
        let n_staging = cfg.tuning.staging_buffers.unwrap_or(6).max(2)
            + if cfg.device == Device::Cpu {
                cfg.max_batches_out
            } else {
                0
            };
        Sizes {
            arena,
            clip_window_arena,
            out_bytes,
            more_bytes,
            extra_bytes,
            n_staging,
            staging_bytes,
            cpu_extra,
        }
    }

    /// Resize::Cpu: where each output's planar batch starts in a staging region, and where the last one ends.
    fn cpu_outs(first: usize, more: &[usize]) -> (Vec<usize>, usize) {
        let mut starts = vec![CPU_OUT];
        let mut end = CPU_OUT + first;
        for n in more {
            let at = end.next_multiple_of(CPU_OUT);
            starts.push(at);
            end = at + n;
        }
        (starts, end)
    }

    fn footprint(&self, cfg: &ImageConfig) -> Vec<forebay_runtime::footprint::Use> {
        use forebay_runtime::footprint::{Place, Use, staging_place};
        let gpu = cfg.device != Device::Cpu;
        let mbo = cfg.max_batches_out as u64;
        let window = "Window(pool_mb=, block_mb=)";
        let mut v = vec![Use::new(
            "read arena",
            Place::Host,
            self.arena as u64,
            true,
            match (cfg.tuning.read_arena, &cfg.window) {
                (None, Some(_)) => window,
                _ => "io.read_arena_mb",
            },
        )];
        if let Some(a) = self.clip_window_arena {
            v.push(Use::new(
                "clip window arena",
                Place::Host,
                a as u64,
                true,
                window,
            ));
        }
        v.push(Use::new(
            "staging regions",
            staging_place(gpu),
            (self.n_staging * self.staging_bytes) as u64,
            true,
            "image.staging_buffers, image.staging_mb",
        ));
        if gpu {
            v.push(Use::new(
                "device staging",
                Place::Gpu,
                self.staging_bytes as u64,
                true,
                "image.staging_mb",
            ));
            v.push(Use::new(
                "output batches",
                Place::Gpu,
                (self.out_bytes + self.more_bytes.iter().sum::<usize>()) as u64 * mbo,
                false,
                "loader.max_batches_out",
            ));
            if self.extra_bytes > 0 {
                v.push(Use::new(
                    "clip extras",
                    Place::Gpu,
                    self.extra_bytes as u64 * mbo,
                    false,
                    "loader.max_batches_out",
                ));
            }
            if cfg.gpu_pool_bytes > 0 {
                v.push(Use::new(
                    "decoded pool",
                    Place::Gpu,
                    cfg.gpu_pool_bytes as u64,
                    true,
                    "image.gpu_pool_mb",
                ));
            }
        }
        v
    }
}

/// The source's transport, object names, per-row blob locations and (manifest sources) dataset.
#[allow(clippy::type_complexity)]
fn open_source(
    cfg: &ImageConfig,
    rt: &tokio::runtime::Runtime,
) -> Result<(Arc<dyn Transport>, Vec<Arc<str>>, Items, Option<Dataset>)> {
    let pack_items = |idx: Vec<u8>| -> Vec<Item> {
        parse_index(&idx)
            .into_iter()
            .map(|e: Entry| Item {
                object: 0,
                offset: e.offset,
                len: e.len,
                label: e.label as i64,
            })
            .collect()
    };
    let mut dataset: Option<Dataset> = None;
    let (transport, objects, idx): (Arc<dyn Transport>, Vec<Arc<str>>, Items) = match &cfg.source {
        Source::Manifest {
            uri,
            endpoint,
            region,
        } => {
            // s3:// and http(s):// datasets fetch their manifest; local manifests name objects
            // relative to the filesystem root.
            let ds = Dataset::open(uri, endpoint.as_deref(), region, None, rt)?;
            let (objects, items) = manifest_items(&ds.manifest, uri, &cfg.blob)?;
            let t = ds.transport.clone();
            dataset = Some(ds);
            (t, objects, items)
        }
        Source::File(dir) => {
            let idx = std::fs::read(dir.join("images.idx"))?;
            (
                Arc::new(FileTransport::new(dir)),
                vec!["images.pack".into()],
                Items::Owned(pack_items(idx)),
            )
        }
        Source::S3 {
            endpoint,
            bucket,
            prefix,
            region,
        } => {
            let store = s3_store(endpoint.as_deref(), bucket, region)
                .map_err(|e| Error::Read(e.to_string()))?;
            let p = prefix.trim_end_matches('/');
            let idx = rt.block_on(async {
                use object_store::ObjectStoreExt;
                let path = object_store::path::Path::from(format!("{p}/images.idx"));
                forebay_io::retry_brief(|| async { store.get(&path).await?.bytes().await }).await
            });
            let idx = idx.map_err(|e| Error::Read(e.to_string()))?.to_vec();
            let object: Arc<str> = format!("{p}/images.pack").into();
            (
                Arc::new(ObjectStoreTransport::new(store)),
                vec![object],
                Items::Owned(pack_items(idx)),
            )
        }
    };
    Ok((transport, objects, idx, dataset))
}

/// Per row: (object index, offset, length) of its extra blob.
type XLocs = Arc<forebay_runtime::rows::Locs>;

/// Extra blob locations per row (clips with an extra column; Lance sources only).
fn extra_locs(cfg: &ImageConfig, manifest_dir: Option<&std::path::Path>) -> Result<Option<XLocs>> {
    // Extra blob locations per row (clips with an extra column; Lance sources only).
    Ok(match cfg.clips.as_ref().and_then(|c| c.extra.as_ref()) {
        None => None,
        Some(x) => {
            let dir = manifest_dir
                .ok_or_else(|| Error::Other("clip extras need a Lance (manifest) source".into()))?;
            let m = forebay_runtime::rows::open_manifest(dir)?;
            let bl = m.file_column(&x.blob).map_err(Error::Other)?;
            // (object indexes are the lane's: `objects` holds the manifest's objects in the same order)
            Some(Arc::new(forebay_runtime::rows::Locs::of(
                Arc::new(m),
                vec![bl],
            )))
        }
    })
}

use forebay_runtime::window_io::WindowSpec;

/// The window plan of an image dataset: blocks are runs of storage-adjacent rows up to
/// `block_bytes`; groups for the rule default to the rows' labels.
fn window_plan(
    cfg: &ImageConfig,
    spec: &WindowSpec,
    idx: &Items,
    clips: Option<&ImageClips>,
) -> Result<forebay_plan::WindowPlan> {
    // Planned units: rows (item mode) or clip units (a unit's bytes: its rows the previous unit
    // does not already hold, so overlapping windows over one track count their shared rows once).
    let (lens, labels): (Vec<u64>, Vec<i64>) = match clips {
        // (window plans size their windows by every row's bytes: one pass over the rows)
        None => (0..idx.len() as u64)
            .map(|r| {
                let e = idx.get(r);
                (e.len as u64, e.label)
            })
            .unzip(),
        Some(cl) => {
            let mut prev = 0..0u64;
            cl.units
                .iter()
                .map(|&(first, len, _)| {
                    let rows = first..first + len as u64;
                    let from = if prev.contains(&first) {
                        prev.end
                    } else {
                        first
                    };
                    let b: u64 = (from..rows.end).map(|r| idx.get(r).len as u64).sum();
                    prev = rows;
                    (b.max(1), idx.get(first).label)
                })
                .unzip()
        }
    };
    let n = lens.len() as u64;
    forebay_runtime::window_io::build_plan(
        cfg.seed,
        cfg.batch as u64 * cfg.rank.size,
        spec,
        &lens,
        repeats_of(cfg, n)?,
        || {
            let mut codes: std::collections::BTreeMap<i64, u32> = Default::default();
            Arc::new(
                labels
                    .iter()
                    .map(|l| {
                        let k = codes.len() as u32;
                        *codes.entry(*l).or_insert(k)
                    })
                    .collect(),
            )
        },
    )
    .map(|wp| wp.with_last(cfg.last))
    .map_err(Error::from)
}

/// A clip unit's reads: every row's frame, and the rows' extras (clips with an extra column).
fn clip_unit_reads(
    cl: &ImageClips,
    unit: u64,
    idx: &Items,
    objects: &[Arc<str>],
    xlocs: Option<&forebay_runtime::rows::Locs>,
) -> Vec<Read> {
    let (first, len, _) = cl.units[unit as usize];
    let mut v: Vec<Read> = (first..first + len as u64)
        .map(|r| item_read(idx, objects, r))
        .collect();
    if let Some(l) = xlocs {
        let mut xr: Vec<u64> = (first..first + len as u64).collect();
        if let Some(&r) = cl.extra_rows.get(unit as usize) {
            xr = vec![r];
        }
        for r in xr {
            let (o, off, n) = l.at(r, 0);
            v.push(Read::new(objects[o as usize].clone(), off..off + n as u64));
        }
    }
    v
}

/// What an image lane will read, step by step, without reading or a GPU: the plan's samples
/// (rows, labels, bytes) and its requests (merged as the lane merges them), for any start and
/// shuffle. Built from the same index, plan and row selection as the lane.
pub struct ImagePlanner {
    cfg: ImageConfig,
    model: ReadModel,
    /// The configured plan (built on first use: epoch bounds, valid items, epochs).
    plan: std::sync::OnceLock<Plan<PerSample>>,
}

/// Per planned sample (image, or clip of `rows` rows), in step order.
#[derive(Debug, Clone, Default)]
pub struct SampleTable {
    pub step: Vec<u64>,
    /// Index in the batch.
    pub slot: Vec<u32>,
    /// Position in the rank's sample stream, epoch, planned unit (image row or clip unit).
    pub position: Vec<u64>,
    pub epoch: Vec<u32>,
    pub unit: Vec<u64>,
    /// First dataset row read and rows read (1 for images, the clip's frames for clips).
    pub row: Vec<u64>,
    pub rows: Vec<u32>,
    pub label: Vec<i64>,
    /// Blob bytes the sample reads (frames and extra).
    pub bytes: Vec<u64>,
    /// Window plans: which of the unit's uses this epoch (0 otherwise).
    pub copy: Vec<u32>,
    /// GPU decoded pool (with `pool_sizes`): the use is cut from a pooled image (no decode).
    pub pool_hit: Vec<bool>,
    /// Window plans: the window the sample's batch belongs to, and the window its read is in
    /// (resident reads: the same or the one before; -1 otherwise).
    pub window: Vec<i64>,
    pub read_window: Vec<i64>,
}

/// Per step: its samples' reads and the GET requests they take (a merged read shared by several
/// steps of a merge group is split between them by the bytes it serves each).
#[derive(Debug, Clone, Default)]
pub struct StepTable {
    pub step: Vec<u64>,
    /// First step of the merge group the step's reads are issued with.
    pub group: Vec<u64>,
    pub samples: Vec<u32>,
    pub reads: Vec<u32>,
    pub bytes: Vec<u64>,
    pub gets: Vec<f64>,
    pub fetched: Vec<f64>,
    /// Window plans: the step's window and whether it satisfies the batch rule (else 0 / true).
    pub window: Vec<u32>,
    pub well_formed: Vec<bool>,
    /// GPU decoded pool hits (with `pool_sizes`; 0 otherwise).
    pub pool_hits: Vec<u32>,
}

type StepReads = (Vec<forebay_plan::Item>, Vec<Read>, Vec<u64>);

impl ImagePlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// forebay_runtime::row_positions). None: this lane makes its batches its own way (window plans, clips).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.model.window.is_some() || self.model.clips.is_some() {
            return None;
        }
        forebay_runtime::row_positions(self.plan(), row, epochs)
    }

    /// What the lane holds while it runs (see forebay_runtime::footprint).
    pub fn footprint(&self) -> Vec<forebay_runtime::footprint::Use> {
        Sizes::of(&self.cfg, self.model.idx.mean_len()).footprint(&self.cfg)
    }

    fn plan(&self) -> &Plan<PerSample> {
        self.plan
            .get_or_init(|| image_plan(&self.cfg, self.model.n_items, self.cfg.shuffle))
    }

    pub fn new(cfg: ImageConfig) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (transport, objects, idx, dataset) = open_source(&cfg, &rt)?;
        let xlocs = extra_locs(&cfg, dataset.as_ref().map(|d| d.manifest.as_path()))?;
        let gap = cfg.tuning.gap(&*transport);
        Self::from_parts(cfg, Arc::new(idx), Arc::new(objects), xlocs, gap)
    }

    fn from_parts(
        cfg: ImageConfig,
        idx: Arc<Items>,
        objects: Arc<Vec<Arc<str>>>,
        xlocs: Option<XLocs>,
        gap: u64,
    ) -> Result<Self> {
        let n = idx.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty pack".into()));
        }
        let clips = cfg.clips.clone().map(Arc::new);
        if let Some(c) = &clips
            && c.units.iter().any(|u| u.0 + u.1 as u64 > n || u.1 == 0)
        {
            return Err(Error::Other("image clip unit outside the dataset".into()));
        }
        let n_items = clips.as_ref().map_or(n, |c| c.units.len() as u64);
        repeats_of(&cfg, n_items)?;
        let group = merge_batches(&cfg, &idx, merge_arena(&cfg));
        let window = match &cfg.window {
            None => None,
            Some(spec) => Some(
                match forebay_runtime::window_io::shared_plan(spec, n_items)? {
                    Some(p) => p,
                    None => Arc::new(window_plan(&cfg, spec, &idx, clips.as_deref())?),
                },
            ),
        };
        Ok(ImagePlanner {
            model: ReadModel {
                window,
                idx,
                objects,
                clips,
                xlocs,
                n_items,
                gap,
                max_coalesced: MAX_COALESCED,
                group,
            },
            cfg,
            plan: Default::default(),
        })
    }

    /// Planned samples (images or clip units) per epoch.
    pub fn len(&self) -> u64 {
        self.model.n_items
    }

    /// The window plan the planner composes batches from (none: a classic plan).
    pub fn window_plan(&self) -> Option<&Arc<forebay_plan::WindowPlan>> {
        self.model.window.as_ref()
    }

    pub fn is_empty(&self) -> bool {
        self.model.n_items == 0
    }

    /// One step's samples, their reads, and each sample's first row.
    fn step_reads(&self, plan: &Plan<PerSample>, step: u64) -> StepReads {
        let (m, cfg) = (&self.model, &self.cfg);
        let items = plan.rank_batch(step, cfg.rank.size, cfg.rank.rank);
        match &m.clips {
            Some(cl) => {
                let (rows, ..) = clip_rows(cl, &items, cfg.seed, cfg.size);
                let reqs = clip_reads(cl, &items, &rows, &m.idx, &m.objects, m.xlocs.as_deref());
                let t = cl.frames as usize;
                let first = (0..items.len()).map(|i| rows[i * t]).collect();
                (items, reqs, first)
            }
            None => {
                let reqs = items
                    .iter()
                    .map(|it| item_read(&m.idx, &m.objects, it.unit))
                    .collect();
                let first = items.iter().map(|it| it.unit).collect();
                (items, reqs, first)
            }
        }
    }

    /// The samples and requests of steps [start, start + steps) (`start`: the lane's start step
    /// if None), with `shuffle` (default: the lane's) and the merge window the lane would use.
    pub fn tables(
        &self,
        start: Option<u64>,
        steps: u64,
        shuffle: Option<Shuffle>,
    ) -> (SampleTable, StepTable) {
        if let (Some(wp), None) = (&self.model.window, shuffle) {
            return self.window_tables(wp, start, steps);
        }
        let (m, cfg) = (&self.model, &self.cfg);
        let sh = shuffle.unwrap_or(cfg.shuffle);
        let plan = image_plan(cfg, m.n_items, sh);
        let window = if shuffle.is_some() {
            let mut c = cfg.clone();
            c.shuffle = sh;
            merge_batches(&c, &m.idx, merge_arena(&c))
        } else {
            m.group
        } as u64;
        let s0 = start.unwrap_or(cfg.start_step);
        let (mut st, mut tt) = (SampleTable::default(), StepTable::default());
        let per = m.clips.as_ref().map_or(1, |c| c.frames) as usize;
        // Merge groups start at multiples of the window from the lane's start step.
        let mut g = s0 - (s0.saturating_sub(cfg.start_step) % window);
        while g < s0 + steps {
            let mut reqs: Vec<Read> = Vec::new();
            let mut spans = Vec::new();
            for step in g..g + window {
                let (items, step_reqs, first) = self.step_reads(&plan, step);
                let k = items.len();
                let in_range = step >= s0 && step < s0 + steps;
                if in_range {
                    for (i, it) in items.iter().enumerate() {
                        // Frames (per per sample), then (clips with extras) one extra per clip.
                        let mut b: u64 = step_reqs[i * per..(i + 1) * per]
                            .iter()
                            .map(|q| q.len() as u64)
                            .sum();
                        if step_reqs.len() > k * per {
                            b += step_reqs[k * per + i].len() as u64;
                        }
                        st.step.push(step);
                        st.slot.push(i as u32);
                        st.position.push(it.position);
                        st.epoch.push(it.epoch);
                        st.unit.push(it.unit);
                        st.row.push(first[i]);
                        st.rows.push(per as u32);
                        st.label.push(m.idx.get(first[i]).label);
                        st.bytes.push(b);
                        st.copy.push(0);
                        st.pool_hit.push(false);
                        st.window.push(-1);
                        st.read_window.push(-1);
                    }
                }
                spans.push((step, in_range, k, reqs.len()..reqs.len() + step_reqs.len()));
                reqs.extend(step_reqs);
            }
            let groups = forebay_io::coalesce(&reqs, m.gap, m.max_coalesced);
            let mut owner = vec![0usize; reqs.len()];
            for (si, span) in spans.iter().enumerate() {
                for i in span.3.clone() {
                    owner[i] = si;
                }
            }
            let (mut gets, mut fetched) = (vec![0f64; spans.len()], vec![0f64; spans.len()]);
            for (gr, members) in &groups {
                let total = members
                    .iter()
                    .map(|&i| reqs[i].len() as u64)
                    .sum::<u64>()
                    .max(1);
                let len = (gr.range.end - gr.range.start) as f64;
                for &i in members {
                    let f = reqs[i].len() as f64 / total as f64;
                    gets[owner[i]] += f;
                    fetched[owner[i]] += f * len;
                }
            }
            for (si, (step, in_range, k, r)) in spans.into_iter().enumerate() {
                if in_range {
                    tt.step.push(step);
                    tt.group.push(g);
                    tt.samples.push(k as u32);
                    tt.reads.push(r.len() as u32);
                    tt.bytes.push(reqs[r].iter().map(|q| q.len() as u64).sum());
                    tt.gets.push(gets[si]);
                    tt.fetched.push(fetched[si]);
                    tt.window.push(((g - cfg.start_step) / window) as u32);
                    tt.well_formed.push(true);
                    tt.pool_hits.push(0);
                }
            }
            g += window;
        }
        (st, tt)
    }

    /// Batches the lane merges reads over (1: each batch alone).
    pub fn merge_window(&self) -> usize {
        self.model.group
    }

    /// Samples (images or clips) per batch.
    pub fn batch(&self) -> usize {
        self.cfg.batch
    }

    /// First global step of epoch `e` (see forebay_runtime::epoch_first_step).
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        forebay_runtime::epoch_first_step(
            self.model.window.as_deref(),
            |e| self.plan().epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see forebay_runtime::epoch_samples).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        forebay_runtime::epoch_samples(
            self.model.window.as_deref(),
            |e| self.plan().epoch_samples(e),
            e,
        )
    }

    /// Step `s` was delivered (see forebay_runtime::release_delivered).
    pub fn delivered(&self, s: u64) {
        forebay_runtime::release_delivered(self.model.window.as_deref(), s);
    }

    /// This rank's real items in step `s` (see forebay_runtime::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        forebay_runtime::valid_items(
            self.model.window.as_deref(),
            |s, d, r| self.plan().valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see forebay_runtime::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        if let Some(sets) = &self.cfg.sets {
            return positions.iter().map(|&p| sets.epoch_of(p)).collect();
        }
        let plan = self.plan();
        forebay_runtime::epochs_of(
            self.model.window.as_deref(),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    /// tables() for a window plan: the composed batches; a window's GETs (its blocks, merged as
    /// read_many merges them) are counted at the first viewed step of that window.
    fn window_tables(
        &self,
        wp: &Arc<forebay_plan::WindowPlan>,
        start: Option<u64>,
        steps: u64,
    ) -> (SampleTable, StepTable) {
        let (m, cfg) = (&self.model, &self.cfg);
        let s0 = start.unwrap_or(cfg.start_step);
        let g = cfg.batch as u64 * cfg.rank.size;
        let (mut st, mut tt) = (SampleTable::default(), StepTable::default());
        let mut seen: std::collections::BTreeSet<(u32, u32)> = Default::default();
        let plan = image_plan(cfg, m.n_items, cfg.shuffle);
        // The lane's pool placement over the same uses (item mode), with the given sizes.
        let mut pool = match (&cfg.pool_sizes, &m.clips) {
            (Some(sz), None) if cfg.gpu_pool_bytes > 0 => Some((
                forebay_runtime::decoded_pool::Placement::new(
                    cfg.gpu_pool_bytes as u64,
                    Some(pool_uses(
                        wp.clone(),
                        cfg.rank.size,
                        cfg.rank.rank,
                        s0,
                        sz.clone(),
                    )),
                ),
                sz.clone(),
            )),
            _ => None,
        };
        for s in s0..s0 + steps {
            let b = wp.rank_batch(s, cfg.rank.size, cfg.rank.rank);
            let pos0 = s * g + cfg.rank.rank * cfg.batch as u64;
            let mut bytes = 0u64;
            let mut hits = 0u32;
            if let Some((pl, _)) = pool.as_mut() {
                pl.enter(b.epoch, b.window);
            }
            // Clip mode: each use's clip rows (the lane's own draw).
            let clip_first: Option<(Vec<u64>, u32)> = m.clips.as_ref().map(|cl| {
                let items: Vec<forebay_plan::Item> = b
                    .uses
                    .iter()
                    .enumerate()
                    .map(|(i, x)| plan.item_of(x.unit, x.copy, b.epoch, pos0 + i as u64))
                    .collect();
                let (rows, ..) = clip_rows(cl, &items, cfg.seed, cfg.size);
                let t = cl.frames as usize;
                ((0..items.len()).map(|i| rows[i * t]).collect(), cl.frames)
            });
            for (i, x) in b.uses.iter().enumerate() {
                let (row, nrows) = match &clip_first {
                    Some((first, t)) => (first[i], *t),
                    None => (x.unit, 1),
                };
                let item_bytes: u64 = (row..row + nrows as u64)
                    .map(|r| m.idx.get(r).len as u64)
                    .sum();
                st.step.push(s);
                st.slot.push(i as u32);
                st.position.push(pos0 + i as u64);
                st.epoch.push(b.epoch);
                st.unit.push(x.unit);
                st.row.push(row);
                st.rows.push(nrows);
                st.label.push(m.idx.get(row).label);
                st.bytes.push(item_bytes);
                st.copy.push(x.copy);
                let hit = pool.as_mut().is_some_and(|(pl, sz)| {
                    let size = sz
                        .get(x.unit as usize)
                        .copied()
                        .filter(|&(w, h)| w > 0 && h > 0);
                    matches!(
                        pl.place((b.epoch, x.read, x.unit), size),
                        forebay_runtime::decoded_pool::Role::Hit(..)
                    )
                });
                st.pool_hit.push(hit);
                st.window.push(b.window as i64);
                st.read_window
                    .push(wp.window_of_read(b.epoch, x.read) as i64);
                hits += hit as u32;
                bytes += item_bytes;
            }
            let (mut gets, mut fetched) = (0f64, 0f64);
            if seen.insert((b.epoch, b.window)) {
                let mut reqs = Vec::new();
                for (blk, _) in wp.window_reads(b.epoch, b.window) {
                    for u in wp.read_units(blk as usize) {
                        match &m.clips {
                            Some(cl) => reqs.extend(clip_unit_reads(
                                cl,
                                u,
                                &m.idx,
                                &m.objects,
                                m.xlocs.as_deref(),
                            )),
                            None => reqs.push(item_read(&m.idx, &m.objects, u)),
                        }
                    }
                }
                for (gr, _) in forebay_io::coalesce(&reqs, m.gap, m.max_coalesced) {
                    gets += 1.0;
                    fetched += (gr.range.end - gr.range.start) as f64;
                }
            }
            tt.step.push(s);
            tt.group.push(s);
            tt.samples.push(b.uses.len() as u32);
            tt.reads.push(b.uses.len() as u32);
            tt.bytes.push(bytes);
            tt.gets.push(gets);
            tt.fetched.push(fetched);
            tt.window.push(b.window);
            tt.well_formed.push(b.well_formed);
            tt.pool_hits.push(hits);
        }
        (st, tt)
    }

    /// Predict the reads of `steps` steps from the lane's start (no IO): with `shuffle` (default:
    /// the lane's), reads merged `gap` bytes apart (default: the lane's) within groups of `window`
    /// consecutive batches (0: as the lane would merge for that shuffle, see `merge_batches`).
    pub fn read_plan(
        &self,
        steps: u64,
        shuffle: Option<Shuffle>,
        gap: Option<u64>,
        window: usize,
    ) -> ReadPlan {
        if let (Some(_), None, None, 0) = (&self.model.window, shuffle, gap, window) {
            // Window plan: from its tables (the composed batches and their windows' reads).
            let (st, tt) = self.tables(None, steps, None);
            let bytes: u64 = st.bytes.iter().sum();
            let primed: u64 = tt
                .bytes
                .iter()
                .map(|&b| b.div_ceil(self.model.max_coalesced as u64).max(1))
                .sum();
            let (same, chance) = label_runs(&self.model.idx);
            return ReadPlan {
                steps,
                samples: st.step.len() as u64,
                reads: st.step.len() as u64,
                bytes,
                fetched: tt.fetched.iter().sum::<f64>() as u64,
                gets: tt.gets.iter().sum::<f64>().round() as u64,
                baked_gets: primed,
                window: 1,
                adjacent_same_label_ppm: same,
                chance_same_label_ppm: chance,
            };
        }
        let m = &self.model;
        let cfg = &self.cfg;
        let plan = image_plan(cfg, m.n_items, shuffle.unwrap_or(cfg.shuffle));
        let gap = gap.unwrap_or(m.gap);
        let window = match (window, shuffle) {
            (0, None) => m.group,
            (0, Some(sh)) => {
                let mut c = cfg.clone();
                c.shuffle = sh;
                merge_batches(&c, &m.idx, merge_arena(&c))
            }
            (w, _) => w,
        } as u64;
        let (same, chance) = label_runs(&m.idx);
        let mut r = ReadPlan {
            steps,
            window,
            adjacent_same_label_ppm: same,
            chance_same_label_ppm: chance,
            ..Default::default()
        };
        let s0 = cfg.start_step;
        let mut s = s0;
        while s < s0 + steps {
            let mut reqs = Vec::new();
            for step in s..(s + window).min(s0 + steps) {
                let items = plan.rank_batch(step, cfg.rank.size, cfg.rank.rank);
                r.samples += items.len() as u64;
                let step_reqs = match &m.clips {
                    Some(cl) => {
                        let (rows, ..) = clip_rows(cl, &items, cfg.seed, cfg.size);
                        clip_reads(cl, &items, &rows, &m.idx, &m.objects, m.xlocs.as_deref())
                    }
                    None => items
                        .iter()
                        .map(|it| item_read(&m.idx, &m.objects, it.unit))
                        .collect(),
                };
                let b: u64 = step_reqs.iter().map(|q| q.len() as u64).sum();
                r.baked_gets += b.div_ceil(m.max_coalesced as u64).max(1);
                reqs.extend(step_reqs);
            }
            r.reads += reqs.len() as u64;
            r.bytes += reqs.iter().map(|q| q.len() as u64).sum::<u64>();
            for (g, _) in forebay_io::coalesce(&reqs, gap, m.max_coalesced) {
                r.gets += 1;
                r.fetched += g.range.end - g.range.start;
            }
            s += window;
        }
        r
    }
}

/// Batches whose reads are merged together (item mode). A block shuffle keeps blocks contiguous but
/// mixes each window of blocks over the batches that consume it, so a batch alone holds fragments
/// of many blocks: merging over the window's batches recovers the blocks (ImageNet batch 256,
/// block:64,64: 228 -> 11 GETs per batch). Capped so a group's bytes stay within a quarter of
/// the read arena. `cfg.merge_batches` > 0 overrides.
/// The read arena that [`merge_batches`] sizes its groups against: the tuned one (`forebay.tuning.Image(
/// read_arena_mb=)`) when set, else the default. (With the fixed default, a block shuffle whose window outgrew a
/// quarter of 256 MiB could not merge whatever the tuning: Blocks(256, 16) over ImageNet on S3 kept 0.6 GETs per
/// sample at a 1 GiB arena.)
fn merge_arena(cfg: &ImageConfig) -> usize {
    cfg.tuning.read_arena.unwrap_or(ARENA)
}

fn merge_batches(cfg: &ImageConfig, idx: &Items, arena: usize) -> usize {
    if cfg.merge_batches > 0 {
        return cfg.merge_batches;
    }
    if cfg.clips.is_some() || cfg.shuffle.block <= 1 {
        return 1;
    }
    let span = cfg.shuffle.block.saturating_mul(cfg.shuffle.window);
    let want = span.div_ceil(cfg.batch as u64).clamp(1, 64) as usize;
    let mean = idx.mean_len();
    let fits = (arena as u64 / 4 / (cfg.batch as u64 * mean.max(1))).max(1) as usize;
    want.min(fits)
}

/// (neighbouring rows sharing a label, the chance of two random rows sharing one), per million.
/// Estimated from the neighbouring pairs of a sample of rows (`rows::sample_rows`).
fn label_runs(idx: &Items) -> (u64, u64) {
    let n = idx.len() as u64;
    if n < 2 {
        return (0, 0);
    }
    let (mut same, mut pairs) = (0u64, 0u64);
    let mut counts: std::collections::HashMap<i64, u64> = Default::default();
    for r in forebay_runtime::rows::sample_rows(n - 1) {
        let (a, b) = (idx.get(r).label, idx.get(r + 1).label);
        same += (a == b) as u64;
        pairs += 1;
        *counts.entry(a).or_default() += 1;
    }
    let chance: f64 = counts
        .values()
        .map(|&c| (c as f64 / pairs as f64).powi(2))
        .sum();
    (same * 1_000_000 / pairs, (chance * 1e6) as u64)
}

/// Repeats of the planned items: cfg.weights (expected uses per epoch) or once each.
fn repeats_of(cfg: &ImageConfig, n: u64) -> Result<Repeats> {
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(w)),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} items",
            w.len()
        ))),
        None => Ok(Repeats::once(n)),
    }
}

fn image_plan(cfg: &ImageConfig, n_items: u64, shuffle: Shuffle) -> Plan<PerSample> {
    Plan::new(
        PerSample(n_items),
        repeats_of(cfg, n_items).expect("weights checked when the planner was built"),
        PlanConfig {
            seed: cfg.seed,
            global_batch: cfg.batch as u64 * cfg.rank.size,
            shuffle,
            sampler: Sampler::Whole,
            aug_epoch_offset: 0,
            draws: cfg.draws,
        },
    )
    .with_last(cfg.last)
    .with_order(cfg.order.clone())
    .with_groups(cfg.mixture.clone())
}

impl PreparedImage {
    pub fn new(cfg: ImageConfig) -> Result<Self> {
        if let (Some(w), None) = (&cfg.window, &cfg.clips) {
            forebay_runtime::window_io::check_arena(w, cfg.tuning.read_arena)?;
        }
        if cfg.device == Device::Cpu {
            // (The GPU-only options, named: the CPU lane never creates a CUDA context.)
            let gpu_only = [
                (
                    cfg.resize == Resize::Gpu,
                    "resize=\"gpu\" (the GPU crop kernel)",
                ),
                (cfg.jpeg != JpegDecode::Cpu, "GPU JPEG decode (nvJPEG)"),
                (cfg.gpu_decompress, "GPU decompression (nvCOMP)"),
                (cfg.gpu_pool_bytes > 0, "the GPU decoded pool (gpu_pool_mb)"),
            ];
            if let Some((_, what)) = gpu_only.iter().find(|(on, _)| *on) {
                return Err(Error::Other(format!(
                    "{what} needs a CUDA device: the CPU image engine decodes and resizes on its threads"
                )));
            }
        }
        let rt = cfg.tuning.runtime(2)?;
        let (transport, objects, idx, dataset) = open_source(&cfg, &rt)?;
        let xlocs = extra_locs(&cfg, dataset.as_ref().map(|d| d.manifest.as_path()))?;
        let idx: Arc<Items> = Arc::new(idx);
        let objects = Arc::new(objects);
        let n = idx.len() as u64;
        if n == 0 {
            return Err(Error::Other("empty pack".into()));
        }
        let clips = cfg.clips.clone().map(Arc::new);
        if let Some(c) = &clips
            && c.units.iter().any(|u| u.0 + u.1 as u64 > n || u.1 == 0)
        {
            return Err(Error::Other("image clip unit outside the dataset".into()));
        }
        // Planned items: images, or clip units.
        let n_items = clips.as_ref().map_or(n, |c| c.units.len() as u64);
        let plan = Arc::new(image_plan(&cfg, n_items, cfg.shuffle));
        let planner = ImagePlanner::from_parts(
            cfg.clone(),
            idx.clone(),
            objects.clone(),
            xlocs.clone(),
            cfg.tuning.gap(&*transport),
        )?;
        Ok(PreparedImage {
            cfg,
            rt,
            transport,
            dataset,
            objects,
            idx,
            xlocs,
            clips,
            plan,
            planner,
        })
    }

    /// Planned samples (images or clip units) per epoch.
    pub fn len(&self) -> u64 {
        self.planner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.planner.is_empty()
    }

    /// The source's groups: the steps of its plan from its start step.
    pub fn feed(&self) -> PlanFeed<RowGroups> {
        let b = self.cfg.batch as u64;
        let groups = RowGroups::new(
            self.plan.clone(),
            self.planner.model.window.clone(),
            b,
            self.cfg.rank,
            self.cfg.seed,
            self.cfg.draws,
        )
        .with_sets(self.cfg.sets.clone());
        PlanFeed::new(groups, self.cfg.start_step)
    }
}

/// The ordinary reader (item mode, no window plan) takes its groups from the feed on its IO task, `group` steps
/// per coalesced read, and the window reader takes each step's window batch from it (so every lane of a join reads
/// one window plan); the feed must be ready (it never waits). Clips are read from the clip units, as the planner
/// previews them.
impl<F> Start<F> for PreparedImage
where
    F: ReadyFeed<Selection = RowSelection> + Send + 'static,
    F::Error: std::fmt::Display,
{
    type Running = ImageLane;

    fn start(self, feed: F) -> Result<ImageLane> {
        let PreparedImage {
            cfg,
            rt,
            transport,
            dataset,
            objects,
            idx,
            xlocs,
            clips,
            plan,
            planner,
        } = self;
        let generation = feed.generation();
        let n = idx.len() as u64;
        // Image slots per batch.
        let slots = cfg.batch * clips.as_ref().map_or(1, |c| c.frames as usize);
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            max_coalesced: MAX_COALESCED,
            ..Default::default()
        });
        let sizes = Sizes::of(&cfg, idx.mean_len());
        let arena_bytes = sizes.arena;
        let window_transport = transport.clone();
        let sched = Scheduler::new(transport, Arena::heap(arena_bytes), io_cfg);
        // Read bytes in flight: 3/4 of the read arena, in BUDGET_UNIT permits, so reads wait for a permit rather than
        // for arena space that the batches they belong to hold (a group takes at most half: Sizes::of keeps that
        // above a batch).
        let budget_units = ((sizes.arena as u64 * 3 / 4) / BUDGET_UNIT).max(1) as u32;

        // CUDA (None on the CPU): context, lane stream, the crop kernel (Triton: compiled for this
        // GPU when the pipeline was built, else the embedded baseline).
        let cuda0 = match cfg.device {
            Device::Cpu => None,
            Device::Cuda(d) => {
                let ctx = CudaContext::new(d)?;
                ctx.bind_to_thread()?;
                let stream = ctx.new_stream()?;
                let kernel = forebay_gpu::triton::load(&ctx, &crop_kernel(cfg.pixels))?;
                Some((ctx, stream, kernel))
            }
        };
        let ctx = cuda0.as_ref().map(|c| c.0.clone());
        let cpu = cfg.resize == Resize::Cpu;
        let (out_bytes, staging_bytes, n_staging, cpu_extra) = (
            sizes.out_bytes,
            sizes.staging_bytes,
            sizes.n_staging,
            sizes.cpu_extra,
        );
        let stats_init = (n_staging * staging_bytes) as u64;
        let mut regions = Vec::with_capacity(n_staging);
        for _ in 0..n_staging {
            let r = PinnedRegion::new(ctx.as_ref(), staging_bytes)?;
            // SAFETY: the region holds staging_bytes >= the zero pixel; we own it exclusively here.
            unsafe { std::ptr::write_bytes(r.as_ptr(), 0, zero_px(cfg.pixels)) };
            regions.push(r);
        }
        let waiting = Waiting::default();
        let free = HostFree::of(regions, staging_bytes, ctx.as_ref(), &waiting);
        let free_rx = free.clone();

        let (cpu_tx, job_rx) = sync_channel::<Job>(slots * 2);
        let (hw_route, hw_rx) = match cfg.jpeg {
            JpegDecode::Hardware { share } => {
                let (tx, rx) = sync_channel::<Job>(slots * 2);
                let below = (share.clamp(0.0, 1.0) as f64 * u64::MAX as f64) as u64;
                (Some((tx, below)), Some(Arc::new(Mutex::new(rx))))
            }
            _ => (None, None),
        };
        let job_tx = JobRouter {
            cpu: cpu_tx,
            hw: hw_route,
        };
        let fatal: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let dispatched = Arc::new(AtomicU64::new(0));
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<Arc<Batch>>(3);
        let aug = Aug {
            out: cfg.size,
            scale: cfg.scale,
            ratio: cfg.ratio,
            flip: cfg.flip,
            // (a DCT-scaled decode averages pixels: nearest reads them at full size)
            dct: cfg.dct_scaling && cfg.interpolation != Interp::Nearest,
            seed: cfg.seed,
            cpu_resize: cpu,
            format: cfg.format,
            gpu: cfg.gpu_decompress,
            full: cfg.gpu_pool_bytes > 0,
            crop: cfg.crop,
            interp: cfg.interpolation,
            cpu_extra,
            px: cfg.pixels,
            salt: cfg.draw_salt,
            cpu_out: CPU_OUT,
        };
        let outs = Sizes::cpu_outs(out_bytes, &sizes.more_bytes).0;
        let augs: Arc<[Aug]> = std::iter::once(aug)
            .chain(cfg.more.iter().zip(&outs[1..]).map(|(o, &at)| Aug {
                out: o.size,
                scale: o.scale,
                ratio: o.ratio,
                flip: o.flip,
                dct: cfg.dct_scaling && o.interpolation != Interp::Nearest,
                crop: o.crop,
                interp: o.interpolation,
                salt: o.draw_salt,
                cpu_out: at,
                ..aug
            }))
            .collect();
        let n_outs = augs.len();
        if n_outs > 1 {
            let edge = |c: &CropMode| matches!(c, CropMode::ShortEdge(_));
            let refused = [
                (cfg.clips.is_some(), "image clips"),
                (cfg.gpu_pool_bytes > 0, "the GPU decoded pool"),
                (cfg.gpu_decompress, "GPU decompression"),
                (
                    cfg.jpeg != JpegDecode::Cpu
                        || cfg.jpeg2000 != J2kDecode::Cpu
                        || cfg.tiff != TiffDecode::Cpu,
                    "the GPU image decoders",
                ),
                (
                    !cfg.buckets.is_empty() || augs.iter().any(|a| edge(&a.crop)),
                    "batches of varying sizes",
                ),
            ];
            if let Some((_, what)) = refused.iter().find(|(on, _)| *on) {
                return Err(Error::Other(format!(
                    "several outputs of one image column: {what} cannot be used with them"
                )));
            }
        }
        let zero = zero_px(cfg.pixels);
        let stats = Arc::new(ImageStats::default());
        stats.staging_bytes.store(stats_init, Relaxed);
        if cfg.pixels != Pixels::RGB8 {
            let refuse = |what: &str| {
                Err(Error::Other(format!(
                    "pixels other than 8-bit RGB decode each image whole on the CPU threads: {what}"
                )))
            };
            if cfg.pixels.channels == 0 {
                return refuse("they need at least one channel");
            }
            if cfg.jpeg != JpegDecode::Cpu {
                return refuse("they need the CPU JPEG decoder");
            }
            if cfg.format != forebay_codec::image::Format::Auto {
                return refuse("they read detected formats, not FBZC blobs");
            }
            if cfg.clips.is_some() {
                return refuse("image clips are 8-bit RGB");
            }
            if cfg.gpu_pool_bytes > 0 {
                return refuse("the GPU decoded pool holds 8-bit RGB");
            }
        }
        if cfg.jpeg != JpegDecode::Cpu && cpu {
            return Err(Error::Other("GPU JPEG decode: needs resize=\"gpu\"".into()));
        }
        let nvjpeg = if cfg.jpeg == JpegDecode::Gpu {
            Some(
                forebay_gpu::nvjpeg::Nvjpeg::load(cfg.nvjpeg_lib.as_deref())
                    .map_err(Error::Other)?,
            )
        } else {
            None
        };
        if cfg.jpeg2000 == J2kDecode::Gpu && (cpu || ctx.is_none()) {
            return Err(Error::Other(
                "GPU JPEG 2000 decode: needs a CUDA device and resize=\"gpu\"".into(),
            ));
        }
        let nvjpeg2k = if cfg.jpeg2000 == J2kDecode::Gpu {
            let lib = forebay_gpu::nvjpeg2k::Nvjpeg2k::load(cfg.nvjpeg2k_lib.as_deref())
                .map_err(Error::Other)?;
            Some(lib)
        } else {
            None
        };
        if cfg.tiff == TiffDecode::Gpu && (cpu || ctx.is_none()) {
            return Err(Error::Other(
                "GPU TIFF decode: needs a CUDA device and resize=\"gpu\"".into(),
            ));
        }
        let nvtiff = if cfg.tiff == TiffDecode::Gpu {
            Some(
                forebay_gpu::nvtiff::Nvtiff::load(cfg.nvtiff_lib.as_deref())
                    .map_err(Error::Other)?,
            )
        } else {
            None
        };
        for _ in 0..cfg.threads.max(1) {
            let (j, d, augs) = (job_rx.clone(), done_tx.clone(), augs.clone());
            let xc = cfg.clips.as_ref().and_then(|c| c.extra.clone());
            let st = stats.clone();
            let gj = ctx
                .as_ref()
                .filter(|_| nvjpeg.is_some() || nvjpeg2k.is_some() || nvtiff.is_some())
                .map(|c| GpuLibs {
                    ctx: c.clone(),
                    nvjpeg: nvjpeg.clone(),
                    nvjpeg2k: nvjpeg2k.clone(),
                    nvtiff: nvtiff.clone(),
                    gpu_huffman_px: cfg.tuning.gpu_huffman_px.unwrap_or(GPU_HUFFMAN_PX),
                });
            let chunk = cfg.tuning.decode_chunk.unwrap_or(1).max(1);
            std::thread::Builder::new()
                .name("forebay-decode".into())
                .spawn(move || decode_worker(j, d, augs, xc, st, gj, chunk))?;
        }
        if let Some(hw_rx) = hw_rx {
            let hw_ctx = ctx
                .clone()
                .ok_or_else(|| Error::Other("hardware JPEG decode needs a CUDA device".into()))?;
            let lib = forebay_gpu::nvjpeg::Nvjpeg::load_backend(cfg.nvjpeg_lib.as_deref())
                .map_err(Error::Other)?;
            stats.hw_backend.store(
                match lib.backend() {
                    forebay_gpu::nvjpeg::Backend::Hardware => 1,
                    _ => 2,
                },
                Relaxed,
            );
            // (A100 engine bench: batch 128 > 32 by 15-35%; 2-4 workers saturate it.)
            let batch = cfg.tuning.hw_jpeg_batch.unwrap_or(64).max(1);
            for _ in 0..cfg.tuning.hw_jpeg_workers.unwrap_or(4).max(1) {
                let (j, d) = (hw_rx.clone(), done_tx.clone());
                let xc = cfg.clips.as_ref().and_then(|c| c.extra.clone());
                let (st, c, l) = (stats.clone(), hw_ctx.clone(), lib.clone());
                std::thread::Builder::new()
                    .name("forebay-hwjpeg".into())
                    .spawn(move || hw_decode_worker(j, d, aug, xc, st, c, l, batch))?;
            }
        }
        // The IO stage hands on batches every slot of which is cut from the decoded pool.
        let done_io = done_tx.clone();
        drop(done_tx);

        let (batch, lookahead, start) = (cfg.batch, cfg.lookahead.max(1), cfg.start_step);
        let draws_mode = cfg.draws;
        let out_size = cfg.size;
        // (steps of their own sizes: a media plan's, or sets of rows)
        let varied = !cfg.bucket_batch.is_empty() || cfg.sets.is_some();
        let (sample_buckets_io2, buckets_io2) = (cfg.sample_buckets.clone(), cfg.buckets.clone());
        let points_io2 = cfg.points.clone();
        let rank = cfg.rank;
        let failure_log = cfg.failure_log.clone();
        let (sched2, idx2, objects2) = (sched.clone(), idx.clone(), objects.clone());
        let fatal_io = fatal.clone();
        let (dispatched_io, dispatched_io2) = (dispatched.clone(), dispatched.clone());
        let group = planner.model.group;
        // Clip mode on a window plan: a range cache under the clip reads.
        if cfg.sets.is_some() && (planner.model.window.is_some() || clips.is_some()) {
            return Err(Error::Other(
                "sets of rows make their own steps: without a window plan or clips".into(),
            ));
        }
        if !cfg.buckets.is_empty() && cfg.sets.is_none() {
            let ok_len = cfg.sample_buckets.as_ref().is_some_and(|b| {
                b.len() as u64 == n && b.iter().all(|&x| (x as usize) < cfg.buckets.len())
            });
            let media = !cfg.bucket_batch.is_empty();
            if (planner.model.window.is_none() && !media) || clips.is_some() || !ok_len {
                return Err(Error::Other(
                    "image buckets: need a window plan (or a media plan's groups), item mode and one bucket per \
                     row"
                        .into(),
                ));
            }
        }
        // GPU decoded pool (window plans, item mode, GPU resize, CPU-decoded images).
        let dpool: Option<CudaSlice<u8>> = if cfg.gpu_pool_bytes > 0 {
            if planner.model.window.is_none() {
                return Err(Error::Other("gpu_pool: needs a window plan".into()));
            }
            if cpu {
                return Err(Error::Other("gpu_pool: needs resize=\"gpu\"".into()));
            }
            let (_, stream, _) = cuda0
                .as_ref()
                .ok_or_else(|| Error::Other("gpu_pool: needs a CUDA device".into()))?;
            Some(stream.alloc_zeros::<u8>(cfg.gpu_pool_bytes)?)
        } else {
            None
        };
        let pool_base: u64 = match (&dpool, &cuda0) {
            (Some(d), Some((_, stream, _))) => d.device_ptr(stream).0,
            _ => 0,
        };
        let cwin = match (&clips, &planner.model.window, &cfg.window) {
            (Some(cl), Some(wp), Some(spec)) => {
                let (cl2, idx4, objects4, xlocs4) =
                    (cl.clone(), idx.clone(), objects.clone(), xlocs.clone());
                let reads: forebay_runtime::window_io::UnitReads = Arc::new(move |u| {
                    clip_unit_reads(&cl2, u, &idx4, &objects4, xlocs4.as_deref())
                });
                let wsched = Scheduler::new(
                    window_transport.clone(),
                    Arena::heap(
                        sizes
                            .clip_window_arena
                            .unwrap_or(forebay_runtime::window_io::arena_bytes(spec, ARENA)),
                    ),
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
                let rc =
                    forebay_runtime::window_io::RangeCache::new(wsched, wp.clone(), reads, disk);
                sched.set_cache(rc.clone());
                Some((wp.clone(), rc))
            }
            _ => None,
        };
        let cwin_sched = cwin.as_ref().map(|(_, rc)| rc.scheduler().clone());
        let io = if let (Some(wp), None) = (planner.model.window.clone(), &clips) {
            let sched2 = sched.clone();
            let (idx3, objects3) = (idx.clone(), objects.clone());
            // (next-use placement when the images' sizes are known ahead, as the planner's model runs it)
            let mut placement = dpool.as_ref().map(|_| {
                forebay_runtime::decoded_pool::Placement::new(
                    cfg.gpu_pool_bytes as u64,
                    cfg.pool_sizes
                        .clone()
                        .map(|sz| pool_uses(wp.clone(), rank.size, rank.rank, start, sz)),
                )
            });
            let (stats_io, done_io, ctx_io) = (stats.clone(), done_io.clone(), ctx.clone());
            let (sample_buckets_io, buckets_io) = (cfg.sample_buckets.clone(), cfg.buckets.clone());
            let points_io = cfg.points.clone();
            let item_sizes_io = cfg.item_sizes.clone();
            let size = cfg.size;
            let disk = dataset.as_ref().and_then(|ds| {
                forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    ds,
                    sched.arena().clone(),
                    rt.handle(),
                )
            });
            rt.spawn(async move {
                let reads: forebay_runtime::window_io::UnitReads =
                    Arc::new(move |u| vec![item_read(&idx3, &objects3, u)]);
                let mut reader = forebay_runtime::window_io::WindowReader::new(
                    sched2.clone(),
                    wp.clone(),
                    reads,
                    disk,
                );
                let g_global = batch as u64 * rank.size;
                let mut feed = feed;
                loop {
                    // (the feed's group: its window batch, as every lane of a join takes it; a group the feed
                    // cannot make ends the lane with its error)
                    let b = match feed.take_group() {
                        Ok(h) => h.borrow().selection.window.clone(),
                        Err(e) => {
                            *fatal_io.lock().unwrap() = Some(e.to_string());
                            return;
                        }
                    };
                    let Some(b) = b else {
                        *fatal_io.lock().unwrap() =
                            Some("a window plan's groups keep its batch".into());
                        return;
                    };
                    let s = b.step;
                    let Some(parts) = reader.batch(&b).await else {
                        return;
                    };
                    let bufs: Vec<Option<Buf>> = parts
                        .into_iter()
                        .zip(&b.uses)
                        .map(|(mut p, u)| {
                            let read = p.pop().expect("one read per image");
                            usable(read, u.unit)
                                .map_err(|w| failure_log.record(s, u.unit, w))
                                .ok()
                        })
                        .collect();
                    let Ok(mut staging) = tokio::task::block_in_place(|| free_rx.take()) else {
                        return;
                    };
                    let k = b.uses.len();
                    let pos0 = s * g_global + rank.rank * batch as u64;
                    // GPU decoded pool: each use's role, placed in step order (deterministic); a hit
                    // is cut from the pooled image with the use's own crop draws, here.
                    use forebay_runtime::decoded_pool::Role;
                    // Variable-size batches: the bucket of the step's first use (the plan's strict
                    // Homogeneous rule makes them all one bucket).
                    let bout = match (
                        &aug.crop,
                        &item_sizes_io,
                        &sample_buckets_io,
                        b.uses.first(),
                    ) {
                        (CropMode::ShortEdge(se), Some(sz), _, _) => {
                            se.canvas(b.uses.iter().enumerate().map(|(i, x)| {
                                let (w, h) = sz[x.unit as usize];
                                se.item_size(
                                    aug.crop_seed(),
                                    forebay_plan::draw_key(
                                        draws_mode,
                                        aug.seed,
                                        x.unit,
                                        b.epoch,
                                        pos0 + i as u64,
                                    ),
                                    w,
                                    h,
                                )
                            }))
                        }
                        (_, _, Some(sb), Some(u)) => buckets_io[sb[u.unit as usize] as usize],
                        _ => size,
                    };
                    let aug = Aug { out: bout, ..aug };
                    let draws: Vec<u64> = b
                        .uses
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            forebay_plan::draw_key(
                                draws_mode,
                                aug.seed,
                                x.unit,
                                b.epoch,
                                pos0 + i as u64,
                            )
                        })
                        .collect();
                    let keys: Vec<u64> = b
                        .uses
                        .iter()
                        .zip(&draws)
                        .map(|(x, &d)| {
                            aug.crop
                                .key(d, x.unit, x.copy, points_io.as_deref().map(|p| &p[..]))
                        })
                        .collect();
                    let (roles, descs0): (Vec<Option<Role>>, Vec<CropDesc>) = match &mut placement {
                        Some(pl) => {
                            pl.enter(b.epoch, b.window);
                            let sizes: Vec<Option<(u32, u32)>> = bufs
                                .iter()
                                .map(|buf| {
                                    buf.as_ref().and_then(|x| {
                                        forebay_codec::image::image_size(x, aug.format).ok()
                                    })
                                })
                                .collect();
                            let roles: Vec<Option<Role>> = b
                                .uses
                                .iter()
                                .zip(&sizes)
                                .map(|(u, size)| Some(pl.place((b.epoch, u.read, u.unit), *size)))
                                .collect();
                            // Whole decodes are larger than the crops staging is sized for: a
                            // batch whose misses and fills need more gets a larger region.
                            let need = 3
                                + desc_tail(k)
                                + roles
                                    .iter()
                                    .zip(&sizes)
                                    .filter(|(r, _)| !matches!(r, Some(Role::Hit(..))))
                                    .map(|(_, z)| z.map_or(0, |(w, h)| w as usize * h as usize * 3))
                                    .sum::<usize>();
                            if staging.len() < need {
                                match PinnedRegion::new(ctx_io.as_ref(), need + need / 4) {
                                    Ok(r) => {
                                        // SAFETY: the new region holds >= 3 bytes and is ours alone.
                                        unsafe { std::ptr::write_bytes(r.as_ptr(), 0, 3) };
                                        staging = Arc::new(r);
                                    }
                                    Err(e) => {
                                        *fatal_io.lock().unwrap() =
                                            Some(format!("pinned staging for step {s}: {e}"));
                                        return;
                                    }
                                }
                            }
                            let descs = roles
                                .iter()
                                .enumerate()
                                .map(|(i, r)| match r {
                                    Some(Role::Hit(off, w, h, _)) => {
                                        lossless_desc(*w, *h, pool_base + off, keys[i], None, aug)
                                    }
                                    _ => zero_desc(),
                                })
                                .collect();
                            (roles, descs)
                        }
                        None => (Vec::new(), vec![zero_desc(); k * n_outs]),
                    };
                    let is_hit = |i: usize| matches!(roles.get(i), Some(Some(Role::Hit(..))));
                    let staging_len = staging.len();
                    let jobs = (0..k).filter(|&i| !is_hit(i)).count();
                    let bt = Arc::new(Batch {
                        crops: vec![[f32::NAN; 4]; k],
                        sizes: slot_sizes(&roles, k),
                        units: Vec::new(),
                        extra_offs: Mutex::new(Vec::new()),
                        gpu_frames: Mutex::new(vec![None; k]),
                        gpu_extras: Mutex::new(Vec::new()),
                        step: s,
                        staging,
                        used: AtomicUsize::new(zero),
                        tail: AtomicUsize::new(desc_tail(k * n_outs)),
                        full: AtomicUsize::new(0),
                        spill: Mutex::new(Vec::new()),
                        spill_used: AtomicUsize::new(0),
                        top: AtomicUsize::new(staging_len),
                        data_end: AtomicUsize::new(3),
                        descs: Mutex::new(descs0),
                        left: AtomicUsize::new(jobs),
                        fails: AtomicUsize::new(0),
                        positions: (pos0..pos0 + k as u64).collect(),
                        draws,
                        keys: keys.clone(),
                        rows: b.uses.iter().map(|x| x.unit).collect(),
                        failed: Mutex::new(vec![false; k]),
                        zeroed: Mutex::default(),
                        log: failure_log.clone(),
                        budget: Mutex::new(Vec::new()),
                        pool_roles: roles,
                        pool_copies: Mutex::new(Vec::new()),
                        jpeg_slots: Mutex::new(Vec::new()),
                        jpeg_blocks: Mutex::new(Vec::new()),
                        jpeg_events: Mutex::new(Vec::new()),
                        out: bout,
                    });
                    for (slot, buf) in bufs.into_iter().enumerate() {
                        match bt.pool_roles.get(slot) {
                            Some(Some(Role::Hit(..))) => {
                                stats_io.pool_hits.fetch_add(1, Relaxed);
                                continue;
                            }
                            Some(Some(Role::Fill(..))) => {
                                stats_io.pool_fills.fetch_add(1, Relaxed);
                            }
                            Some(Some(Role::Miss)) => {
                                stats_io.pool_misses.fetch_add(1, Relaxed);
                            }
                            _ => {}
                        }
                        let job = Job {
                            batch: bt.clone(),
                            slot,
                            jpeg: buf,
                            draw: keys[slot],
                            crop: None,
                            extra: None,
                        };
                        if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                            return;
                        }
                    }
                    if jobs == 0 && tokio::task::block_in_place(|| done_io.send(bt)).is_err() {
                        return;
                    }
                    dispatched_io2.store(s + 1, Relaxed);
                }
            })
        } else if let Some(cl) = clips {
            let (sched2, plan2, idx2, objects2, size, seed) = (
                sched.clone(),
                plan.clone(),
                idx.clone(),
                objects.clone(),
                cfg.size,
                cfg.seed,
            );
            // GPU decoded pool (window plans): frames keyed by (epoch, row), placed in step order.
            let mut placement = dpool.as_ref().map(|_| {
                forebay_runtime::decoded_pool::Placement::new(cfg.gpu_pool_bytes as u64, None)
            });
            let (stats_clip, done_clip, ctx_clip) = (stats.clone(), done_io.clone(), ctx.clone());
            let has_extra = cl.extra.is_some();
            rt.spawn(async move {
                let t = cl.frames as u64;
                // Step by step (clips are planned whole; an unreadable frame is a failed slot that
                // repeats another): each clip's rows and box, one read_many per batch (adjacent
                // frames coalesce).
                // Stage 1 (sequential): plan each batch and reserve its read bytes in step order, so
                // batches further ahead can never hold the read arena while the head batch waits
                // (the reservation returns when the batch's decodes finish). Stage 2 (concurrent, in
                // order): the reads.
                let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
                let (plan3, idx3, objects3, cl3, xlocs3) = (
                    plan2.clone(),
                    idx2.clone(),
                    objects2.clone(),
                    cl.clone(),
                    xlocs.clone(),
                );
                // Window plans: a window's clip units are read whole into a range cache on the
                // scheduler; each step's clips are the composed uses, read (from the cache) once
                // their window is resident.
                let wcache = cwin.clone();
                let planned = futures::stream::iter(start..).then(move |s| {
                    let (plan, idx, objects, cl, xlocs, budget) = (
                        plan3.clone(),
                        idx3.clone(),
                        objects3.clone(),
                        cl3.clone(),
                        xlocs3.clone(),
                        budget.clone(),
                    );
                    let wcache = wcache.clone();
                    async move {
                        let mut win: Option<(u32, u32)> = None;
                        let items = match &wcache {
                            Some((wp, rc)) => {
                                let bt = wp.rank_batch(s, rank.size, rank.rank);
                                rc.wait(bt.epoch, bt.window).await;
                                win = Some((bt.epoch, bt.window));
                                let g = batch as u64 * rank.size;
                                let pos0 = s * g + rank.rank * batch as u64;
                                bt.uses
                                    .iter()
                                    .enumerate()
                                    .map(|(i, x)| {
                                        plan.item_of(x.unit, x.copy, bt.epoch, pos0 + i as u64)
                                    })
                                    .collect()
                            }
                            None => plan.rank_batch(s, rank.size, rank.rank),
                        };
                        let (rows, crops, pos, cunits, draws) = clip_rows(&cl, &items, seed, size);
                        // The clips' extras go in the same read_many: a batch claims all its
                        // read memory at once, in step order. (Reading them after the frames let
                        // later batches fill the in-flight byte budget first, and this batch's
                        // extras then waited for memory only its own delivery would free.)
                        let reqs = clip_reads(&cl, &items, &rows, &idx, &objects, xlocs.as_deref());
                        let nframes = rows.len();
                        let need: u64 = reqs.iter().map(|r| r.len() as u64).sum();
                        let units = (need.div_ceil(BUDGET_UNIT) as u32).clamp(1, budget_units);
                        let permit = budget.acquire_many_owned(units).await.ok();
                        (
                            s,
                            rows,
                            (crops, cunits, draws),
                            pos,
                            reqs,
                            nframes,
                            permit,
                            win,
                        )
                    }
                });
                let reads = planned
                    .map(|(s, rows, crops, pos, reqs, nframes, permit, win)| {
                        let sched = sched2.clone();
                        async move {
                            let mut bufs = sched.read_many(reqs).await;
                            let extras: Vec<Option<Buf>> = bufs
                                .split_off(nframes)
                                .into_iter()
                                .map(|r| r.ok())
                                .collect();
                            (s, rows, crops, pos, bufs, extras, permit, win)
                        }
                    })
                    .buffered(lookahead);
                futures::pin_mut!(reads);
                while let Some((
                    s,
                    rows,
                    (crops, cunits, draws),
                    pos,
                    bufs,
                    mut extras,
                    permit,
                    win,
                )) = reads.next().await
                {
                    let Ok(mut staging) = tokio::task::block_in_place(|| free_rx.take()) else {
                        return;
                    };
                    let k = rows.len();
                    // GPU decoded pool: each frame's role (a frame carrying its clip's extra is
                    // decoded, not cut from the pool, so the extra still has its job).
                    use forebay_runtime::decoded_pool::Role;
                    let (roles, descs0): (Vec<Option<Role>>, Vec<CropDesc>) =
                        match (&mut placement, win) {
                            (Some(pl), Some((e, w))) => {
                                pl.enter(e, w);
                                let sizes: Vec<Option<(u32, u32)>> = bufs
                                    .iter()
                                    .map(|b| {
                                        b.as_ref().ok().and_then(|x| {
                                            forebay_codec::image::image_size(x, aug.format).ok()
                                        })
                                    })
                                    .collect();
                                let roles: Vec<Option<Role>> = (0..k)
                                    .map(|i| {
                                        let r = pl.place((e, 0, rows[i]), sizes[i]);
                                        match r {
                                            Role::Hit(..) if has_extra && i % t as usize == 0 => {
                                                Some(Role::Miss)
                                            }
                                            r => Some(r),
                                        }
                                    })
                                    .collect();
                                let need = 3
                                    + desc_tail(k)
                                    + roles
                                        .iter()
                                        .zip(&sizes)
                                        .filter(|(r, _)| !matches!(r, Some(Role::Hit(..))))
                                        .map(|(_, z)| {
                                            z.map_or(0, |(w, h)| w as usize * h as usize * 3)
                                        })
                                        .sum::<usize>();
                                if staging.len() < need {
                                    match PinnedRegion::new(ctx_clip.as_ref(), need + need / 4) {
                                        Ok(r) => {
                                            // SAFETY: the new region holds >= 3 bytes, ours alone.
                                            unsafe { std::ptr::write_bytes(r.as_ptr(), 0, 3) };
                                            staging = Arc::new(r);
                                        }
                                        Err(e) => {
                                            *fatal_io.lock().unwrap() =
                                                Some(format!("pinned staging for step {s}: {e}"));
                                            return;
                                        }
                                    }
                                }
                                let aug_out = Aug { out: size, ..aug };
                                let descs = roles
                                    .iter()
                                    .enumerate()
                                    .map(|(i, r)| match r {
                                        Some(Role::Hit(off, w, h, _)) => lossless_desc(
                                            *w,
                                            *h,
                                            pool_base + off,
                                            pos[i],
                                            Some(crops[i]),
                                            aug_out,
                                        ),
                                        _ => zero_desc(),
                                    })
                                    .collect();
                                (roles, descs)
                            }
                            _ => (Vec::new(), vec![zero_desc(); k]),
                        };
                    let is_hit = |i: usize| matches!(roles.get(i), Some(Some(Role::Hit(..))));
                    let jobs = (0..k).filter(|&i| !is_hit(i)).count();
                    let staging_len = staging.len();
                    let b = Arc::new(Batch {
                        crops: crops.clone(),
                        sizes: slot_sizes(&roles, k),
                        units: cunits.clone(),
                        extra_offs: Mutex::new(vec![None; k / t as usize]),
                        gpu_frames: Mutex::new(vec![None; k]),
                        gpu_extras: Mutex::new(vec![None; k / t as usize]),
                        step: s,
                        staging,
                        used: AtomicUsize::new(zero),
                        tail: AtomicUsize::new(desc_tail(k)),
                        full: AtomicUsize::new(0),
                        spill: Mutex::new(Vec::new()),
                        spill_used: AtomicUsize::new(0),
                        top: AtomicUsize::new(staging_len),
                        data_end: AtomicUsize::new(3),
                        descs: Mutex::new(descs0),
                        left: AtomicUsize::new(jobs),
                        fails: AtomicUsize::new(0),
                        positions: pos.clone(),
                        draws: draws.clone(),
                        keys: draws.clone(),
                        rows: rows.clone(),
                        failed: Mutex::new(vec![false; k]),
                        zeroed: Mutex::default(),
                        log: failure_log.clone(),
                        budget: Mutex::new(permit.into_iter().collect()),
                        pool_roles: roles,
                        pool_copies: Mutex::new(Vec::new()),
                        jpeg_slots: Mutex::new(Vec::new()),
                        jpeg_blocks: Mutex::new(Vec::new()),
                        jpeg_events: Mutex::new(Vec::new()),
                        out: size,
                    });
                    for (slot, buf) in bufs.into_iter().enumerate() {
                        match b.pool_roles.get(slot) {
                            Some(Some(Role::Hit(..))) => {
                                stats_clip.pool_hits.fetch_add(1, Relaxed);
                                continue;
                            }
                            Some(Some(Role::Fill(..))) => {
                                stats_clip.pool_fills.fetch_add(1, Relaxed);
                            }
                            Some(Some(Role::Miss)) => {
                                stats_clip.pool_misses.fetch_add(1, Relaxed);
                            }
                            _ => {}
                        }
                        let job = Job {
                            batch: b.clone(),
                            slot,
                            jpeg: usable(buf, rows[slot])
                                .map_err(|w| b.log.record(s, rows[slot], w))
                                .ok(),
                            draw: draws[slot],
                            crop: Some(crops[slot]),
                            extra: if slot % t as usize == 0 {
                                extras
                                    .get_mut(slot / t as usize)
                                    .and_then(Option::take)
                                    .map(|buf| (slot / t as usize, buf))
                            } else {
                                None
                            },
                        };
                        if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                            return;
                        }
                    }
                    if jobs == 0 && tokio::task::block_in_place(|| done_clip.send(b)).is_err() {
                        return;
                    }
                    dispatched_io.store(s + 1, Relaxed);
                }
            })
        } else {
            // A remote dataset's disk cache, evicted by this plan's next uses (rank-local positions).
            let disk = dataset.as_ref().and_then(|ds| {
                forebay_runtime::plan_cache::for_dataset(
                    &cfg.tuning,
                    ds,
                    sched.arena().clone(),
                    rt.handle(),
                )
            });
            if let Some(dc) = &disk {
                let (p, ix, ob) = (plan.clone(), idx.clone(), objects.clone());
                let at: forebay_runtime::plan_cache::ReadsAt = Arc::new(move |q| {
                    vec![item_read(
                        &ix,
                        &ob,
                        p.item(rank.position(batch as u64, q)).unit,
                    )]
                });
                let per_epoch = plan.epoch_len(0) / rank.size.max(1);
                // (the lane advances the clock to the end of the group it plans; fetched ahead
                // from a group further)
                let plan = forebay_runtime::plan_cache::PlanNextUse::new(at, per_epoch);
                let lead = (group * batch) as u64;
                forebay_runtime::plan_cache::attach(&sched, dc, plan, lead, per_epoch);
            }
            rt.spawn(async move {
                // Reads in groups of `group` batches of consecutive stream positions (one read_many
                // each, so runs of adjacent items coalesce, across batches too: a block shuffle
                // spreads each window's blocks over the batches that consume it); unreadable items
                // keep their slots and fail there, as items that do not decode.
                // Steps of their own sizes (`varied`): each group is one step, every slot kept.
                let span = (group * batch) as u64;
                // Stage 1 (sequential): plan each group and reserve its read bytes in order, one
                // permit per item (returned when that item's batch has decoded). Concurrent
                // read_many calls otherwise interleave their arena allocations: groups further
                // ahead filled the arena, their finished reads waited in order behind the head
                // group, and the head group waited for arena space only they held (the CLIP bench
                // hung in fb.tune with no read in flight). Stage 2 (concurrent, in order): reads.
                let budget = Arc::new(tokio::sync::Semaphore::new(budget_units as usize));
                let fatal_feed = fatal_io.clone();
                let planned = futures::stream::unfold(feed, move |mut feed| {
                    let (idx, objects, budget) = (idx2.clone(), objects2.clone(), budget.clone());
                    let (disk, fatal) = (disk.clone(), fatal_feed.clone());
                    async move {
                        // `group` successive groups from the feed, each use with its index in this rank's stream.
                        let mut items: Vec<(u64, RowUse)> = Vec::with_capacity(span as usize);
                        let mut sizes: Vec<(usize, Option<u32>)> = Vec::with_capacity(group);
                        for _ in 0..group {
                            let h = match feed.take_group() {
                                Ok(h) => h,
                                Err(e) => {
                                    fatal.lock().unwrap().get_or_insert(e.to_string());
                                    return None;
                                }
                            };
                            let g: &Group<RowSelection> = h.borrow();
                            sizes.push((g.slots, g.selection.size));
                            let q0 = g.step * batch as u64;
                            items.extend(
                                g.selection
                                    .uses
                                    .iter()
                                    .enumerate()
                                    .map(|(i, u)| (q0 + i as u64, *u)),
                            );
                        }
                        let q_end = items.last().map_or(0, |x| x.0 + 1);
                        // (past the planned positions: a read's next use is one after them)
                        if let Some(dc) = &disk {
                            dc.advance(q_end);
                        }
                        let reqs: Vec<_> = items
                            .iter()
                            .map(|(_, u)| item_read(&idx, &objects, u.row))
                            .collect();
                        let units: Vec<u32> = reqs
                            .iter()
                            .map(|r| (r.len() as u64).div_ceil(BUDGET_UNIT).max(1) as u32)
                            .collect();
                        // At most half the budget per group: items left over from the group
                        // before (fewer than a batch, waiting for this one's) hold at most that,
                        // so this group can always be admitted. A larger group's last items
                        // carry no permit.
                        let total = units.iter().sum::<u32>().clamp(1, (budget_units / 2).max(1));
                        let mut all = budget.acquire_many_owned(total).await.ok();
                        let permits: Vec<_> = units
                            .iter()
                            .map(|&u| all.as_mut().and_then(|p| p.split(u as usize)))
                            .collect();
                        Some(((items, reqs, permits, sizes), feed))
                    }
                });
                let reads = planned
                    .map(|(items, reqs, permits, sizes)| {
                        let sched = sched2.clone();
                        async move {
                            let bufs = sched.read_many(reqs).await;
                            (items, bufs, permits, sizes)
                        }
                    })
                    .buffered(lookahead.div_ceil(group).max(1) + usize::from(group > 1));
                futures::pin_mut!(reads);
                type Good = (
                    RowUse,
                    std::result::Result<Buf, Why>,
                    Option<tokio::sync::OwnedSemaphorePermit>,
                );
                let mut good: std::collections::VecDeque<Good> = Default::default();
                let mut s = start;
                // Consecutive failed reads: a run this long with no success means reading cannot succeed.
                let (mut run, give_up) = (0usize, (64 * batch).max(1024));
                // (the slots of the steps read, in order, and which output size each has)
                let mut step_sizes: std::collections::VecDeque<(usize, Option<u32>)> = Default::default();
                while let Some((items, bufs, permits, sizes)) = reads.next().await {
                    if varied {
                        step_sizes.extend(sizes);
                    }
                    for (((_, it), buf), permit) in items.into_iter().zip(bufs).zip(permits) {
                        match &buf {
                            Ok(_) => run = 0,
                            Err(e) => {
                                run += 1;
                                if run >= give_up {
                                    *fatal_io.lock().unwrap() = Some(format!(
                                        "{run} consecutive reads failed with none succeeding, e.g. {e}"
                                    ));
                                    return;
                                }
                            }
                        }
                        good.push_back((it, usable(buf, it.row), permit));
                    }
                    loop {
                    // (this step's images)
                    let (batch, size) = if varied {
                        match step_sizes.front() {
                            Some(&n) => n,
                            None => break,
                        }
                    } else {
                        (batch, None)
                    };
                    if good.len() < batch {
                        break;
                    }
                    step_sizes.pop_front();
                    let taken: Vec<_> = good.drain(..batch).collect();
                    let Ok(staging) = tokio::task::block_in_place(|| free_rx.take()) else {
                        return;
                    };
                    let mut permits = Vec::with_capacity(batch);
                    let (items, bufs): (Vec<_>, Vec<_>) = taken
                        .into_iter()
                        .map(|(it, b, p)| {
                            permits.extend(p);
                            (it, b)
                        })
                        .unzip();
                    let staging_len = staging.len();
                    let b = Arc::new(Batch {
                        crops: vec![[f32::NAN; 4]; batch],
                        sizes: slot_sizes(&[], batch),
                        units: Vec::new(),
                        extra_offs: Mutex::new(Vec::new()),
                        gpu_frames: Mutex::new(vec![None; batch]),
                        gpu_extras: Mutex::new(Vec::new()),
                        step: s,
                        staging,
                        // [0, zero_px): the zero pixel for failed items
                        used: AtomicUsize::new(zero),
                        tail: AtomicUsize::new(desc_tail(batch * n_outs)),
                        full: AtomicUsize::new(0),
                        spill: Mutex::new(Vec::new()),
                        spill_used: AtomicUsize::new(0),
                        top: AtomicUsize::new(staging_len),
                        data_end: AtomicUsize::new(3),
                        descs: Mutex::new(vec![zero_desc(); batch * n_outs]),
                        left: AtomicUsize::new(batch),
                        fails: AtomicUsize::new(0),
                        positions: items.iter().map(|it| it.position).collect(),
                        draws: items.iter().map(|it| it.draw).collect(),
                        keys: items.iter().map(|it| aug.crop.key(it.draw, it.row, it.copy, points_io2.as_deref().map(|p| &p[..]))).collect(),
                        rows: items.iter().map(|it| it.row).collect(),
                        failed: Mutex::new(vec![false; batch]),
                        zeroed: Mutex::default(),
                        log: failure_log.clone(),
                        budget: Mutex::new(permits),
                        pool_roles: Vec::new(),
                        pool_copies: Mutex::new(Vec::new()),
                        jpeg_slots: Mutex::new(Vec::new()),
                        jpeg_blocks: Mutex::new(Vec::new()),
                        jpeg_events: Mutex::new(Vec::new()),
                        // (the size the step drew; a media plan's: its first row's bucket)
                        out: match (size, &sample_buckets_io2, items.first()) {
                            (Some(k), _, _) => buckets_io2.get(k as usize).copied().unwrap_or(out_size),
                            (None, Some(sb), Some(it)) if varied => {
                                buckets_io2[sb[it.row as usize] as usize]
                            }
                            _ => out_size,
                        },
                    });
                    for (slot, (it, buf)) in items.iter().zip(bufs).enumerate() {
                        let job = Job {
                            batch: b.clone(),
                            slot,
                            jpeg: buf.map_err(|w| b.log.record(b.step, it.row, w)).ok(),
                            draw: b.keys[slot],
                            crop: None,
                            extra: None,
                        };
                        if tokio::task::block_in_place(|| job_tx.send(job)).is_err() {
                            return;
                        }
                    }
                    s += 1;
                    dispatched_io2.store(s, Relaxed);
                    }
                }
            })
        };
        let cuda = match cuda0 {
            None => None,
            Some((ctx, stream, kernel)) => {
                let extra_pool = cfg.clips.as_ref().and_then(|c| c.extra.as_ref()).map(|x| {
                    let bytes = x.bytes * cfg.batch;
                    BufferPool::new(ctx.clone(), bytes, cfg.max_batches_out, &waiting)
                });
                let gpu = if cfg.gpu_decompress {
                    Some(GpuDecode {
                        nvcomp: forebay_gpu::nvcomp::Nvcomp::load(cfg.nvcomp_lib.as_deref())
                            .map_err(Error::Other)?,
                        zstd: None,
                        unshuffle: forebay_gpu::triton::load(&ctx, "blob_unshuffle")?,
                        unfilter: forebay_gpu::triton::load(&ctx, "blob_unfilter_rgb8")?,
                        region: stream.alloc_zeros::<u8>(REGION_PAD)?,
                    })
                } else {
                    None
                };
                let pool = BufferPool::new(ctx.clone(), out_bytes, cfg.max_batches_out, &waiting);
                let more_pools = sizes
                    .more_bytes
                    .iter()
                    .map(|&n| BufferPool::new(ctx.clone(), n, cfg.max_batches_out, &waiting))
                    .collect();
                // SAFETY: written by H2D before every kernel read.
                let dstage = unsafe { stream.alloc::<u8>(staging_bytes) }?;
                Some(LaneCuda {
                    stream,
                    ctx,
                    kernel,
                    pool,
                    more_pools,
                    dstage,
                    dpool,
                    extra_pool,
                    gpu,
                    inflight: VecDeque::new(),
                    pending_status: None,
                    uploads: Default::default(),
                })
            }
        };
        // A closer wakes the IO stage's wait for a staging region and the waits for output buffers, and stops the
        // IO task (the consumer's wait polls the flag).
        let stop = Stop::new();
        {
            let free = free.clone();
            let pools: Vec<BufferPool> = cuda
                .iter()
                .flat_map(|c| {
                    std::iter::once(c.pool.clone())
                        .chain(c.more_pools.iter().cloned())
                        .chain(c.extra_pool.clone())
                })
                .collect();
            let io = io.abort_handle();
            stop.on_stop(move || {
                free.close();
                pools.iter().for_each(BufferPool::close);
                io.abort();
            });
        }
        log::debug!(
            "image engine started at step {} on {:?}, {} samples a step on this rank",
            cfg.start_step,
            cfg.device,
            cfg.batch
        );
        Ok(ImageLane {
            stop,
            finished: false,
            generation,
            aug,
            augs,
            window_sched: cwin_sched,
            cuda,
            fatal,
            dispatched,
            stats,
            next: cfg.start_step,
            cfg,
            rt,
            io,
            sched,
            done_rx,
            free,
            waiting,
            pending: BTreeMap::new(),
            n,
            planner,
        })
    }
}

impl ImageLane {
    /// The lane's planner (what it reads, without reading).
    pub fn planner(&self) -> &ImagePlanner {
        &self.planner
    }

    /// Counters since start, by name.
    pub fn counters(&self) -> Vec<(&'static str, u64)> {
        let s = &self.stats;
        vec![
            ("images", s.images.load(Relaxed)),
            ("png", s.png.load(Relaxed)),
            ("fbzc", s.fbzc.load(Relaxed)),
            ("jpeg", s.jpeg.load(Relaxed)),
            ("bytes", s.bytes.load(Relaxed)),
            ("extra_bytes", s.extra_bytes.load(Relaxed)),
            ("decode_ns", s.decode_ns.load(Relaxed)),
            ("staging_full", s.staging_full.load(Relaxed)),
            ("staging_high", s.staging_high.load(Relaxed)),
            ("staging_bytes", s.staging_bytes.load(Relaxed)),
            ("pool_hits", s.pool_hits.load(Relaxed)),
            ("gpu_jpeg", s.gpu_jpeg.load(Relaxed)),
            ("hw_jpeg", s.hw_jpeg.load(Relaxed)),
            ("hw_ns", s.hw_ns.load(Relaxed)),
            ("hw_calls", s.hw_calls.load(Relaxed)),
            ("hw_padded", s.hw_padded.load(Relaxed)),
            ("hw_backend", s.hw_backend.load(Relaxed)),
            ("pool_fills", s.pool_fills.load(Relaxed)),
            ("pool_misses", s.pool_misses.load(Relaxed)),
        ]
    }

    /// Images in the source.
    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The step the next batch will be.
    pub fn step(&self) -> u64 {
        self.next
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// The window reads' scheduler, when a range cache serves the lane's reads (clip mode).
    pub fn window_scheduler(&self) -> Option<&Scheduler> {
        self.window_sched.as_ref()
    }

    /// Where the engine stands, for the warning about a long wait.
    fn progress(&self) -> String {
        let pending: Vec<u64> = self.pending.keys().copied().take(8).collect();
        format!(
            "step {}: IO has dispatched steps < {} ({}); decoded \
             and waiting: {pending:?}; uploads in flight: {}; read arena: {}; {}",
            self.next,
            self.dispatched.load(Relaxed),
            if self.io.is_finished() {
                "IO task ended"
            } else {
                "IO task running"
            },
            self.cuda.as_ref().map_or(0, |c| c.inflight.len()),
            arena_summary(self.sched.arena()),
            self.sched.stats(),
        )
    }

    /// Staging buffers whose upload has completed go back to the decode side; the error of an nvCOMP status that
    /// reported a corrupt chunk in one of them.
    fn retire(&mut self) -> Option<String> {
        let Some(cu) = self.cuda.as_mut() else {
            return None; // (CPU: regions come back from the consumer's HostTensors)
        };
        let mut corrupt = None;
        let mut done = Vec::new();
        while let Some((ev, _, _)) = cu.inflight.front() {
            if !ev.is_complete() {
                break;
            }
            done.push(cu.inflight.pop_front().unwrap());
        }
        for (_, s, status) in done {
            if let Some((off, n)) = status {
                // SAFETY: the completed upload's stream copied n i32 statuses to [off, off + 4n) of
                // this staging region, which nothing writes until it is handed back below.
                let st =
                    unsafe { std::slice::from_raw_parts(s.as_ptr().add(off) as *const i32, n) };
                if let Some((i, v)) = st.iter().enumerate().find(|(_, v)| **v != 0) {
                    corrupt.get_or_insert(format!(
                        "nvCOMP zstd: chunk {i} of {n} failed (status {v}): corrupt FBZC blob?"
                    ));
                }
            }
            self.free.put(self.fit_staging(s));
        }
        corrupt
    }

    /// A recycled staging region, replaced by a larger one when batches have needed more (1.25 x
    /// the high-water need, so spills stop); the old one is free (its upload completed).
    fn fit_staging(&self, s: Arc<PinnedRegion>) -> Arc<PinnedRegion> {
        let need = self.stats.staging_high.load(Relaxed) as usize;
        if s.len() >= need {
            return s;
        }
        let want = (need + need / 4).next_multiple_of(1 << 20);
        let ctx = self.cuda.as_ref().map(|c| &c.ctx);
        match PinnedRegion::new(ctx, want) {
            Ok(r) => {
                // SAFETY: the new region holds >= 3 bytes and is ours alone.
                unsafe { std::ptr::write_bytes(r.as_ptr(), 0, 3) };
                self.stats
                    .staging_bytes
                    .fetch_add((want - s.len()) as u64, Relaxed);
                Arc::new(r)
            }
            Err(_) => s, // (no pinned memory to spare: keep spilling)
        }
    }

    /// Each item's source rectangle [x, y, w, h] (image pixels) and flip, as its decode drew them:
    /// output (canvas) pixel u of an (oh, ow) batch reads source x = r.x + u r.w / ow (flipped:
    /// r.x + r.w - u r.w / ow), likewise y. `sizes`: the items' (width, height); `draws`: their
    /// draw keys (Job::draw). For map stages that move annotations (boxes, polygons, keypoints) with
    /// the image. Not for clips (their batch reports crops).
    pub fn item_crops(
        &self,
        output: usize,
        out: (u32, u32),
        sizes: &[(u32, u32)],
        draws: &[u64],
    ) -> Vec<([f32; 4], bool)> {
        Self::crops_of(
            Aug {
                out,
                ..self.augs[output]
            },
            sizes,
            draws,
        )
    }

    fn crops_of(aug: Aug, sizes: &[(u32, u32)], draws: &[u64]) -> Vec<([f32; 4], bool)> {
        sizes
            .iter()
            .zip(draws)
            .map(|(&(w, h), &p)| {
                let (c, flags) = item_crop(&aug, w, h, p);
                (
                    [c.x as f32, c.y as f32, c.w as f32, c.h as f32],
                    flags & 1 != 0,
                )
            })
            .collect()
    }

    fn deliver(&mut self) -> Result<ImageBatch> {
        let _waiting = self.waiting.enter();
        if let Some(cu) = &self.cuda {
            cu.ctx.bind_to_thread()?;
        }
        let wait = forebay_core::trace::span(c"image.wait");
        let mut stalled = Wait::default();
        let b = loop {
            // (a delivered batch whose GPU decompression reported a corrupt chunk fails the loop at the next
            // batch: its validation finishes after its delivery, see docs/development/gpu-contract.md)
            if let Some(e) = self.retire() {
                return Err(Error::Read(e));
            }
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
                    if self.stop.is_stopped() {
                        return Err(Error::Other("image engine stopped".into()));
                    }
                    stalled.check(|| self.progress());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(match self.fatal.lock().unwrap().clone() {
                        Some(e) => Error::Read(e),
                        None => Error::Other("image engine stopped".into()),
                    });
                }
            }
        };
        drop(wait);
        let _up = forebay_core::trace::span(c"image.upload").arg("step", b.step);
        let (h, w) = (b.out.0 as i32, b.out.1 as i32);
        // Resize::Cpu: the decode threads marked the failed slots; the GPU path finds them at upload.
        let subs = match self.cfg.resize {
            Resize::Cpu => {
                let failed: Vec<bool> = b.failed.lock().unwrap().clone();
                let subs = self.substitutes(&b, &failed)?;
                self.zero_missing_extras(&b);
                self.fill_failed(&b, h, w, subs.as_deref());
                self.zero_slots(&b, h, w);
                subs
            }
            _ => None,
        };
        // CPU: the staging region itself is the batch.
        let Some(mut cu) = self.cuda.take() else {
            return self.finish_host(b, h, w, subs.as_deref());
        };
        let r = self.upload(&mut cu, b, h, w, subs);
        self.cuda = Some(cu);
        r
    }

    /// Where the batch's failed slots take their example from ([`forebay_source::example::settle`]), per image slot:
    /// None when no slot is replaced. A clip is one example: a clip with a failed frame takes another clip, every
    /// frame (and its extra), so `src[c * frames + f] = src_clip[c] * frames + f`. Zeroed examples are recorded
    /// in `b.zeroed` instead (every frame of a zeroed clip).
    fn substitutes(&self, b: &Batch, failed: &[bool]) -> Result<Option<Vec<usize>>> {
        use forebay_source::example::{Resolution, settle_sets};
        let valid = self.valid(b) as usize;
        let t = self.clip_frames(b);
        let per_example: Vec<bool> = failed.chunks(t).map(|f| f.iter().any(|&x| x)).collect();
        let set = self
            .cfg
            .sets
            .as_ref()
            .map_or(1, |s| s.step(b.step).count as usize);
        match settle_sets(
            &per_example,
            valid,
            set,
            self.cfg.failures,
            "image engine",
            b.step,
        )? {
            Resolution::Intact | Resolution::Lost => Ok(None),
            Resolution::Substituted(src) => Ok(Some(
                (0..failed.len()).map(|i| src[i / t] * t + i % t).collect(),
            )),
            Resolution::Zeroed => {
                *b.zeroed.lock().unwrap() =
                    (0..failed.len()).filter(|&i| per_example[i / t]).collect();
                Ok(None)
            }
        }
    }

    /// Resize::Cpu: each output's start in a staging region and bytes per slot, for a batch whose first output is
    /// `h` x `w`.
    fn cpu_slots(&self, h: i32, w: i32) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first = self.cfg.pixels.bytes() * (h * w) as usize;
        std::iter::once((CPU_OUT, first))
            .chain(self.augs[1..].iter().map(|a| (a.cpu_out, a.slot_bytes())))
    }

    /// Resize::Cpu batches: zeroed slots' pixels (a failed slot is zero already; a zeroed clip's other frames
    /// are not) and their clips' extras are zeros.
    fn zero_slots(&self, b: &Batch, h: i32, w: i32) {
        let zeroed = b.zeroed.lock().unwrap();
        if zeroed.is_empty() {
            return;
        }
        for (at, slot) in self.cpu_slots(h, w) {
            for &s in zeroed.iter() {
                // SAFETY: slot s is a `slot`-byte range inside its output's [at, at + k slot) of the region; the
                // decode threads are done with this batch.
                unsafe { std::ptr::write_bytes(b.staging.as_ptr().add(at + s * slot), 0, slot) };
            }
        }
        if let Some(x) = self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref()) {
            let t = self.clip_frames(b);
            let n = b.extra_offs.lock().unwrap().len();
            for c in (0..n).filter(|&c| zeroed.contains(&(c * t))) {
                // SAFETY: clip c's row of the extras block lies inside the region (sized for it); the decode
                // threads are done with this batch.
                unsafe {
                    std::ptr::write_bytes(
                        b.staging.as_ptr().add(self.aug.cpu_extra + c * x.bytes),
                        0,
                        x.bytes,
                    )
                };
            }
        }
    }

    /// Whether clip (or image) `c`'s extra row is delivered zeroed.
    fn extra_zeroed(&self, b: &Batch, c: usize) -> bool {
        let t = self.clip_frames(b);
        b.zeroed.lock().unwrap().contains(&(c * t))
    }

    /// Image slots per example: a clip's frames, else 1.
    /// The batch's real examples: every slot of a media plan's step (its fillers are the plan's), else the
    /// plan's count for its step.
    fn valid(&self, b: &Batch) -> u64 {
        if let Some(sets) = &self.cfg.sets {
            let st = sets.step(b.step);
            st.valid(self.cfg.rank.rank) * st.count as u64
        } else if self.cfg.bucket_batch.is_empty() {
            self.planner.valid(b.step)
        } else {
            b.rows.len() as u64
        }
    }

    fn clip_frames(&self, b: &Batch) -> usize {
        match &self.cfg.clips {
            Some(c) if c.frames > 0 && !b.units.is_empty() => c.frames as usize,
            _ => 1,
        }
    }

    /// The clip whose extra clip `c` delivers under `subs` (per image slot, see `substitutes`).
    fn extra_src(&self, b: &Batch, subs: Option<&[usize]>, c: usize) -> usize {
        let t = self.clip_frames(b);
        subs.and_then(|s| s.get(c * t)).map_or(c, |&j| j / t)
    }

    /// Resize::Cpu batches: failed slots get their substitute's pixels (see `substitutes`), as the
    /// GPU path repeats the substitute's crop.
    fn fill_failed(&self, b: &Batch, h: i32, w: i32, subs: Option<&[usize]>) {
        if let (Some(_), Some(x)) = (subs, self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref())) {
            let n = b.extra_offs.lock().unwrap().len();
            for c in 0..n {
                let j = self.extra_src(b, subs, c);
                if j != c {
                    // SAFETY: clip rows of the extras block are disjoint `x.bytes` ranges inside the region
                    // (sized for them); the decode threads are done with this batch.
                    unsafe {
                        let base = b.staging.as_ptr().add(self.aug.cpu_extra);
                        std::ptr::copy_nonoverlapping(
                            base.add(j * x.bytes),
                            base.add(c * x.bytes),
                            x.bytes,
                        );
                    }
                }
            }
        }
        if let Some(subs) = subs {
            for (at, slot) in self.cpu_slots(h, w) {
                for (s, &src) in subs.iter().enumerate().filter(|&(s, &j)| s != j) {
                    // SAFETY: slots are disjoint `slot`-byte ranges inside their output's [at, at + k slot)
                    // of the region; the decode threads are done with this batch.
                    unsafe {
                        let base = b.staging.as_ptr().add(at);
                        std::ptr::copy_nonoverlapping(
                            base.add(src * slot),
                            base.add(s * slot),
                            slot,
                        );
                    }
                }
            }
        }
    }

    /// Resize::Cpu clip extras: rows whose extra was not decoded (unreadable, undecodable) are
    /// zeros, not a previous batch's bytes.
    fn zero_missing_extras(&self, b: &Batch) {
        let Some(x) = self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref()) else {
            return;
        };
        for (c, off) in b.extra_offs.lock().unwrap().iter().enumerate() {
            if off.is_none() {
                // SAFETY: clip c's row of the extras block lies inside the region (sized for it);
                // the decode threads are done with this batch.
                unsafe {
                    std::ptr::write_bytes(
                        b.staging.as_ptr().add(self.aug.cpu_extra + c * x.bytes),
                        0,
                        x.bytes,
                    )
                };
            }
        }
    }

    /// A CPU lane's batch: its staging region as a host tensor (and the clip extras after the
    /// images, a view of the same region), back to the IO stage once the consumer drops them.
    /// The images tensor's shape: [B, C, h, w], B the batch's own slots (steps can differ).
    fn images_shape(&self, b: &Batch, h: i32, w: i32) -> Vec<i64> {
        let c = self.cfg.pixels.channels as i64;
        vec![b.rows.len() as i64, c, h as i64, w as i64]
    }

    fn finish_host(
        &mut self,
        b: Arc<Batch>,
        h: i32,
        w: i32,
        subs: Option<&[usize]>,
    ) -> Result<ImageBatch> {
        let images = HostTensor::lane(
            b.staging.clone(),
            CPU_OUT,
            &self.free,
            self.images_shape(&b, h, w),
            px_dtype(self.cfg.pixels),
        )?;
        let extra = match self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref()) {
            Some(x) => {
                let n = b.extra_offs.lock().unwrap().len() as i64;
                let t = images.view(self.aug.cpu_extra, vec![n, x.bytes as i64], DType::U8)?;
                Some(BatchTensor::Host(t))
            }
            None => None,
        };
        let more = self.augs[1..]
            .iter()
            .map(|a| {
                let shape = self.images_shape(&b, a.out.0 as i32, a.out.1 as i32);
                let t = images.view(a.cpu_out, shape, px_dtype(self.cfg.pixels))?;
                Ok(BatchTensor::Host(t))
            })
            .collect::<Result<Vec<_>>>()?;
        self.next += 1;
        let mut r = self.batch_of(&b, BatchTensor::Host(images), more, subs);
        r.extra = extra;
        let rows = forebay_source::example::gather(&b.rows, subs);
        let shape = self.field_shape(rows.len());
        r.fields.extend(forebay_runtime::device::field_batch(
            forebay_runtime::device::field_tensors(
                &self.cfg.fields,
                &rows,
                self.field_valid(r.valid),
                &shape,
                None,
            )?,
            None,
        )?);
        Ok(r)
    }

    /// Upload the batch to the GPU and lay it out there (crop kernel, GPU decodes, extras).
    fn upload(
        &mut self,
        cu: &mut LaneCuda,
        b: Arc<Batch>,
        h: i32,
        w: i32,
        subs: Option<Vec<usize>>,
    ) -> Result<ImageBatch> {
        let mut out = cu.pool.get(&cu.stream)?;
        let mut more = cu
            .more_pools
            .iter()
            .map(|p| p.get(&cu.stream))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if self.cfg.resize == Resize::Cpu {
            // The decode threads wrote the finished batch: one H2D straight into the output.
            let n = b.rows.len() * self.cfg.pixels.bytes() * (h * w) as usize;
            // SAFETY: [CPU_OUT, CPU_OUT + n) holds the batch (every slot written or zeroed); the
            // region stays alive (Arc in `inflight`) until the event below completes.
            let host = unsafe { std::slice::from_raw_parts(b.staging.as_ptr().add(CPU_OUT), n) };
            cu.stream.memcpy_htod(host, &mut out.slice_mut(0..n))?;
            for (a, out) in self.augs[1..].iter().zip(&mut more) {
                let n = b.rows.len() * a.slot_bytes();
                // SAFETY: as above, for this output's [cpu_out, cpu_out + n).
                let host =
                    unsafe { std::slice::from_raw_parts(b.staging.as_ptr().add(a.cpu_out), n) };
                cu.stream.memcpy_htod(host, &mut out.slice_mut(0..n))?;
            }
            // Clip extras: the [B, bytes] block after the images, one more H2D.
            let extra = match (
                &cu.extra_pool,
                self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref()),
            ) {
                (Some(pool), Some(x)) => {
                    let rows = b.extra_offs.lock().unwrap().len();
                    let nx = rows * x.bytes;
                    let mut dst = pool.get(&cu.stream)?;
                    // SAFETY: [cpu_extra, + nx) holds the extras block (every row decoded or
                    // zeroed); the region stays alive until the upload's event completes.
                    let host = unsafe {
                        std::slice::from_raw_parts(b.staging.as_ptr().add(self.aug.cpu_extra), nx)
                    };
                    cu.stream.memcpy_htod(host, &mut dst.slice_mut(0..nx))?;
                    Some((dst, pool.clone(), rows, x.bytes))
                }
                _ => None,
            };
            let (mut r, ready) = self.seal(cu, b, (out, more), h, w, subs.as_deref())?;
            if let Some((dst, pool, n, bytes)) = extra {
                r.extra = Some(BatchTensor::Cuda(DeviceTensor::new(
                    dst,
                    pool,
                    cu.stream.clone(),
                    vec![n as i64, bytes as i64],
                    DType::U8,
                    ready,
                    cu.ctx.ordinal() as i32,
                )));
            }
            return Ok(r);
        }
        // FBZC blobs staged compressed: plan their GPU decompression (sets the frames' crop offsets
        // and stages the nvCOMP tables) before the batch's single upload.
        self.stats
            .staging_full
            .fetch_add(b.full.load(Relaxed) as u64, Relaxed);
        let spill_bytes = b.spill_used.load(Relaxed);
        if cu.dstage.len() < b.staging.len() + spill_bytes {
            // A larger staging region (or spills past it): grow the device copy (the old one is
            // freed in stream order, after the kernels that read it).
            // SAFETY: written by the H2D below before any kernel reads it.
            cu.dstage = unsafe { cu.stream.alloc::<u8>(b.staging.len() + spill_bytes) }?;
        }
        let gpu_out = cu.plan_gpu(&b)?;
        let mut descs = b.descs.lock().unwrap().clone();
        // Failed items (read or decode): reuse another item's decoded crop (next good slot).
        let slots = b.rows.len();
        let mut failed: Vec<bool> = descs[..slots]
            .iter()
            .map(|d| d.width == 1 && d.height == 1 && d.offset == 0)
            .collect();
        // Decoded pool: descriptors become absolute device addresses (staged images: staging base +
        // offset; hits already point into the pool), and the kernel's base is 0. A hit whose
        // pooled image failed to decode is a failed slot.
        let pooled = cu.dpool.is_some();
        let js = b.jpeg_slots.lock().unwrap().clone();
        let on_gpu = |i: usize| js.get(i).copied().unwrap_or(false);
        // FBZC frames decompressed on the GPU: their offsets are in the decompression region.
        let staged: Vec<bool> = b
            .gpu_frames
            .lock()
            .unwrap()
            .iter()
            .map(Option::is_some)
            .collect();
        let region_base = match (&cu.gpu, gpu_out.frames) {
            (Some(g), true) => Some(g.region.device_ptr(&cu.stream).0),
            _ => None,
        };
        if pooled {
            let base = cu.dstage.device_ptr(&cu.stream).0;
            for (i, d) in descs.iter_mut().enumerate() {
                match b.pool_roles.get(i) {
                    Some(Some(forebay_runtime::decoded_pool::Role::Hit(_, _, _, e))) => {
                        failed[i] = e.failed.load(Relaxed);
                        if failed[i] {
                            b.fails.fetch_add(1, Relaxed);
                            b.log.record(
                                b.step,
                                b.rows[i],
                                Why::decode("the decode it shares with an earlier use failed"),
                            );
                            *d = zero_desc();
                            d.offset = base;
                        }
                    }
                    _ if on_gpu(i) => {} // decoded by nvJPEG: already a device address
                    _ if staged.get(i).copied().unwrap_or(false) && region_base.is_some() => {
                        d.offset += region_base.unwrap()
                    }
                    _ => d.offset += base,
                }
            }
        }
        // GPU JPEG: those slots' descriptors already hold device addresses; the rest become
        // absolute (staging base + offset) and the kernel's base is 0 (as for the pool). The kernel
        // waits for the decode streams.
        let gpu_jpeg = js.iter().any(|&x| x);
        if gpu_jpeg && !pooled {
            let base = cu.dstage.device_ptr(&cu.stream).0;
            for (i, d) in descs.iter_mut().enumerate() {
                if !on_gpu(i) {
                    d.offset += base;
                }
            }
        }
        // The kernel (and pool fills from GPU-decoded images) wait for the decode streams.
        for ev in b.jpeg_events.lock().unwrap().drain(..) {
            cu.stream.wait(&ev)?;
        }
        // A failed slot repeats its substitute's crop (see `substitutes`).
        b.failed.lock().unwrap().clone_from(&failed);
        let subs = self.substitutes(&b, &failed)?;
        if let Some(subs) = &subs {
            for output in descs.chunks_mut(slots) {
                for (s, &src) in subs.iter().enumerate() {
                    output[s] = output[src];
                }
            }
        }
        {
            // A zeroed clip's frames all take one of its failed frames' (zero) descriptor.
            let t = self.clip_frames(&b);
            for &s in b.zeroed.lock().unwrap().iter() {
                let c = s / t;
                if let Some(f) = (c * t..(c + 1) * t).find(|&i| failed[i]) {
                    descs[s] = descs[f];
                }
            }
        }
        // The crop descriptors travel in the staging too: a pageable copy would sync the stream.
        let descs_off = stage_bytes(&b, as_bytes(&descs), 16)
            .ok_or_else(|| Error::Other("staging full for descriptors: raise staging_mb".into()))?;
        let (len, top) = (b.staging.len(), b.top.load(Relaxed));
        let used = b.data_end.load(Relaxed).min(top);
        // SAFETY: [0, used) holds the data (decoded crops, staged chunks, the zero pixel) and
        // [top, len) the tables; the region
        // stays alive (Arc in `inflight`) until the upload's event completes. Both copies are
        // pinned, so neither syncs the stream.
        let data = unsafe { std::slice::from_raw_parts(b.staging.as_ptr(), used) };
        cu.stream
            .memcpy_htod(data, &mut cu.dstage.slice_mut(0..used))?;
        if top < len {
            // SAFETY: [top, len) holds the staged tables, inside the live region (as above).
            let tables =
                unsafe { std::slice::from_raw_parts(b.staging.as_ptr().add(top), len - top) };
            cu.stream
                .memcpy_htod(tables, &mut cu.dstage.slice_mut(top..len))?;
        }
        // Spills, after the region (pageable copies, which synchronise: rare once the regions have
        // grown to the high-water need).
        for (off, data) in b.spill.lock().unwrap().drain(..) {
            cu.stream
                .memcpy_htod(&data[..], &mut cu.dstage.slice_mut(off..off + data.len()))?;
        }
        self.stats
            .staging_high
            .fetch_max((used + spill_bytes + (len - top)) as u64, Relaxed);
        cu.run_gpu(&b, &gpu_out)?;
        if let Some(dp) = &cu.dpool {
            // Fill the pool from this upload before any kernel cuts from it (same stream).
            let (pbase, sbase) = (
                dp.device_ptr(&cu.stream).0,
                cu.dstage.device_ptr(&cu.stream).0,
            );
            let region = cu.gpu.as_ref().map(|g| g.region.device_ptr(&cu.stream).0);
            let slot_off = b.descs.lock().unwrap().clone();
            for &(slot, src, kind, poff, bytes) in b.pool_copies.lock().unwrap().iter() {
                let from = match kind {
                    PoolSrc::Staging => sbase + src,
                    PoolSrc::Device => src,
                    // plan_gpu set the slot's descriptor offset into the region.
                    PoolSrc::Region => match region {
                        Some(r) => r + slot_off[slot].offset,
                        None => continue,
                    },
                };
                // SAFETY: the source lies in the uploaded staging bytes [0, used) (a decoded image
                // reserved there) or is a GPU-decoded image's buffer (alive until after the crop
                // kernel; its decode stream was waited on above); the destination is the pool range
                // placed for it; the device buffers outlive the stream's work.
                let r = unsafe {
                    cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                        pbase + poff,
                        from,
                        bytes,
                        cu.stream.cu_stream(),
                    )
                };
                if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("pool copy: {r:?}")));
                }
            }
        }
        let descs_ptr = cu.dstage.device_ptr(&cu.stream).0 + descs_off as u64;
        let px = self.cfg.pixels;
        // Frames decompressed on the GPU live in the device region, the rest in staging.
        let src_base: u64 = match (&gpu_out.frames, &cu.gpu) {
            _ if pooled || gpu_jpeg => 0,
            (true, Some(g)) => g.region.device_ptr(&cu.stream).0,
            _ => cu.dstage.device_ptr(&cu.stream).0,
        };
        let first = Aug {
            out: (h as u32, w as u32),
            ..self.aug
        };
        let outputs = std::iter::once(first).chain(self.augs[1..].iter().copied());
        for (k, (aug, out)) in outputs
            .zip(std::iter::once(&mut out).chain(&mut more))
            .enumerate()
        {
            use forebay_gpu::triton::Arg::{I32, Ptr};
            let (h, w) = aug.out;
            let grid = (
                slots as u32,
                (w * h).div_ceil(cu.kernel.meta.block.max(1)),
                if px == Pixels::RGB8 { 1 } else { px.channels },
            );
            let descs_ptr = descs_ptr + (k * slots * std::mem::size_of::<CropDesc>()) as u64;
            let (op, _w) = out.device_ptr_mut(&cu.stream);
            // (The descriptors three times: the kernel reads them as int64 / int32 / float32.)
            let mut args = vec![
                Ptr(src_base),
                Ptr(descs_ptr),
                Ptr(descs_ptr),
                Ptr(descs_ptr),
                Ptr(op),
                I32(w as i32),
                I32(h as i32),
                I32(aug.interp.mode()),
            ];
            if px != Pixels::RGB8 {
                args.push(I32(px.channels as i32));
            }
            // SAFETY: forebay.kernels.image.image_crop_resize(staging, d64, d32, df, out, dw, dh) for 8-bit RGB,
            // image_crop_resize_px(..., C) otherwise; every desc lies inside the uploaded staging bytes (16-byte
            // aligned for the latter); `out` holds batch * px.bytes() * h * w bytes.
            unsafe { cu.kernel.launch_raw(cu.stream.cu_stream(), grid, &args) }
                .map_err(Error::Other)?;
        }
        // GPU JPEG buffers: freed in the lane stream's order, after the kernel (which waited for the decode streams).
        for block in std::mem::take(&mut *b.jpeg_blocks.lock().unwrap()) {
            block.free_on(&cu.stream);
        }
        let extra = match (
            &cu.extra_pool,
            self.cfg.clips.as_ref().and_then(|c| c.extra.as_ref()),
        ) {
            (Some(pool), Some(x)) if gpu_out.extras.is_some() => {
                let (base, stride, rows, filter) = gpu_out.extras.unwrap();
                let dst = pool.get(&cu.stream)?;
                let g = cu.gpu.as_ref().expect("GPU extras imply GPU decode");
                let region = g.region.device_ptr(&cu.stream).0 + base as u64;
                let dptr = dst.device_ptr(&cu.stream).0;
                match filter {
                    forebay_codec::Filter::Shuffle { elem } => {
                        let n = (x.bytes / elem) as u64;
                        use forebay_gpu::triton::Arg::{I32, I64, Ptr};
                        let grid = (
                            (n as u32).div_ceil(g.unshuffle.meta.block.max(1)),
                            rows.len() as u32,
                            1,
                        );
                        // SAFETY: blob_unshuffle(in, out, n, elem, in_stride, out_stride): rows x
                        // stride bytes of decompressed region in, rows x bytes of the [B, bytes] out.
                        unsafe {
                            g.unshuffle.launch_raw(
                                cu.stream.cu_stream(),
                                grid,
                                &[
                                    Ptr(region),
                                    Ptr(dptr),
                                    I64(n as i64),
                                    I32(elem as i32),
                                    I64(stride as i64),
                                    I64(x.bytes as i64),
                                ],
                            )
                        }
                        .map_err(Error::Other)?;
                    }
                    _ => {
                        for c in 0..rows.len() {
                            // SAFETY: row c of the region (x.bytes decompressed) -> row c of dst.
                            unsafe {
                                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                                    dptr + (c * x.bytes) as u64,
                                    region + (c * stride) as u64,
                                    x.bytes,
                                    cu.stream.cu_stream(),
                                )
                            };
                        }
                    }
                }
                for (c, ok) in rows.iter().enumerate() {
                    if !ok || self.extra_zeroed(&b, c) {
                        // SAFETY: row c of the [B, bytes] output, after its writes on the stream.
                        unsafe {
                            cudarc::driver::sys::cuMemsetD8Async(
                                dptr + (c * x.bytes) as u64,
                                0,
                                x.bytes,
                                cu.stream.cu_stream(),
                            )
                        };
                    }
                }
                for c in 0..rows.len() {
                    let j = self.extra_src(&b, subs.as_deref(), c);
                    if j != c {
                        // SAFETY: rows j and c of the [B, bytes] output, after their writes on the stream (a
                        // substitute's row is never itself replaced).
                        unsafe {
                            cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                                dptr + (c * x.bytes) as u64,
                                dptr + (j * x.bytes) as u64,
                                x.bytes,
                                cu.stream.cu_stream(),
                            )
                        };
                    }
                }
                Some((dst, pool.clone(), rows.len(), x.bytes))
            }
            (Some(pool), Some(x)) => {
                let dst = pool.get(&cu.stream)?;
                let dptr = {
                    let (p, _s) = cudarc::driver::DevicePtr::device_ptr(&dst, &cu.stream);
                    p
                };
                let (src, _s) = cudarc::driver::DevicePtr::device_ptr(&cu.dstage, &cu.stream);
                let offs = b.extra_offs.lock().unwrap().clone();
                for c in 0..offs.len() {
                    let off = match self.extra_zeroed(&b, c) {
                        true => &None,
                        false => &offs[self.extra_src(&b, subs.as_deref(), c)],
                    };
                    let d = dptr + (c * x.bytes) as u64;
                    // SAFETY: the clip's decoded extra is x.bytes inside the uploaded staging bytes;
                    // the destination is clip c's row of the [B, bytes] buffer.
                    unsafe {
                        match off {
                            Some(o) => cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                                d,
                                src + *o as u64,
                                x.bytes,
                                cu.stream.cu_stream(),
                            ),
                            None => cudarc::driver::sys::cuMemsetD8Async(
                                d,
                                0,
                                x.bytes,
                                cu.stream.cu_stream(),
                            ),
                        };
                    }
                }
                Some((dst, pool.clone(), offs.len(), x.bytes))
            }
            _ => None,
        };
        let (mut r, ready) = self.seal(cu, b, (out, more), h, w, subs.as_deref())?;
        if let Some((dst, pool, n, bytes)) = extra {
            r.extra = Some(BatchTensor::Cuda(DeviceTensor::new(
                dst,
                pool,
                cu.stream.clone(),
                vec![n as i64, bytes as i64],
                DType::U8,
                ready,
                cu.ctx.ordinal() as i32,
            )));
        }
        Ok(r)
    }

    /// Record the batch's ready event, queue its staging buffer for retirement, wrap it up (and
    /// return the ready event, which the batch's other tensors share).
    fn seal(
        &mut self,
        cu: &mut LaneCuda,
        b: Arc<Batch>,
        (out, more): (CudaSlice<u8>, Vec<CudaSlice<u8>>),
        h: i32,
        w: i32,
        subs: Option<&[usize]>,
    ) -> Result<(ImageBatch, Arc<CudaEvent>)> {
        // (a failed example's fields are its substitute's, as its pixels are)
        let ex = subs;
        let rows = forebay_source::example::gather(&b.rows, ex);
        let fields = forebay_runtime::device::field_tensors(
            &self.cfg.fields,
            &rows,
            self.field_valid(self.valid(&b)),
            &self.field_shape(rows.len()),
            Some((&cu.ctx, &cu.stream, &mut cu.uploads)),
        )?;
        let ready = Arc::new(cu.ctx.new_event(None)?);
        ready.record(&cu.stream)?;
        let upload_done = cu.ctx.new_event(None)?;
        upload_done.record(&cu.stream)?;
        cu.inflight
            .push_back((upload_done, b.staging.clone(), cu.pending_status.take()));
        self.next += 1;
        let images = DeviceTensor::new(
            out,
            cu.pool.clone(),
            cu.stream.clone(),
            self.images_shape(&b, h, w),
            px_dtype(self.cfg.pixels),
            ready.clone(),
            cu.ctx.ordinal() as i32,
        );
        let more = more
            .into_iter()
            .zip(&cu.more_pools)
            .zip(&self.augs[1..])
            .map(|((out, pool), a)| {
                BatchTensor::Cuda(DeviceTensor::new(
                    out,
                    pool.clone(),
                    cu.stream.clone(),
                    self.images_shape(&b, a.out.0 as i32, a.out.1 as i32),
                    px_dtype(self.cfg.pixels),
                    ready.clone(),
                    cu.ctx.ordinal() as i32,
                ))
            })
            .collect();
        let mut r = self.batch_of(&b, BatchTensor::Cuda(images), more, subs);
        r.fields.extend(forebay_runtime::device::field_batch(
            fields,
            Some((&cu.ctx, &cu.stream, &ready)),
        )?);
        Ok((r, ready))
    }

    /// The field values of a batch of `valid` real samples: its images, or its clips' frames.
    fn field_valid(&self, valid: u64) -> usize {
        match &self.cfg.clips {
            Some(c) if c.frames > 0 => valid as usize * c.frames as usize,
            _ => valid as usize,
        }
    }

    /// A field's shape for `n` values: [n], or [clips, frames] (one value per frame).
    fn field_shape(&self, n: usize) -> Vec<i64> {
        match &self.cfg.clips {
            Some(c) if c.frames > 0 => vec![(n / c.frames as usize) as i64, c.frames as i64],
            _ => vec![n as i64],
        }
    }

    /// The batch's metadata around its images.
    fn batch_of(
        &self,
        b: &Batch,
        images: BatchTensor,
        more: Vec<BatchTensor>,
        subs: Option<&[usize]>,
    ) -> ImageBatch {
        // A failed example delivers its substitute's: row, position, epoch, label, draw and crop.
        let ex = subs;
        let rows = forebay_source::example::gather(&b.rows, ex);
        let positions = forebay_source::example::gather(&b.positions, ex);
        let draws = forebay_source::example::gather(&b.draws, ex);
        let keys = forebay_source::example::gather(&b.keys, ex);
        let loaded: Vec<u64> = b.sizes.iter().map(|s| s.load(Relaxed)).collect();
        let loaded = forebay_source::example::gather(&loaded, ex);
        self.planner.delivered(b.step);
        let valid = self.valid(b);
        // Items: the crop and flip each image drew, replayed from its size and draw key (the decode threads drew the
        // same: the draws depend only on them) for the batch's output size, so the batch carries them.
        // Each item's size is the one its decode read from the header (the manifest's when it was not read).
        let idx = &self.planner.model.idx;
        let shape = images.shape();
        let sizes: Vec<Option<(u32, u32)>> = rows
            .iter()
            .zip(&loaded)
            .map(|(&r, &s)| match s {
                0 => idx.size(r),
                v => Some(((v >> 32) as u32, v as u32)),
            })
            .collect();
        // (each output's crop and flip of every image: NaN and false for those of unknown size)
        let drawn = |aug: Aug| -> (Vec<[f32; 4]>, Vec<bool>) {
            let known: Vec<(u32, u32)> = sizes.iter().map(|s| s.unwrap_or((0, 0))).collect();
            Self::crops_of(aug, &known, &keys)
                .into_iter()
                .zip(&sizes)
                .map(|(c, s)| s.map_or(([f32::NAN; 4], false), |_| c))
                .unzip()
        };
        let replayed = sizes.iter().any(Option::is_some);
        let (crops, flips) = if b.units.is_empty() && shape.len() >= 2 && replayed {
            let out = (shape[shape.len() - 2] as u32, shape[shape.len() - 1] as u32);
            drawn(Aug { out, ..self.aug })
        } else {
            (forebay_source::example::gather(&b.crops, ex), Vec::new())
        };
        let more = more
            .into_iter()
            .zip(self.cfg.more.iter().zip(&self.augs[1..]))
            .map(|(images, (o, &aug))| {
                let (crops, flips) = if replayed {
                    drawn(aug)
                } else {
                    (vec![[f32::NAN; 4]; rows.len()], Vec::new())
                };
                OutputBatch {
                    name: o.name.clone(),
                    images,
                    crops,
                    flips,
                }
            })
            .collect();
        ImageBatch {
            step: b.step,
            images,
            fields: Vec::new(),
            image_sizes: match (&self.cfg.crop, &self.cfg.item_sizes) {
                (CropMode::ShortEdge(se), Some(sz)) if b.units.is_empty() => rows
                    .iter()
                    .zip(&draws)
                    .map(|(&r, &d)| {
                        let (w, h) = sz.get(r as usize).copied().unwrap_or((0, 0));
                        let (nw, nh) = se.item_size(self.aug.crop_seed(), d, w, h);
                        [nh as i64, nw as i64]
                    })
                    .collect(),
                _ => Vec::new(),
            },
            epochs: self.planner.epochs_of(&positions),
            positions,
            crops,
            flips,
            more,
            valid,
            units: if b.units.is_empty() {
                rows.clone()
            } else {
                forebay_source::example::gather(&b.units, ex)
            },
            rows,
            extra: None,
            zeroed: {
                let t = self.clip_frames(b);
                let z = b.zeroed.lock().unwrap();
                z.iter().filter(|&&s| s % t == 0).map(|&s| s / t).collect()
            },
            replaced: ex.map_or_else(Vec::new, |src| {
                // (per example: a clip's pairs are clip slots)
                let t = self.clip_frames(b);
                src.iter()
                    .step_by(t)
                    .enumerate()
                    .filter(|&(s, &j)| s != j / t && (s as u64) < valid)
                    .map(|(s, &j)| (s, j / t))
                    .collect()
            }),
            failures: {
                // (a clip is one example, however many of its frames failed)
                let t = self.clip_frames(b);
                let f = b.failed.lock().unwrap();
                let per: Vec<bool> = f.chunks(t).map(|c| c.iter().any(|&x| x)).collect();
                forebay_source::example::failed_examples(&per, valid as usize)
            },
        }
    }
}

impl LaneCuda {
    /// Plan the GPU decompression of the batch's staged FBZC blobs (before its upload): lay them out
    /// in the device region, point frame crops there, and stage the nvCOMP chunk tables, status
    /// slots and frame descriptors into the batch's staging so they upload with it.
    fn plan_gpu(&mut self, b: &Batch) -> Result<GpuOut> {
        let mut out = GpuOut::default();
        let Some(g) = self.gpu.as_mut() else {
            return Ok(out);
        };
        let frames = b.gpu_frames.lock().unwrap().clone();
        let extras = b.gpu_extras.lock().unwrap().clone();
        if frames.iter().all(Option::is_none) && extras.iter().all(Option::is_none) {
            return Ok(out);
        }
        let align = |n: usize| n.div_ceil(REGION_PAD) * REGION_PAD;
        // Region layout: [zero pad][extras: one row per clip][frames].
        let mut at = REGION_PAD;
        let mut blobs: Vec<(usize, &Staged)> = Vec::new();
        if let Some(st) = extras.iter().flatten().next() {
            let stride = align(st.header.total);
            out.extras = Some((
                at,
                stride,
                extras.iter().map(Option::is_some).collect(),
                st.header.filter,
            ));
            for (c, e) in extras.iter().enumerate() {
                if let Some(e) = e {
                    blobs.push((at + c * stride, e));
                }
            }
            at += stride * extras.len();
        }
        let mut images = Vec::new();
        {
            let mut descs = b.descs.lock().unwrap();
            for (slot, f) in frames.iter().enumerate() {
                if let Some(f) = f
                    && let forebay_codec::Filter::Rgb8 { width, height } = f.header.filter
                {
                    blobs.push((at, f));
                    images.push(forebay_gpu::kernels::Rgb8Image {
                        offset: at as u64,
                        width: width as i32,
                        height: height as i32,
                    });
                    descs[slot].offset = at as u64;
                    at += align(f.header.total);
                }
            }
        }
        out.frames = frames.iter().any(Option::is_some);
        if g.region.len() < at {
            g.region = self.stream.alloc_zeros::<u8>(at + at / 4)?;
        }
        let src = self.dstage.device_ptr(&self.stream).0;
        let dst = g.region.device_ptr(&self.stream).0;
        let mut chunks = Vec::new();
        let mut max_chunk = 1;
        for (ro, st) in &blobs {
            max_chunk = max_chunk.max(st.header.chunk);
            for (i, (off, len)) in st.chunks.iter().enumerate() {
                chunks.push((
                    src + *off as u64,
                    *len as usize,
                    dst + (*ro + i * st.header.chunk) as u64,
                    st.header.chunk_len(i),
                ));
            }
        }
        if g.zstd
            .as_ref()
            .is_none_or(|z| z.max_chunks() < chunks.len())
        {
            g.zstd = Some(
                forebay_gpu::nvcomp::ZstdBatch::new(
                    g.nvcomp.clone(),
                    &self.stream,
                    chunks.len() + chunks.len() / 4,
                    max_chunk,
                )
                .map_err(Error::Other)?,
            );
        }
        let full = || Error::Other("staging full for GPU decode tables: raise staging_mb".into());
        let words = forebay_gpu::nvcomp::table_words(&chunks);
        out.tables = stage_bytes(b, as_bytes(&words), 8).ok_or_else(full)?;
        out.statuses = stage_bytes(b, &vec![0u8; 4 * chunks.len()], 8).ok_or_else(full)?;
        out.chunks = chunks.len();
        if !images.is_empty() {
            out.images = stage_bytes(b, as_bytes(&images), 16).ok_or_else(full)?;
            out.n_images = images.len();
            out.max_width = images.iter().map(|m| m.width).max().unwrap_or(1) as u32;
        }
        Ok(out)
    }

    /// Queue the planned GPU decompression (after the batch's upload): one nvCOMP call for every
    /// chunk, the statuses back to staging (checked when the batch retires), the Rgb8 unfilter.
    fn run_gpu(&mut self, b: &Batch, plan: &GpuOut) -> Result<()> {
        let Some(g) = self.gpu.as_mut() else {
            return Ok(());
        };
        if plan.chunks == 0 {
            return Ok(());
        }
        let _s = forebay_core::trace::span(c"image.gpu_decode").arg("step", b.step);
        let base = self.dstage.device_ptr(&self.stream).0;
        g.zstd
            .as_mut()
            .unwrap()
            .decompress(
                &self.stream,
                plan.chunks,
                base + plan.tables as u64,
                base + plan.statuses as u64,
            )
            .map_err(Error::Other)?;
        // SAFETY: plan.chunks i32 statuses from the device copy of staging back to the same offset
        // of the (pinned) host staging, on the stream after the decompression.
        let r = unsafe {
            cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                b.staging.as_ptr().add(plan.statuses) as *mut std::ffi::c_void,
                base + plan.statuses as u64,
                4 * plan.chunks,
                self.stream.cu_stream(),
            )
        };
        if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("status copy: {r:?}")));
        }
        self.pending_status = Some((plan.statuses, plan.chunks));
        if plan.n_images > 0 {
            let dst = g.region.device_ptr(&self.stream).0;
            let imgs = base + plan.images as u64;
            use forebay_gpu::triton::Arg::Ptr;
            let grid = (
                plan.max_width.div_ceil(g.unfilter.meta.block.max(1)),
                plan.n_images as u32,
                1,
            );
            // (The descriptors twice: read as int64 / int32 views.)
            // SAFETY: blob_unfilter_rgb8(base, d64, d32): each descriptor's w x h x 3 bytes lie inside
            // the region (laid out in plan_gpu); the descriptors were uploaded with the staging.
            unsafe {
                g.unfilter.launch_raw(
                    self.stream.cu_stream(),
                    grid,
                    &[Ptr(dst), Ptr(imgs), Ptr(imgs)],
                )
            }
            .map_err(Error::Other)?;
        }
        Ok(())
    }
}

impl forebay_source::Batch for ImageBatch {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid as usize
    }
}

impl Engine for ImageLane {
    type Batch = ImageBatch;
    type Error = Error;

    /// The next batch, in step order. Blocks until its items are decoded; GPU work is queued, not waited for
    /// (consumers wait on the tensor's ready event).
    fn next_batch(&mut self) -> Result<ImageBatch> {
        if self.finished {
            return Err(Error::Other("image engine finished".into()));
        }
        self.deliver()
    }

    fn finish(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.finished, true) {
            return Ok(());
        }
        self.stop.stop();
        let mut late = None;
        if let Some(cu) = &self.cuda
            && let Err(e) = cu.stream.synchronize()
        {
            late = Some(e.into());
        }
        // (the delivered batches' uploads are complete: a corrupt chunk their GPU decompression reported surfaces
        // here, after the last batch)
        if let Some(e) = self.retire() {
            late.get_or_insert(Error::Read(e));
        }
        // The runtime's worker threads may be blocked in block_in_place; don't wait for them. The decode threads
        // end when the IO task's job sender goes.
        let rt = std::mem::replace(
            &mut self.rt,
            tokio::runtime::Builder::new_current_thread().build()?,
        );
        rt.shutdown_background();
        late.map_or(Ok(()), Err)
    }

    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

impl Drop for ImageLane {
    fn drop(&mut self) {
        log::debug!("image engine stopped before step {}", self.next);
        let _ = self.finish();
    }
}
/// A batch of an image lane started beside other sources ([`forebay_source::example::Policy::Report`]): its failed
/// items keep their slots, zeroed, and are reported to the join, which resolves them in every source at once.
pub struct ReportedImage {
    key: GroupKey,
    batch: ImageBatch,
}

impl ReportedImage {
    /// The batch as the lane delivered it (failed slots zeroed, nothing replaced).
    pub fn batch(&self) -> &ImageBatch {
        &self.batch
    }
}

impl forebay_source::Batch for ReportedImage {
    fn step(&self) -> u64 {
        self.batch.step
    }

    fn valid(&self) -> usize {
        self.batch.valid as usize
    }
}

/// `v` with each slot taken from its donor, when `v` holds one value per slot.
fn gather_slots<T: Clone>(v: &mut Vec<T>, src: &[usize]) {
    if v.len() == src.len() {
        *v = src.iter().map(|&j| v[j].clone()).collect();
    }
}

impl JoinPart for ReportedImage {
    type Delivered = ImageBatch;
    type Error = Error;

    fn key(&self) -> GroupKey {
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

    /// `Gather` copies each failed slot's image, extra bytes and fields from its donor on the lane's stream
    /// (in place: a donor never failed) and gathers the slots' identity, crops and flips; `Zero` zeroes its
    /// slots' image and extra bytes (their fields stay the planned examples': [`Decision::Zero`]).
    fn resolve(self, d: Decision<'_>, _cx: &mut Recovery) -> Result<ImageBatch> {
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
                b.images.copy_slots(&moves)?;
                if let Some(t) = &mut b.extra {
                    t.copy_slots(&moves)?;
                }
                for (_, t) in &mut b.fields {
                    t.copy_slots(&moves)?;
                }
                for o in &mut b.more {
                    o.images.copy_slots(&moves)?;
                    gather_slots(&mut o.crops, src);
                    gather_slots(&mut o.flips, src);
                }
                gather_slots(&mut b.positions, src);
                gather_slots(&mut b.rows, src);
                gather_slots(&mut b.crops, src);
                gather_slots(&mut b.flips, src);
                gather_slots(&mut b.epochs, src);
                gather_slots(&mut b.units, src);
                gather_slots(&mut b.image_sizes, src);
                b.replaced = moves.into_iter().filter(|&(i, _)| i < valid).collect();
            }
            Decision::Zero(slots) => {
                b.images.zero_slots(slots)?;
                for o in &mut b.more {
                    o.images.zero_slots(slots)?;
                }
                if let Some(t) = &mut b.extra {
                    t.zero_slots(slots)?;
                }
                b.zeroed = slots.to_vec();
            }
        }
        Ok(b)
    }
}

impl Reports for ImageLane {
    type Part = ReportedImage;

    /// The next batch as a join's part: only for a lane of items (not clips) opened with
    /// [`forebay_source::example::Policy::Report`].
    fn next_part(&mut self) -> Result<ReportedImage> {
        if self.cfg.failures != forebay_source::example::Policy::Report || self.cfg.clips.is_some()
        {
            return Err(Error::Other(
                "image engine: a join takes an engine of items that reports its failures".into(),
            ));
        }
        let batch = self.next_batch()?;
        Ok(ReportedImage {
            key: GroupKey {
                generation: self.generation,
                rank: self.cfg.rank.rank,
                step: batch.step,
                attempt: 0,
            },
            batch,
        })
    }
}

/// The GPU decoded pool's use stream for a window plan: each step's uses from `start`, keyed as the lane places
/// them, with each image's decoded bytes from its known size (0 when unknown: placed as a miss).
fn pool_uses(
    wp: Arc<forebay_plan::WindowPlan>,
    dp: u64,
    rank: u64,
    start: u64,
    sizes: Arc<Vec<(u32, u32)>>,
) -> forebay_runtime::decoded_pool::UseStream<forebay_runtime::decoded_pool::Key> {
    Box::new((start..).map(move |s| {
        let b = wp.rank_batch(s, dp, rank);
        b.uses
            .iter()
            .map(|u| {
                let (w, h) = sizes.get(u.unit as usize).copied().unwrap_or((0, 0));
                ((b.epoch, u.read, u.unit), w as u64 * h as u64 * 3)
            })
            .collect()
    }))
}

#[cfg(test)]
mod merge_tests {
    use super::{ImageConfig, Item, Items, Source, merge_arena, merge_batches};
    use forebay_plan::Shuffle;

    /// A block shuffle merges the reads of the batches that share a mixing window, as many as a quarter of the read
    /// arena holds; a tuned arena raises that, so large blocks can merge (Blocks(256, 16): 16 batches of 256).
    #[test]
    fn merge_groups_follow_the_tuned_arena() {
        let idx = Items::Owned(
            (0..50_000)
                .map(|i| Item {
                    object: 0,
                    offset: i * 60_000,
                    len: 60_000,
                    label: 0,
                })
                .collect(),
        );
        let mut cfg = ImageConfig::new(Source::File(std::path::PathBuf::from("unused")), 256);
        cfg.shuffle = Shuffle {
            block: 256,
            window: 16,
        };
        let default = merge_batches(&cfg, &idx, merge_arena(&cfg));
        assert_eq!(default, 4, "256 MiB / 4 over 256 x 60 KB per batch");
        cfg.tuning.read_arena = Some(1 << 30);
        assert_eq!(
            merge_batches(&cfg, &idx, merge_arena(&cfg)),
            16,
            "the whole window of 16 batches"
        );
    }
}

#[cfg(test)]
mod extra_tests {
    use super::{ExtraCodec, decode_extra};

    #[test]
    fn shuffle_zstd_roundtrip() {
        for elem in [1usize, 2, 4, 8] {
            let raw: Vec<u8> = (0..elem * 1000).map(|i| (i * 7 + i / 13) as u8).collect();
            let n = raw.len() / elem;
            let mut sh = vec![0u8; raw.len()];
            for i in 0..n {
                for k in 0..elem {
                    sh[k * n + i] = raw[i * elem + k];
                }
            }
            let z = zstd::bulk::compress(&sh, 3).unwrap();
            let mut out = vec![0u8; raw.len()];
            decode_extra(ExtraCodec::ShuffleZstd { elem }, &z, &mut out).unwrap();
            assert_eq!(out, raw, "elem {elem}");
            assert!(decode_extra(ExtraCodec::ShuffleZstd { elem }, &z, &mut out[..elem]).is_none());
        }
    }
}

#[cfg(test)]
mod planar_tests {
    use super::to_planar;

    /// The vectorised conversion writes what a per-pixel indexed loop writes, for whole rows and for a part of wider
    /// rows.
    #[test]
    fn to_planar_matches_the_indexed_loop() {
        for (w, h, stride) in [
            (224usize, 224usize, 224usize),
            (17, 5, 17),
            (1, 3, 1),
            (33, 1, 33),
            (17, 5, 40),
        ] {
            let px: Vec<u8> = (0..stride * h * 3)
                .map(|i| (i * 31 + i / 7) as u8)
                .collect();
            for flip in [false, true] {
                let plane = w * h;
                let mut want = vec![0u8; 3 * plane];
                for y in 0..h {
                    for x in 0..w {
                        let s = (y * stride + if flip { w - 1 - x } else { x }) * 3;
                        let o = y * w + x;
                        want[o] = px[s];
                        want[plane + o] = px[s + 1];
                        want[2 * plane + o] = px[s + 2];
                    }
                }
                let mut got = vec![0u8; 3 * plane];
                to_planar(&px, stride, &mut got, (w, h), flip);
                assert_eq!(got, want, "{w}x{h} of {stride} flip={flip}");
            }
        }
    }
}
