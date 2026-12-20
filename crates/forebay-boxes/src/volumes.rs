//! Volumes (`forebay.tools.ingest_volumes`): each row is a volume, an image of `C` channels and a uint8 label over
//! one 3D chunk grid, each chunk compressed independently (FBZC), plus an index (`patch_index`, "FBVI": shape,
//! chunk offsets and the sorted voxel indices of every label value).
//!
//! The index is read for every volume when the store opens (small reads), so where a box lies
//! ([`crate::unit::BoxUnit::Boxes`]: a centre drawn by the label classes' odds) is known before any chunk is read.
use std::ops::Range;
use std::sync::Arc;

use forebay_core::Buf;
use forebay_core::arena::Arena;
use forebay_io::{Config as IoConfig, Read, Scheduler};
use forebay_plan::{ItemKeys, Op};
use forebay_runtime::dataset::Dataset;
use forebay_runtime::device::DType;
use forebay_runtime::rows::Locs;
use futures::StreamExt;

use crate::store::{ArrayLayout, ChunkKey, ChunkStore, Grid, Intensity, Out, value_bytes};
use crate::{Error, Result};

/// Draws of the box sampler (class, voxel, background retries).
const PATCH_OP: Op = Op::User(7);
/// Background draws tried before giving up on finding a background voxel.
const BG_TRIES: u32 = 256;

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
    /// Valid background voxels as runs (start, cumulative length through this run) of the linear index, when
    /// ingested with image_threshold (MONAI: label 0 and image > threshold); empty: every label-0 voxel is
    /// background.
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

    /// The volume's chunk grid (edge chunks hold only the voxels inside it).
    pub fn chunk_grid(&self) -> Grid {
        Grid::new(
            self.dims.iter().map(|&d| d as u64).collect(),
            self.chunk.iter().map(|&c| c as u64).collect(),
            true,
        )
        .expect("a parsed index has a 3D grid of non-empty chunks")
    }
}

/// Where a box's centre falls (MONAI's RandCropByPosNegLabel / RandCropByLabelClasses): the odds of a foreground
/// and a background centre, or per-class ratios.
#[derive(Debug, Clone, PartialEq)]
pub struct Centres {
    /// Foreground / background centre odds (RandCropByPosNegLabel pos, neg).
    pub pos: f64,
    pub neg: f64,
    /// Per-class centre ratios, index 0 = background (RandCropByLabelClasses); replaces pos / neg.
    pub ratios: Option<Vec<f64>>,
    /// A uniform voxel of the whole volume, whatever its label (`forebay.Anywhere`); replaces the odds.
    pub uniform: bool,
}

impl Default for Centres {
    fn default() -> Self {
        Centres {
            pos: 1.0,
            neg: 1.0,
            ratios: None,
            uniform: false,
        }
    }
}

/// One drawn box: the label value at its centre's class (0 = background), its centre and first voxel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchDraw {
    pub class: i32,
    pub centre: [u32; 3],
    pub start: [i64; 3],
}

/// The box of an item: a class by the configured odds (only classes present in the volume), a uniform voxel of it
/// (background: uniform voxels rejected while foreground), and the box of `size` around it shifted inside the
/// volume.
pub fn draw_patch(c: &Centres, size: [u32; 3], vi: &VolumeIndex, keys: &ItemKeys) -> PatchDraw {
    let n = vi.voxels();
    if c.uniform {
        // A uniform voxel; its class is the label there (0: background).
        let lin = ((keys.uniform(PATCH_OP, 1) * n as f64) as u64).min(n.saturating_sub(1));
        let class = vi
            .classes
            .iter()
            .position(|cl| cl.binary_search(&(lin as u32)).is_ok())
            .map_or(0, |i| i + 1);
        return place(vi, size, lin, class);
    }
    let fg: u64 = vi.classes.iter().map(|c| c.len() as u64).sum();
    let bg = vi.bg_runs.last().map_or(n - fg.min(n), |r| r.1);
    let k = vi.classes.len();
    let mut w = vec![0.0f64; k + 1];
    match &c.ratios {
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
                w[0] = c.neg.max(0.0);
            }
            if fg > 0 {
                for (wi, cl) in w[1..].iter_mut().zip(&vi.classes) {
                    *wi = c.pos.max(0.0) * cl.len() as f64 / fg as f64;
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
        let cl = &vi.classes[class - 1];
        let i = ((keys.uniform(PATCH_OP, 1) * cl.len() as f64) as usize).min(cl.len() - 1);
        cl[i] as u64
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
    place(vi, size, lin, class)
}

/// The box of `size` centred on voxel `lin`, shifted inside the volume.
fn place(vi: &VolumeIndex, size: [u32; 3], lin: u64, class: usize) -> PatchDraw {
    let centre = vi.coords(lin);
    let start = [0, 1, 2].map(|a| {
        let (c, p, d) = (centre[a] as i64, size[a] as i64, vi.dims[a] as i64);
        (c - p / 2).clamp(0, (d - p).max(0))
    });
    PatchDraw {
        class: class as i32,
        centre,
        start,
    }
}

/// What a volume store delivers besides the stored values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VolumeOut {
    /// Image value (stored units) outside the volume when a box is larger than it.
    pub pad_value: f64,
    /// Map the image to float32 (MONAI ScaleIntensityRange); None: the stored dtype.
    pub intensity: Option<Intensity>,
}

/// The volumes of a dataset as a chunk store: arrays `image` (`[C, D, H, W]` of the stored dtype) and `label`
/// (`[1, D, H, W]` uint8).
pub struct Volumes {
    objects: Arc<Vec<Arc<str>>>,
    /// Per volume: its image, label and patch_index blobs.
    locs: Arc<Locs>,
    index: Arc<Vec<VolumeIndex>>,
    grids: Vec<Grid>,
    arrays: Vec<ArrayLayout>,
}

impl Volumes {
    /// Open the volumes of `ds` (manifest columns `image`, `label` and `patch_index`): every volume's index is read
    /// here.
    pub fn open(
        ds: &Dataset,
        tuning: &forebay_runtime::Tuning,
        io_limit: usize,
        out: &VolumeOut,
        rt: &tokio::runtime::Runtime,
    ) -> Result<Self> {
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
        let objects: Vec<Arc<str>> = m.objects_at(&ds.uri);
        let locs = Locs::of(Arc::new(m), cols);
        let n = locs.len() as u64;
        if n == 0 {
            return Err(Error::Other(format!("no volumes in {}", ds.uri)));
        }
        // Every volume's index (small reads; the planner needs them all).
        let sched = Scheduler::new(
            ds.transport.clone(),
            Arena::heap(256 << 20),
            tuning.io(IoConfig {
                hedge: None,
                initial_limit: io_limit.max(32),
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
        let pad = value_bytes(dtype, out.pad_value);
        let arrays = vec![
            ArrayLayout {
                elem: dtype.size(),
                lead: channels as usize,
                fill: pad.clone(),
                pad,
                out: Out::Typed {
                    dtype,
                    lead: vec![channels as i64],
                },
                intensity: out.intensity,
            },
            ArrayLayout {
                elem: 1,
                lead: 1,
                fill: vec![0],
                pad: vec![0],
                out: Out::Typed {
                    dtype: DType::U8,
                    lead: vec![1],
                },
                intensity: None,
            },
        ];
        Ok(Volumes {
            grids: index.iter().map(VolumeIndex::chunk_grid).collect(),
            objects,
            locs: Arc::new(locs),
            index: Arc::new(index),
            arrays,
        })
    }

    /// Every volume's index, by row.
    pub fn index(&self) -> &Arc<Vec<VolumeIndex>> {
        &self.index
    }

    /// Volumes in the dataset.
    pub fn len(&self) -> u64 {
        self.locs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.locs.is_empty()
    }
}

impl ChunkStore for Volumes {
    fn arrays(&self) -> &[ArrayLayout] {
        &self.arrays
    }

    fn grid(&self, row: u64) -> &Grid {
        &self.grids[row as usize]
    }

    fn key(&self, row: u64, chunk: u64) -> ChunkKey {
        (row, chunk)
    }

    fn stored(&self, _key: ChunkKey) -> bool {
        true
    }

    fn reads(&self, (row, c): ChunkKey, out: &mut Vec<Read>) {
        let vi = &self.index[row as usize];
        let (li, ll) = (self.locs.at(row, 0), self.locs.at(row, 1));
        let r = vi.img_range(c as usize);
        out.push(Read::new(
            self.objects[li.0 as usize].clone(),
            li.1 + r.start..li.1 + r.end,
        ));
        let r = vi.lab_range(c as usize);
        out.push(Read::new(
            self.objects[ll.0 as usize].clone(),
            ll.1 + r.start..ll.1 + r.end,
        ));
    }

    fn row_reads(&self, row: u64) -> Vec<Read> {
        let l = self.locs.row(row);
        l[..2]
            .iter()
            .map(|x| Read::new(self.objects[x.0 as usize].clone(), x.1..x.1 + x.2 as u64))
            .collect()
    }

    fn row_bytes(&self, row: u64) -> u64 {
        self.locs.at(row, 0).2 as u64 + self.locs.at(row, 1).2 as u64
    }

    fn decoded_bytes(&self, (row, c): ChunkKey) -> u64 {
        let vi = &self.index[row as usize];
        self.grids[row as usize].chunk_elements(c)
            * (vi.channels as u64 * vi.dtype.size() as u64 + 1)
    }

    fn decode(
        &self,
        (row, c): ChunkKey,
        stored: &[Buf],
        out: &mut [Vec<u8>],
        scratch: &mut Vec<u8>,
    ) -> std::result::Result<(), String> {
        let vox = self.grids[row as usize].chunk_elements(c) as usize;
        for (a, (l, (b, o))) in self
            .arrays
            .iter()
            .zip(stored.iter().zip(out.iter_mut()))
            .enumerate()
        {
            o.resize(l.box_bytes(vox), 0);
            forebay_codec::decode_into(b, o, scratch).map_err(|e| {
                format!(
                    "chunk {c} ({}): {e}",
                    if a == 0 { "image" } else { "label" }
                )
            })?;
        }
        Ok(())
    }

    fn fbzc(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An FBVI index (as ingest_volumes writes it) of a volume with the given fg voxels (class 1).
    pub(crate) fn index(dims: [u32; 3], chunk: u32, fg: &[u32]) -> VolumeIndex {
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
    fn parse_and_grid() {
        let vi = index([40, 70, 33], 32, &[5, 700, 9000]);
        assert_eq!(vi.grid, [2, 3, 2]);
        assert_eq!(vi.classes[0], vec![5, 700, 9000]);
        let g = vi.chunk_grid();
        assert_eq!(g.chunk_box(11).1[..3], [8, 6, 1]);
    }

    #[test]
    fn draws_follow_odds_and_stay_inside() {
        let fg: Vec<u32> = (0..64u32).map(|i| 30_000 + i).collect();
        let vi = index([64, 64, 64], 32, &fg);
        let mut c = Centres {
            pos: 3.0,
            neg: 1.0,
            ratios: None,
            uniform: false,
        };
        let size = [16, 16, 16];
        let draws: Vec<PatchDraw> = (0..4000)
            .map(|i| draw_patch(&c, size, &vi, &keys(0, i)))
            .collect();
        let pos = draws.iter().filter(|d| d.class == 1).count() as f64 / 4000.0;
        assert!((pos - 0.75).abs() < 0.03, "{pos}");
        for d in &draws {
            let lin = (d.centre[0] * 64 + d.centre[1]) * 64 + d.centre[2];
            assert_eq!(d.class == 1, fg.binary_search(&lin).is_ok());
            assert!((0..3).all(|k| d.start[k] >= 0 && d.start[k] + 16 <= 64));
        }
        // Deterministic.
        assert_eq!(draw_patch(&c, size, &vi, &keys(0, 7)), draws[7]);
        // Ratios: background only.
        c.ratios = Some(vec![1.0, 0.0]);
        assert!((0..100).all(|i| draw_patch(&c, size, &vi, &keys(0, i)).class == 0));
        // Anywhere: uniform voxels, the class the label there.
        c.uniform = true;
        let any: Vec<PatchDraw> = (0..4000)
            .map(|i| draw_patch(&c, size, &vi, &keys(0, i)))
            .collect();
        assert!(any.iter().filter(|d| d.class == 1).count() < 20);
        for d in &any {
            let lin = (d.centre[0] * 64 + d.centre[1]) * 64 + d.centre[2];
            assert_eq!(d.class == 1, fg.binary_search(&lin).is_ok());
        }
    }

    #[test]
    fn small_volume_pads() {
        let vi = index([8, 40, 40], 32, &[]);
        let d = draw_patch(&Centres::default(), [16, 16, 16], &vi, &keys(1, 0));
        assert_eq!(d.class, 0);
        assert_eq!(d.start[0], 0);
    }
}
