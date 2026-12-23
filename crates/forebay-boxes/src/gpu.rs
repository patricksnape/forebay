//! GPU decompression, a capability of a store of FBZC chunks (volumes): the workers copy each step's stored chunks
//! into its pinned staging once, however many boxes use them; the consumer uploads the staging with the frame
//! tables, nvCOMP decompresses every frame in one call, and the gather kernel (`forebay.kernels.patch.patch_gather`)
//! cuts each box from the decompressed chunks into the batch buffers (an image of `C` channels and a uint8 label).
//! A chunk the decoded pool keeps is decompressed into device memory of its own ([`DeviceChunk`]), and later steps
//! cut from it there.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::{Buf, Region};
use forebay_gpu::kernels::PatchChunkDesc;
use forebay_gpu::pinned::PinnedRegion;
use forebay_runtime::decoded_pool::Filler;

use crate::engine::Kept;
use crate::model::GPU_ALIGN;
use crate::store::Grid;
use crate::{Error, Result};

/// One stored FBZC blob in staging: its header and its frames' (staging offset, length).
pub(crate) struct StagedBlob {
    header: forebay_codec::Header,
    frames: Vec<(usize, u32)>,
}

/// A chunk's blobs in staging, one per array (None: not staged, gathered as pad).
pub(crate) struct StagedChunk {
    blobs: Vec<Option<StagedBlob>>,
    /// Its extent per box axis.
    size: [u32; 3],
}

/// A decompressed chunk that stays on the device: its blobs one after another, written on the lane's stream before
/// any later step reads them there.
pub(crate) struct DeviceChunk {
    data: CudaSlice<u8>,
    /// Its descriptor, with offsets into `data`.
    desc: PatchChunkDesc,
}

/// Where a step gets a chunk from.
pub(crate) enum GatherChunk<'a> {
    /// Decompressed for this step, and kept when the pool asks for it. None: not staged.
    Staged(Option<&'a StagedChunk>, Option<Filler<Kept>>),
    /// The pool's. None: its fill failed.
    Pooled(Option<Arc<Kept>>),
}

/// The alignment of a decompressed blob.
const BLOB_ALIGN: usize = 256;

/// A staged chunk whose blobs decompress to what the gather kernel reads: the bytes it takes and its descriptor,
/// with offsets from its start.
fn described(c: &StagedChunk) -> Option<(usize, PatchChunkDesc)> {
    let elem = |h: &forebay_codec::Header| match h.filter {
        forebay_codec::Filter::None => Some(0),
        forebay_codec::Filter::Shuffle { elem } => Some(elem as i32),
        forebay_codec::Filter::Rgb8 { .. } => None,
    };
    let [Some(image), Some(label), ..] = &c.blobs[..] else {
        return None;
    };
    let lab = image.header.total.next_multiple_of(BLOB_ALIGN);
    let desc = PatchChunkDesc {
        cs: c.size.map(|x| x as i32),
        img: 0,
        lab: lab as u64,
        img_elem: elem(&image.header)?,
        lab_elem: elem(&label.header)?,
        ok: 1,
    };
    Some((lab + label.header.total.next_multiple_of(BLOB_ALIGN), desc))
}

/// A slot's chunk table: its first chunk coordinate and extent along each axis (its chunks are the slot's, in C
/// order over that range).
#[derive(Clone, Copy)]
pub(crate) struct SlotGpu {
    c0: [i32; 3],
    tn: [i32; 3],
}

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
        // SAFETY: [start, start + need + GPU_ALIGN) was reserved for this blob alone inside the staging region
        // (cap <= its length); `at` stays inside it.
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

/// Stage a chunk's stored blobs (`None`: its read failed).
pub(crate) fn stage_chunk(
    grid: &Grid,
    chunk: u64,
    bufs: Option<&[Buf]>,
    staging: &PinnedRegion,
    used: &AtomicUsize,
    cap: usize,
) -> StagedChunk {
    let (_, e) = grid.chunk_box(chunk);
    StagedChunk {
        blobs: match bufs {
            Some(bs) => bs
                .iter()
                .map(|b| stage_fbzc(b, staging, used, cap))
                .collect(),
            None => Vec::new(),
        },
        size: [e[0] as u32, e[1] as u32, e[2] as u32],
    }
}

/// A slot's chunk table for a box at `start` of `size` in `grid`.
pub(crate) fn slot_table(grid: &Grid, start: &[i64], size: &[u64]) -> SlotGpu {
    let r = [0, 1, 2].map(|k| {
        let lo = start[k].max(0) as u64;
        let hi = (start[k] + size[k] as i64).min(grid.shape[k] as i64).max(0) as u64;
        (lo / grid.chunk[k], hi.div_ceil(grid.chunk[k]))
    });
    SlotGpu {
        c0: r.map(|(a, _)| a as i32),
        tn: r.map(|(a, b)| b.saturating_sub(a) as i32),
    }
}

/// The device state of GPU decompression: nVCOMP, its batch decompressor, the gather kernel, the device copy of
/// staging and the decompressed chunks.
pub(crate) struct BoxGpu {
    nvcomp: Arc<forebay_gpu::nvcomp::Nvcomp>,
    zstd: Option<forebay_gpu::nvcomp::ZstdBatch>,
    gather: forebay_gpu::triton::Kernel,
    dstage: CudaSlice<u8>,
    dec: Option<CudaSlice<u8>>,
}

/// One slot of a step as the gather sees it: its box's first voxel, volume dims and chunk size, its table and its
/// chunks (indices into the step's staged chunks), or None (a failed or padding slot: gathered as pad).
pub(crate) struct GatherSlot<'a> {
    pub start: [i64; 3],
    pub grid: &'a Grid,
    pub table: SlotGpu,
    pub chunks: Vec<usize>,
}

impl BoxGpu {
    pub fn new(
        ctx: &Arc<cudarc::driver::CudaContext>,
        stream: &Arc<CudaStream>,
        nvcomp_lib: Option<&std::path::Path>,
        stage_bytes: usize,
    ) -> Result<BoxGpu> {
        Ok(BoxGpu {
            nvcomp: forebay_gpu::nvcomp::Nvcomp::load(nvcomp_lib).map_err(Error::Other)?,
            zstd: None,
            gather: forebay_gpu::triton::load(ctx, "patch_gather")?,
            // SAFETY: written by the H2D of each step before any kernel reads it.
            dstage: unsafe { stream.alloc::<u8>(stage_bytes) }?,
            dec: None,
        })
    }

    /// Upload a step's staged chunks and tables, decompress every frame with one nvCOMP call, and gather the boxes
    /// into the batch buffers `pi` (image `[B, C, D, H, W]` of `es`-byte elements) and `pl` (label `[B, 1, D, H,
    /// W]`). A slot whose chunks were not all staged is marked in `failed`. Returns the statuses' (staging offset,
    /// frames), checked when the staging retires.
    #[allow(clippy::too_many_arguments)]
    pub fn batch(
        &mut self,
        stream: &Arc<CudaStream>,
        staging: &PinnedRegion,
        used: usize,
        chunks: Vec<GatherChunk<'_>>,
        slots: &[Option<GatherSlot<'_>>],
        failed: &mut [bool],
        size: [u32; 3],
        channels: u32,
        es: usize,
        pad: &[u8],
        out: (u64, u64),
    ) -> Result<(usize, usize)> {
        use forebay_gpu::kernels::PatchSlotDesc;

        let g = self;
        // Each chunk the step decompresses: into the pool's own memory, or at an offset of the step's.
        let mut cur = 0usize;
        let mut placed = Vec::with_capacity(chunks.len());
        for c in &chunks {
            placed.push(match c {
                GatherChunk::Staged(Some(s), keep) => described(s).map(|(bytes, desc)| {
                    let at = keep.is_none().then_some(cur);
                    cur += at.map_or(0, |_| bytes);
                    (bytes, desc, at)
                }),
                _ => None,
            });
        }
        if g.dec.as_ref().is_none_or(|d| d.len() < cur.max(1)) {
            // SAFETY: every byte the gather reads is written by the decompression first.
            g.dec = Some(unsafe { stream.alloc::<u8>(cur.max(1) + cur / 4) }?);
        }
        let dbase = g.dstage.device_ptr(stream).0;
        let decp = g.dec.as_ref().unwrap().device_ptr(stream).0;
        let mut frames = Vec::new();
        let mut max_frame = 1usize;
        // The pool's chunks are held until the gather that reads them is queued.
        let mut held: Vec<Arc<Kept>> = Vec::new();
        // (each chunk's descriptor once, with addresses, then copied into every slot's table that names it)
        let mut descs: Vec<Option<PatchChunkDesc>> = Vec::with_capacity(chunks.len());
        let at = |d: &PatchChunkDesc, base: u64| PatchChunkDesc {
            img: base + d.img,
            lab: base + d.lab,
            ..*d
        };
        for (c, place) in chunks.into_iter().zip(placed) {
            descs.push(match c {
                GatherChunk::Pooled(Some(kept)) => {
                    let Kept::Device(d) = &*kept else {
                        unreachable!("the pool of a lane that decompresses on the GPU");
                    };
                    let desc = at(&d.desc, d.data.device_ptr(stream).0);
                    held.push(kept);
                    Some(desc)
                }
                GatherChunk::Staged(Some(c), keep) => match place {
                    Some((bytes, desc, offset)) => {
                        let own = match offset {
                            // SAFETY: the decompression below writes it before any step reads it.
                            None => Some(unsafe { stream.alloc::<u8>(bytes) }?),
                            Some(_) => None,
                        };
                        let base = match (&own, offset) {
                            (Some(o), _) => o.device_ptr(stream).0,
                            (None, o) => decp + o.unwrap_or(0) as u64,
                        };
                        let made = at(&desc, base);
                        for (b, to) in c.blobs.iter().flatten().zip([made.img, made.lab]) {
                            max_frame = max_frame.max(b.header.chunk);
                            for (j, &(so, len)) in b.frames.iter().enumerate() {
                                frames.push((
                                    dbase + so as u64,
                                    len as usize,
                                    to + (j * b.header.chunk) as u64,
                                    b.header.chunk_len(j),
                                ));
                            }
                        }
                        if let (Some(data), Some(keep)) = (own, keep) {
                            let kept = Arc::new(Kept::Device(DeviceChunk { data, desc }));
                            held.push(kept.clone());
                            keep.put(kept);
                        }
                        Some(made)
                    }
                    None => None,
                },
                _ => None,
            });
        }
        // (the kernel reads offsets from one base: the lowest address)
        let decp = descs.iter().flatten().map(|d| d.img).min().unwrap_or(decp);
        for d in descs.iter_mut().flatten() {
            d.img -= decp;
            d.lab -= decp;
        }
        let mut sdesc = Vec::with_capacity(slots.len());
        let mut cdesc: Vec<PatchChunkDesc> = Vec::new();
        for (i, s) in slots.iter().enumerate() {
            let Some(s) = s else {
                sdesc.push(PatchSlotDesc::default());
                continue;
            };
            let table = cdesc.len() as i32;
            let mut ok = true;
            for &k in &s.chunks {
                match descs[k] {
                    Some(d) => cdesc.push(d),
                    None => {
                        ok = false;
                        // (not read: the kernel divides by its extents all the same)
                        cdesc.push(PatchChunkDesc {
                            cs: [1; 3],
                            ..Default::default()
                        });
                    }
                }
            }
            if !ok {
                failed[i] = true;
            }
            sdesc.push(PatchSlotDesc {
                start: s.start,
                dims: [0, 1, 2].map(|k| s.grid.shape[k] as i32),
                chunk: [0, 1, 2].map(|k| s.grid.chunk[k] as i32),
                c0: s.table.c0,
                tn: s.table.tn,
                table,
                valid: 1,
            });
        }
        // Tables, statuses and descriptors after the staged chunks, uploaded with them.
        let words = match frames.is_empty() {
            true => Vec::new(),
            false => forebay_gpu::nvcomp::table_words(&frames),
        };
        let mut at = used.next_multiple_of(64);
        let mut put = |bytes: &[u8], align: usize| -> Result<usize> {
            let o = at.next_multiple_of(align);
            if o + bytes.len() > staging.len() {
                return Err(Error::Other(
                    "box engine: GPU staging full (a bug: the bound is too small)".into(),
                ));
            }
            // SAFETY: [o, o + len) lies inside this step's staging, past every staged chunk.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.as_ptr().add(o), bytes.len())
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
        // SAFETY: staging [0, at) is initialised (chunks, then the tail just written); the staging outlives the
        // copy (kept until the upload's event completes); dstage holds at least the staging's bytes.
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(dbase, staging.as_ptr().cast(), at, stream.cu_stream())
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("H2D: {r:?}")));
        }
        if !frames.is_empty() {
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
                    staging.as_ptr().add(st_off).cast(),
                    dbase + st_off as u64,
                    4 * frames.len(),
                    stream.cu_stream(),
                )
            };
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("status copy: {r:?}")));
            }
        }
        let [pd, ph, pw] = size.map(|x| x as i32);
        let mut padv = 0u64;
        for (k, b) in pad.iter().enumerate().take(8) {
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
        // SAFETY: forebay.kernels.patch.patch_gather; descriptors and decompressed chunks were laid out above and
        // uploaded / decompressed on this stream; outputs are the batch buffers ([B, C, D, H, W] of es bytes,
        // [B, 1, D, H, W] u8) for sdesc.len() <= B slots.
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
                    Ptr(out.0),
                    Ptr(out.1),
                    I32(pd),
                    I32(ph),
                    I32(pw),
                    I32(channels as i32),
                    I32(es as i32),
                    I64(padv as i64),
                ],
            )
        }
        .map_err(Error::Other)?;
        drop(held);
        Ok((st_off, frames.len()))
    }
}
