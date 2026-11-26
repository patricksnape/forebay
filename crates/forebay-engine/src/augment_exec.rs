//! The fused augment stage run from Rust: per batch, the draws (forebay_plan::augment), one packed
//! parameter upload and the Triton kernels (forebay.kernels.augment through forebay_cuda::triton),
//! all on the caller's stream (PyTorch's current stream) with no Python in between. The Python
//! stage makes one call per batch and column (forebay.augment.fused uses it on CUDA; the
//! Triton-from-Python path stays as the reference).
//!
//! Parameter layout and kernel sequence are forebay.augment.fused's: the contrast means (MODE 0
//! partial sums + augment_mean) when a ColorJitter contrast is drawn, MODE 1 into the output (or a
//! float32 buffer when blurring, then two blur passes and augment_post).
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use forebay_core::Region;
use forebay_cuda::pinned::PinnedRegion;
use forebay_cuda::triton::{self, Arg, Kernel};
use forebay_plan::augment::{
    AugFlag, AugSpec, GeoOp, RaKind, RaSpec, augment_params, geometric_params, ra_geo_matrix,
    randaugment_draws,
};

use crate::device::DType;
use crate::{Error, Result};

const BLOCK: u32 = 1024;
const RING: usize = 4;

/// The augment kernels' variant suffix for an output dtype (float32 / bfloat16 / float16).
fn dtype_suffix(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        other => {
            return Err(Error::Other(format!(
                "augment output dtype: float32, bfloat16 or float16, got {other:?}"
            )));
        }
    })
}

/// The augment ops of a stage (normalised by the Python side).
#[derive(Clone, Debug)]
pub struct AugmentSpec {
    pub geo: Vec<GeoOp>,
    pub aug: AugSpec,
    pub seed: u64,
    /// Output element type: float32, bfloat16 or float16.
    pub out: DType,
    /// RandAugment, run first on the uint8 input (forebay.randaugment.apply_fused).
    pub ra: Option<RaSpec>,
}

/// A device allocation grown on demand (freed after the stream that used it drained).
struct DevBuf {
    ptr: u64,
    cap: usize,
}

impl DevBuf {
    fn ensure(&mut self, bytes: usize, stream: sys::CUstream) -> Result<u64> {
        if bytes <= self.cap {
            return Ok(self.ptr);
        }
        // SAFETY: plain driver allocation calls; the old block is freed only after the stream that
        // last used it has finished.
        unsafe {
            if self.ptr != 0 {
                ck(sys::cuStreamSynchronize(stream))?;
                ck(sys::cuMemFree_v2(self.ptr))?;
            }
            let mut p = 0u64;
            ck(sys::cuMemAlloc_v2(&mut p, bytes.max(256)))?;
            self.ptr = p;
        }
        self.cap = bytes.max(256);
        Ok(self.ptr)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: the executor's work is synchronised before it drops (AugmentExec::drop).
            unsafe {
                sys::cuMemFree_v2(self.ptr);
            }
        }
    }
}

fn ck(r: sys::CUresult) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Other(format!("augment: CUDA {r:?}")))
    }
}

/// One pinned staging slot: the packed parameters of a batch, reusable once its copy completed.
struct Slot {
    host: PinnedRegion,
    copied: Option<sys::CUevent>,
}

pub struct AugmentExec {
    ctx: Arc<CudaContext>,
    spec: AugmentSpec,
    main_part: Kernel,
    main_out: Kernel,
    main_f32: Kernel,
    mean: Kernel,
    blur: Kernel,
    post: Kernel,
    channel_mean: Kernel,
    occlude: Kernel,
    ra: Option<[Kernel; 4]>,
    ring: Vec<Slot>,
    next: usize,
    params: DevBuf,
    part: DevBuf,
    means: DevBuf,
    channel_means: DevBuf,
    tmp_a: DevBuf,
    tmp_b: DevBuf,
    ra_bufs: [DevBuf; 2],
    ra_hist: DevBuf,
    ra_lut: DevBuf,
    ra_mean: DevBuf,
    last_stream: sys::CUstream,
}

// SAFETY: the raw stream / event handles are only used under &mut self.
unsafe impl Send for AugmentExec {}

/// Packs host arrays at 8-byte aligned offsets (the layout forebay.geometric.to_device_many uses).
#[derive(Default)]
struct Pack {
    bytes: Vec<u8>,
}

impl Pack {
    fn put<T: Copy>(&mut self, v: &[T]) -> usize {
        let off = self.bytes.len().div_ceil(8) * 8;
        self.bytes.resize(off, 0);
        // SAFETY: T is a plain number type; its bytes are copied as is.
        let b = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        self.bytes.extend_from_slice(b);
        off
    }
}

impl AugmentExec {
    pub fn new(ctx: Arc<CudaContext>, spec: AugmentSpec) -> Result<Self> {
        ctx.bind_to_thread()?;
        let out = dtype_suffix(spec.out)?;
        let load = |n: &str| triton::load(&ctx, n);
        let mut ring = Vec::with_capacity(RING);
        for _ in 0..RING {
            ring.push(Slot {
                host: PinnedRegion::alloc(&ctx, 1 << 16)?,
                copied: None,
            });
        }
        Ok(AugmentExec {
            main_part: load("augment_main_part")?,
            main_out: load(&format!("augment_main_{out}"))?,
            main_f32: load("augment_main_f32")?,
            mean: load("augment_mean")?,
            blur: load("augment_blur")?,
            post: load(&format!("augment_post_{out}"))?,
            channel_mean: load(&format!("augment_channel_mean_{out}"))?,
            occlude: load(&format!("augment_occlude_{out}"))?,
            ra: match spec.ra {
                Some(_) => Some([
                    load("randaugment_hist")?,
                    load("randaugment_lut")?,
                    load("randaugment_mean")?,
                    load("randaugment_apply")?,
                ]),
                None => None,
            },
            ctx,
            spec,
            ring,
            next: 0,
            params: DevBuf { ptr: 0, cap: 0 },
            part: DevBuf { ptr: 0, cap: 0 },
            means: DevBuf { ptr: 0, cap: 0 },
            channel_means: DevBuf { ptr: 0, cap: 0 },
            tmp_a: DevBuf { ptr: 0, cap: 0 },
            tmp_b: DevBuf { ptr: 0, cap: 0 },
            ra_bufs: [DevBuf { ptr: 0, cap: 0 }, DevBuf { ptr: 0, cap: 0 }],
            ra_hist: DevBuf { ptr: 0, cap: 0 },
            ra_lut: DevBuf { ptr: 0, cap: 0 },
            ra_mean: DevBuf { ptr: 0, cap: 0 },
            last_stream: std::ptr::null_mut(),
        })
    }

    /// Output (height, width) for an (h, w) input: the crop size, else the input's.
    pub fn out_size(&self, h: u32, w: u32) -> (u32, u32) {
        self.spec
            .geo
            .iter()
            .rev()
            .find_map(|o| match o {
                GeoOp::ScaleCrop { size, .. } => Some(*size),
                _ => None,
            })
            .unwrap_or((h, w))
    }

    /// Augment `n_img` = positions x `frames` uint8 images [n_img, 3, h, w] (contiguous, at `x`)
    /// into `out` [n_img, 3, ch, cw] (the stage's dtype), column `column`, on `stream`; with
    /// `occlude`, Occlude's boxes are filled last (a clip's frames share its boxes).
    ///
    /// # Safety
    /// `x` must hold n_img x 3 x h x w bytes and `out` n_img x 3 x ch x cw elements of the stage's
    /// dtype, both device memory of this executor's context, valid until `stream` has run the work;
    /// `stream` belongs to that context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &mut self,
        x: u64,
        frames: u32,
        h: u32,
        w: u32,
        positions: &[u64],
        column: u32,
        out: u64,
        occlude: bool,
        stream: sys::CUstream,
    ) -> Result<()> {
        self.ctx.bind_to_thread()?;
        self.last_stream = stream;
        let n = positions.len();
        let n_img = (n as u32) * frames.max(1);
        let sp = &self.spec;
        let g = if sp.geo.is_empty() {
            None
        } else {
            Some(geometric_params(&sp.geo, sp.seed, positions, h, w).map_err(Error::Other)?)
        };
        let (ch, cw) = g.as_ref().map_or((h, w), |g| (g.ch, g.cw));
        let a = augment_params(&sp.aug, sp.seed, positions, ch, cw, column);
        // Flags (forebay.augment.fused's).
        let bit = |f: AugFlag| f as i32;
        let mut flags = 0i32;
        if let Some(g) = &g {
            flags |= bit(AugFlag::Geom);
            if g.affine {
                flags |= bit(AugFlag::Affine);
            }
        }
        if sp.aug.jitter.is_some() {
            flags |= bit(AugFlag::Cj);
        }
        if a.gray.iter().any(|&v| v) {
            flags |= bit(AugFlag::Gray);
        }
        if a.gamma.iter().any(|&v| v != 1.0) {
            flags |= bit(AugFlag::Gamma);
        }
        let blur = sp.aug.blur.is_some() && a.blur_on.iter().any(|&v| v);
        let epix = sp
            .aug
            .erase
            .as_ref()
            .is_some_and(|e| e.mode == forebay_plan::augment::EraseMode::Pixel);
        // Parameters, packed as fused() uploads them.
        let mut geo = vec![0f32; n * 15];
        if let Some(g) = &g {
            for i in 0..n {
                let (inv, ai) = (&g.inv[i], &g.affine_inv[i]);
                let row = &mut geo[i * 15..i * 15 + 15];
                for (k, v) in [
                    inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2],
                ]
                .iter()
                .enumerate()
                {
                    row[k] = *v as f32;
                }
                for (k, v) in [ai[0][0], ai[0][1], ai[0][2], ai[1][0], ai[1][1], ai[1][2]]
                    .iter()
                    .enumerate()
                {
                    row[6 + k] = *v as f32;
                }
                for c in 0..3 {
                    row[12 + c] = (g.fill[c] / 255.0) as f32;
                }
            }
        }
        let fac: Vec<f32> = a.cj_factors.iter().flatten().map(|&v| v as f32).collect();
        let ord: Vec<i32> = a.cj_order.iter().flatten().copied().collect();
        let gray: Vec<i32> = a.gray.iter().map(|&v| v as i32).collect();
        let gam: Vec<f32> = a.gamma.iter().map(|&v| v as f32).collect();
        let boxv: Vec<i32> = a.erase.iter().flatten().map(|&v| v as i32).collect();
        let ev: Vec<f32> = a.erase_value.iter().flatten().map(|&v| v as f32).collect();
        let key: Vec<i64> = a.erase_key.clone();
        let (mean, std) = sp
            .aug
            .normalize
            .as_ref()
            .map_or(([0.0; 3], [1.0; 3]), |n| (n.mean, n.std));
        let erase_value = sp
            .aug
            .erase
            .as_ref()
            .map_or([0.0; 3], |e| e.value.map(|v| v as f32));
        let norm: Vec<f32> = mean
            .iter()
            .chain(&std)
            .chain(&erase_value)
            .copied()
            .collect();
        let on: Vec<i32> = a.blur_on.iter().map(|&v| v as i32).collect();
        let sig: Vec<f32> = a.sigma.iter().map(|&v| v as f32).collect();
        let mut pk = Pack::default();
        // RandAugment layers (per image: a clip's frames share their sample's draws).
        struct Layer {
            need: usize,
            args: usize,
            kind: usize,
            mats: usize,
            args32: usize,
            codes: usize,
            any_need: bool,
            any_lut: bool,
        }
        let mut layers: Vec<Layer> = Vec::new();
        let mut fill_off = 0;
        if let Some(ra) = &sp.ra {
            let d = randaugment_draws(ra, sp.seed, positions);
            let t = frames.max(1) as usize;
            fill_off = pk.put(&ra.fill);
            #[allow(clippy::needless_range_loop)] // (layer j of every sample's draws)
            for j in 0..ra.n as usize {
                let per = |i: usize| d[i / t][j];
                let imgs = n * t;
                if (0..imgs).all(|i| per(i).0.is_none()) {
                    continue; // (no image applies an op in this layer)
                }
                let ops: Vec<_> = (0..imgs).map(|i| per(i).0).collect();
                let args: Vec<f64> = (0..imgs).map(|i| per(i).1).collect();
                let kind: Vec<i32> = ops
                    .iter()
                    .map(|o| o.map_or(RaKind::Skip, |o| o.kind()) as i32)
                    .collect();
                let mut mats = vec![0f64; imgs * 6];
                for (i, o) in ops.iter().enumerate() {
                    if let Some(o) = o.filter(|o| o.kind() == RaKind::Geo) {
                        mats[i * 6..i * 6 + 6]
                            .copy_from_slice(&ra_geo_matrix(o, args[i], w as f64, h as f64));
                    }
                }
                let need: Vec<i32> = ops
                    .iter()
                    .map(|o| o.is_some_and(|o| o.needs_hist()) as i32)
                    .collect();
                let codes: Vec<i32> = ops
                    .iter()
                    .map(|o| o.map_or(0, |o| o.lut() as i32))
                    .collect();
                let args32: Vec<f32> = args.iter().map(|&a| a as f32).collect();
                layers.push(Layer {
                    any_need: need.iter().any(|&v| v != 0),
                    any_lut: kind.contains(&(RaKind::Lut as i32)),
                    need: pk.put(&need),
                    args: pk.put(&args),
                    kind: pk.put(&kind),
                    mats: pk.put(&mats),
                    args32: pk.put(&args32),
                    codes: pk.put(&codes),
                });
            }
        }
        let o = [
            pk.put(&geo),
            pk.put(&fac),
            pk.put(&ord),
            pk.put(&gray),
            pk.put(&gam),
            pk.put(&boxv),
            pk.put(&ev),
            pk.put(&key),
            pk.put(&norm),
            pk.put(&on),
            pk.put(&sig),
        ];
        // Occlude's boxes per image (a clip's frames repeat its sample's boxes).
        let m_boxes = a.occlude.first().map_or(0, |v| v.len());
        let occluded = occlude && a.occlude.iter().flatten().any(|b| b[2] > 0);
        let boxes_off = occluded.then(|| {
            let t = frames.max(1) as usize;
            let bx: Vec<i64> = (0..n * t)
                .flat_map(|i| a.occlude[i / t].iter().flatten().copied())
                .collect();
            pk.put(&bx)
        });
        // Upload through the next pinned slot (reused only once its last copy completed).
        let slot = &mut self.ring[self.next];
        self.next = (self.next + 1) % RING;
        // SAFETY: driver calls on handles this executor owns; the slot's host bytes are written only
        // after its previous copy finished (event synchronised).
        unsafe {
            if let Some(ev) = slot.copied.take() {
                ck(sys::cuEventSynchronize(ev))?;
                ck(sys::cuEventDestroy_v2(ev))?;
            }
            if slot.host.len() < pk.bytes.len() {
                slot.host = PinnedRegion::alloc(&self.ctx, pk.bytes.len().next_power_of_two())?;
            }
            std::ptr::copy_nonoverlapping(pk.bytes.as_ptr(), slot.host.as_ptr(), pk.bytes.len());
        }
        let dp = self.params.ensure(pk.bytes.len(), stream)?;
        // SAFETY: as above; the device buffer is used in stream order only.
        unsafe {
            ck(sys::cuMemcpyHtoDAsync_v2(
                dp,
                slot.host.as_ptr() as *const std::ffi::c_void,
                pk.bytes.len(),
                stream,
            ))?;
            let mut ev = std::ptr::null_mut();
            ck(sys::cuEventCreate(
                &mut ev,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            ))?;
            ck(sys::cuEventRecord(ev, stream))?;
            slot.copied = Some(ev);
        }
        let p = |k: usize| Arg::Ptr(dp + o[k] as u64);
        // RandAugment, layer by layer (ping-pong; the input is never written).
        let mut x = x;
        if let Some(rk) = &self.ra {
            let bytes = n_img as usize * 3 * (h * w) as usize;
            let bufs = [
                self.ra_bufs[0].ensure(bytes, stream)?,
                self.ra_bufs[1].ensure(bytes, stream)?,
            ];
            let hist = self.ra_hist.ensure(n_img as usize * 4 * 256 * 4, stream)?;
            let lut = self.ra_lut.ensure(n_img as usize * 3 * 256, stream)?;
            let rmean = self.ra_mean.ensure(n_img as usize * 4, stream)?;
            let nb_in = (h * w).div_ceil(BLOCK);
            let q = |off: usize| Arg::Ptr(dp + off as u64);
            for (li, l) in layers.iter().enumerate() {
                // SAFETY: buffers sized above; arguments follow forebay.kernels.randaugment's signatures.
                unsafe {
                    ck(sys::cuMemsetD8Async(
                        hist,
                        0,
                        n_img as usize * 4 * 256 * 4,
                        stream,
                    ))?;
                    if l.any_need {
                        rk[0]
                            .launch_raw(
                                stream,
                                (n_img, nb_in, 1),
                                &[
                                    Arg::Ptr(x),
                                    Arg::Ptr(hist),
                                    q(l.need),
                                    Arg::I32((h * w) as i32),
                                ],
                            )
                            .map_err(Error::Other)?;
                    }
                    if l.any_lut {
                        rk[1]
                            .launch_raw(
                                stream,
                                (n_img, 3, 1),
                                &[Arg::Ptr(hist), q(l.codes), q(l.args), Arg::Ptr(lut)],
                            )
                            .map_err(Error::Other)?;
                    }
                    rk[2]
                        .launch_raw(
                            stream,
                            (n_img, 1, 1),
                            &[Arg::Ptr(hist), Arg::Ptr(rmean), Arg::I32((h * w) as i32)],
                        )
                        .map_err(Error::Other)?;
                    let dst = bufs[li % 2];
                    rk[3]
                        .launch_raw(
                            stream,
                            (n_img, nb_in, 1),
                            &[
                                Arg::Ptr(x),
                                Arg::Ptr(dst),
                                q(l.kind),
                                q(l.args32),
                                Arg::Ptr(rmean),
                                Arg::Ptr(lut),
                                q(l.mats),
                                q(fill_off),
                                Arg::I32(h as i32),
                                Arg::I32(w as i32),
                            ],
                        )
                        .map_err(Error::Other)?;
                    x = dst;
                }
            }
        }
        let nb = (ch * cw).div_ceil(BLOCK);
        let means = self.means.ensure(n_img as usize * 4, stream)?;
        // SAFETY: zeroing the means (no contrast drawn: the kernels read zeros).
        unsafe { ck(sys::cuMemsetD8Async(means, 0, n_img as usize * 4, stream))? };
        let base = |xp: u64, outp: u64, part: u64, f: i32| {
            vec![
                Arg::Ptr(xp),
                Arg::Ptr(outp),
                Arg::Ptr(part),
                Arg::Ptr(means),
                p(0),
                p(1),
                p(2),
                p(3),
                p(4),
                p(5),
                p(8),
                p(6),
                p(7),
                Arg::I32(h as i32),
                Arg::I32(w as i32),
                Arg::I32(ch as i32),
                Arg::I32(cw as i32),
                Arg::I32(frames.max(1) as i32),
                Arg::I32(nb as i32),
                Arg::I32(f),
            ]
        };
        let contrast = sp.aug.jitter.is_some() && a.cj_order.iter().flatten().any(|&c| c == 1);
        // SAFETY: arguments follow each kernel's signature; buffers hold what the grids touch.
        unsafe {
            if contrast {
                let part = self.part.ensure(n_img as usize * nb as usize * 4, stream)?;
                self.main_part
                    .launch_raw(stream, (n_img, nb, 1), &base(x, x, part, flags))
                    .map_err(Error::Other)?;
                self.mean
                    .launch_raw(
                        stream,
                        (n_img, 1, 1),
                        &[
                            Arg::Ptr(part),
                            Arg::Ptr(means),
                            Arg::I32(nb as i32),
                            Arg::F32(1.0 / (ch * cw) as f32),
                        ],
                    )
                    .map_err(Error::Other)?;
            }
            let mut f1 = flags;
            if !blur {
                if sp.aug.normalize.is_some() {
                    f1 |= bit(AugFlag::Norm);
                }
                if sp.aug.erase.is_some() {
                    f1 |= bit(AugFlag::Erase);
                }
            }
            if epix {
                f1 |= bit(AugFlag::Epix);
            }
            let plane = n_img as usize * 3 * (ch * cw) as usize * 4;
            if !blur {
                self.main_out
                    .launch_raw(stream, (n_img, nb, 1), &base(x, out, means, f1))
                    .map_err(Error::Other)?;
            } else {
                let ta = self.tmp_a.ensure(plane, stream)?;
                let tb = self.tmp_b.ensure(plane, stream)?;
                self.main_f32
                    .launch_raw(stream, (n_img, nb, 1), &base(x, ta, means, f1))
                    .map_err(Error::Other)?;
                let k = sp.aug.blur.as_ref().map_or(1, |b| b.kernel_size);
                for (src, dst, axis) in [(ta, tb, 0), (tb, ta, 1)] {
                    self.blur
                        .launch_raw(
                            stream,
                            (n_img * 3, nb, 1),
                            &[
                                Arg::Ptr(src),
                                Arg::Ptr(dst),
                                p(9),
                                p(10),
                                Arg::I32(ch as i32),
                                Arg::I32(cw as i32),
                                Arg::I32(frames.max(1) as i32),
                                Arg::I32(axis),
                                Arg::I32(k),
                            ],
                        )
                        .map_err(Error::Other)?;
                }
                let mut pf = 0;
                if sp.aug.normalize.is_some() {
                    pf |= bit(AugFlag::Norm);
                }
                if sp.aug.erase.is_some() {
                    pf |= bit(AugFlag::Erase);
                }
                if epix {
                    pf |= bit(AugFlag::Epix);
                }
                self.post
                    .launch_raw(
                        stream,
                        (n_img, nb, 1),
                        &[
                            Arg::Ptr(ta),
                            Arg::Ptr(out),
                            p(5),
                            p(8),
                            p(6),
                            p(7),
                            Arg::I32(ch as i32),
                            Arg::I32(cw as i32),
                            Arg::I32(frames.max(1) as i32),
                            Arg::I32(pf),
                        ],
                    )
                    .map_err(Error::Other)?;
            }
        }
        if let Some(off) = boxes_off {
            let cm = self.channel_means.ensure(n_img as usize * 3 * 4, stream)?;
            let plane = (ch * cw) as i64;
            // SAFETY: `out` is the contiguous [n_img, 3, ch, cw] output; the boxes were uploaded with
            // the parameters (n_img x m_boxes x 4 int64).
            unsafe {
                self.channel_mean
                    .launch_raw(
                        stream,
                        (n_img * 3, 1, 1),
                        &[Arg::Ptr(out), Arg::Ptr(cm), Arg::I32(plane as i32)],
                    )
                    .map_err(Error::Other)?;
                self.occlude
                    .launch_raw(
                        stream,
                        (n_img, (ch * cw).div_ceil(BLOCK), 1),
                        &[
                            Arg::Ptr(out),
                            Arg::Ptr(cm),
                            Arg::Ptr(dp + off as u64),
                            Arg::I32(m_boxes as i32),
                            Arg::I32(3),
                            Arg::I32(ch as i32),
                            Arg::I32(cw as i32),
                            Arg::I64(3 * plane),
                            Arg::I64(plane),
                            Arg::I64(cw as i64),
                            Arg::I64(1),
                        ],
                    )
                    .map_err(Error::Other)?;
            }
        }
        Ok(())
    }
}

impl Drop for AugmentExec {
    fn drop(&mut self) {
        // SAFETY: drain the last stream before the buffers (DevBuf) and pinned slots are freed.
        unsafe {
            if !self.last_stream.is_null() {
                sys::cuStreamSynchronize(self.last_stream);
            }
            for s in &mut self.ring {
                if let Some(ev) = s.copied.take() {
                    sys::cuEventDestroy_v2(ev);
                }
            }
        }
    }
}
