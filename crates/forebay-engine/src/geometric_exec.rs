//! The geometric targets run from Rust: per batch, the geometric draws (forebay_plan::augment, the
//! same ones the augment stage makes for its columns), one packed parameter upload and one Triton
//! kernel per target (forebay.kernels.geometric), on the caller's stream. Framework-neutral: the
//! targets are raw device views (pointer, dtype, shape, element strides), whichever array library
//! owns them.
//!
//! Roles: Image / Mask / Depth / VectorField resample through geometric_warp (nearest for masks;
//! vector fields through the forward linear map; Image's 3 channels take the affine fill);
//! Points / Boxes map through the forward matrix (HFlip's pairs swap a flipped sample's points;
//! boxes enclose their mapped corners); Intrinsics follow the image (K' = T(-1/2) F T(1/2) K).
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::augment::{GeoOp, M3, Role, WarpFlag, geometric_params, inv3, matmul};

use crate::device::DType;
use crate::exec_buf::{Pack, StreamFence, Uploader};
use crate::{Error, Result};

/// A target's device memory: `shape` / `strides` (in elements) as the role reads it: dense roles
/// [images, C, H, W] (any strides), Points / Boxes float32 contiguous [samples, ..., D],
/// Intrinsics contiguous [samples, 3, 3].
#[derive(Clone, Debug)]
pub struct View {
    pub ptr: u64,
    pub dtype: DType,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

/// One target column: its role, input and output (the output has the input's dtype; dense
/// outputs are [images, C, ch, cw]).
#[derive(Clone, Debug)]
pub struct Target {
    pub role: Role,
    pub src: View,
    pub dst: View,
}

pub struct GeometricExec {
    /// (First: dropped first, waiting for the last batch before the buffers go.)
    fence: StreamFence,
    ctx: Arc<CudaContext>,
    ops: Vec<GeoOp>,
    seed: u64,
    /// HFlip's point pairs (empty: no swaps).
    pairs: Vec<(u32, u32)>,
    upload: Uploader,
}

// SAFETY: the executor's raw handles are used only under its owner's lock (one batch at a time).
unsafe impl Send for GeometricExec {}

fn warp_suffix(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::U8 => "u8",
        DType::U16 => "u16",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        other => {
            return Err(Error::Other(format!(
                "geometric: dense targets of {} are not supported",
                other.name()
            )));
        }
    })
}

fn check(cond: bool, what: impl FnOnce() -> String) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(Error::Other(format!("geometric: {}", what())))
    }
}

impl GeometricExec {
    pub fn new(ctx: Arc<CudaContext>, ops: Vec<GeoOp>, seed: u64) -> Result<Self> {
        ctx.bind_to_thread()?;
        let pairs = ops
            .iter()
            .flat_map(|o| match o {
                GeoOp::HFlip { pairs, .. } => pairs.clone(),
                _ => Vec::new(),
            })
            .collect();
        Ok(GeometricExec {
            fence: StreamFence::default(),
            upload: Uploader::new(&ctx)?,
            ctx,
            ops,
            seed,
            pairs,
        })
    }

    /// Transform `targets` of a batch of `positions` (inputs h x w; dense targets hold
    /// positions x `frames` images, a clip's frames sharing its draw) on `stream`.
    ///
    /// # Safety
    /// Every view must be device memory of this executor's context matching its shape, strides and
    /// dtype (outputs sized as [`Target`] says), valid until `stream` has run the work; `stream`
    /// belongs to that context.
    pub unsafe fn run(
        &mut self,
        targets: &[Target],
        positions: &[u64],
        frames: u32,
        h: u32,
        w: u32,
        stream: sys::CUstream,
    ) -> Result<()> {
        self.fence.enter(stream)?;
        // SAFETY: the caller's guarantees, passed on.
        let r = unsafe { self.run_batch(targets, positions, frames, h, w, stream) };
        self.fence.leave()?;
        r
    }

    /// [`Self::run`]'s work, between the fence's enter and leave.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_batch(
        &mut self,
        targets: &[Target],
        positions: &[u64],
        frames: u32,
        h: u32,
        w: u32,
        stream: sys::CUstream,
    ) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let n = positions.len();
        let t = frames.max(1) as usize;
        let g = geometric_params(&self.ops, self.seed, positions, h, w).map_err(Error::Other)?;
        let (ch, cw) = (g.ch as i64, g.cw as i64);
        let mut pk = Pack::default();
        let mut offs = Vec::with_capacity(targets.len());
        for tg in targets {
            let (src, dst) = (&tg.src, &tg.dst);
            check(src.dtype == dst.dtype, || {
                format!("{:?}: output dtype differs from the input's", tg.role)
            })?;
            match tg.role {
                Role::Image | Role::Mask | Role::Depth | Role::VectorField => {
                    check(
                        src.shape.len() == 4
                            && src.strides.len() == 4
                            && dst.strides.len() == 4
                            && src.shape[0] == (n * t) as i64
                            && src.shape[2] == h as i64
                            && src.shape[3] == w as i64
                            && dst.shape == [src.shape[0], src.shape[1], ch, cw],
                        || format!("{:?}: views {:?} -> {:?}", tg.role, src.shape, dst.shape),
                    )?;
                    let c = src.shape[1];
                    let mut prm = vec![0f64; n * t * 19];
                    for i in 0..n * t {
                        let s = i / t;
                        let p = &mut prm[i * 19..i * 19 + 19];
                        let (inv, ai) = (&g.inv[s], &g.affine_inv[s]);
                        p[..3].copy_from_slice(&inv[0]);
                        p[3..6].copy_from_slice(&inv[1]);
                        p[6..9].copy_from_slice(&ai[0]);
                        p[9..12].copy_from_slice(&ai[1]);
                        if tg.role == Role::VectorField {
                            // The forward linear map: the affine's, then the drawn scale and flips
                            // (RAFT scales flow by the draw, not the rounded size); float32 values.
                            let a = inv3(ai);
                            let (sx, sy) = (g.sx[s] * g.fx[s], g.sy[s] * g.fy[s]);
                            for (k, v) in [a[0][0] * sx, a[0][1] * sy, a[1][0] * sx, a[1][1] * sy]
                                .into_iter()
                                .enumerate()
                            {
                                p[12 + k] = v as f32 as f64;
                            }
                        }
                        if tg.role == Role::Image && c == 3 {
                            let scale = if src.dtype == DType::U8 { 1.0 } else { 255.0 };
                            for k in 0..3 {
                                p[16 + k] = g.fill[k] / scale;
                            }
                        }
                    }
                    offs.push(pk.put(&prm));
                }
                Role::Points | Role::Boxes => {
                    let d = *src.shape.last().unwrap_or(&0);
                    let rows: i64 = src.shape.iter().product::<i64>() / d.max(1);
                    check(
                        src.dtype == DType::F32
                            && src.shape.first() == Some(&(n as i64))
                            && src.shape.len() >= 2
                            && d >= if tg.role == Role::Points { 2 } else { 4 }
                            && dst.shape == src.shape,
                        || {
                            format!(
                                "{:?}: float32 [samples, ..., D] views, got {:?} {:?}",
                                tg.role, src.dtype, src.shape
                            )
                        },
                    )?;
                    let fwd: Vec<f32> = g
                        .fwd
                        .iter()
                        .flatten()
                        .flatten()
                        .map(|&v| v as f32)
                        .collect();
                    let mut o = vec![pk.put(&fwd)];
                    if tg.role == Role::Points {
                        let k = src.shape[src.shape.len() - 2];
                        let mut perm: Vec<i32> = (0..k as i32).collect();
                        for &(a, b) in &self.pairs {
                            check((a as i64) < k && (b as i64) < k, || {
                                format!("HFlip pair ({a}, {b}) out of range for {k} points")
                            })?;
                            perm.swap(a as usize, b as usize);
                        }
                        let flip: Vec<i32> =
                            g.fx.iter()
                                .map(|&f| (f < 0.0 && !self.pairs.is_empty()) as i32)
                                .collect();
                        o.push(pk.put(&flip));
                        o.push(pk.put(&perm));
                        o.push(k as usize);
                    }
                    o.push(rows as usize);
                    offs.extend(o);
                }
                Role::Intrinsics => {
                    check(
                        matches!(src.dtype, DType::F32 | DType::F64)
                            && src.shape == [n as i64, 3, 3]
                            && dst.shape == src.shape,
                        || {
                            format!(
                                "Intrinsics: float32 / float64 [samples, 3, 3], got {:?} {:?}",
                                src.dtype, src.shape
                            )
                        },
                    )?;
                    // OpenCV pixel centres sit at integer coordinates, forebay's at + 0.5.
                    let shift = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
                    let m: Vec<f64> = g
                        .fwd
                        .iter()
                        .flat_map(|f| matmul(&matmul(&shift(-0.5), f), &shift(0.5)))
                        .flatten()
                        .collect();
                    offs.push(pk.put(&m));
                }
            }
        }
        let dp = self.upload.upload(&pk, stream)?;
        let at = |off: usize| Arg::Ptr(dp + off as u64);
        let mut o = offs.into_iter();
        for tg in targets {
            let (src, dst) = (&tg.src, &tg.dst);
            match tg.role {
                Role::Image | Role::Mask | Role::Depth | Role::VectorField => {
                    let k = triton::load(
                        &self.ctx,
                        &format!("geometric_warp_{}", warp_suffix(src.dtype)?),
                    )?;
                    let mut flags = 0;
                    if tg.role == Role::Mask {
                        flags |= WarpFlag::Nearest as i32;
                    }
                    if tg.role == Role::VectorField {
                        flags |= WarpFlag::Vector as i32;
                    }
                    if g.affine {
                        flags |= WarpFlag::Affine as i32;
                    }
                    let (ss, ds) = (&src.strides, &dst.strides);
                    let grid = (
                        src.shape[0] as u32,
                        ((ch * cw) as u32).div_ceil(k.meta.block.max(1)),
                        1,
                    );
                    // SAFETY: the caller guarantees the views; the parameters were uploaded above.
                    unsafe {
                        k.launch_raw(
                            stream,
                            grid,
                            &[
                                Arg::Ptr(src.ptr),
                                Arg::Ptr(dst.ptr),
                                at(o.next().unwrap()),
                                Arg::I32(src.shape[1] as i32),
                                Arg::I32(h as i32),
                                Arg::I32(w as i32),
                                Arg::I32(ch as i32),
                                Arg::I32(cw as i32),
                                Arg::I64(ss[0]),
                                Arg::I64(ss[1]),
                                Arg::I64(ss[2]),
                                Arg::I64(ss[3]),
                                Arg::I64(ds[0]),
                                Arg::I64(ds[1]),
                                Arg::I64(ds[2]),
                                Arg::I64(ds[3]),
                                Arg::I32(flags),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
                Role::Points => {
                    let k = triton::load(&self.ctx, "geometric_points")?;
                    let (fwd, flip, perm, kp, rows) = (
                        o.next().unwrap(),
                        o.next().unwrap(),
                        o.next().unwrap(),
                        o.next().unwrap(),
                        o.next().unwrap(),
                    );
                    let d = *src.shape.last().unwrap();
                    let grid = ((rows as u32).div_ceil(k.meta.block.max(1)), 1, 1);
                    // SAFETY: as above (float32 contiguous rows x d in and out).
                    unsafe {
                        k.launch_raw(
                            stream,
                            grid,
                            &[
                                Arg::Ptr(src.ptr),
                                Arg::Ptr(dst.ptr),
                                at(fwd),
                                at(flip),
                                at(perm),
                                Arg::I64((rows / n) as i64),
                                Arg::I64(kp as i64),
                                Arg::I32(d as i32),
                                Arg::I64(rows as i64),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
                Role::Boxes => {
                    let k = triton::load(&self.ctx, "geometric_boxes")?;
                    let (fwd, rows) = (o.next().unwrap(), o.next().unwrap());
                    let d = *src.shape.last().unwrap();
                    let grid = ((rows as u32).div_ceil(k.meta.block.max(1)), 1, 1);
                    // SAFETY: as above.
                    unsafe {
                        k.launch_raw(
                            stream,
                            grid,
                            &[
                                Arg::Ptr(src.ptr),
                                Arg::Ptr(dst.ptr),
                                at(fwd),
                                Arg::I64((rows / n) as i64),
                                Arg::I32(d as i32),
                                Arg::I64(rows as i64),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
                Role::Intrinsics => {
                    let v = if src.dtype == DType::F64 {
                        "f64"
                    } else {
                        "f32"
                    };
                    let k = triton::load(&self.ctx, &format!("geometric_intrinsics_{v}"))?;
                    let grid = (((n * 9) as u32).div_ceil(k.meta.block.max(1)), 1, 1);
                    // SAFETY: as above ([n, 3, 3] contiguous in and out).
                    unsafe {
                        k.launch_raw(
                            stream,
                            grid,
                            &[
                                Arg::Ptr(src.ptr),
                                Arg::Ptr(dst.ptr),
                                at(o.next().unwrap()),
                                Arg::I32(n as i32),
                            ],
                        )
                    }
                    .map_err(Error::Other)?;
                }
            }
        }
        Ok(())
    }

    /// The output size (ch, cw) for an h x w input.
    pub fn out_size(&self, h: u32, w: u32) -> Result<(u32, u32)> {
        let g = geometric_params(&self.ops, self.seed, &[0], h, w).map_err(Error::Other)?;
        Ok((g.ch, g.cw))
    }
}
