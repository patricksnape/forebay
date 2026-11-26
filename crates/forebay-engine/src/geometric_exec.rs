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

use cudarc::driver::{CudaContext, DevicePtr, sys};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::augment::{GeoOp, M3, Role, WarpFlag, geometric_params, inv3, matmul};

use crate::device::DType;
use crate::device::{DeviceTensor, Imported, Memory, View};
use crate::exec_buf::{ExecStream, Pack, Uploader};
use crate::{Error, Result};

/// One target of a batch for the kernels: role, input and output as [images, C, H, W] views
/// (dense roles) or as stored (points, boxes, intrinsics).
#[derive(Clone, Debug)]
struct Target {
    role: Role,
    src: View,
    dst: View,
}

/// How a dense target's dims read as [images, C, H, W] (forebay.kinds' layouts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// [N, H, W] (one channel).
    Nhw,
    Nchw,
    Nhwc,
}

/// A dense input read as [images, C, H, W]: clips ([B, T, ...]) merge B and T.
#[derive(Clone, Debug)]
struct Dense {
    layout: Layout,
    /// Frames per sample (1 without a T dim).
    frames: i64,
    video: bool,
    /// (images, C, H, W) and their element strides.
    dims: [i64; 4],
    strides: [i64; 4],
}

fn dense(v: &View, role: Role, samples: i64) -> Result<Dense> {
    let (sh, st) = (&v.shape, &v.strides);
    let video = sh.len() == 5;
    let (frames, n, n_stride, rest, rest_st) = if video {
        check(st[0] == sh[1] * st[1] || sh[1] == 1, || {
            format!("{role:?}: clip dims B, T of {sh:?} (strides {st:?}) do not merge")
        })?;
        (sh[1], sh[0] * sh[1], st[1], &sh[2..], &st[2..])
    } else {
        (1, sh[0], st[0], &sh[1..], &st[1..])
    };
    check(sh.first() == Some(&samples), || {
        format!("{role:?}: {samples} samples expected, got shape {sh:?}")
    })?;
    let chan = |c: i64| matches!(c, 1 | 3 | 4);
    let (layout, dims, strides) = match rest.len() {
        2 => (
            Layout::Nhw,
            [n, 1, rest[0], rest[1]],
            [n_stride, 0, rest_st[0], rest_st[1]],
        ),
        3 => {
            let (a, b, c) = (rest[0], rest[1], rest[2]);
            let nhwc = if role == Role::VectorField {
                matches!(c, 2 | 3)
            } else {
                !(chan(a) && !chan(c)) && chan(c)
            };
            if nhwc {
                (
                    Layout::Nhwc,
                    [n, c, a, b],
                    [n_stride, rest_st[2], rest_st[0], rest_st[1]],
                )
            } else {
                (
                    Layout::Nchw,
                    [n, a, b, c],
                    [n_stride, rest_st[0], rest_st[1], rest_st[2]],
                )
            }
        }
        _ => {
            return Err(Error::Other(format!(
                "geometric: {role:?} targets are [B, (T,) C, H, W], [B, (T,) H, W, C] or [B, (T,) H, W]; got {sh:?}"
            )));
        }
    };
    Ok(Dense {
        layout,
        frames,
        video,
        dims,
        strides,
    })
}

impl Dense {
    /// The output for (ch, cw): contiguous in the input's layout; (stored shape, [N, C, ch, cw]
    /// strides).
    fn output(&self, ch: i64, cw: i64) -> (Vec<i64>, [i64; 4]) {
        let [n, c, _, _] = self.dims;
        let (inner, st): (Vec<i64>, [i64; 4]) = match self.layout {
            Layout::Nhw => (vec![ch, cw], [ch * cw, 0, cw, 1]),
            Layout::Nchw => (vec![c, ch, cw], [c * ch * cw, ch * cw, cw, 1]),
            Layout::Nhwc => (vec![ch, cw, c], [ch * cw * c, 1, cw * c, c]),
        };
        let mut shape = if self.video {
            vec![n / self.frames, self.frames]
        } else {
            vec![n]
        };
        shape.extend(inner);
        (shape, st)
    }
}

pub struct GeometricExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    ops: Vec<GeoOp>,
    seed: u64,
    /// HFlip's point pairs (empty: no swaps).
    pairs: Vec<(u32, u32)>,
    upload: Uploader,
}

fn warp_suffix(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::U8 | DType::Bool => "u8",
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
    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> u64 {
        self.es.raw() as u64
    }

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
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            ops,
            seed,
            pairs,
        })
    }

    /// Transform `targets` (role, imported array, on this executor's GPU) of a batch of
    /// `positions`, one draw per sample; `size`: the input (H, W) when no dense target gives it.
    /// Returns one output per target, in order, ready on this executor's stream: dense targets in
    /// their input's layout with H, W replaced (clips [B, T, ...] share their sample's draw),
    /// points / boxes float32, intrinsics in their dtype. Inputs are released once the work read
    /// them.
    pub fn run(
        &mut self,
        targets: Vec<(Role, Imported)>,
        positions: &[u64],
        size: Option<(u32, u32)>,
    ) -> Result<Vec<DeviceTensor>> {
        let _span = crate::trace::span(c"geometric.run");
        self.ctx.bind_to_thread()?;
        let n = positions.len() as i64;
        let gpu = Memory::Cuda(self.ctx.ordinal() as i32);
        let is_dense = |r: Role| {
            matches!(
                r,
                Role::Image | Role::Mask | Role::Depth | Role::VectorField
            )
        };
        let mut layouts = Vec::with_capacity(targets.len());
        let mut hw: Option<(i64, i64)> = size.map(|(h, w)| (h as i64, w as i64));
        for (role, imp) in &targets {
            let v = &imp.view;
            check(v.memory == gpu, || {
                format!("{role:?}: on {:?}, the executor runs on {gpu:?}", v.memory)
            })?;
            if is_dense(*role) {
                let d = dense(v, *role, n)?;
                let (h, w) = (d.dims[2], d.dims[3]);
                match hw {
                    Some(s) if s != (h, w) => {
                        return Err(Error::Other(format!(
                            "geometric: {role:?} is {h} x {w}, other targets {} x {}",
                            s.0, s.1
                        )));
                    }
                    _ => hw = Some((h, w)),
                }
                layouts.push(Some(d));
            } else {
                layouts.push(None);
            }
        }
        let (h, w) = hw.ok_or_else(|| {
            Error::Other(
                "geometric: no image / mask / depth / vector_field target and no size".into(),
            )
        })?;
        let (ch, cw) = self.out_size(h as u32, w as u32)?;
        let (ch, cw) = (ch as i64, cw as i64);
        // Outputs, and the kernels' views of them, grouped by frames per sample.
        let mut outs = Vec::with_capacity(targets.len());
        let mut copies = Vec::new(); // (strided points / boxes / intrinsics made contiguous)
        let mut groups: std::collections::BTreeMap<i64, Vec<Target>> = Default::default();
        let st = self.es.stream.clone();
        for ((role, imp), lay) in targets.iter().zip(&layouts) {
            let v = &imp.view;
            let (shape, dtype, src, dst_view, frames) = match lay {
                Some(d) => {
                    let (shape, ost) = d.output(ch, cw);
                    let src = View {
                        shape: d.dims.to_vec(),
                        strides: d.strides.to_vec(),
                        ..v.clone()
                    };
                    let dst = View {
                        ptr: 0,
                        memory: gpu,
                        dtype: v.dtype,
                        shape: vec![d.dims[0], d.dims[1], ch, cw],
                        strides: ost.to_vec(),
                    };
                    (shape, v.dtype, src, dst, d.frames)
                }
                None => {
                    let src = match self.es.contiguous(v)? {
                        Some((buf, cv)) => {
                            copies.push(buf);
                            cv
                        }
                        None => v.clone(),
                    };
                    let dst = View {
                        ptr: 0,
                        ..src.clone()
                    };
                    (v.shape.clone(), v.dtype, src, dst, 1)
                }
            };
            let buf = self
                .es
                .alloc(shape.iter().product::<i64>() as usize * dtype.size())?;
            let ptr = buf.device_ptr(&st).0;
            groups.entry(frames).or_default().push(Target {
                role: *role,
                src,
                dst: View { ptr, ..dst_view },
            });
            outs.push((buf, shape, dtype));
        }
        let stream = self.es.raw();
        let mut r = Ok(());
        for (frames, ts) in &groups {
            // SAFETY: every view was built from a checked import (alive until retired) or an output
            // allocated above for its shape.
            r = unsafe {
                self.run_batch(ts, positions, *frames as u32, h as u32, w as u32, stream)
            };
            if r.is_err() {
                break;
            }
        }
        drop(copies); // (freed in stream order, after the kernels)
        let imports = targets.into_iter().map(|(_, i)| i).collect();
        let ready = self.es.finish(imports)?;
        r?;
        Ok(outs
            .into_iter()
            .map(|(buf, shape, dtype)| self.es.tensor(buf, shape, dtype, ready.clone()))
            .collect())
    }

    /// [`Self::run`]'s kernels for one frames-per-sample group of targets.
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
                Role::Points | Role::PointsIndex | Role::Boxes => {
                    let d = *src.shape.last().unwrap_or(&0);
                    let rows: i64 = src.shape.iter().product::<i64>() / d.max(1);
                    check(
                        src.dtype == DType::F32
                            && src.shape.first() == Some(&(n as i64))
                            && src.shape.len() >= 2
                            && d >= if tg.role == Role::Boxes { 4 } else { 2 }
                            && dst.shape == src.shape,
                        || {
                            format!(
                                "{:?}: float32 [samples, ..., D] views, got {:?} {:?}",
                                tg.role, src.dtype, src.shape
                            )
                        },
                    )?;
                    // Pixel-index points: the forward map conjugated by the half-pixel shift,
                    // T(-1/2) F T(+1/2) (an integer coordinate is a pixel centre).
                    let half = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
                    let fwd: Vec<f32> = g
                        .fwd
                        .iter()
                        .map(|f| match tg.role {
                            Role::PointsIndex => matmul(&matmul(&half(-0.5), f), &half(0.5)),
                            _ => *f,
                        })
                        .flat_map(|f| f.into_iter().flatten())
                        .map(|v| v as f32)
                        .collect();
                    let mut o = vec![pk.put(&fwd)];
                    if tg.role != Role::Boxes {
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
                Role::Points | Role::PointsIndex => {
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
