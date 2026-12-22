//! The geometric targets run from Rust: per batch, the geometric draws (forebay_plan::augment, the
//! same ones the augment stage makes for its columns) and one Triton kernel per target
//! (forebay.kernels.geometric), as a KernelSpec run on the shared executor (kernel_exec). Framework-neutral: the
//! targets are raw device views (pointer, dtype, shape, element strides), whichever array library
//! owns them.
//!
//! Roles: Image / Mask / Depth / VectorField resample through geometric_warp (nearest for masks;
//! vector fields through the forward linear map; Image's 3 channels take the affine fill);
//! Points / Boxes map through the forward matrix (HFlip's pairs swap a flipped sample's points;
//! boxes enclose their mapped corners); Intrinsics follow the image (K' = T(-1/2) F T(1/2) K).
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use forebay_gpu::triton;
use forebay_plan::augment::{GeoOp, GeoParams, M3, Role, WarpFlag, geometric_params, inv3, matmul};
use forebay_plan::kernel::{Binding, KernelSpec, Launch, OutputSpec, Tables};

use crate::kernel_exec::KernelExec;
use crate::{Error, ExecResult as Result};
use forebay_runtime::device::DType;
use forebay_runtime::device::{DeviceTensor, Imported, Memory, View};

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
    /// The shared executor: each batch's launches are a KernelSpec built from its draws.
    kx: KernelExec,
    ctx: Arc<CudaContext>,
    ops: Vec<GeoOp>,
    /// HFlip's point pairs (empty: no swaps).
    pairs: Vec<(u32, u32)>,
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
    pub fn stream(&self) -> &Arc<CudaStream> {
        self.kx.stream()
    }

    pub fn new(ctx: Arc<CudaContext>, ops: Vec<GeoOp>) -> Result<Self> {
        ctx.bind_to_thread()?;
        let pairs = ops
            .iter()
            .flat_map(|o| match o {
                GeoOp::HFlip { pairs, .. } => pairs.clone(),
                _ => Vec::new(),
            })
            .collect();
        Ok(GeometricExec {
            kx: // (built-in kernels draw from the draw keys alone and bind no seed)
            KernelExec::new(ctx.clone(), 0)?,
            ctx,
            ops,
            pairs,
        })
    }

    /// Transform `targets` (role, imported array, on this executor's GPU) of a batch of
    /// `draws`, one draw per sample; `size`: the input (H, W) when no dense target gives it.
    /// Returns one output per target, in order, ready on this executor's stream: dense targets in
    /// their input's layout with H, W replaced (clips [B, T, ...] share their sample's draw),
    /// points / boxes float32, intrinsics in their dtype. Inputs are released once the work read
    /// them.
    ///
    /// `params`: the maps to apply instead of the executor's draws, such as a decoder's crops
    /// ([`forebay_plan::augment::crop_params`]); the output size is theirs.
    pub fn run(
        &mut self,
        targets: Vec<(Role, Imported)>,
        draws: &[u64],
        size: Option<(u32, u32)>,
        params: Option<GeoParams>,
    ) -> Result<Vec<DeviceTensor>> {
        let _span = forebay_core::trace::span(c"geometric.run");
        self.ctx.bind_to_thread()?;
        let (spec, tables) = self.batch_spec(&targets, draws, size, params)?;
        let imports = targets.into_iter().map(|(_, i)| i).collect();
        self.kx.run(&spec, imports, &tables.slices(), draws)
    }

    /// One batch's launches: one kernel per target over the batch's draws (as tables), dense
    /// targets read through their own strides, the others made contiguous.
    fn batch_spec(
        &self,
        targets: &[(Role, Imported)],
        draws: &[u64],
        size: Option<(u32, u32)>,
        params: Option<GeoParams>,
    ) -> Result<(KernelSpec, Tables)> {
        let n = draws.len() as i64;
        let gpu = Memory::Cuda(self.ctx.ordinal() as i32);
        let is_dense = |r: Role| {
            matches!(
                r,
                Role::Image | Role::Mask | Role::Depth | Role::VectorField
            )
        };
        let mut layouts = Vec::with_capacity(targets.len());
        let mut hw: Option<(i64, i64)> = size.map(|(h, w)| (h as i64, w as i64));
        for (role, imp) in targets {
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
        let g = match params {
            Some(g) => {
                check(g.inv.len() == n as usize, || {
                    format!("{} maps for {n} samples", g.inv.len())
                })?;
                g
            }
            None => {
                let (h, w) = hw.ok_or_else(|| {
                    Error::Other(
                        "geometric: no image / mask / depth / vector_field target and no size"
                            .into(),
                    )
                })?;
                geometric_params(&self.ops, draws, h as u32, w as u32).map_err(Error::Other)?
            }
        };
        let (h, w) = hw.unwrap_or((0, 0));
        let (ch, cw) = (g.ch as i64, g.cw as i64);
        let nu = n as usize;
        let block =
            |name: &str| -> Result<u32> { Ok(triton::load(&self.ctx, name)?.meta.block.max(1)) };
        let (b_out, tab, i32c, i64c) = (
            Binding::output,
            Binding::table,
            Binding::int32,
            Binding::int64,
        );
        let mut ks = KernelSpec::default();
        let mut tb = Tables::default();
        for (ti, ((role, imp), lay)) in targets.iter().zip(&layouts).enumerate() {
            let src = &imp.view;
            let ti = ti as u32;
            match (role, lay) {
                (Role::Image | Role::Mask | Role::Depth | Role::VectorField, Some(d)) => {
                    let t = d.frames as usize;
                    let (shape, ost) = d.output(ch, cw);
                    let out = ks.output(OutputSpec::new(src.dtype.name(), &shape, false, true));
                    let c = d.dims[1];
                    let mut prm = vec![0f64; nu * t * 19];
                    for i in 0..nu * t {
                        let s = i / t;
                        let p = &mut prm[i * 19..i * 19 + 19];
                        let (inv, ai) = (&g.inv[s], &g.affine_inv[s]);
                        p[..3].copy_from_slice(&inv[0]);
                        p[3..6].copy_from_slice(&inv[1]);
                        p[6..9].copy_from_slice(&ai[0]);
                        p[9..12].copy_from_slice(&ai[1]);
                        if *role == Role::VectorField {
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
                        if *role == Role::Image && c == 3 {
                            let scale = if src.dtype == DType::U8 { 1.0 } else { 255.0 };
                            for k in 0..3 {
                                p[16 + k] = g.fill[k] / scale;
                            }
                        }
                    }
                    let mut flags = 0;
                    if *role == Role::Mask {
                        flags |= WarpFlag::Nearest as i64;
                    }
                    if *role == Role::VectorField {
                        flags |= WarpFlag::Vector as i64;
                    }
                    if g.affine {
                        flags |= WarpFlag::Affine as i64;
                    }
                    let name = format!("geometric_warp_{}", warp_suffix(src.dtype)?);
                    let (ss, ds) = (d.strides, ost);
                    let mut args = vec![
                        Binding::input_raw(ti),
                        b_out(out),
                        tab(tb.put(&prm)),
                        i32c(c),
                    ];
                    args.extend([h, w, ch, cw].map(i32c));
                    args.extend(ss.into_iter().chain(ds).map(i64c));
                    args.push(i32c(flags));
                    let grid = [
                        d.dims[0] as u32,
                        ((ch * cw) as u32).div_ceil(block(&name)?),
                        1,
                    ];
                    ks.launches.push(Launch::new(&name, args, grid));
                }
                (Role::Points | Role::PointsIndex | Role::Boxes, _) => {
                    let dd = *src.shape.last().unwrap_or(&0);
                    let rows: i64 = src.shape.iter().product::<i64>() / dd.max(1);
                    check(
                        src.dtype == DType::F32
                            && src.shape.first() == Some(&n)
                            && src.shape.len() >= 2
                            && dd >= if *role == Role::Boxes { 4 } else { 2 },
                        || {
                            format!(
                                "{role:?}: float32 [samples, ..., D] views, got {:?} {:?}",
                                src.dtype, src.shape
                            )
                        },
                    )?;
                    let out = ks.output(OutputSpec::new("float32", &src.shape, false, true));
                    // Pixel-index points: the forward map conjugated by the half-pixel shift,
                    // T(-1/2) F T(+1/2) (an integer coordinate is a pixel centre).
                    let half = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
                    let fwd: Vec<f32> = g
                        .fwd
                        .iter()
                        .map(|f| match role {
                            Role::PointsIndex => matmul(&matmul(&half(-0.5), f), &half(0.5)),
                            _ => *f,
                        })
                        .flat_map(|f| f.into_iter().flatten())
                        .map(|v| v as f32)
                        .collect();
                    let t_fwd = tb.put(&fwd);
                    if *role == Role::Boxes {
                        let name = "geometric_boxes";
                        let grid = [(rows as u32).div_ceil(block(name)?), 1, 1];
                        ks.launches.push(Launch::new(
                            name,
                            vec![
                                Binding::input(ti),
                                b_out(out),
                                tab(t_fwd),
                                i64c(rows / n),
                                i32c(dd),
                                i64c(rows),
                            ],
                            grid,
                        ));
                    } else {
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
                        let name = "geometric_points";
                        let grid = [(rows as u32).div_ceil(block(name)?), 1, 1];
                        ks.launches.push(Launch::new(
                            name,
                            vec![
                                Binding::input(ti),
                                b_out(out),
                                tab(t_fwd),
                                tab(tb.put(&flip)),
                                tab(tb.put(&perm)),
                                i64c(rows / n),
                                i64c(k),
                                i32c(dd),
                                i64c(rows),
                            ],
                            grid,
                        ));
                    }
                }
                (Role::Intrinsics, _) => {
                    check(
                        matches!(src.dtype, DType::F32 | DType::F64) && src.shape == [n, 3, 3],
                        || {
                            format!(
                                "Intrinsics: float32 / float64 [samples, 3, 3], got {:?} {:?}",
                                src.dtype, src.shape
                            )
                        },
                    )?;
                    let out = ks.output(OutputSpec::new(src.dtype.name(), &src.shape, false, true));
                    // OpenCV pixel centres sit at integer coordinates, forebay's at + 0.5.
                    let shift = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
                    let m: Vec<f64> = g
                        .fwd
                        .iter()
                        .flat_map(|f| matmul(&matmul(&shift(-0.5), f), &shift(0.5)))
                        .flatten()
                        .collect();
                    let name = format!(
                        "geometric_intrinsics_{}",
                        if src.dtype == DType::F64 {
                            "f64"
                        } else {
                            "f32"
                        }
                    );
                    let grid = [((nu * 9) as u32).div_ceil(block(&name)?), 1, 1];
                    ks.launches.push(Launch::new(
                        &name,
                        vec![Binding::input(ti), b_out(out), tab(tb.put(&m)), i32c(n)],
                        grid,
                    ));
                }
                (r, None) => {
                    return Err(Error::Other(format!(
                        "geometric: role {r:?} is not a target role"
                    )));
                }
            }
        }
        Ok((ks, tb))
    }

    /// The output size (ch, cw) for an h x w input.
    pub fn out_size(&self, h: u32, w: u32) -> Result<(u32, u32)> {
        let g = geometric_params(&self.ops, &[0], h, w).map_err(Error::Other)?;
        Ok((g.ch, g.cw))
    }
}
