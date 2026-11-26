//! Landmark heatmaps run from Rust: one kernel (forebay.kernels.heatmap) per batch on the
//! executor's stream, reading the points where they are (the GPU: no host round trip); the
//! contours' neighbour table is uploaded once per point count.
use std::sync::Arc;

use cudarc::driver::{CudaContext, DevicePtr};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::augment::{HeatmapSpec, Role};

use crate::device::{DType, DeviceTensor, Imported, Memory, View};
use crate::exec_buf::{ExecStream, Pack, Uploader};
use crate::{Error, Result};

pub struct HeatmapExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    spec: HeatmapSpec,
    upload: Uploader,
}

fn bad(what: String) -> Error {
    Error::Other(format!("heatmaps: {what}"))
}

impl HeatmapExec {
    pub fn new(ctx: Arc<CudaContext>, spec: HeatmapSpec) -> Result<Self> {
        spec.validate().map_err(bad)?;
        ctx.bind_to_thread()?;
        Ok(HeatmapExec {
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            spec,
        })
    }

    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> u64 {
        self.es.raw() as u64
    }

    /// Heatmaps of `points` (float32 [..., K, 2] on this GPU; `role` Points (continuous
    /// coordinates) or PointsIndex (pixel-index)) for an image of (h, w): float32 [..., K, h /
    /// stride, w / stride], ready on this executor's stream.
    pub fn run(&mut self, points: Imported, h: u32, w: u32, role: Role) -> Result<DeviceTensor> {
        let _span = crate::trace::span(c"heatmap.run");
        self.ctx.bind_to_thread()?;
        let v = &points.view;
        let nd = v.shape.len();
        if v.memory != Memory::Cuda(self.ctx.ordinal() as i32)
            || v.dtype != DType::F32
            || nd < 2
            || v.shape[nd - 1] != 2
        {
            return Err(bad(format!(
                "points: float32 [..., K, 2] on this GPU, got {} {:?} on {:?}",
                v.dtype.name(),
                v.shape,
                v.memory
            )));
        }
        let shift = match role {
            Role::PointsIndex => 0.0f32,
            Role::Points => 0.5,
            r => return Err(bad(format!("points role Points or PointsIndex, got {r:?}"))),
        };
        let s = self.spec.stride;
        if h == 0 || w == 0 || !h.is_multiple_of(s) || !w.is_multiple_of(s) {
            return Err(bad(format!(
                "image {h} x {w} is not a multiple of stride {s}"
            )));
        }
        let (oh, ow) = ((h / s) as i64, (w / s) as i64);
        let k = v.shape[nd - 2];
        let rows = v.numel() / 2;
        let mut pk = Pack::default();
        let o_nbr = pk.put(&self.spec.neighbours(k as usize).map_err(bad)?);
        let stream = self.es.raw();
        let dp = self.upload.upload(&pk, stream)?;
        let copy = self.es.contiguous(v)?;
        let src: &View = copy.as_ref().map_or(v, |(_, cv)| cv);
        let mut shape = v.shape[..nd - 1].to_vec();
        shape.extend([oh, ow]);
        let out = self.es.alloc((rows * oh * ow) as usize * 4)?;
        let st = self.es.stream.clone();
        let op = out.device_ptr(&st).0;
        let kern = triton::load(&self.ctx, "heatmap_gaussian")?;
        let r = if rows == 0 {
            Ok(())
        } else {
            // SAFETY: points checked as float32 [..., K, 2] on this GPU (made contiguous), alive
            // until retired; `out` allocated for [rows, oh, ow]; the neighbour table uploaded above.
            unsafe {
                kern.launch_raw(
                    stream,
                    (
                        rows as u32,
                        ((oh * ow) as u32).div_ceil(kern.meta.block.max(1)),
                        1,
                    ),
                    &[
                        Arg::Ptr(src.ptr),
                        Arg::Ptr(dp + o_nbr as u64),
                        Arg::Ptr(op),
                        Arg::I32(k as i32),
                        Arg::I32(h as i32),
                        Arg::I32(w as i32),
                        Arg::I32(oh as i32),
                        Arg::I32(ow as i32),
                        Arg::F32(self.spec.sigma as f32),
                        Arg::F32(self.spec.radius as f32),
                        Arg::F32(self.spec.along as f32),
                        Arg::I32(self.spec.snap as i32),
                        Arg::F32(shift),
                    ],
                )
            }
        };
        drop(copy); // (freed in stream order, after the kernel)
        let ready = self.es.finish(vec![points])?;
        r.map_err(Error::Other)?;
        Ok(self.es.tensor(out, shape, DType::F32, ready))
    }
}
