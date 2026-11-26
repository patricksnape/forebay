//! YOLO Mosaic + RandomPerspective + RandomHSV + RandomFlip run from Rust: per batch the draws and
//! the box path (forebay_plan::augment::mosaic_params / mosaic_boxes, on the host: boxes are small
//! ragged arrays) and one kernel (forebay.kernels.mosaic) for the images on the executor's stream.
use std::sync::Arc;

use cudarc::driver::{CudaContext, DevicePtr};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::augment::{MosaicSpec, inv3, mosaic_boxes, mosaic_layout, mosaic_params};

use crate::device::{DType, DeviceTensor, Imported, Memory};
use crate::exec_buf::{ExecStream, Pack, Uploader};
use crate::{Error, Result};

pub struct MosaicExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    spec: MosaicSpec,
    seed: u64,
    upload: Uploader,
    /// OpenCV's 8-bit RGB -> HSV division tables (hsv_shift 12): sdiv[256], hdiv[256].
    tabs: Vec<i32>,
}

fn bad(what: String) -> Error {
    Error::Other(format!("mosaic: {what}"))
}

/// A host import's values as f64 / i64 (any numeric dtype, contiguous after `numel`).
fn host_values(v: &crate::device::View) -> Result<Vec<f64>> {
    if v.memory != Memory::Host {
        return Err(bad("boxes and classes are host arrays".into()));
    }
    let n = v.numel() as usize;
    let st = crate::device::View::contiguous_strides(&v.shape);
    if v.strides != st && n > 1 {
        return Err(bad(format!(
            "host arrays must be contiguous, got strides {:?}",
            v.strides
        )));
    }
    // SAFETY: a host import of n contiguous elements of its dtype, alive for this call.
    let at = |i: usize| unsafe {
        let q = v.ptr as usize + i * v.dtype.size();
        match v.dtype {
            DType::F64 => *(q as *const f64),
            DType::F32 => *(q as *const f32) as f64,
            DType::I64 => *(q as *const i64) as f64,
            DType::I32 => *(q as *const i32) as f64,
            DType::I16 => *(q as *const i16) as f64,
            DType::U16 => *(q as *const u16) as f64,
            DType::U8 | DType::Bool => *(q as *const u8) as f64,
            DType::F16 | DType::BF16 => f64::NAN,
        }
    };
    let out: Vec<f64> = (0..n).map(at).collect();
    if out.iter().any(|x| x.is_nan()) && matches!(v.dtype, DType::F16 | DType::BF16) {
        return Err(bad("boxes: float32 / float64 or integers".into()));
    }
    Ok(out)
}

impl MosaicExec {
    pub fn new(ctx: Arc<CudaContext>, spec: MosaicSpec, seed: u64) -> Result<Self> {
        ctx.bind_to_thread()?;
        let div = |num: f64| -> Vec<i32> {
            std::iter::once(0)
                .chain((1..256).map(|i| (num / i as f64).round_ties_even() as i32))
                .collect()
        };
        let mut tabs = div((255i64 << 12) as f64);
        tabs.extend(div((180i64 << 12) as f64 / 6.0));
        Ok(MosaicExec {
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            spec,
            seed,
            tabs,
        })
    }

    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> u64 {
        self.es.raw() as u64
    }

    /// Mosaic the batch: `images` uint8 [B, 3, s, s] (the lane's letterboxed images, content
    /// top-left, sizes[i] = (h, w)) on this GPU; per image `boxes` [n, 4] xyxy and `cls` [n] host
    /// arrays. Returns (images uint8 [B, 3, s, s] ready on this executor's stream, per image boxes
    /// [m x 4] and classes [m]).
    #[allow(clippy::type_complexity)]
    pub fn run(
        &mut self,
        images: Imported,
        sizes: &[(i64, i64)],
        boxes: Vec<Imported>,
        cls: Vec<Imported>,
        positions: &[u64],
    ) -> Result<(DeviceTensor, Vec<Vec<f32>>, Vec<Vec<i64>>)> {
        let _span = crate::trace::span(c"mosaic.run");
        self.ctx.bind_to_thread()?;
        let b = positions.len();
        let s = self.spec.imgsz as i64;
        let v = &images.view;
        if v.memory != Memory::Cuda(self.ctx.ordinal() as i32)
            || v.dtype != DType::U8
            || v.shape != [b as i64, 3, s, s]
            || sizes.len() != b
            || boxes.len() != b
            || cls.len() != b
        {
            return Err(bad(format!(
                "uint8 images [{b}, 3, {s}, {s}] on the GPU with {b} sizes / boxes / classes expected, got {} {:?}",
                v.dtype.name(),
                v.shape
            )));
        }
        if b < 4 {
            return Err(bad(format!(
                "a batch of at least 4 images (partners from the batch), got {b}"
            )));
        }
        let bx: Vec<Vec<f64>> = boxes
            .iter()
            .map(|i| host_values(&i.view))
            .collect::<Result<_>>()?;
        let cl: Vec<Vec<i64>> = cls
            .iter()
            .map(|i| host_values(&i.view).map(|v| v.into_iter().map(|x| x as i64).collect()))
            .collect::<Result<_>>()?;
        for j in 0..b {
            if bx[j].len() != 4 * cl[j].len() {
                return Err(bad(format!(
                    "image {j}: {} box values for {} classes",
                    bx[j].len(),
                    cl[j].len()
                )));
            }
        }
        let p = mosaic_params(&self.spec, self.seed, positions);
        let mut prm = Vec::with_capacity(b * 6);
        let mut rect = Vec::with_capacity(b * 28);
        let mut lut = Vec::with_capacity(b * 768);
        let (mut out_boxes, mut out_cls) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for i in 0..b {
            let mi = inv3(&p.m[i]);
            prm.extend_from_slice(&mi[0]);
            prm.extend_from_slice(&mi[1]);
            if p.on[i] {
                let idx = [i, p.partners[i][0], p.partners[i][1], p.partners[i][2]];
                let lay = mosaic_layout(s, p.xc[i], p.yc[i], idx.map(|j| sizes[j]));
                for (j, l) in idx.iter().zip(lay) {
                    // (x1a, y1a, x2a, y2a, source, x1b - x1a, y1b - y1a)
                    rect.extend(
                        [l[0], l[1], l[2], l[3], *j as i64, l[4] - l[0], l[5] - l[1]]
                            .map(|x| x as i32),
                    );
                }
            } else {
                // Without the mosaic: the s x s image itself at the canvas origin.
                rect.extend([0, 0, s as i32, s as i32, i as i32, 0, 0]);
                rect.extend([0i32; 21]);
            }
            // ultralytics RandomHSV's LUTs (numpy: float64, astype(uint8) truncates).
            let g = p.gains[i];
            for x in 0..256 {
                lut.push(((x as f64 + g[0] * 180.0).rem_euclid(180.0)) as u8);
            }
            for (c, gain) in g.iter().enumerate().skip(1) {
                for x in 0..256 {
                    // (saturation's 0 stays 0)
                    lut.push(if c == 1 && x == 0 {
                        0
                    } else {
                        (x as f64 * (gain + 1.0)).clamp(0.0, 255.0) as u8
                    });
                }
            }
            let (ob, oc) = mosaic_boxes(&self.spec, &p, i, sizes, &bx, &cl);
            out_boxes.push(ob.iter().flatten().map(|&x| x as f32).collect());
            out_cls.push(oc);
        }
        let flip: Vec<i32> = p.flip.iter().map(|&f| f as i32).collect();
        let mut pk = Pack::default();
        let o = [
            pk.put(&prm),
            pk.put(&rect),
            pk.put(&lut),
            pk.put(&self.tabs),
            pk.put(&flip),
        ];
        let stream = self.es.raw();
        let dp = self.upload.upload(&pk, stream)?;
        let copy = self.es.contiguous(v)?;
        let src = copy.as_ref().map_or(v.ptr, |(_, cv)| cv.ptr);
        let shape = vec![b as i64, 3, s, s];
        let out = self.es.alloc((b as i64 * 3 * s * s) as usize)?;
        let st = self.es.stream.clone();
        let op = out.device_ptr(&st).0;
        let k = triton::load(&self.ctx, "mosaic_compose")?;
        let at = |i: usize| Arg::Ptr(dp + o[i] as u64);
        // SAFETY: `images` checked as [B, 3, s, s] uint8 on this GPU (made contiguous), alive until
        // retired; `out` allocated for the same shape; the tables uploaded above.
        let r = unsafe {
            k.launch_raw(
                stream,
                (b as u32, ((s * s) as u32).div_ceil(k.meta.block.max(1)), 1),
                &[
                    Arg::Ptr(src),
                    Arg::Ptr(op),
                    at(0),
                    at(1),
                    at(2),
                    at(3),
                    at(4),
                    Arg::I32(s as i32),
                    Arg::I32(2 * s as i32),
                    Arg::F32(self.spec.fill as f32),
                    Arg::I32(self.spec.hsv.is_some() as i32),
                ],
            )
        };
        drop(copy); // (freed in stream order, after the kernel)
        let mut imports = vec![images];
        imports.extend(boxes);
        imports.extend(cls);
        let ready = self.es.finish(imports)?;
        r.map_err(Error::Other)?;
        Ok((
            self.es.tensor(out, shape, DType::U8, ready),
            out_boxes,
            out_cls,
        ))
    }
}
