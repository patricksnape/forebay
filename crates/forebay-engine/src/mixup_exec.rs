//! Mixup / CutMix run from Rust: per batch the draws (forebay_plan::augment::mixup_params), one
//! packed upload, the mix kernel and the soft targets kernel (forebay.kernels.mixup) on the
//! executor's stream. Inputs come through DLPack from any library; outputs are forebay tensors.
use std::sync::Arc;

use cudarc::driver::{CudaContext, DevicePtr};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::augment::{MixupSpec, mixup_params};

use crate::device::{DType, DeviceTensor, Imported, Memory, View};
use crate::exec_buf::{ExecStream, Pack, Uploader};
use crate::{Error, Result};

pub struct MixupExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    spec: MixupSpec,
    seed: u64,
    upload: Uploader,
}

fn bad(what: String) -> Error {
    Error::Other(format!("mixup: {what}"))
}

impl MixupExec {
    pub fn new(ctx: Arc<CudaContext>, spec: MixupSpec, seed: u64) -> Result<Self> {
        ctx.bind_to_thread()?;
        Ok(MixupExec {
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            spec,
            seed,
        })
    }

    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> u64 {
        self.es.raw() as u64
    }

    /// Mix `x` (float32 / bfloat16 / float16 [B, C, H, W] or clips [B, T, C, H, W], one draw per
    /// clip) with partner B - 1 - i; `labels` ([B] integers, on this GPU or the host) become the
    /// smoothed, mixed soft targets. Returns (mixed images in x's shape and dtype, targets [B,
    /// num_classes] float32), ready on this executor's stream; inputs are released once the work
    /// read them.
    pub fn run(
        &mut self,
        x: Imported,
        labels: Imported,
        positions: &[u64],
    ) -> Result<(DeviceTensor, DeviceTensor)> {
        let _span = crate::trace::span(c"mixup.run");
        self.ctx.bind_to_thread()?;
        let gpu = Memory::Cuda(self.ctx.ordinal() as i32);
        let b = positions.len() as i64;
        let v = &x.view;
        let suffix = match v.dtype {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            d => {
                return Err(bad(format!(
                    "images are float32 / bfloat16 / float16, got {}",
                    d.name()
                )));
            }
        };
        if v.memory != gpu || !(v.shape.len() == 4 || v.shape.len() == 5) || v.shape[0] != b {
            return Err(bad(format!(
                "images [{b}, (T,) C, H, W] on {gpu:?} expected, got {:?} on {:?}",
                v.shape, v.memory
            )));
        }
        let l = &labels.view;
        if l.numel() != b
            || !matches!(
                l.dtype,
                DType::I64 | DType::I32 | DType::I16 | DType::U8 | DType::U16
            )
            || !(l.memory == gpu || l.memory == Memory::Host)
        {
            return Err(bad(format!(
                "labels: {b} integers on {gpu:?} or the host, got {} {:?} on {:?}",
                l.dtype.name(),
                l.shape,
                l.memory
            )));
        }
        let nd = v.shape.len();
        let (h, w) = (v.shape[nd - 2], v.shape[nd - 1]);
        let ct: i64 = v.shape[1..nd - 2].iter().product();
        // [B, C, H, W] strides for the kernel (clips: T and C merged, when their strides allow).
        let mergeable = nd == 4 || v.strides[1] == v.shape[2] * v.strides[2] || v.shape[1] == 1;
        let copy = if mergeable {
            None
        } else {
            self.es.contiguous(v)?
        };
        let xv: &View = copy.as_ref().map_or(v, |(_, cv)| cv);
        let s_in = [
            xv.strides[0],
            xv.strides[nd - 3],
            xv.strides[nd - 2],
            xv.strides[nd - 1],
        ];
        let p = mixup_params(&self.spec, self.seed, positions, h as u32, w as u32).map_err(bad)?;
        let mut pk = Pack::default();
        let lam: Vec<f32> = p.lam.iter().map(|&v| v as f32).collect();
        let cut: Vec<i32> = p.cutmix.iter().map(|&c| c as i32).collect();
        let bx: Vec<i64> = p.boxes.iter().flatten().copied().collect();
        let (o_lam, o_cut, o_box) = (pk.put(&lam), pk.put(&cut), pk.put(&bx));
        let host_labels = (l.memory == Memory::Host).then(|| {
            let at = |i: i64| -> i64 {
                let q = l.ptr
                    + (i * l.strides.first().copied().unwrap_or(1)) as u64 * l.dtype.size() as u64;
                // SAFETY: a host import of `b` integers of its dtype at these strides (checked above).
                unsafe {
                    match l.dtype {
                        DType::I64 => *(q as *const i64),
                        DType::I32 => *(q as *const i32) as i64,
                        DType::I16 => *(q as *const i16) as i64,
                        DType::U16 => *(q as *const u16) as i64,
                        _ => *(q as *const u8) as i64,
                    }
                }
            };
            (0..b).map(at).collect::<Vec<i64>>()
        });
        let o_lab = host_labels.as_ref().map(|v| pk.put(v));
        let lab_copy = match (&host_labels, l.dtype) {
            (None, DType::I64 | DType::I32) => self.es.contiguous(l)?,
            (None, d) => {
                return Err(bad(format!(
                    "device labels are int64 / int32, got {}",
                    d.name()
                )));
            }
            _ => None,
        };
        let stream = self.es.raw();
        let dp = self.upload.upload(&pk, stream)?;
        let (lab_ptr, lab_kind) = match (o_lab, &lab_copy) {
            (Some(off), _) => (dp + off as u64, "i64"),
            (None, Some((_, cv))) => (cv.ptr, if l.dtype == DType::I64 { "i64" } else { "i32" }),
            (None, None) => (l.ptr, if l.dtype == DType::I64 { "i64" } else { "i32" }),
        };
        let out = self.es.alloc(v.numel() as usize * v.dtype.size())?;
        let classes = self.spec.num_classes as i64;
        let targets = self.es.alloc((b * classes) as usize * 4)?;
        let st = self.es.stream.clone();
        let (op, tp) = (out.device_ptr(&st).0, targets.device_ptr(&st).0);
        let mix = triton::load(&self.ctx, &format!("mixup_mix_{suffix}"))?;
        let tk = triton::load(&self.ctx, &format!("mixup_targets_{lab_kind}"))?;
        let (s, c) = (self.spec.label_smoothing, classes as f64);
        let at = |off: usize| Arg::Ptr(dp + off as u64);
        // SAFETY: the views were checked (imports alive until retired); outputs allocated above
        // for x's numel and [B, classes]; parameters uploaded above.
        let r = unsafe {
            mix.launch_raw(
                stream,
                (
                    b as u32,
                    ((h * w) as u32).div_ceil(mix.meta.block.max(1)),
                    1,
                ),
                &[
                    Arg::Ptr(xv.ptr),
                    Arg::Ptr(op),
                    at(o_lam),
                    at(o_cut),
                    at(o_box),
                    Arg::I32(b as i32),
                    Arg::I32(ct as i32),
                    Arg::I32(h as i32),
                    Arg::I32(w as i32),
                    Arg::I64(s_in[0]),
                    Arg::I64(s_in[1]),
                    Arg::I64(s_in[2]),
                    Arg::I64(s_in[3]),
                    Arg::I64(ct * h * w),
                    Arg::I64(h * w),
                    Arg::I64(w),
                    Arg::I64(1),
                ],
            )
            .and_then(|_| {
                tk.launch_raw(
                    stream,
                    (b as u32, (classes as u32).div_ceil(tk.meta.block.max(1)), 1),
                    &[
                        Arg::Ptr(lab_ptr),
                        at(o_lam),
                        Arg::Ptr(tp),
                        Arg::I32(b as i32),
                        Arg::I32(classes as i32),
                        Arg::F32((s / c) as f32),
                        Arg::F32((1.0 - s + s / c) as f32),
                    ],
                )
            })
        };
        let (shape, dtype) = (v.shape.clone(), v.dtype);
        drop((copy, lab_copy)); // (freed in stream order, after the kernels)
        let ready = self.es.finish(vec![x, labels])?;
        r.map_err(Error::Other)?;
        Ok((
            self.es.tensor(out, shape, dtype, ready.clone()),
            self.es.tensor(targets, vec![b, classes], DType::F32, ready),
        ))
    }
}
