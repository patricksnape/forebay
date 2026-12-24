//! Declarative Triton launches run from Rust (forebay_plan::kernel::KernelSpec; forebay.kernel.Kernel):
//! per batch the inputs (DLPack imports: GPU arrays made contiguous when needed, host arrays
//! uploaded), the spec's expressions evaluated over their shapes, the outputs allocated, one packed
//! upload (host inputs, tables, draws) and the launches in order on the executor's stream;
//! inputs are released once the work read them. User kernels and built-in stages share it: a
//! built-in executor computes its per-batch draws as host tables and hands them over.
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_gpu::triton::{self, Arg};
use forebay_plan::kernel::{BindKind, KernelSpec, eval, shape};

use crate::exec_buf::{DevBuf, ExecStream, Pack, Uploader, ck};
use crate::{Error, ExecResult as Result};
use forebay_runtime::device::{DType, DeviceTensor, Imported, Memory, View};

pub struct KernelExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    seed: u64,
    upload: Uploader,
    /// Scratch outputs (not returned), by output index: grown on demand, reused across batches
    /// (stream order keeps a batch's reuse after the previous batch's work).
    scratch: Vec<DevBuf>,
}

fn bad(what: String) -> Error {
    Error::Other(format!("kernel: {what}"))
}

/// `{N}` in a kernel name: input N's dtype (short form).
fn variant(name: &str, inputs: &[&View]) -> Result<String> {
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let j = rest[i..]
            .find('}')
            .ok_or(bad(format!("kernel name {name}: unclosed {{")))?;
        let n: usize = rest[i + 1..i + j]
            .parse()
            .map_err(|_| bad(format!("kernel name {name}: {{N}} expected")))?;
        let v = inputs.get(n).ok_or(bad(format!(
            "kernel name {name}: input {n} of {}",
            inputs.len()
        )))?;
        out.push_str(v.dtype.short());
        rest = &rest[i + j + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

impl KernelExec {
    pub fn new(ctx: Arc<CudaContext>, seed: u64) -> Result<Self> {
        ctx.bind_to_thread()?;
        Ok(KernelExec {
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            seed,
            scratch: Vec::new(),
        })
    }

    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> &Arc<CudaStream> {
        self.es.stream()
    }

    /// Run `spec`'s launches on `inputs` (GPU arrays on this executor's device or host arrays),
    /// with host `tables` and the batch's `draws`; returns the returned outputs, ready on this
    /// executor's stream. Built-in executors build a spec per batch (their launches depend on the
    /// draws); declared kernels pass the same one every batch.
    pub fn run(
        &mut self,
        spec: &KernelSpec,
        inputs: Vec<Imported>,
        tables: &[&[u8]],
        draws: &[u64],
    ) -> Result<Vec<DeviceTensor>> {
        let _span = forebay_core::trace::span(c"kernel.run");
        self.ctx.bind_to_thread()?;
        let sp = spec;
        sp.validate(inputs.len(), tables.len()).map_err(bad)?;
        let dtypes: Vec<DType> = sp
            .outputs
            .iter()
            .map(|o| DType::parse(&o.dtype))
            .collect::<forebay_runtime::Result<_>>()?;
        let gpu = Memory::Cuda(self.ctx.ordinal() as i32);
        let views: Vec<&View> = inputs.iter().map(|i| &i.view).collect();
        for (i, v) in views.iter().enumerate() {
            if v.memory != gpu && v.memory != Memory::Host {
                return Err(bad(format!(
                    "input {i} is on {:?}; this executor runs on {gpu:?}",
                    v.memory
                )));
            }
        }
        let shapes: Vec<Vec<i64>> = views.iter().map(|v| v.shape.clone()).collect();
        let samples = draws.len() as i64;
        let ev = |e: &[forebay_plan::kernel::ExprOp]| eval(e, &shapes, samples).map_err(bad);
        // Which inputs are passed as pointers (the others only lend their shapes).
        let mut as_ptr = vec![false; inputs.len()];
        let mut want_pos = false;
        for l in &sp.launches {
            for a in &l.args {
                match a.kind {
                    BindKind::Input => as_ptr[a.index as usize] = true,
                    BindKind::InputRaw if views[a.index as usize].memory != gpu => {
                        return Err(bad(format!(
                            "{}: input {} is bound by its own pointer and strides, so it must be on {gpu:?}",
                            l.kernel, a.index
                        )));
                    }
                    BindKind::Positions => want_pos = true,
                    _ => {}
                }
            }
        }
        // One packed upload: host inputs, tables, draws.
        let mut pk = Pack::default();
        let mut host_off = vec![None; inputs.len()];
        for (i, v) in views.iter().enumerate() {
            if as_ptr[i] && v.memory == Memory::Host {
                if !v.is_contiguous() {
                    return Err(bad(format!("host input {i} must be contiguous")));
                }
                let n = v.numel() as usize * v.dtype.size();
                // SAFETY: a host import of n contiguous bytes, alive for this call.
                let b = unsafe { std::slice::from_raw_parts(v.ptr as *const u8, n) };
                host_off[i] = Some(pk.put(b));
            }
        }
        let table_off: Vec<usize> = tables.iter().map(|t| pk.put(t)).collect();
        let pos: Vec<i64> = draws.iter().map(|&p| p as i64).collect();
        let pos_off = want_pos.then(|| pk.put(&pos));
        let stream = self.es.raw();
        let dp = self.upload.upload(&pk, stream)?;
        // GPU inputs as contiguous pointers.
        let mut copies: Vec<Option<(CudaSlice<u8>, View)>> = Vec::with_capacity(inputs.len());
        let mut ptrs = vec![0u64; inputs.len()];
        for (i, v) in views.iter().enumerate() {
            let c = if as_ptr[i] && v.memory == gpu {
                self.es.contiguous(v)?
            } else {
                None
            };
            ptrs[i] = match (&c, host_off[i]) {
                (Some((_, cv)), _) => cv.ptr,
                (None, Some(off)) => dp + off as u64,
                (None, None) => v.ptr,
            };
            copies.push(c);
        }
        // Outputs: returned ones freshly allocated (the consumer owns them), scratch reused.
        let st = self.es.stream.clone();
        if self.scratch.len() < sp.outputs.len() {
            self.scratch.resize_with(sp.outputs.len(), DevBuf::default);
        }
        let mut outs: Vec<(Option<CudaSlice<u8>>, Vec<i64>)> = Vec::with_capacity(sp.outputs.len());
        let mut optr = Vec::with_capacity(sp.outputs.len());
        for (i, (o, &dt)) in sp.outputs.iter().zip(&dtypes).enumerate() {
            let shp = shape(&o.shape, &shapes, samples).map_err(bad)?;
            if shp.iter().any(|&d| d < 0) {
                return Err(bad(format!("output shape {shp:?}")));
            }
            let bytes = shp.iter().product::<i64>() as usize * dt.size();
            let (buf, ptr) = if o.returned {
                let b = self.es.alloc(bytes)?;
                let p = b.device_ptr(&st).0;
                (Some(b), p)
            } else {
                (None, self.scratch[i].ensure(bytes.max(1), stream)?)
            };
            if o.zero {
                // SAFETY: the buffer holds `bytes` (at least 1) on this stream.
                unsafe { ck(sys::cuMemsetD8Async(ptr, 0, bytes.max(1), stream))? };
            }
            optr.push(ptr);
            outs.push((buf, shp));
        }
        let mut r = Ok(());
        for l in &sp.launches {
            let name = variant(&l.kernel, &views)?;
            let k = triton::load(&self.ctx, &name)?;
            let mut args = Vec::with_capacity(l.args.len());
            for a in &l.args {
                args.push(match a.kind {
                    BindKind::Input => Arg::Ptr(ptrs[a.index as usize]),
                    BindKind::InputRaw => Arg::Ptr(views[a.index as usize].ptr),
                    BindKind::Output => Arg::Ptr(optr[a.index as usize]),
                    BindKind::Table => Arg::Ptr(dp + table_off[a.index as usize] as u64),
                    BindKind::Positions => Arg::Ptr(dp + pos_off.unwrap_or(0) as u64),
                    BindKind::Int32 => {
                        let v = ev(&a.expr)?;
                        let v32 = i32::try_from(v)
                            .map_err(|_| bad(format!("{name}: {v} does not fit int32")))?;
                        Arg::I32(v32)
                    }
                    BindKind::Int64 => Arg::I64(ev(&a.expr)?),
                    BindKind::Float32 => Arg::F32(a.value as f32),
                    BindKind::Seed => Arg::I64(self.seed as i64),
                });
            }
            let mut g = [1u32; 3];
            for (d, e) in l.grid.iter().enumerate() {
                let v = ev(e)?;
                g[d] = u32::try_from(v).map_err(|_| bad(format!("{name}: grid dim {v}")))?;
            }
            if g.contains(&0) {
                continue; // (an empty batch: nothing to launch)
            }
            // SAFETY: the arguments follow the spec, which the caller declared against the
            // kernel's signature (launch_raw checks the count); pointers are this batch's live
            // inputs (retired after the work), uploads and outputs.
            r = unsafe { k.launch_raw(stream, (g[0], g[1], g[2]), &args) };
            if r.is_err() {
                break;
            }
        }
        drop(copies); // (freed in stream order, after the launches)
        let ready = self.es.finish(inputs)?;
        r.map_err(Error::Other)?;
        Ok(outs
            .into_iter()
            .zip(&dtypes)
            .filter_map(|((buf, shp), &dt)| buf.map(|b| self.es.tensor(b, shp, dt, ready.clone())))
            .collect())
    }
}
