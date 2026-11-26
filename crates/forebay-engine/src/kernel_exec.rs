//! Declarative Triton launches run from Rust (forebay_plan::kernel::KernelSpec; forebay.Kernel):
//! per batch the inputs (DLPack imports: GPU arrays made contiguous when needed, host arrays
//! uploaded), the spec's expressions evaluated over their shapes, the outputs allocated, one packed
//! upload (host inputs, tables, positions) and the launches in order on the executor's stream;
//! inputs are released once the work read them. User kernels and built-in stages share it: a
//! built-in executor computes its per-batch draws as host tables and hands them over.
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, DevicePtr, sys};
use forebay_cuda::triton::{self, Arg};
use forebay_plan::kernel::{BindKind, KernelSpec, eval, shape};

use crate::device::{DType, DeviceTensor, Imported, Memory, View};
use crate::exec_buf::{ExecStream, Pack, Uploader, ck};
use crate::{Error, Result};

pub struct KernelExec {
    /// (First: dropped first, draining the stream before the buffers go.)
    es: ExecStream,
    ctx: Arc<CudaContext>,
    spec: KernelSpec,
    seed: u64,
    dtypes: Vec<DType>,
    upload: Uploader,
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
    pub fn new(ctx: Arc<CudaContext>, spec: KernelSpec, seed: u64) -> Result<Self> {
        ctx.bind_to_thread()?;
        let dtypes = spec
            .outputs
            .iter()
            .map(|o| DType::parse(&o.dtype))
            .collect::<Result<_>>()?;
        Ok(KernelExec {
            es: ExecStream::new(&ctx)?,
            upload: Uploader::new(&ctx)?,
            ctx,
            spec,
            seed,
            dtypes,
        })
    }

    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> u64 {
        self.es.raw() as u64
    }

    /// Run the spec's launches on `inputs` (GPU arrays on this executor's device or host arrays),
    /// with host `tables` and the batch's `positions`; returns the returned outputs, ready on this
    /// executor's stream.
    pub fn run(
        &mut self,
        inputs: Vec<Imported>,
        tables: &[&[u8]],
        positions: &[u64],
    ) -> Result<Vec<DeviceTensor>> {
        let _span = crate::trace::span(c"kernel.run");
        self.ctx.bind_to_thread()?;
        let sp = &self.spec;
        sp.validate(inputs.len(), tables.len()).map_err(bad)?;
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
        let samples = positions.len() as i64;
        let ev = |e: &[forebay_plan::kernel::ExprOp]| eval(e, &shapes, samples).map_err(bad);
        // Which inputs are passed as pointers (the others only lend their shapes).
        let mut as_ptr = vec![false; inputs.len()];
        let mut want_pos = false;
        for l in &sp.launches {
            for a in &l.args {
                match a.kind {
                    BindKind::Input => as_ptr[a.index as usize] = true,
                    BindKind::Positions => want_pos = true,
                    _ => {}
                }
            }
        }
        // One packed upload: host inputs, tables, positions.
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
        let pos: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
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
        // Outputs.
        let st = self.es.stream.clone();
        let mut outs = Vec::with_capacity(sp.outputs.len());
        for (o, &dt) in sp.outputs.iter().zip(&self.dtypes) {
            let shp = shape(&o.shape, &shapes, samples).map_err(bad)?;
            if shp.iter().any(|&d| d < 0) {
                return Err(bad(format!("output shape {shp:?}")));
            }
            let bytes = shp.iter().product::<i64>() as usize * dt.size();
            let buf = self.es.alloc(bytes)?;
            if o.zero {
                // SAFETY: `buf` holds `bytes` (at least 1) on this stream.
                unsafe {
                    ck(sys::cuMemsetD8Async(
                        buf.device_ptr(&st).0,
                        0,
                        bytes.max(1),
                        stream,
                    ))?
                };
            }
            outs.push((buf, shp));
        }
        let optr: Vec<u64> = outs.iter().map(|(b, _)| b.device_ptr(&st).0).collect();
        let mut r = Ok(());
        for l in &sp.launches {
            let name = variant(&l.kernel, &views)?;
            let k = triton::load(&self.ctx, &name)?;
            let mut args = Vec::with_capacity(l.args.len());
            for a in &l.args {
                args.push(match a.kind {
                    BindKind::Input => Arg::Ptr(ptrs[a.index as usize]),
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
            .zip(&sp.outputs)
            .zip(&self.dtypes)
            .filter(|((_, o), _)| o.returned)
            .map(|(((buf, shp), _), &dt)| self.es.tensor(buf, shp, dt, ready.clone()))
            .collect())
    }
}
