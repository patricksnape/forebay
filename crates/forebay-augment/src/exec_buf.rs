//! Shared machinery of the Rust stage executors (augment_exec, geometric_exec, kernel_exec, ...): the
//! executor's own stream (outputs, ready events, retiring imported inputs), device buffers grown
//! on demand, and the per-batch parameter pack uploaded through a ring of pinned slots.
use std::sync::Arc;

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::Region;
use forebay_gpu::pinned::PinnedRegion;
use forebay_gpu::triton::{self, Arg};

use crate::{Error, ExecResult as Result};
use forebay_runtime::device::{DType, DeviceTensor, Imported, Recycler, View};

/// Pinned slots in flight: a slot is rewritten only once its previous copy completed.
const RING: usize = 4;

pub(crate) fn ck(r: sys::CUresult) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Other(format!("executor: CUDA {r:?}")))
    }
}

/// A device allocation grown on demand (the old block freed after the stream that used it drained).
#[derive(Default)]
pub(crate) struct DevBuf {
    ptr: u64,
    cap: usize,
}

impl DevBuf {
    pub(crate) fn ensure(&mut self, bytes: usize, stream: sys::CUstream) -> Result<u64> {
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
            // SAFETY: the owning executor synchronises its last stream before it drops.
            unsafe {
                sys::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// A batch's parameters packed into one buffer (each array 8-byte aligned), uploaded at once.
#[derive(Default)]
pub(crate) struct Pack {
    pub(crate) bytes: Vec<u8>,
}

impl Pack {
    /// Append `v`; returns its byte offset.
    pub(crate) fn put<T: Copy>(&mut self, v: &[T]) -> usize {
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

struct Slot {
    host: PinnedRegion,
    copied: Option<sys::CUevent>,
}

/// Uploads packs through the next pinned slot into a device buffer, on the caller's stream.
pub(crate) struct Uploader {
    ctx: Arc<CudaContext>,
    ring: Vec<Slot>,
    next: usize,
    dev: DevBuf,
}

// SAFETY: the slots' raw event handles are only used by the owning executor, under &mut self.
unsafe impl Send for Uploader {}

impl Uploader {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let mut ring = Vec::with_capacity(RING);
        for _ in 0..RING {
            ring.push(Slot {
                host: PinnedRegion::alloc(ctx, 1 << 16)?,
                copied: None,
            });
        }
        Ok(Uploader {
            ctx: ctx.clone(),
            ring,
            next: 0,
            dev: DevBuf::default(),
        })
    }

    /// Copy `pk` to the device in stream order; returns its device address (valid for this batch's
    /// kernels: the next upload may reuse the buffer, in stream order).
    pub(crate) fn upload(&mut self, pk: &Pack, stream: sys::CUstream) -> Result<u64> {
        let _span = forebay_core::trace::span(c"exec.upload");
        let slot = &mut self.ring[self.next];
        self.next = (self.next + 1) % RING;
        // SAFETY: driver calls on handles this uploader owns; the slot's host bytes are written only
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
        let dp = self.dev.ensure(pk.bytes.len(), stream)?;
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
        Ok(dp)
    }
}

impl Drop for Uploader {
    fn drop(&mut self) {
        for s in &mut self.ring {
            if let Some(ev) = s.copied.take() {
                // SAFETY: an event this uploader created; synchronised before its slot is freed.
                unsafe {
                    sys::cuEventSynchronize(ev);
                    sys::cuEventDestroy_v2(ev);
                }
            }
        }
    }
}

/// An executor's own stream: its outputs are allocated on it and handed out with a ready event
/// (consumers wait on it at export, as for lane batches); its imported inputs are released only
/// after the work that read them completed (the producer may reuse the memory at once).
pub(crate) struct ExecStream {
    ctx: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    /// The outputs' buffers.
    recycler: Recycler,
    retire: Arc<Retire>,
}

/// Imports waiting for the work that read them: a thread releases each batch's as soon as its
/// event completes (holding them until the next batch kept lane buffers out of the pool: with
/// map overlap and the consumer's batch, that exhausted max_batches_out and deadlocked the lane).
/// A batch's ready event and the imports its work read.
type Retiring = (Arc<CudaEvent>, Vec<Imported>);

#[derive(Default)]
struct Retire {
    /// (pending batches, stopped, a batch being retired)
    queue: Mutex<(VecDeque<Retiring>, bool, bool)>,
    more: Condvar,
    /// Signalled when the queue is empty and nothing is being retired.
    idle: Condvar,
}

/// Every live executor's retire queue (for [`quiesce`]).
static RETIRES: Mutex<Vec<std::sync::Weak<Retire>>> = Mutex::new(Vec::new());
/// Set by [`quiesce`] at interpreter exit: imports are leaked from then on, never released.
static EXITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Release every import still waiting in an executor's retire queue and stop releasing any later
/// (they are leaked). Call at interpreter exit without holding the GIL (forebay registers it with atexit, followed
/// by the image lanes' `forebay_image::image::quiesce_gpu_decodes`): an import's deleter may take the GIL
/// (PyTorch's does), and a thread taking it while Python finalises is ended by pthread_exit, whose unwinding
/// through Rust aborts the process.
pub fn quiesce() {
    let live: Vec<Arc<Retire>> = RETIRES
        .lock()
        .unwrap()
        .iter()
        .filter_map(|w| w.upgrade())
        .collect();
    for r in live {
        let mut q = r.queue.lock().unwrap();
        while !q.0.is_empty() || q.2 {
            q = r.idle.wait(q).unwrap();
        }
    }
    EXITING.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Drop `imports`, or leak them once the interpreter is exiting ([`quiesce`]).
fn release(imports: Vec<Imported>) {
    if EXITING.load(std::sync::atomic::Ordering::SeqCst) {
        std::mem::forget(imports);
    } else {
        drop(imports);
    }
}

// SAFETY: the events are only synchronised and the imports only dropped (their producers'
// deleters are thread-safe: PyTorch / JAX free in C++, NumPy / CuPy take the GIL themselves).
unsafe impl Send for Retire {}
// SAFETY: as above; the queue is behind a mutex.
unsafe impl Sync for Retire {}

impl Retire {
    fn run(&self) {
        loop {
            let (ev, imports) = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if let Some(item) = q.0.pop_front() {
                        q.2 = true;
                        break item;
                    }
                    q.2 = false;
                    self.idle.notify_all();
                    if q.1 {
                        return;
                    }
                    q = self.more.wait(q).unwrap();
                }
            };
            {
                let _span = forebay_core::trace::span(c"exec.retire");
                let _ = ev.synchronize();
            }
            release(imports);
        }
    }
}

impl ExecStream {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let retire = Arc::new(Retire::default());
        {
            let mut all = RETIRES.lock().unwrap();
            all.retain(|w| w.strong_count() > 0);
            all.push(Arc::downgrade(&retire));
        }
        let r = retire.clone();
        let ctx2 = ctx.clone();
        std::thread::Builder::new()
            .name("forebay-retire".into())
            .spawn(move || {
                let _ = ctx2.bind_to_thread();
                r.run()
            })?;
        Ok(ExecStream {
            ctx: ctx.clone(),
            stream: ctx.new_stream()?,
            recycler: Recycler::default(),
            retire,
        })
    }

    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub(crate) fn raw(&self) -> sys::CUstream {
        self.stream.cu_stream()
    }

    /// An output buffer of `bytes`, allocated in stream order.
    pub(crate) fn alloc(&self, bytes: usize) -> Result<CudaSlice<u8>> {
        // SAFETY: every byte of an output is written by the executor's kernels before its ready
        // event.
        Ok(unsafe { self.recycler.get(&self.stream, bytes.max(1)) }?)
    }

    /// `v` made contiguous on this stream (array_copy), when it is not: the copy's buffer (freed
    /// in stream order when dropped, so drop it after the work that reads it is enqueued) and its
    /// view.
    pub(crate) fn contiguous(&self, v: &View) -> Result<Option<(CudaSlice<u8>, View)>> {
        let _span = forebay_core::trace::span(c"exec.copy");
        if v.is_contiguous() {
            return Ok(None);
        }
        if v.shape.len() > 6 {
            return Err(Error::Other(format!(
                "executor: strided arrays of up to 6 dims, got {:?}",
                v.shape
            )));
        }
        let pad = 6 - v.shape.len();
        let dims: Vec<i64> = std::iter::repeat_n(1, pad)
            .chain(v.shape.iter().copied())
            .collect();
        let st: Vec<i64> = std::iter::repeat_n(0, pad)
            .chain(v.strides.iter().copied())
            .collect();
        let n = v.numel();
        let buf = self.alloc(n as usize * v.dtype.size())?;
        let k = triton::load(&self.ctx, "array_copy")?;
        let dst = buf.device_ptr(&self.stream).0;
        let mut args = vec![Arg::Ptr(v.ptr), Arg::Ptr(dst), Arg::I64(n)];
        args.extend(dims[1..].iter().map(|&d| Arg::I64(d)));
        args.extend(st.iter().map(|&s| Arg::I64(s)));
        args.push(Arg::I32(v.dtype.size() as i32));
        // SAFETY: `v` describes live device memory (an import the caller keeps until retired);
        // `buf` holds its numel x esize bytes.
        unsafe {
            k.launch_raw(
                self.raw(),
                ((n as u64).div_ceil(k.meta.block.max(1) as u64) as u32, 1, 1),
                &args,
            )
        }
        .map_err(Error::Other)?;
        let view = View {
            ptr: dst,
            strides: View::contiguous_strides(&v.shape),
            ..v.clone()
        };
        Ok(Some((buf, view)))
    }

    /// After a batch's work was enqueued: its ready event; `imports` are released (by the retire
    /// thread) as soon as it completed.
    pub(crate) fn finish(&mut self, imports: Vec<Imported>) -> Result<Arc<CudaEvent>> {
        let ev = Arc::new(self.stream.record_event(None)?);
        self.retire
            .queue
            .lock()
            .unwrap()
            .0
            .push_back((ev.clone(), imports));
        self.retire.more.notify_one();
        Ok(ev)
    }

    /// A tensor of `buf` (contiguous `shape` of `dtype`), ready at `ready`.
    pub(crate) fn tensor(
        &self,
        buf: CudaSlice<u8>,
        shape: Vec<i64>,
        dtype: DType,
        ready: Arc<CudaEvent>,
    ) -> DeviceTensor {
        DeviceTensor::owned(
            self.ctx.clone(),
            buf,
            self.stream.clone(),
            shape,
            None,
            dtype,
            ready,
        )
        .recycled(&self.recycler)
    }
}

impl Drop for ExecStream {
    fn drop(&mut self) {
        // The work done, the imports still queued go here (not joined: a deleter taking the GIL on
        // the retire thread must not wait on a dropping thread that holds it); the executor's
        // buffers drop after this field.
        let _ = self.stream.synchronize();
        let rest = {
            let mut q = self.retire.queue.lock().unwrap();
            q.1 = true;
            std::mem::take(&mut q.0)
        };
        self.retire.more.notify_one();
        for (_, imports) in rest {
            release(imports);
        }
    }
}
