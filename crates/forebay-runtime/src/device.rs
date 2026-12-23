//! Device batch tensors: pooled GPU buffers handed to consumers without copies (DLPack).
//!
//! A lane writes each batch into a buffer from its [`BufferPool`] on the lane stream and records a
//! ready event. Export ([`DeviceTensor::into_dlpack`]) makes the consumer's stream wait on that event
//! (no host sync). When the consumer frees the tensor, the buffer goes back to the pool together
//! with an event recorded on the consumer's stream at that moment; the lane stream waits on it
//! before writing the buffer again, so work the consumer queued on the tensor finishes first.
//!
//! Stage executors (augment, geometric, mixup) produce owned tensors the same way: a buffer they
//! allocate on their stream ([`DeviceTensor::owned`]), freed in stream order after the consumer's
//! release. Their inputs come in through DLPack from any array library ([`Imported`]).
//!
//! Lanes on the CPU ([`Device::Cpu`]) hand out [`HostTensor`]s instead: the batch stays in the host
//! staging region the decode threads wrote it into, and the region goes back to the lane when the
//! consumer drops the tensor (DLPack kDLCPU, or the Python buffer protocol).
use forebay_core::logger::Wait;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::Region;
use forebay_gpu::dlpack::{DLDataType, DLDevice, DLManagedTensor, DLTensor};
use forebay_gpu::pinned::PinnedRegion;

use crate::{Error, Result};

const KDL_CUDA: i32 = 2;
const KDL_CPU: i32 = 1;

/// Where a lane produces its batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Host memory only: no CUDA context is created, batches are [`HostTensor`]s.
    Cpu,
    /// This CUDA device (ordinal): batches are [`DeviceTensor`]s.
    Cuda(usize),
}

impl Device {
    /// The CUDA ordinal (None on the CPU).
    pub fn cuda(self) -> Option<usize> {
        match self {
            Device::Cpu => None,
            Device::Cuda(n) => Some(n),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    I64,
    F32,
    BF16,
    I16,
    U16,
    I32,
    F16,
    F64,
    /// One byte, 0 / 1 (kernels treat it as uint8).
    Bool,
}

impl DType {
    /// Every dtype, in DType order.
    pub const ALL: [DType; 10] = [
        DType::U8,
        DType::I64,
        DType::F32,
        DType::BF16,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::F16,
        DType::F64,
        DType::Bool,
    ];

    /// The NumPy / PyTorch / JAX name ("uint8", "bfloat16", ...).
    pub fn name(self) -> &'static str {
        match self {
            DType::U8 => "uint8",
            DType::I64 => "int64",
            DType::F32 => "float32",
            DType::BF16 => "bfloat16",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::F16 => "float16",
            DType::F64 => "float64",
            DType::Bool => "bool",
        }
    }

    /// The short form kernel variants are named by ("u8", "bf16", "f32", ...; bool as "u8").
    pub fn short(self) -> &'static str {
        match self {
            DType::U8 | DType::Bool => "u8",
            DType::I64 => "i64",
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::I16 => "i16",
            DType::U16 => "u16",
            DType::I32 => "i32",
            DType::F16 => "f16",
            DType::F64 => "f64",
        }
    }

    /// From [`DType::name`].
    pub fn parse(name: &str) -> Result<DType> {
        DType::ALL
            .into_iter()
            .find(|d| d.name() == name)
            .ok_or_else(|| {
                Error::Other(format!(
                    "dtype {name}: one of {}",
                    DType::ALL.map(DType::name).join(", ")
                ))
            })
    }

    fn dl(self) -> DLDataType {
        let (code, bits) = match self {
            DType::U8 => (1, 8),
            DType::I64 => (0, 64),
            DType::F32 => (2, 32),
            DType::BF16 => (4, 16),
            DType::I16 => (0, 16),
            DType::U16 => (1, 16),
            DType::I32 => (0, 32),
            DType::F16 => (2, 16),
            DType::F64 => (2, 64),
            DType::Bool => (6, 8),
        };
        DLDataType {
            code,
            bits,
            lanes: 1,
        }
    }

    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::Bool => 1,
            DType::I64 | DType::F64 => 8,
            DType::F32 => 4,
            DType::BF16 | DType::I16 | DType::U16 | DType::F16 => 2,
            DType::I32 => 4,
        }
    }
}

impl From<forebay_source::decoder::DType> for DType {
    fn from(d: forebay_source::decoder::DType) -> DType {
        use forebay_source::decoder::DType as D;
        match d {
            D::U8 => DType::U8,
            D::I16 => DType::I16,
            D::U16 => DType::U16,
            D::I32 => DType::I32,
            D::I64 => DType::I64,
            D::F32 => DType::F32,
            D::F64 => DType::F64,
            D::Bool => DType::Bool,
            other => unreachable!("decoder dtype {other:?} has no device dtype"),
        }
    }
}

struct Free {
    buf: CudaSlice<u8>,
    /// Recorded on the consumer's stream when it released the buffer.
    released: Option<CudaEvent>,
}

/// A lane's consumer waiting in `next_batch`, shared by the lane's output buffers (device pools and
/// host regions). An output whose every buffer is held by the consumer while it waits allocates one
/// more: no buffer can come back before the consumer has its batch (a loop that keeps batches, such
/// as a trainer holding an optimizer step's micro-batches while it fetches the next step's).
#[derive(Clone, Default)]
pub struct Waiting(Arc<AtomicUsize>);

impl Waiting {
    /// The consumer waits until the guard drops (held over a lane's `next_batch`).
    pub fn enter(&self) -> WaitingGuard {
        self.0.fetch_add(1, Ordering::SeqCst);
        WaitingGuard(self.0.clone())
    }

    fn now(&self) -> bool {
        self.0.load(Ordering::SeqCst) > 0
    }
}

/// See [`Waiting::enter`].
#[must_use]
pub struct WaitingGuard(Arc<AtomicUsize>);

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct PoolInner {
    ctx: Arc<CudaContext>,
    bytes: usize,
    cap: usize,
    state: Mutex<(Vec<Free>, usize)>, // (free buffers, buffers alive)
    cv: Condvar,
    /// Buffers handed out as DeviceTensors and not yet dropped (held by the consumer).
    out: AtomicUsize,
    waiting: Waiting,
    /// Set when the lane is dropped: waiting gets fail, returned buffers are freed.
    closed: AtomicBool,
}

/// Fixed-size device buffers: up to `cap` are made as batches need them, then a batch waits for one
/// the consumer released, unless the consumer holds them all and waits for its next batch
/// ([`Waiting`]): the pool then grows by one, and keeps the buffers it grew by.
#[derive(Clone)]
pub struct BufferPool(Arc<PoolInner>);

impl BufferPool {
    pub fn new(ctx: Arc<CudaContext>, bytes: usize, cap: usize, waiting: &Waiting) -> Self {
        BufferPool(Arc::new(PoolInner {
            ctx,
            bytes,
            cap: cap.max(1),
            state: Mutex::new((Vec::new(), 0)),
            cv: Condvar::new(),
            out: AtomicUsize::new(0),
            waiting: waiting.clone(),
            closed: AtomicBool::new(false),
        }))
    }

    /// The lane is gone: wake and fail any waiting `get` (a blocked IO task otherwise kept the
    /// pool, and its device memory, alive after the lane was dropped), free the idle buffers now
    /// and the consumer's when it drops them.
    pub fn close(&self) {
        self.0.closed.store(true, Ordering::Relaxed);
        let mut g = self.0.state.lock().unwrap();
        for f in g.0.drain(..) {
            free_after(f.buf, f.released);
        }
        self.0.cv.notify_all();
    }

    /// A buffer ready to be written on `stream` (which is made to wait for the consumer's last use).
    pub fn get(&self, stream: &Arc<CudaStream>) -> Result<CudaSlice<u8>> {
        let p = &self.0;
        let mut g = p.state.lock().unwrap();
        let mut waiting = None;
        let mut stalled = Wait::default();
        loop {
            if p.closed.load(Ordering::Relaxed) {
                return Err(Error::Other("engine closed".into()));
            }
            if !g.0.is_empty() {
                // A buffer the consumer is done with on the GPU already (its release event complete),
                // else the one released longest ago: the newest (Vec::pop) carries the latest release
                // event - the end of the training step in flight - and the lane stream's wait on it
                // pushed this batch's upload and crop to that step boundary, where the next step waited
                // for them (A100 ResNet-18: the ~14 ms upload ran between steps, +17% per step).
                let i =
                    g.0.iter()
                        .position(|f| f.released.as_ref().is_none_or(|e| e.is_complete()))
                        .unwrap_or(0);
                let f = g.0.remove(i);
                drop(g);
                if let Some(ev) = &f.released {
                    stream.wait(ev)?;
                }
                return Ok(f.buf);
            }
            // Below the cap; or the consumer holds every buffer while it waits for a batch, so none
            // can come back (the buffers in batches being made or not yet taken are not held).
            if g.1 < p.cap || (p.waiting.now() && p.out.load(Ordering::SeqCst) >= g.1) {
                g.1 += 1;
                drop(g);
                // SAFETY: the lane writes every byte of a batch it hands out before the ready event.
                return Ok(unsafe { stream.alloc::<u8>(p.bytes) }?);
            }
            // (Every buffer out: the consumer holds them, or they are in batches being made.)
            stalled.check(|| format!("one of {} device buffers to come back", g.1));
            if waiting.is_none() {
                waiting = Some(forebay_core::trace::span(c"pool.wait"));
            }
            g = p.cv.wait_timeout(g, Duration::from_millis(20)).unwrap().0;
        }
    }

    fn put(&self, buf: CudaSlice<u8>, released: Option<CudaEvent>) {
        if self.0.closed.load(Ordering::Relaxed) {
            free_after(buf, released);
            return;
        }
        let mut g = self.0.state.lock().unwrap();
        g.0.push(Free { buf, released });
        self.0.cv.notify_one();
    }
}

/// The largest buffer a [`Recycler`] keeps, and the bytes and buffers it keeps idle in all.
const RECYCLED: usize = 16 << 20;
const RECYCLED_IDLE: usize = 64 << 20;
const RECYCLED_BUFFERS: usize = 64;

/// Small device buffers of one stream, of any size, used again instead of freed: allocating and freeing one costs tens
/// of microseconds, on the thread that drops the batch. A buffer is used again once the consumer's work on it is done;
/// until then a request gets a new one, so nothing waits.
#[derive(Clone, Default)]
pub struct Recycler(Arc<Mutex<Idle>>);

#[derive(Default)]
struct Idle(Vec<Free>);

impl Recycler {
    /// A buffer of `bytes` on `stream`, always the same one.
    ///
    /// # Safety
    /// Its bytes are whatever they were: the caller writes them, on `stream`, before anything reads them.
    pub unsafe fn get(&self, stream: &Arc<CudaStream>, bytes: usize) -> Result<CudaSlice<u8>> {
        let idle = {
            let mut g = self.0.lock().unwrap();
            let done = |f: &Free| f.released.as_ref().is_none_or(|e| e.is_complete());
            let i = g.0.iter().position(|f| f.buf.len() == bytes && done(f));
            i.map(|i| g.0.remove(i).buf)
        };
        match idle {
            Some(buf) => Ok(buf),
            // SAFETY: the caller's.
            None => Ok(unsafe { stream.alloc::<u8>(bytes) }?),
        }
    }

    fn put(&self, buf: CudaSlice<u8>, released: Option<CudaEvent>) {
        if buf.len() > RECYCLED {
            return free_after(buf, released);
        }
        let mut old = Vec::new();
        {
            let mut g = self.0.lock().unwrap();
            g.0.push(Free { buf, released });
            let mut held: usize = g.0.iter().map(|f| f.buf.len()).sum();
            while held > RECYCLED_IDLE || g.0.len() > RECYCLED_BUFFERS {
                let f = g.0.remove(0);
                held -= f.buf.len();
                old.push(f);
            }
        }
        for f in old {
            free_after(f.buf, f.released);
        }
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        for f in self.0.drain(..) {
            free_after(f.buf, f.released);
        }
    }
}

/// Free `buf` once the work on it from other streams (up to each of `used`) is done: cudarc orders the free on
/// the buffer's own (lane) stream, so that stream waits for the events first.
pub fn free_after(buf: CudaSlice<u8>, used: impl IntoIterator<Item = CudaEvent>) {
    // (from any thread: the last holder of a batch)
    let _ = buf.context().bind_to_thread();
    for ev in used {
        // (Best effort: a failed wait means the context is already broken.)
        let _ = buf.stream().wait(&ev);
    }
    drop(buf);
}

/// A device tensor backed by a pooled buffer, valid once `ready` has completed on the lane stream.
pub struct DeviceTensor {
    buf: Option<CudaSlice<u8>>,
    /// None: an owned buffer (freed or recycled, not pooled, after the consumer's release).
    pool: Option<BufferPool>,
    /// Where an owned buffer goes when it is small (None: it is freed).
    recycler: Option<Recycler>,
    ctx: Arc<CudaContext>,
    /// Element strides (None: contiguous).
    pub strides: Option<Vec<i64>>,
    stream: Arc<CudaStream>,
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub ready: Arc<CudaEvent>,
    pub device: i32,
    consumer: Option<sys::CUstream>,
    /// Keeps `consumer` alive when it is one of forebay's own streams: a batch may outlive the stage that read it.
    reader: Option<Arc<CudaStream>>,
    /// The host memory these values were uploaded from, while they are the same: a padded list column's.
    host: Option<Vec<u8>>,
    /// Exported with no consumer stream (DLPack `stream=None` / `-1`): the consumer's work on the
    /// buffer is on a stream forebay does not know, so the buffer is reused only after the context
    /// synchronises.
    unordered: bool,
}

// SAFETY: the raw consumer stream handle is only used to record an event on release; CUDA stream
// handles may be used from any thread.
unsafe impl Send for DeviceTensor {}

impl DeviceTensor {
    pub fn new(
        buf: CudaSlice<u8>,
        pool: BufferPool,
        stream: Arc<CudaStream>,
        shape: Vec<i64>,
        dtype: DType,
        ready: Arc<CudaEvent>,
        device: i32,
    ) -> Self {
        pool.0.out.fetch_add(1, Ordering::SeqCst);
        DeviceTensor {
            buf: Some(buf),
            ctx: pool.0.ctx.clone(),
            pool: Some(pool),
            recycler: None,
            strides: None,
            stream,
            shape,
            dtype,
            ready,
            device,
            consumer: None,
            reader: None,
            host: None,
            unordered: false,
        }
    }

    /// A tensor in a buffer the caller allocated on `stream` (`strides` in elements; None:
    /// contiguous), ready once `ready` completes.
    #[allow(clippy::too_many_arguments)]
    pub fn owned(
        ctx: Arc<CudaContext>,
        buf: CudaSlice<u8>,
        stream: Arc<CudaStream>,
        shape: Vec<i64>,
        strides: Option<Vec<i64>>,
        dtype: DType,
        ready: Arc<CudaEvent>,
    ) -> Self {
        DeviceTensor {
            buf: Some(buf),
            pool: None,
            recycler: None,
            device: ctx.ordinal() as i32,
            ctx,
            strides,
            stream,
            shape,
            dtype,
            ready,
            consumer: None,
            reader: None,
            host: None,
            unordered: false,
        }
    }

    /// The tensor's buffer came from `r`, on the tensor's stream, and goes back to it.
    pub fn recycled(mut self, r: &Recycler) -> Self {
        self.recycler = Some(r.clone());
        self
    }

    pub fn ptr(&self) -> u64 {
        let (p, _sync) = self.buf.as_ref().unwrap().device_ptr(&self.stream);
        p
    }

    /// Queue `f(base address, stream)` on the tensor's stream after the work its ready event covers, then move the
    /// ready event past it (before export: the tensor is still the lane's).
    fn on_stream(&mut self, f: impl FnOnce(u64, sys::CUstream) -> Result<()>) -> Result<()> {
        self.host = None;
        self.ctx.bind_to_thread()?;
        self.stream.wait(&self.ready)?;
        f(self.ptr(), self.stream.cu_stream())?;
        self.ready = Arc::new(self.stream.record_event(None)?);
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * self.dtype.size()
    }

    /// Make the `slot` bytes at slot `dst` a copy of slot `src` for every `(dst, src)` in `moves` (slots of `slot`
    /// bytes from the start of the buffer; a source is never a destination), queued on the tensor's stream after its
    /// writes; the ready event moves past the copies. The tensor must not be exported yet.
    pub fn copy_slots(&mut self, moves: &[(usize, usize)], slot: usize) -> Result<()> {
        if moves.is_empty() || slot == 0 {
            return Ok(());
        }
        let n = self.bytes() / slot;
        if let Some(&(d, s)) = moves.iter().find(|&&(d, s)| d >= n || s >= n) {
            return Err(Error::Other(format!("copy_slots: slot {s} to {d} of {n}")));
        }
        self.on_stream(|base, stream| {
            for &(d, s) in moves {
                // SAFETY: two distinct slots inside the tensor's buffer, on its stream after its writes.
                let r = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        base + (d * slot) as u64,
                        base + (s * slot) as u64,
                        slot,
                        stream,
                    )
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("copy_slots: {r:?}")));
                }
            }
            Ok(())
        })
    }

    /// Zero the slots `slots` of `slot` bytes each, as [`DeviceTensor::copy_slots`] orders its copies.
    pub fn zero_slots(&mut self, slots: &[usize], slot: usize) -> Result<()> {
        if slots.is_empty() || slot == 0 {
            return Ok(());
        }
        let n = self.bytes() / slot;
        if let Some(&s) = slots.iter().find(|&&s| s >= n) {
            return Err(Error::Other(format!("zero_slots: slot {s} of {n}")));
        }
        self.on_stream(|base, stream| {
            for &s in slots {
                // SAFETY: a slot inside the tensor's buffer, on its stream after its writes.
                let r = unsafe { sys::cuMemsetD8Async(base + (s * slot) as u64, 0, slot, stream) };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("zero_slots: {r:?}")));
                }
            }
            Ok(())
        })
    }

    /// A new tensor of `shape` (this tensor's dtype) on this tensor's stream: the byte ranges `(offset, len)` of
    /// this tensor end to end, copied after its writes, ready once the copies complete. Its buffer is its own
    /// (freed, not pooled).
    pub fn gathered(&self, ranges: &[(usize, usize)], shape: Vec<i64>) -> Result<DeviceTensor> {
        let total: usize = ranges.iter().map(|r| r.1).sum();
        let have = self.bytes();
        if let Some(&(o, l)) = ranges.iter().find(|&&(o, l)| o + l > have) {
            return Err(Error::Other(format!(
                "gathered: bytes {o}..{} of {have}",
                o + l
            )));
        }
        self.ctx.bind_to_thread()?;
        self.stream.wait(&self.ready)?;
        // SAFETY: every byte the tensor exposes is written by the copies below before its ready event.
        let buf = unsafe { self.stream.alloc::<u8>(total.max(8)) }?;
        {
            let (dst, _sync) = buf.device_ptr(&self.stream);
            let src = self.ptr();
            let mut at = 0u64;
            for &(o, l) in ranges {
                if l > 0 {
                    // SAFETY: inside both buffers (checked above; `buf` holds the ranges' total), on the stream.
                    let r = unsafe {
                        sys::cuMemcpyDtoDAsync_v2(
                            dst + at,
                            src + o as u64,
                            l,
                            self.stream.cu_stream(),
                        )
                    };
                    if r != sys::CUresult::CUDA_SUCCESS {
                        return Err(Error::Other(format!("gathered: {r:?}")));
                    }
                }
                at += l as u64;
            }
        }
        let ready = Arc::new(self.stream.record_event(None)?);
        Ok(DeviceTensor::owned(
            self.ctx.clone(),
            buf,
            self.stream.clone(),
            shape,
            None,
            self.dtype,
            ready,
        ))
    }

    /// `values` as a new int64 tensor of shape `[values.len()]` on this tensor's stream (after its writes), ready
    /// once the copy completes.
    pub fn sibling_i64(&self, values: &[i64]) -> Result<DeviceTensor> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.sibling(&bytes, DType::I64, vec![values.len() as i64])
    }

    /// The little-endian values `bytes` as a new tensor on this tensor's stream (after its writes), ready once the
    /// copy completes.
    pub fn sibling(&self, bytes: &[u8], dtype: DType, shape: Vec<i64>) -> Result<DeviceTensor> {
        if bytes.len() as i64 != shape.iter().product::<i64>() * dtype.size() as i64 {
            return Err(Error::Other(format!(
                "sibling: {} bytes for {shape:?} of {}",
                bytes.len(),
                dtype.name()
            )));
        }
        self.ctx.bind_to_thread()?;
        self.stream.wait(&self.ready)?;
        // SAFETY: written by the copy below before the ready event.
        let mut buf = unsafe { self.stream.alloc::<u8>(bytes.len().max(8)) }?;
        // (pageable memory: the driver stages it before the call returns)
        if !bytes.is_empty() {
            self.stream.memcpy_htod(bytes, &mut buf)?;
        }
        let ready = Arc::new(self.stream.record_event(None)?);
        Ok(DeviceTensor::owned(
            self.ctx.clone(),
            buf,
            self.stream.clone(),
            shape,
            None,
            dtype,
            ready,
        ))
    }

    /// Element strides (row-major when the tensor is contiguous).
    pub fn element_strides(&self) -> Vec<i64> {
        self.strides
            .clone()
            .unwrap_or_else(|| View::contiguous_strides(&self.shape))
    }

    /// Bytes from the first element to one past the last one the strides reach (= bytes() when
    /// contiguous).
    pub fn span_bytes(&self) -> usize {
        span(&self.shape, &self.element_strides(), self.dtype)
    }

    /// Hand the tensor to a consumer on stream `consumer` (`None`: the consumer synchronises
    /// itself; `Some(null)`: the legacy default stream): the stream is made to wait on `ready`, and
    /// on drop the buffer goes back to its pool after the work the consumer queued on it so far.
    pub fn export_to(&mut self, consumer: Option<sys::CUstream>) -> Result<()> {
        // (the consumer may write to it)
        self.host = None;
        if let (Some(old), Some(new)) = (self.consumer, consumer)
            && old != new
        {
            // A second consumer (after a stage borrowed the tensor): it waits for the first one's work, so
            // the release event recorded on it covers both.
            self.ctx.bind_to_thread()?;
            let ev = self.ctx.new_event(None)?;
            // SAFETY: both are stream handles from the export protocol; the event outlives the calls (the wait
            // is queued before it drops, and CUDA keeps a recorded event's state).
            let r = unsafe {
                let r = sys::cuEventRecord(ev.cu_event(), old);
                if r == sys::CUresult::CUDA_SUCCESS {
                    sys::cuStreamWaitEvent(new, ev.cu_event(), 0)
                } else {
                    r
                }
            };
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!(
                    "export: ordering after the earlier consumer: {r:?}"
                )));
            }
        }
        if let Some(s) = consumer {
            // SAFETY: `s` is a stream handle supplied by the consumer (DLPack / export protocol);
            // the event is alive (Arc).
            let r = unsafe { sys::cuStreamWaitEvent(s, self.ready.cu_event(), 0) };
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("cuStreamWaitEvent: {r:?}")));
            }
        }
        match consumer {
            Some(_) => {
                self.consumer = consumer;
                self.reader = None;
            }
            // (an earlier consumer's ordering is kept)
            None => self.unordered = true,
        }
        Ok(())
    }

    /// The same bytes as `dtype` with `shape` (contiguous tensors; the byte count must match).
    /// Keep the first `n` entries along the leading dimension (same memory, a prefix).
    pub fn narrow(&mut self, n: i64) -> Result<()> {
        match self.shape.first() {
            Some(&d) if (0..=d).contains(&n) => {
                self.shape[0] = n;
                Ok(())
            }
            _ => Err(Error::Other(format!(
                "narrow: {n} entries of a tensor of shape {:?}",
                self.shape
            ))),
        }
    }

    pub fn reinterpret(&mut self, dtype: DType, shape: Vec<i64>) -> Result<()> {
        if self.strides.is_some() {
            return Err(Error::Other("reinterpret: the tensor is strided".into()));
        }
        let n = shape.iter().product::<i64>() as usize * dtype.size();
        if shape.iter().any(|&d| d < 0) || n != self.bytes() {
            return Err(Error::Other(format!(
                "reinterpret: {:?} {} is {n} bytes, the tensor holds {}",
                shape,
                dtype.name(),
                self.bytes()
            )));
        }
        self.dtype = dtype;
        self.shape = shape;
        Ok(())
    }

    /// Copy the tensor's span (span_bytes(): its elements as laid out by its strides) to host
    /// memory `dst`, after the tensor is ready; returns once the copy is done (at once when the values are still in
    /// host memory). The copy is queued
    /// on the tensor's own stream (never the default stream).
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        let n = self.span_bytes();
        if let Some(h) = self.host.as_deref().and_then(|h| h.get(..dst.len()))
            && dst.len() == n
        {
            dst.copy_from_slice(h);
            return Ok(());
        }
        if dst.len() != n {
            return Err(Error::Other(format!(
                "copy_to_host: {} bytes given, the tensor spans {n}",
                dst.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let buf = self.buf.as_ref().unwrap();
        self.stream.wait(&self.ready)?;
        self.stream.memcpy_dtoh(&buf.slice(0..n), dst)?;
        self.stream.record_event(None)?.synchronize()?;
        Ok(())
    }

    /// Hand the tensor to a DLPack consumer. `consumer` is its stream (`None`: the consumer
    /// synchronises itself; `Some(null)`: the legacy default stream); it is made to wait on `ready`.
    pub fn into_dlpack(mut self, consumer: Option<sys::CUstream>) -> Result<*mut DLManagedTensor> {
        self.export_to(consumer)?;
        let ptr = self.ptr();
        let (ndim, dtype, device) = (self.shape.len() as i32, self.dtype.dl(), self.device);
        let mut owner = Box::new(self);
        let shape = owner.shape.as_mut_ptr();
        let strides = owner
            .strides
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let mt = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: ptr as *mut c_void,
                device: DLDevice {
                    device_type: KDL_CUDA,
                    device_id: device,
                },
                ndim,
                dtype,
                shape,
                strides,
                byte_offset: 0,
            },
            manager_ctx: Box::into_raw(owner).cast(),
            deleter: Some(delete),
        });
        Ok(Box::into_raw(mt))
    }
}

impl Drop for DeviceTensor {
    fn drop(&mut self) {
        let Some(buf) = self.buf.take() else { return };
        if let Some(p) = &self.pool {
            p.0.out.fetch_sub(1, Ordering::SeqCst);
        }
        let ctx = self.ctx.clone();
        if self.unordered {
            // (no stream to record on: wait for all the context's work, the consumer's included)
            if ctx.bind_to_thread().is_ok() {
                let _ = ctx.synchronize();
            }
        }
        let released = self.consumer.and_then(|s| {
            ctx.bind_to_thread().ok()?;
            let ev = ctx.new_event(None).ok()?;
            // SAFETY: `s` is the consumer's stream from export; recording marks the end of the work
            // it has queued on this buffer so far.
            let r = unsafe { sys::cuEventRecord(ev.cu_event(), s) };
            (r == sys::CUresult::CUDA_SUCCESS).then_some(ev)
        });
        match (&self.pool, &self.recycler) {
            (Some(p), _) => p.put(buf, released),
            (None, Some(r)) => r.put(buf, released),
            (None, None) => free_after(buf, released),
        }
    }
}

unsafe extern "C" fn delete(mt: *mut DLManagedTensor) {
    if mt.is_null() {
        return;
    }
    // SAFETY: `mt` and its manager_ctx come from Box::into_raw in into_dlpack; DLPack calls the
    // deleter exactly once.
    unsafe {
        let mt = Box::from_raw(mt);
        drop(Box::from_raw(mt.manager_ctx.cast::<DeviceTensor>()));
    }
}

/// A lane's batch tensor: on its CUDA device, or in host memory ([`Device::Cpu`] lanes).
pub enum BatchTensor {
    Cuda(DeviceTensor),
    Host(HostTensor),
}

impl BatchTensor {
    /// Keep the first `n` entries along the leading dimension.
    pub fn narrow(&mut self, n: i64) -> Result<()> {
        match self {
            BatchTensor::Cuda(t) => t.narrow(n),
            BatchTensor::Host(t) => t.narrow(n),
        }
    }

    /// The tensor's shape.
    pub fn shape(&self) -> &[i64] {
        match self {
            BatchTensor::Cuda(t) => &t.shape,
            BatchTensor::Host(t) => &t.shape,
        }
    }

    /// Bytes per entry of the leading dimension (a slot of a batch), for a contiguous tensor.
    fn slot_bytes(&self, what: &str) -> Result<(usize, usize)> {
        let (shape, strided, bytes) = match self {
            BatchTensor::Cuda(t) => (&t.shape, t.strides.is_some(), t.bytes()),
            BatchTensor::Host(t) => (&t.shape, t.strides.is_some(), t.bytes()),
        };
        match shape.first() {
            Some(&n) if n > 0 && !strided => Ok((n as usize, bytes / n as usize)),
            Some(0) => Ok((0, 0)),
            _ => Err(Error::Other(format!(
                "{what}: a batch tensor of shape {shape:?}{}",
                if strided { ", strided" } else { "" }
            ))),
        }
    }

    /// Make slot `dst` a copy of slot `src` for every `(dst, src)` in `moves` (slots along the leading dimension).
    /// A source is never a destination. On the device the copies are queued on the tensor's stream after its
    /// writes, and the tensor's ready event moves past them; the tensor must not be exported yet.
    pub fn copy_slots(&mut self, moves: &[(usize, usize)]) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let (n, sb) = self.slot_bytes("copy_slots")?;
        if let Some(&(d, s)) = moves.iter().find(|&&(d, s)| d >= n || s >= n) {
            return Err(Error::Other(format!("copy_slots: slot {s} to {d} of {n}")));
        }
        match self {
            BatchTensor::Cuda(t) => t.copy_slots(moves, sb),
            BatchTensor::Host(t) => {
                let base = t.ptr();
                for &(d, s) in moves {
                    // SAFETY: two distinct slots inside the tensor (checked above), not yet handed out.
                    unsafe {
                        std::ptr::copy_nonoverlapping(base.add(s * sb), base.add(d * sb), sb)
                    };
                }
                Ok(())
            }
        }
    }

    /// Zero the slots `slots` (along the leading dimension), as [`BatchTensor::copy_slots`] orders its copies.
    pub fn zero_slots(&mut self, slots: &[usize]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let (n, sb) = self.slot_bytes("zero_slots")?;
        if let Some(&s) = slots.iter().find(|&&s| s >= n) {
            return Err(Error::Other(format!("zero_slots: slot {s} of {n}")));
        }
        match self {
            BatchTensor::Cuda(t) => t.zero_slots(slots, sb),
            BatchTensor::Host(t) => {
                let base = t.ptr();
                for &s in slots {
                    // SAFETY: a slot inside the tensor (checked above), not yet handed out.
                    unsafe { std::ptr::write_bytes(base.add(s * sb), 0, sb) };
                }
                Ok(())
            }
        }
    }
}

/// A host tensor that owns its memory: a lane's staging region (at `offset`), sent back to the
/// lane's free-region channel when the last tensor over it drops (a batch's tensors can share one
/// region: [`HostTensor::view`]), the way device batches return to their pool. Its bytes are
/// written before the lane hands it out (no ready event: host work is done).
pub struct HostTensor {
    owner: Arc<HostOwner>,
    offset: usize,
    /// Element strides (None: contiguous).
    pub strides: Option<Vec<i64>>,
    pub shape: Vec<i64>,
    pub dtype: DType,
}

/// A lane's free host regions: its output buffers on the CPU (Device::Cpu), and staging regions
/// that become the batch there. The consumer's [`HostTensor`]s send theirs back when they drop
/// ([`HostTensor::lane`]); the lane takes them, and puts back the ones it used itself. Like a
/// [`BufferPool`] it grows by one region when the consumer holds every region and waits for its
/// next batch ([`Waiting`]). A stop flag keeps a lane being dropped from leaving a thread waiting
/// for a region the consumer still holds.
#[derive(Clone)]
pub struct HostFree(Arc<HostFreeInner>);

struct HostFreeInner {
    tx: Sender<Arc<PinnedRegion>>,
    rx: Mutex<Receiver<Arc<PinnedRegion>>>,
    stop: AtomicBool,
    /// The size of a region it grows by, pinned in `ctx` (None: plain host memory).
    bytes: usize,
    ctx: Option<Arc<CudaContext>>,
    /// Regions made (free, in the lane, or held by the consumer).
    alive: AtomicUsize,
    /// Regions held by the consumer's HostTensors.
    out: AtomicUsize,
    waiting: Waiting,
}

impl HostFree {
    /// `n` free host buffers of `bytes` each.
    pub fn new(n: usize, bytes: usize, waiting: &Waiting) -> Self {
        let regions = (0..n).map(|_| PinnedRegion::host(bytes)).collect();
        Self::of(regions, bytes, None, waiting)
    }

    /// The free `regions`; it grows by regions of `bytes`, pinned in `ctx` (None: plain host memory).
    pub fn of(
        regions: Vec<PinnedRegion>,
        bytes: usize,
        ctx: Option<&Arc<CudaContext>>,
        waiting: &Waiting,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Arc<PinnedRegion>>();
        let n = regions.len();
        for r in regions {
            let _ = tx.send(Arc::new(r)); // (the receiver is alive: never fails)
        }
        HostFree(Arc::new(HostFreeInner {
            tx,
            rx: Mutex::new(rx),
            stop: AtomicBool::new(false),
            bytes,
            ctx: ctx.cloned(),
            alive: AtomicUsize::new(n),
            out: AtomicUsize::new(0),
            waiting: waiting.clone(),
        }))
    }

    /// The next free region: blocks until one is put back, unless the consumer holds them all and
    /// waits for its next batch (then a new, zeroed one); fails once `close`d.
    pub fn take(&self) -> Result<Arc<PinnedRegion>> {
        let p = &*self.0;
        let rx = p.rx.lock().unwrap();
        loop {
            if let Ok(r) = rx.try_recv() {
                return Ok(r);
            }
            if p.stop.load(Ordering::Relaxed) {
                return Err(Error::Other("engine stopped".into()));
            }
            if p.waiting.now() && p.out.load(Ordering::SeqCst) >= p.alive.load(Ordering::SeqCst) {
                p.alive.fetch_add(1, Ordering::SeqCst);
                let r = PinnedRegion::new(p.ctx.as_ref(), p.bytes)?;
                // SAFETY: the new region holds r.len() bytes and is ours alone.
                unsafe { std::ptr::write_bytes(r.as_ptr(), 0, r.len()) };
                return Ok(Arc::new(r));
            }
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(r) => return Ok(r),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("engine stopped".into()));
                }
            }
        }
    }

    /// A region the lane is done with (one it never handed to the consumer).
    pub fn put(&self, r: Arc<PinnedRegion>) {
        let _ = self.0.tx.send(r);
    }

    /// The lane is going: waiting `take`s give up.
    pub fn close(&self) {
        self.0.stop.store(true, Ordering::Relaxed);
    }
}

/// The region behind one or more [`HostTensor`]s: back to where it came from when the last one drops.
struct HostOwner {
    region: Option<Arc<PinnedRegion>>,
    back: Back,
}

/// Where a [`HostOwner`]'s region goes when it drops.
enum Back {
    /// Freed.
    Free,
    /// Offered to a recycling channel (freed when it is full or gone).
    Channel(SyncSender<Arc<PinnedRegion>>),
    /// Back to a lane's free regions.
    Lane(HostFree),
}

impl Drop for HostOwner {
    fn drop(&mut self) {
        let Some(r) = self.region.take() else { return };
        match std::mem::replace(&mut self.back, Back::Free) {
            Back::Free => {}
            // (The lane is gone when the send fails: the region is freed with the value.)
            Back::Channel(tx) => {
                let _ = tx.try_send(r);
            }
            Back::Lane(free) => {
                free.0.out.fetch_sub(1, Ordering::SeqCst);
                free.put(r);
            }
        }
    }
}

impl HostTensor {
    /// The bytes of `region` from `offset` as `dtype` with `shape` (contiguous); the region goes
    /// back through `recycle` on drop. Fails if the tensor does not fit the region.
    pub fn new(
        region: Arc<PinnedRegion>,
        offset: usize,
        recycle: Option<SyncSender<Arc<PinnedRegion>>>,
        shape: Vec<i64>,
        dtype: DType,
    ) -> Result<Self> {
        let back = recycle.map_or(Back::Free, Back::Channel);
        Self::owned(region, back, offset, shape, dtype)
    }

    /// A lane's batch in `region`, one of `free`'s (as [`HostTensor::new`]): the region goes back
    /// to `free` on drop, and counts as held by the consumer until then.
    pub fn lane(
        region: Arc<PinnedRegion>,
        offset: usize,
        free: &HostFree,
        shape: Vec<i64>,
        dtype: DType,
    ) -> Result<Self> {
        // (On failure the owner drops at once: the region goes back and the count with it.)
        free.0.out.fetch_add(1, Ordering::SeqCst);
        Self::owned(region, Back::Lane(free.clone()), offset, shape, dtype)
    }

    fn owned(
        region: Arc<PinnedRegion>,
        back: Back,
        offset: usize,
        shape: Vec<i64>,
        dtype: DType,
    ) -> Result<Self> {
        let owner = Arc::new(HostOwner {
            region: Some(region),
            back,
        });
        Self::over(owner, offset, shape, dtype)
    }

    /// Plain host memory of `bytes` (zeroed) as a `dtype` tensor of `shape`, freed on drop: for
    /// small per-batch outputs that do not live in a lane's staging.
    pub fn zeros(shape: Vec<i64>, dtype: DType) -> Result<Self> {
        let n = shape.iter().product::<i64>().max(0) as usize * dtype.size();
        let r = PinnedRegion::host(n);
        // SAFETY: the region holds >= n bytes and is ours alone.
        unsafe { std::ptr::write_bytes(r.as_ptr(), 0, r.len()) };
        Self::new(Arc::new(r), 0, None, shape, dtype)
    }

    /// Another tensor over the same region (`offset` bytes into it): the region goes back to the
    /// lane once this tensor and every other view are gone. For a batch's further outputs that the
    /// lane laid out in the same staging (e.g. clip extras after the images).
    pub fn view(&self, offset: usize, shape: Vec<i64>, dtype: DType) -> Result<Self> {
        Self::over(self.owner.clone(), offset, shape, dtype)
    }

    fn over(owner: Arc<HostOwner>, offset: usize, shape: Vec<i64>, dtype: DType) -> Result<Self> {
        let region = owner.region.as_ref().expect("live host region");
        let n = shape.iter().product::<i64>() as usize * dtype.size();
        if shape.iter().any(|&d| d < 0) || offset + n > region.len() {
            return Err(Error::Other(format!(
                "host tensor {shape:?} {} at {offset} does not fit a {}-byte region",
                dtype.name(),
                region.len()
            )));
        }
        Ok(HostTensor {
            owner,
            offset,
            strides: None,
            shape,
            dtype,
        })
    }

    /// The host address of the first element.
    pub fn ptr(&self) -> *mut u8 {
        let r = self.owner.region.as_ref().expect("live host tensor");
        // SAFETY: `over` checked offset + bytes <= the region's length.
        unsafe { r.as_ptr().add(self.offset) }
    }

    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * self.dtype.size()
    }

    /// Element strides (row-major when the tensor is contiguous).
    pub fn element_strides(&self) -> Vec<i64> {
        self.strides
            .clone()
            .unwrap_or_else(|| View::contiguous_strides(&self.shape))
    }

    /// Bytes from the first element to one past the last one the strides reach (= bytes() when
    /// contiguous).
    pub fn span_bytes(&self) -> usize {
        span(&self.shape, &self.element_strides(), self.dtype)
    }

    /// The tensor's span as a byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: span_bytes() bytes from ptr() lie inside the region (checked in `over`; strides
        // only come from the constructor as None); nothing writes them while the tensor is shared.
        unsafe { std::slice::from_raw_parts(self.ptr(), self.span_bytes()) }
    }

    /// The same bytes as `dtype` with `shape` (contiguous tensors; the byte count must match).
    /// Keep the first `n` entries along the leading dimension (same memory, a prefix).
    pub fn narrow(&mut self, n: i64) -> Result<()> {
        match self.shape.first() {
            Some(&d) if (0..=d).contains(&n) => {
                self.shape[0] = n;
                Ok(())
            }
            _ => Err(Error::Other(format!(
                "narrow: {n} entries of a tensor of shape {:?}",
                self.shape
            ))),
        }
    }

    pub fn reinterpret(&mut self, dtype: DType, shape: Vec<i64>) -> Result<()> {
        if self.strides.is_some() {
            return Err(Error::Other("reinterpret: the tensor is strided".into()));
        }
        let n = shape.iter().product::<i64>() as usize * dtype.size();
        if shape.iter().any(|&d| d < 0) || n != self.bytes() {
            return Err(Error::Other(format!(
                "reinterpret: {:?} {} is {n} bytes, the tensor holds {}",
                shape,
                dtype.name(),
                self.bytes()
            )));
        }
        self.dtype = dtype;
        self.shape = shape;
        Ok(())
    }

    /// Copy the tensor's span (span_bytes()) to `dst`.
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        let src = self.as_bytes();
        if dst.len() != src.len() {
            return Err(Error::Other(format!(
                "copy_to_host: {} bytes given, the tensor spans {}",
                dst.len(),
                src.len()
            )));
        }
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Hand the tensor to a DLPack consumer (kDLCPU); the region goes back to the lane when the
    /// consumer calls the deleter.
    pub fn into_dlpack(self) -> *mut DLManagedTensor {
        let ptr = self.ptr();
        let (ndim, dtype) = (self.shape.len() as i32, self.dtype.dl());
        let mut owner = Box::new(self);
        let shape = owner.shape.as_mut_ptr();
        let strides = owner
            .strides
            .as_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let mt = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: ptr.cast(),
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim,
                dtype,
                shape,
                strides,
                byte_offset: 0,
            },
            manager_ctx: Box::into_raw(owner).cast(),
            deleter: Some(delete_host),
        });
        Box::into_raw(mt)
    }
}

/// Bytes from the first element to one past the last one `strides` reach.
fn span(shape: &[i64], strides: &[i64], dtype: DType) -> usize {
    if shape.contains(&0) {
        return 0;
    }
    let last: i64 = shape.iter().zip(strides).map(|(&n, s)| (n - 1) * s).sum();
    (last as usize + 1) * dtype.size()
}

unsafe extern "C" fn delete_host(mt: *mut DLManagedTensor) {
    if mt.is_null() {
        return;
    }
    // SAFETY: `mt` and its manager_ctx come from Box::into_raw in HostTensor::into_dlpack; DLPack
    // calls the deleter exactly once.
    unsafe {
        let mt = Box::from_raw(mt);
        drop(Box::from_raw(mt.manager_ctx.cast::<HostTensor>()));
    }
}

/// Where a [`View`]'s memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    Cuda(i32),
    Host,
}

/// Memory as the stage executors read it: address, dtype, shape and element strides.
#[derive(Clone, Debug)]
pub struct View {
    pub ptr: u64,
    pub memory: Memory,
    pub dtype: DType,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

impl View {
    /// Contiguous (row-major) strides of `shape`.
    pub fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
        let mut st = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * shape[i + 1].max(1);
        }
        st
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides == View::contiguous_strides(&self.shape)
    }

    pub fn numel(&self) -> i64 {
        self.shape.iter().product()
    }
}

impl DType {
    /// From a DLPack dtype.
    fn from_dl(t: DLDataType) -> Result<DType> {
        Ok(match (t.code, t.bits, t.lanes) {
            (1, 8, 1) => DType::U8,
            (6, 8, 1) => DType::Bool,
            (1, 16, 1) => DType::U16,
            (0, 16, 1) => DType::I16,
            (0, 32, 1) => DType::I32,
            (0, 64, 1) => DType::I64,
            (2, 16, 1) => DType::F16,
            (2, 32, 1) => DType::F32,
            (2, 64, 1) => DType::F64,
            (4, 16, 1) => DType::BF16,
            _ => {
                return Err(Error::Other(format!(
                    "DLPack dtype (code {}, {} bits, {} lanes) is not supported",
                    t.code, t.bits, t.lanes
                )));
            }
        })
    }
}

/// An array imported through DLPack from any library (PyTorch, JAX, CuPy, NumPy). The producer's
/// deleter runs when this drops: the executors keep imports until their stream finished with them
/// (exec_buf's retire queue), since the producer may reuse the memory at once.
pub struct Imported {
    mt: *mut DLManagedTensor,
    pub view: View,
}

// SAFETY: the managed tensor is only read here and released once (its deleter, on drop).
unsafe impl Send for Imported {}

impl Imported {
    /// Take ownership of `mt` (a consumed "dltensor" capsule's pointer).
    ///
    /// # Safety
    /// `mt` must be a valid DLManagedTensor whose ownership passes to the returned value.
    pub unsafe fn from_raw(mt: *mut DLManagedTensor) -> Result<Imported> {
        // (Owned from here: an error drops it, which calls the producer's deleter.)
        let mut imp = Imported {
            mt,
            view: View {
                ptr: 0,
                memory: Memory::Host,
                dtype: DType::U8,
                shape: vec![],
                strides: vec![],
            },
        };
        // SAFETY: valid per the caller.
        let t = unsafe { &(*mt).dl_tensor };
        let memory = match t.device.device_type {
            1 | 3 => Memory::Host, // (kDLCPU, kDLCUDAHost)
            2 => Memory::Cuda(t.device.device_id),
            d => {
                return Err(Error::Other(format!(
                    "DLPack device type {d}: CUDA or host memory"
                )));
            }
        };
        let n = t.ndim.max(0) as usize;
        // SAFETY: DLPack guarantees `shape` (and `strides` when non-null) hold ndim values.
        let shape: Vec<i64> = unsafe { std::slice::from_raw_parts(t.shape, n) }.to_vec();
        let strides = if t.strides.is_null() {
            View::contiguous_strides(&shape)
        } else {
            // SAFETY: as above.
            unsafe { std::slice::from_raw_parts(t.strides, n) }.to_vec()
        };
        imp.view = View {
            ptr: t.data as u64 + t.byte_offset,
            memory,
            dtype: DType::from_dl(t.dtype)?,
            shape,
            strides,
        };
        Ok(imp)
    }
}

impl Imported {
    /// A forebay tensor read in place, not consumed: `stream` waits for it to be ready and becomes its consumer, so
    /// its buffer is freed (or pooled again) only after the work queued on `stream` so far, whenever it is dropped.
    /// The tensor keeps `stream` alive until then.
    pub fn borrow(t: &mut DeviceTensor, stream: &Arc<CudaStream>) -> Result<Imported> {
        t.export_to(Some(stream.cu_stream()))?;
        t.reader = Some(stream.clone());
        Ok(Imported {
            mt: std::ptr::null_mut(),
            view: View {
                ptr: t.ptr(),
                memory: Memory::Cuda(t.device),
                dtype: t.dtype,
                shape: t.shape.clone(),
                strides: t.element_strides(),
            },
        })
    }
}

impl Imported {
    /// Host memory read in place: `data` holds `shape` contiguous values of `dtype`.
    ///
    /// # Safety
    /// `data` must stay alive, and unchanged, until every use of the returned value has ended.
    pub unsafe fn host(data: &[u8], dtype: DType, shape: Vec<i64>) -> Result<Imported> {
        let bytes = shape.iter().product::<i64>() * dtype.size() as i64;
        if bytes != data.len() as i64 {
            return Err(Error::Other(format!(
                "{} bytes hold no {} values of shape {shape:?}",
                data.len(),
                dtype.name()
            )));
        }
        Ok(Imported {
            mt: std::ptr::null_mut(),
            view: View {
                ptr: data.as_ptr() as u64,
                memory: Memory::Host,
                dtype,
                strides: View::contiguous_strides(&shape),
                shape,
            },
        })
    }
}

impl Drop for Imported {
    fn drop(&mut self) {
        if self.mt.is_null() {
            return; // (borrowed: the tensor's owner releases it)
        }
        // SAFETY: `mt` is owned by this value; its deleter (if any) is called exactly once.
        unsafe {
            if let Some(d) = (*self.mt).deleter {
                d(self.mt);
            }
        }
    }
}

/// A lane's uploads of host values on its stream: each into a device buffer of its own (not pooled: a consumer may
/// keep a batch's labels or outputs). Values in pinned memory ([`Staging`]) are copied from where they are, and kept
/// until their copy completes; others are copied into pinned staging of the uploads', reused once its copy completes
/// (a pageable copy would wait for the batch's kernels queued before it).
#[derive(Default)]
pub struct Uploads {
    /// The device buffers of [`Uploads::upload`].
    recycler: Recycler,
    free: Vec<PinnedRegion>,
    inflight: std::collections::VecDeque<(CudaEvent, Held)>,
}

/// Host memory an upload in flight copies from.
enum Held {
    /// The uploads' own staging (reused once the copy completes).
    Staging(PinnedRegion),
    /// Pinned values (given back to their staging when dropped, once the copy completes).
    Values {
        _values: forebay_source::decoder::Values,
    },
}

impl Uploads {
    /// Staging and values whose copies have completed go back.
    fn reclaim(&mut self) {
        while self
            .inflight
            .front()
            .is_some_and(|(ev, _)| ev.is_complete())
        {
            if let (_, Held::Staging(r)) = self.inflight.pop_front().unwrap() {
                self.free.push(r);
            }
        }
    }

    /// `bytes` on `stream`'s device, ready once an event recorded on `stream` after this call completes.
    pub fn upload(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        bytes: &[u8],
    ) -> Result<CudaSlice<u8>> {
        self.reclaim();
        let n = bytes.len().max(8);
        // The smallest free region that holds the bytes; else a new one, rounded up to a power of two so that
        // uploads whose sizes vary from batch to batch (lists) reuse it.
        let fit = (0..self.free.len())
            .filter(|&i| self.free[i].len() >= n)
            .min_by_key(|&i| self.free[i].len());
        let region = match fit {
            Some(i) => self.free.swap_remove(i),
            None => PinnedRegion::alloc(ctx, n.next_power_of_two())?,
        };
        // SAFETY: the region is free (its last copy completed) or new, and at least n bytes.
        let host = unsafe { std::slice::from_raw_parts_mut(region.as_ptr(), n) };
        host[..bytes.len()].copy_from_slice(bytes);
        // SAFETY: written by the copy below before any reader (the batch's ready event follows it).
        let mut dst = unsafe { self.recycler.get(stream, n) }?;
        stream.memcpy_htod(&host[..], &mut dst)?;
        let done = ctx.new_event(None)?;
        done.record(stream)?;
        self.inflight.push_back((done, Held::Staging(region)));
        Ok(dst)
    }

    /// `values` on `stream`'s device, ready once an event recorded on `stream` after this call completes. Pinned
    /// values are copied from where they are and held until the copy completes. Others (past a [`Staging`]'s cap)
    /// are copied straight from their pageable memory, which the driver stages before the call returns, with no
    /// pinned memory of the uploads': they come back, free to reuse.
    pub fn values(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        values: forebay_source::decoder::Values,
    ) -> Result<(CudaSlice<u8>, Option<forebay_source::decoder::Values>)> {
        self.reclaim();
        let bytes = values.as_bytes();
        // SAFETY: written by the copy below before any reader (the batch's ready event follows it).
        let mut dst = unsafe { stream.alloc::<u8>(bytes.len().max(8)) }?;
        stream.memcpy_htod(bytes, &mut dst)?;
        if !values.is_pinned() {
            return Ok((dst, Some(values)));
        }
        // (from page-locked memory: asynchronous; the values stay in `inflight` until the copy completes)
        let done = ctx.new_event(None)?;
        done.record(stream)?;
        self.inflight
            .push_back((done, Held::Values { _values: values }));
        Ok((dst, None))
    }

    /// Bytes of the uploads' own pinned staging (free and in flight).
    pub fn staged_bytes(&self) -> usize {
        let held = self.inflight.iter().filter_map(|(_, h)| match h {
            Held::Staging(r) => Some(r.len()),
            Held::Values { .. } => None,
        });
        self.free.iter().map(PinnedRegion::len).chain(held).sum()
    }

    /// `values` as int64 on the device (see [`Uploads::upload`]).
    pub fn upload_i64(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        values: &[i64],
    ) -> Result<CudaSlice<u8>> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload(ctx, stream, &bytes)
    }
}

impl Drop for Uploads {
    /// The copies in flight finish before their host memory is freed or given back.
    fn drop(&mut self) {
        for (ev, _) in &self.inflight {
            let _ = ev.synchronize();
        }
    }
}

/// Pinned staging a lane on a GPU decodes its outputs into ([`forebay_source::decoder::Values::Lent`]), so that
/// their uploads ([`Uploads::values`]) copy from it directly: regions in size classes ([`region_bytes`]), each given
/// back when the values in it are dropped (after their upload completes) and reused, up to a cap in all. A request
/// the cap leaves no room for gets none (the lane then decodes into host memory): a decode never waits for pinned
/// memory. The cap is fixed, or sized by the lane from the steps it holds ([`Staging::hold`]).
pub struct Staging {
    /// None: plain host memory (as [`PinnedRegion::new`]).
    ctx: Option<Arc<CudaContext>>,
    cap: AtomicUsize,
    /// The cap was given: [`Staging::hold`] leaves it.
    fixed: bool,
    /// (free regions, bytes of every region made: free and lent)
    state: Mutex<(Vec<PinnedRegion>, usize)>,
}

impl Staging {
    /// Staging pinned for `ctx`'s GPU (None: plain host memory), of `cap` bytes at most; None: sized by the lane
    /// ([`Staging::hold`]; nothing before it).
    pub fn new(ctx: Option<Arc<CudaContext>>, cap: Option<usize>) -> Arc<Staging> {
        Arc::new(Staging {
            ctx,
            cap: AtomicUsize::new(cap.unwrap_or(0)),
            fixed: cap.is_some(),
            state: Mutex::new((Vec::new(), 0)),
        })
    }

    /// A sized staging's cap grows to `bytes` (what the steps its lane holds take); a fixed cap stays.
    pub fn hold(&self, bytes: usize) {
        if !self.fixed {
            self.cap.fetch_max(bytes, Ordering::Relaxed);
        }
    }

    /// The cap in effect.
    pub fn cap(&self) -> usize {
        self.cap.load(Ordering::Relaxed)
    }

    /// A region of at least `bytes`: a free one of its size class ([`region_bytes`]) or the next, else a new one
    /// of its size class when the cap has room (free regions that do not fit are freed to make it); None when it has
    /// none.
    pub fn lend(self: &Arc<Self>, bytes: usize) -> Option<Box<dyn Region>> {
        let need = region_bytes(bytes);
        let mut g = self.state.lock().unwrap();
        // (a free region much larger than the request stays for a request of its size)
        let fit = (0..g.0.len())
            .filter(|&i| g.0[i].len() >= need && g.0[i].len() < 2 * need)
            .min_by_key(|&i| g.0[i].len());
        if let Some(i) = fit {
            let r = g.0.swap_remove(i);
            return Some(self.lent(r));
        }
        while g.1 + need > self.cap() {
            let r = g.0.pop()?;
            g.1 -= r.len();
        }
        g.1 += need;
        drop(g);
        match PinnedRegion::new(self.ctx.as_ref(), need) {
            Ok(r) => Some(self.lent(r)),
            Err(_) => {
                self.state.lock().unwrap().1 -= need;
                None
            }
        }
    }

    fn lent(self: &Arc<Self>, r: PinnedRegion) -> Box<dyn Region> {
        Box::new(LentRegion {
            region: Some(r),
            home: Arc::downgrade(self),
        })
    }

    /// Bytes of pinned memory made (free and lent).
    pub fn bytes(&self) -> usize {
        self.state.lock().unwrap().1
    }
}

/// Where a lane on a GPU puts its steps: its context, its own stream (its decode side uploads each step on it, ahead
/// of the consumer) and the pinned staging its outputs are decoded into.
#[derive(Clone)]
pub struct LaneGpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub staging: Arc<Staging>,
}

impl LaneGpu {
    /// CUDA device `ordinal`, a new stream on it, and staging of `cap` bytes (None: sized by the lane).
    pub fn new(ordinal: usize, cap: Option<usize>) -> Result<LaneGpu> {
        let ctx = CudaContext::new(ordinal)?;
        forebay_core::info_once!(
            "CUDA device {ordinal}: {}",
            ctx.name().unwrap_or_else(|_| "unknown".into())
        );
        let stream = ctx.new_stream()?;
        Ok(LaneGpu {
            staging: Staging::new(Some(ctx.clone()), cap),
            ctx,
            stream,
        })
    }
}

/// The bytes of a [`Staging`] region for a request of `bytes`: rounded up to a granule, and to a sixteenth of the
/// largest power of two in it, so that requests of nearby sizes share regions (sixteen size classes per doubling, at
/// most ~6% unused) and a cap holds as many steps as their bytes allow.
pub fn region_bytes(bytes: usize) -> usize {
    let g = forebay_core::GRANULE;
    let n = bytes.max(g);
    let floor = 1usize << (usize::BITS - 1 - n.leading_zeros());
    let step = (floor / 16).max(g);
    n.div_ceil(step) * step
}

/// A [`Staging`] region lent out: back to the staging when dropped (freed when the staging is gone).
struct LentRegion {
    region: Option<PinnedRegion>,
    home: std::sync::Weak<Staging>,
}

impl Drop for LentRegion {
    fn drop(&mut self) {
        let r = self.region.take().unwrap();
        if let Some(h) = self.home.upgrade() {
            h.state.lock().unwrap().0.push(r);
        }
    }
}

// SAFETY: a PinnedRegion, owned by this value until it drops.
unsafe impl Region for LentRegion {
    fn as_ptr(&self) -> *mut u8 {
        self.region.as_ref().unwrap().as_ptr()
    }
    fn len(&self) -> usize {
        self.region.as_ref().unwrap().len()
    }
    fn is_pinned(&self) -> bool {
        self.region.as_ref().unwrap().is_pinned()
    }
    fn kind(&self) -> &'static str {
        "staging"
    }
}

/// A dataset column a lane delivers with every batch (`Pipeline.fields`): one value per row, or per unit when the
/// plan's units carry their own values; or a list per row ([`FieldList`]).
#[derive(Clone)]
pub struct FieldColumn {
    pub name: String,
    /// The values, little-endian, `dtype.size()` bytes each (the caller's memory, kept alive by the Arc): one per
    /// row, or every row's list end to end.
    pub values: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub dtype: DType,
    /// Set for a list column: where each row's list lies in `values`.
    pub list: Option<FieldList>,
}

/// A list column's layout: row `r`'s list is values `offsets[r]..offsets[r + 1]`. A batch delivers the lists of
/// its items end to end (the column's name), their offsets from 0 (`B + 1`, `offsets_key`) and lengths
/// (`length_key`). With `pad`, each item's list is padded with zeros to that many rows instead, `[B, pad, ..row]`,
/// beside its length.
#[derive(Clone)]
pub struct FieldList {
    /// The shape of one row of a list, such as `[4]` for boxes (empty: a number). Offsets count rows.
    pub row: Vec<i64>,
    /// No list is longer than this: the caller checks.
    pub pad: Option<usize>,
    /// int64 little-endian, one more than the rows, from 0 (the caller's memory, kept alive by the Arc).
    pub offsets: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub offsets_key: String,
    pub length_key: String,
}

impl std::fmt::Debug for FieldColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "FieldColumn({}, {:?}, list: {})",
            self.name,
            self.dtype,
            self.list.is_some()
        )
    }
}

/// One output of a batch's fields: its key, values and shape.
pub struct FieldPart {
    pub name: String,
    pub out: FieldOut,
    pub shape: Vec<i64>,
}

impl FieldColumn {
    /// The values of items `idx`, packed (an item past the column: zero).
    fn gather(&self, idx: &[u64]) -> Vec<u8> {
        /// (a fixed value size: each copy is one load and store)
        fn by<const K: usize>(v: &[u8], idx: &[u64], out: &mut [u8]) {
            for (o, &i) in out.as_chunks_mut::<K>().0.iter_mut().zip(idx) {
                let i = i as usize * K;
                if let Some(s) = v.get(i..i + K) {
                    o.copy_from_slice(s);
                }
            }
        }
        let (v, k) = ((*self.values).as_ref(), self.dtype.size());
        let mut out = vec![0u8; idx.len() * k];
        match k {
            1 => by::<1>(v, idx, &mut out),
            2 => by::<2>(v, idx, &mut out),
            4 => by::<4>(v, idx, &mut out),
            _ => by::<8>(v, idx, &mut out),
        }
        out
    }

    /// The lists of items `idx` end to end, their offsets from 0 (`idx.len() + 1`) and lengths, the last two as
    /// int64 little-endian bytes (an item past the column, or at or past `valid`: an empty list).
    fn gather_lists(
        &self,
        list: &FieldList,
        idx: &[u64],
        valid: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let v = (*self.values).as_ref();
        let k = self.dtype.size() * list.row.iter().product::<i64>() as usize;
        let offs = (*list.offsets).as_ref();
        let at = |r: usize| -> Option<usize> {
            offs.get(r * 8..r * 8 + 8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize)
        };
        let span = |i: u64| -> (usize, usize) {
            let r = i as usize;
            match (at(r), at(r + 1)) {
                (Some(a), Some(b)) if a <= b && b * k <= v.len() => (a, b),
                _ => (0, 0),
            }
        };
        let pad = idx.len() - valid.min(idx.len());
        let idx = &idx[..idx.len() - pad];
        let total: usize = idx.iter().map(|&i| span(i)).map(|(a, b)| b - a).sum();
        let mut values = Vec::with_capacity(list.pad.map_or(total, |p| p * (idx.len() + pad)) * k);
        let mut offsets = Vec::with_capacity((idx.len() + 1) * 8);
        let mut lengths = Vec::with_capacity(idx.len() * 8);
        let mut end = 0i64;
        offsets.extend_from_slice(&0i64.to_le_bytes());
        for &i in idx {
            let (a, b) = span(i);
            values.extend_from_slice(&v[a * k..b * k]);
            if let Some(p) = list.pad {
                values.resize(values.len() + p.saturating_sub(b - a) * k, 0);
            }
            let n = (b - a) as i64;
            end += n;
            offsets.extend_from_slice(&end.to_le_bytes());
            lengths.extend_from_slice(&n.to_le_bytes());
        }
        values.resize(values.len() + list.pad.unwrap_or(0) * pad * k, 0);
        for _ in 0..pad {
            offsets.extend_from_slice(&end.to_le_bytes());
            lengths.extend_from_slice(&0i64.to_le_bytes());
        }
        (values, offsets, lengths)
    }
}

/// The batch's fields: the values of items `idx` of each column, uploaded on the lane's stream (`cuda`: the
/// tensors are ready once `ready`, recorded after this call, completes) or as host tensors. A column's values have
/// `shape` (whose product is `idx.len()`); a list column gives its values, offsets and lengths (of `shape`), with
/// the items from `valid` on (a partial batch's padding) as empty lists.
pub fn field_tensors(
    cols: &[FieldColumn],
    idx: &[u64],
    valid: usize,
    shape: &[i64],
    mut cuda: Option<(&Arc<CudaContext>, &Arc<CudaStream>, &mut Uploads)>,
) -> Result<Vec<FieldPart>> {
    let mut out = Vec::with_capacity(cols.len());
    let mut put =
        |name: &str, bytes: Vec<u8>, dtype: DType, shape: Vec<i64>, keep: bool| -> Result<()> {
            let f = match cuda.as_mut() {
                Some((ctx, stream, up)) => {
                    let buf = up.upload(ctx, stream, &bytes)?;
                    FieldOut::Device(buf, dtype, keep.then_some(bytes), up.recycler.clone())
                }
                None => FieldOut::Host(bytes, dtype),
            };
            out.push(FieldPart {
                name: name.to_string(),
                out: f,
                shape,
            });
            Ok(())
        };
    for c in cols {
        match &c.list {
            None => put(&c.name, c.gather(idx), c.dtype, shape.to_vec(), false)?,
            Some(list) => {
                let (values, offsets, lengths) = c.gather_lists(list, idx, valid);
                let per = list.row.iter().product::<i64>();
                let mut dims = match list.pad {
                    Some(p) => [shape, &[p as i64]].concat(),
                    None => vec![values.len() as i64 / (c.dtype.size() as i64 * per)],
                };
                dims.extend(&list.row);
                put(&c.name, values, c.dtype, dims, list.pad.is_some())?;
                if list.pad.is_none() {
                    put(
                        &list.offsets_key,
                        offsets,
                        DType::I64,
                        vec![idx.len() as i64 + 1],
                        false,
                    )?;
                }
                put(
                    &list.length_key,
                    lengths,
                    DType::I64,
                    shape.to_vec(),
                    list.pad.is_some(),
                )?;
            }
        }
    }
    Ok(out)
}

/// One output of [`gather_fields`]: its key, little-endian values, dtype and shape.
pub type HostField = (String, Vec<u8>, DType, Vec<i64>);

/// The fields of items `idx` in host memory, for lanes that assemble their batches in Python, as
/// [`field_tensors`] lays them out (the items from `valid` on hold empty lists).
pub fn gather_fields(cols: &[FieldColumn], idx: &[u64], valid: usize) -> Result<Vec<HostField>> {
    field_tensors(cols, idx, valid, &[idx.len() as i64], None)?
        .into_iter()
        .map(|p| match p.out {
            FieldOut::Host(bytes, dtype) => Ok((p.name, bytes, dtype, p.shape)),
            FieldOut::Device(..) => Err(Error::Other("fields: device values".into())),
        })
        .collect()
}

/// The tensors of [`field_tensors`]' parts (device ones ready with `cuda`'s event).
pub fn field_batch(
    parts: Vec<FieldPart>,
    cuda: Option<(&Arc<CudaContext>, &Arc<CudaStream>, &Arc<CudaEvent>)>,
) -> Result<Vec<(String, BatchTensor)>> {
    parts
        .into_iter()
        .map(|p| Ok((p.name, p.out.tensor(p.shape, cuda)?)))
        .collect()
}

/// A field's batch values before they become a [`BatchTensor`] (device ones once the batch's ready event exists).
pub enum FieldOut {
    /// (and the host memory it was uploaded from, where a stage may want it: padded lists)
    Device(CudaSlice<u8>, DType, Option<Vec<u8>>, Recycler),
    Host(Vec<u8>, DType),
}

impl FieldOut {
    /// The tensor of `shape` (its items' values; device: ready with `ready`).
    pub fn tensor(
        self,
        shape: Vec<i64>,
        cuda: Option<(&Arc<CudaContext>, &Arc<CudaStream>, &Arc<CudaEvent>)>,
    ) -> Result<BatchTensor> {
        Ok(match (self, cuda) {
            (FieldOut::Device(buf, dtype, host, recycler), Some((ctx, stream, ready))) => {
                let mut t = DeviceTensor::owned(
                    ctx.clone(),
                    buf,
                    stream.clone(),
                    shape,
                    None,
                    dtype,
                    ready.clone(),
                )
                .recycled(&recycler);
                t.host = host;
                BatchTensor::Cuda(t)
            }
            (FieldOut::Host(bytes, dtype), _) => {
                let region = Arc::new(PinnedRegion::host(bytes.len().max(8)));
                // SAFETY: the new region is at least bytes.len() long and nothing else holds it.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.as_ptr(), bytes.len())
                };
                BatchTensor::Host(HostTensor::new(region, 0, None, shape, dtype)?)
            }
            (FieldOut::Device(..), None) => {
                return Err(Error::Other("field: device values without a stream".into()));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch may outlive the stage that read it: releasing it records an event on that stage's stream.
    #[test]
    fn a_tensor_keeps_the_stream_that_read_it() -> Result<()> {
        if std::env::var_os("FOREBAY_GPU_TESTS").is_none() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let (own, reader, last) = (ctx.new_stream()?, ctx.new_stream()?, ctx.new_stream()?);
        let make = || -> Result<DeviceTensor> {
            let buf = own.alloc_zeros::<u8>(8)?;
            let ready = Arc::new(own.record_event(None)?);
            let ctx = ctx.clone();
            Ok(DeviceTensor::owned(
                ctx,
                buf,
                own.clone(),
                vec![8],
                None,
                DType::U8,
                ready,
            ))
        };
        let (mut held, mut handed) = (make()?, make()?);
        drop(Imported::borrow(&mut held, &reader)?);
        drop(Imported::borrow(&mut handed, &reader)?);
        let alive = Arc::downgrade(&reader);
        drop(reader);
        // Given to another consumer, which waits for the reader's work: that stream is not needed any more.
        handed.export_to(Some(last.cu_stream()))?;
        assert_eq!(alive.strong_count(), 1);
        drop(held);
        assert_eq!(alive.strong_count(), 0);
        Ok(())
    }

    /// A buffer that another stream still writes is freed after that write, not at once.
    #[test]
    fn a_free_waits_for_the_writes_of_other_streams() -> Result<()> {
        if std::env::var_os("FOREBAY_GPU_TESTS").is_none() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let (own, writer) = (ctx.new_stream()?, ctx.new_stream()?);
        // SAFETY: never read.
        let buf = unsafe { own.alloc::<u8>(64) }?;
        own.synchronize()?;
        unsafe extern "C" fn slow(_: *mut std::ffi::c_void) {
            std::thread::sleep(Duration::from_millis(500));
        }
        // SAFETY: a function that takes nothing, on a live stream.
        let r =
            unsafe { sys::cuLaunchHostFunc(writer.cu_stream(), Some(slow), std::ptr::null_mut()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
        free_after(buf, [writer.record_event(None)?]);
        let freed = own.record_event(None)?;
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            !freed.is_complete(),
            "freed while the writer was still running"
        );
        freed.synchronize()?;
        Ok(())
    }

    /// A list column gathers its items' lists end to end, with offsets from 0 and lengths; a row past the
    /// column, and the items from `valid` on, hold empty lists.
    #[test]
    fn list_fields_gather_by_item() {
        let values: Vec<u8> = [10i64, 11, 20, 30, 31, 32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let offsets: Vec<u8> = [0i64, 2, 3, 3, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let col = FieldColumn {
            name: "h".into(),
            values: Arc::new(values),
            dtype: DType::I64,
            list: Some(FieldList {
                row: vec![],
                pad: None,
                offsets: Arc::new(offsets),
                offsets_key: "h_offsets".into(),
                length_key: "h_len".into(),
            }),
        };
        let i64s = |b: &[u8]| -> Vec<i64> {
            b.chunks(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let got = gather_fields(std::slice::from_ref(&col), &[3, 0, 9, 1, 3], 4).unwrap();
        let names: Vec<&str> = got.iter().map(|g| g.0.as_str()).collect();
        assert_eq!(names, ["h", "h_offsets", "h_len"]);
        assert_eq!(i64s(&got[0].1), [30, 31, 32, 10, 11, 20]);
        assert_eq!(got[0].3, [6]);
        assert_eq!(i64s(&got[1].1), [0, 3, 5, 5, 6, 6]);
        assert_eq!(i64s(&got[2].1), [3, 2, 0, 1, 0]);
    }

    /// A list of rows (boxes) counts its offsets in rows, and pads to `pad` rows with zeros.
    #[test]
    fn list_fields_of_rows_pad() {
        let bytes = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut col = FieldColumn {
            name: "b".into(),
            values: Arc::new(bytes(&[1, 2, 3, 4, 5, 6])),
            dtype: DType::I64,
            list: Some(FieldList {
                row: vec![2],
                pad: None,
                offsets: Arc::new(bytes(&[0, 2, 2, 3])),
                offsets_key: "b_offsets".into(),
                length_key: "b_len".into(),
            }),
        };
        let got = gather_fields(std::slice::from_ref(&col), &[2, 0], 2).unwrap();
        assert_eq!(
            (&got[0].1, &got[0].3),
            (&bytes(&[5, 6, 1, 2, 3, 4]), &vec![3, 2])
        );
        assert_eq!(got[1].1, bytes(&[0, 1, 3]));
        col.list.as_mut().unwrap().pad = Some(2);
        let got = gather_fields(std::slice::from_ref(&col), &[2, 1, 0], 2).unwrap();
        let names: Vec<&str> = got.iter().map(|g| g.0.as_str()).collect();
        assert_eq!(names, ["b", "b_len"]);
        assert_eq!(got[0].1, bytes(&[5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(got[0].3, [3, 2, 2]);
        assert_eq!(got[1].1, bytes(&[1, 0, 0]));
    }

    /// A consumer that keeps every batch: each `take` while it waits for its next batch is a new
    /// region, and the regions it releases are taken again rather than more made.
    #[test]
    fn host_regions_grow_while_the_consumer_holds_them_all() {
        let waiting = Waiting::default();
        let free = HostFree::new(2, 64, &waiting);
        let t = |free: &HostFree| {
            let r = free.take().unwrap();
            HostTensor::lane(r, 0, free, vec![64], DType::U8).unwrap()
        };
        let mut held = Vec::new();
        {
            let _w = waiting.enter();
            for _ in 0..6 {
                held.push(t(&free));
            }
        }
        assert_eq!(free.0.alive.load(Ordering::SeqCst), 6);
        assert_eq!(free.0.out.load(Ordering::SeqCst), 6);
        held.truncate(2);
        let _w = waiting.enter();
        for _ in 0..4 {
            held.push(t(&free));
        }
        assert_eq!(free.0.alive.load(Ordering::SeqCst), 6);
    }

    /// While the consumer is not waiting (it may still release a batch) a `take` waits.
    #[test]
    fn host_regions_wait_for_a_consumer_that_is_busy() {
        let waiting = Waiting::default();
        let free = HostFree::new(1, 64, &waiting);
        let held = HostTensor::lane(free.take().unwrap(), 0, &free, vec![64], DType::U8).unwrap();
        let f2 = free.clone();
        let taker = std::thread::spawn(move || f2.take().map(|_| ()));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!taker.is_finished());
        drop(held);
        taker.join().unwrap().unwrap();
        assert_eq!(free.0.alive.load(Ordering::SeqCst), 1);
    }

    /// Staging lends a free region that fits, else a new one while the cap has room (freeing free regions too small
    /// to make it), and none past the cap; a lent region comes back when dropped.
    #[test]
    fn staging_reuses_its_regions_and_lends_none_past_its_cap() {
        let g = forebay_core::GRANULE;
        let st = Staging::new(None, Some(4 * g));
        let a = st.lend(10).unwrap();
        assert_eq!((a.len(), st.bytes()), (g, g));
        let p = a.as_ptr();
        drop(a);
        let b = st.lend(g).unwrap();
        assert_eq!((b.as_ptr(), st.bytes()), (p, g));
        let c = st.lend(2 * g).unwrap();
        assert_eq!((c.len(), st.bytes()), (2 * g, 3 * g));
        assert!(st.lend(2 * g).is_none(), "past the cap");
        drop(b);
        // (the free region is too small for 2 granules: it goes, making room for a new one)
        let d = st.lend(2 * g).unwrap();
        assert_eq!((d.len(), st.bytes()), (2 * g, 4 * g));
        drop((c, d));
        assert_eq!(st.bytes(), 4 * g);
        assert!(Staging::new(None, Some(0)).lend(1).is_none());
        // (a region lent out when its staging goes is freed when dropped)
        let e = st.lend(1).unwrap();
        drop(st);
        drop(e);
    }

    /// Regions are sized to their request's class, not its power of two: a cap holds as many requests as their bytes
    /// allow, and nearby sizes share a class.
    #[test]
    fn staging_regions_are_sized_by_class_not_power_of_two() {
        let g = forebay_core::GRANULE;
        for bytes in [1, g, g + 1, 87_500_000, (64 << 20) + 1, 1 << 30] {
            let r = region_bytes(bytes);
            assert!(r >= bytes && r.is_multiple_of(g), "{bytes}: {r}");
            assert!(r <= g.max(bytes + bytes / 16 + g), "{bytes}: {r}");
        }
        assert_eq!(region_bytes(87_000_000), region_bytes(87_500_000));
        let st = Staging::new(None, Some(256 << 20));
        let held: Vec<_> = (0..4).map_while(|_| st.lend(87_500_000)).collect();
        // (84 MiB each: three fit, where powers of two (128 MiB) held two)
        assert_eq!(held.len(), 3);
        assert!(st.bytes() <= 256 << 20);
        // (a sized staging lends nothing until its lane sizes it, and keeps the largest size it was given)
        let sized = Staging::new(None, None);
        assert!(sized.lend(1).is_none());
        sized.hold(3 * g);
        sized.hold(2 * g);
        assert_eq!(sized.cap(), 3 * g);
        assert!(sized.lend(2 * g).is_some());
        st.hold(1 << 30);
        assert_eq!(st.cap(), 256 << 20, "a given cap stays");
    }
}
