//! Device batch tensors: pooled GPU buffers handed to consumers without copies (DLPack).
//!
//! A lane writes each batch into a buffer from its [`BufferPool`] on the lane stream and records a
//! ready event. Export ([`DeviceTensor::into_dlpack`]) makes the consumer's stream wait on that event
//! (no host sync). When the consumer frees the tensor, the buffer goes back to the pool together
//! with an event recorded on the consumer's stream at that moment; the lane stream waits on it
//! before writing the buffer again, so work the consumer queued on the tensor finishes first.
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_cuda::dlpack::{DLDataType, DLDevice, DLManagedTensor, DLTensor};

use crate::{Error, Result};

const KDL_CUDA: i32 = 2;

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
}

impl DType {
    /// Every dtype, in DType order.
    pub const ALL: [DType; 9] = [
        DType::U8,
        DType::I64,
        DType::F32,
        DType::BF16,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::F16,
        DType::F64,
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
        };
        DLDataType {
            code,
            bits,
            lanes: 1,
        }
    }

    pub fn size(self) -> usize {
        match self {
            DType::U8 => 1,
            DType::I64 | DType::F64 => 8,
            DType::F32 => 4,
            DType::BF16 | DType::I16 | DType::U16 | DType::F16 => 2,
            DType::I32 => 4,
        }
    }
}

struct Free {
    buf: CudaSlice<u8>,
    /// Recorded on the consumer's stream when it released the buffer.
    released: Option<CudaEvent>,
}

struct PoolInner {
    ctx: Arc<CudaContext>,
    bytes: usize,
    cap: usize,
    state: Mutex<(Vec<Free>, usize)>, // (free buffers, buffers alive)
    cv: Condvar,
    /// Buffers handed out as DeviceTensors and not yet dropped (held by the consumer).
    out: std::sync::atomic::AtomicUsize,
    /// Set when the lane is dropped: waiting gets fail, returned buffers are freed.
    closed: std::sync::atomic::AtomicBool,
}

/// Fixed-size device buffers, at most `cap` alive (the consumer holding `cap` batches stalls the lane).
#[derive(Clone)]
pub struct BufferPool(Arc<PoolInner>);

impl BufferPool {
    pub fn new(ctx: Arc<CudaContext>, bytes: usize, cap: usize) -> Self {
        BufferPool(Arc::new(PoolInner {
            ctx,
            bytes,
            cap: cap.max(1),
            state: Mutex::new((Vec::new(), 0)),
            cv: Condvar::new(),
            out: std::sync::atomic::AtomicUsize::new(0),
            closed: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    /// The lane is gone: wake and fail any waiting `get` (a blocked IO task otherwise kept the
    /// pool, and its device memory, alive after the lane was dropped), free the idle buffers now
    /// and the consumer's when it drops them.
    pub fn close(&self) {
        self.0
            .closed
            .store(true, std::sync::atomic::Ordering::Relaxed);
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
        let t0 = std::time::Instant::now();
        let mut warned = false;
        loop {
            // Only when the consumer holds every buffer (not when they are in batches still being
            // decoded: that is ordinary backpressure from a slow source).
            if !warned
                && t0.elapsed() > Duration::from_secs(30)
                && p.out.load(std::sync::atomic::Ordering::Relaxed) >= p.cap
            {
                // The lane waits for a batch buffer to come back: normal while training steps are
                // long, a deadlock if the consumer keeps references to every handed-out batch.
                eprintln!(
                    "forebay: the training loop has held all {} output batch buffers for 30 s; if it \
                     keeps batches (e.g. a list of tensors), clone what you keep or raise \
                     max_batches_out",
                    p.cap
                );
                warned = true;
            }
            if p.closed.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::Other("lane closed".into()));
            }
            if let Some(f) = g.0.pop() {
                drop(g);
                if let Some(ev) = &f.released {
                    stream.wait(ev)?;
                }
                return Ok(f.buf);
            }
            if g.1 < p.cap {
                g.1 += 1;
                drop(g);
                // SAFETY: the lane writes every byte of a batch it hands out before the ready event.
                return Ok(unsafe { stream.alloc::<u8>(p.bytes) }?);
            }
            g = p.cv.wait_timeout(g, Duration::from_millis(100)).unwrap().0;
        }
    }

    fn put(&self, buf: CudaSlice<u8>, released: Option<CudaEvent>) {
        if self.0.closed.load(std::sync::atomic::Ordering::Relaxed) {
            free_after(buf, released);
            return;
        }
        let mut g = self.0.state.lock().unwrap();
        g.0.push(Free { buf, released });
        self.0.cv.notify_one();
    }
}

/// Free `buf` once the consumer's work on it (up to `released`) is done: cudarc orders the free on
/// the buffer's own (lane) stream, so that stream waits for the consumer's event first.
fn free_after(buf: CudaSlice<u8>, released: Option<CudaEvent>) {
    if let Some(ev) = &released {
        // (Best effort: a failed wait means the context is already broken.)
        let _ = buf.stream().wait(ev);
    }
    drop(buf);
}

/// A device tensor backed by a pooled buffer, valid once `ready` has completed on the lane stream.
pub struct DeviceTensor {
    buf: Option<CudaSlice<u8>>,
    pool: BufferPool,
    stream: Arc<CudaStream>,
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub ready: Arc<CudaEvent>,
    pub device: i32,
    consumer: Option<sys::CUstream>,
}

// SAFETY: the raw consumer stream handle is only used to record an event on release; CUDA stream
// handles may be used from any thread.
unsafe impl Send for DeviceTensor {}

impl DeviceTensor {
    pub(crate) fn new(
        buf: CudaSlice<u8>,
        pool: BufferPool,
        stream: Arc<CudaStream>,
        shape: Vec<i64>,
        dtype: DType,
        ready: Arc<CudaEvent>,
        device: i32,
    ) -> Self {
        pool.0
            .out
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DeviceTensor {
            buf: Some(buf),
            pool,
            stream,
            shape,
            dtype,
            ready,
            device,
            consumer: None,
        }
    }

    pub fn ptr(&self) -> u64 {
        let (p, _sync) = self.buf.as_ref().unwrap().device_ptr(&self.stream);
        p
    }

    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * self.dtype.size()
    }

    /// Hand the tensor to a DLPack consumer. `consumer` is its stream (`None`: the consumer
    /// synchronises itself; `Some(null)`: the legacy default stream); it is made to wait on `ready`.
    pub fn into_dlpack(mut self, consumer: Option<sys::CUstream>) -> Result<*mut DLManagedTensor> {
        if let Some(s) = consumer {
            // SAFETY: `s` is a stream handle supplied by the consumer per the DLPack protocol; the
            // event is alive (Arc).
            let r = unsafe { sys::cuStreamWaitEvent(s, self.ready.cu_event(), 0) };
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("cuStreamWaitEvent: {r:?}")));
            }
        }
        self.consumer = consumer;
        let ptr = self.ptr();
        let (ndim, dtype, device) = (self.shape.len() as i32, self.dtype.dl(), self.device);
        let mut owner = Box::new(self);
        let shape = owner.shape.as_mut_ptr();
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
                strides: std::ptr::null_mut(),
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
        self.pool
            .0
            .out
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        let ctx = self.pool.0.ctx.clone();
        let released = self.consumer.and_then(|s| {
            ctx.bind_to_thread().ok()?;
            let ev = ctx.new_event(None).ok()?;
            // SAFETY: `s` is the consumer's stream from export; recording marks the end of the work
            // it has queued on this buffer so far.
            let r = unsafe { sys::cuEventRecord(ev.cu_event(), s) };
            (r == sys::CUresult::CUDA_SUCCESS).then_some(ev)
        });
        self.pool.put(buf, released);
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
