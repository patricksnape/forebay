//! Shared machinery of the Rust stage executors (augment_exec, geometric_exec): device buffers
//! grown on demand, the per-batch parameter pack and its upload through a ring of pinned slots,
//! all on the caller's stream.
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use forebay_core::Region;
use forebay_cuda::pinned::PinnedRegion;

use crate::{Error, Result};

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

/// Orders an executor's batches across the callers' streams: its buffers are reused batch to
/// batch, so work on a new stream first waits for the last batch (an event this fence owns, so a
/// caller's stream may be gone by then); dropping waits for it too.
pub(crate) struct StreamFence {
    stream: sys::CUstream,
    done: Option<sys::CUevent>,
}

impl Default for StreamFence {
    fn default() -> Self {
        StreamFence {
            stream: std::ptr::null_mut(),
            done: None,
        }
    }
}

// SAFETY: the raw handles are used only by the owning executor, under its owner's lock.
unsafe impl Send for StreamFence {}

impl StreamFence {
    /// Before a batch on `stream`.
    pub(crate) fn enter(&mut self, stream: sys::CUstream) -> Result<()> {
        if stream != self.stream {
            if let Some(ev) = self.done {
                // SAFETY: an event this fence created and recorded.
                ck(unsafe { sys::cuEventSynchronize(ev) })?;
            }
            self.stream = stream;
        }
        Ok(())
    }

    /// After a batch's work was enqueued on the entered stream.
    pub(crate) fn leave(&mut self) -> Result<()> {
        // SAFETY: plain event calls on the caller's live stream.
        unsafe {
            let ev = match self.done {
                Some(ev) => ev,
                None => {
                    let mut ev = std::ptr::null_mut();
                    ck(sys::cuEventCreate(
                        &mut ev,
                        sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                    ))?;
                    self.done = Some(ev);
                    ev
                }
            };
            ck(sys::cuEventRecord(ev, self.stream))
        }
    }
}

impl Drop for StreamFence {
    fn drop(&mut self) {
        if let Some(ev) = self.done.take() {
            // SAFETY: an event this fence created; waited for before the executor's buffers go.
            unsafe {
                sys::cuEventSynchronize(ev);
                sys::cuEventDestroy_v2(ev);
            }
        }
    }
}
