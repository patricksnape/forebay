//! Small raw items for a GPU: a step's items are read together into one pinned region and uploaded with one copy per
//! column. Streaming each item on its own (see [`crate::tensor`]) costs a copy and an event an item, which is most of
//! a step's time once items are a few KiB.
//!
//! With `Tuning::gpu_pool` large enough for the whole dataset's columns, the rows are loaded into device memory once,
//! and a step is the rows' numbers and one kernel per column that gathers them (`forebay.kernels.blob.rows_gather`).
use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use forebay_core::arena::Region;
use forebay_gpu::pinned::PinnedRegion;
use forebay_gpu::triton::{Arg, Kernel};
use forebay_io::{Read, Scheduler};
use forebay_plan::{PerSample, Plan};
use forebay_runtime::failures::Why;
use forebay_runtime::group::RowSelection;
use forebay_runtime::plan_cache::LaneCache;
use forebay_runtime::rows::Locs;
use forebay_source::{Feed, Group};
use futures::StreamExt;

use crate::tensor::{Copier, Delivered, Finished, Outs, TensorSpec, misfit};
use crate::{Error, Result};

/// The largest item, over a row's columns, and the largest batch that are packed.
const ITEM: usize = 32 << 10;
const BATCH: usize = 8 << 20;
/// The bytes of rows read at once when they are loaded into device memory.
const LOAD: usize = 16 << 20;

/// Whether a lane with these columns and `slots` items a step packs them.
pub(crate) fn packs(specs: &[TensorSpec], slots: usize) -> bool {
    let row: usize = specs.iter().map(TensorSpec::bytes).sum();
    row <= ITEM && row * slots <= BATCH
}

/// The steps read ahead of the one being uploaded.
pub(crate) fn steps_ahead(items: usize, slots: usize) -> usize {
    (items / slots.max(1)).clamp(4, 16)
}

/// The lane's rows and where their bytes are.
pub(crate) struct Rows {
    pub specs: Vec<TensorSpec>,
    pub locs: Arc<Locs>,
    pub objects: Arc<Vec<Arc<str>>>,
    pub sched: Scheduler,
}

impl Rows {
    /// The bytes of a row in the batch, over its columns.
    fn row_bytes(&self) -> usize {
        self.specs.iter().map(TensorSpec::bytes).sum()
    }

    /// Read `rows` into `to`, column after column, each `rows.len()` items of its slot's bytes (the rest of a short
    /// item zeroed). Returns the items that failed as (slot, column, reason); their bytes are zeros.
    ///
    /// # Safety
    /// Nothing else reads or writes the first `rows.len() * row_bytes()` bytes of `to` meanwhile.
    async unsafe fn read(&self, rows: &[u64], to: &PinnedRegion) -> Failed {
        assert!(rows.len() * self.row_bytes() <= to.len());
        let mut failed = Vec::new();
        let (mut reads, mut places) = (Vec::new(), Vec::new());
        let mut column = 0;
        for (col, spec) in self.specs.iter().enumerate() {
            let slot_bytes = spec.bytes();
            for (slot, &row) in rows.iter().enumerate() {
                let (object, offset, len) = self.locs.at(row, col);
                let at = column + slot * slot_bytes;
                if !spec.stored_ok(len as usize) {
                    failed.push((slot, col, misfit(spec, len as usize)));
                    // SAFETY: the item's slot, inside the region (asserted above).
                    unsafe { to.as_ptr().add(at).write_bytes(0, slot_bytes) };
                    continue;
                }
                let len = len as usize;
                // SAFETY: as above; a stored item is at most its slot's bytes.
                unsafe { to.as_ptr().add(at + len).write_bytes(0, slot_bytes - len) };
                if len > 0 {
                    let object = self.objects[object as usize].clone();
                    reads.push(Read::new(object, offset..offset + len as u64));
                    places.push((slot, col, at, len));
                }
            }
            column += rows.len() * slot_bytes;
        }
        let got = self.sched.read_many(reads).await;
        for (r, (slot, col, at, len)) in got.into_iter().zip(places) {
            // SAFETY: as above; a read returns the bytes asked for (checked).
            let to = unsafe { std::slice::from_raw_parts_mut(to.as_ptr().add(at), len) };
            match r {
                Ok(b) if b.len() == len => to.copy_from_slice(&b),
                Ok(b) => {
                    to.fill(0);
                    failed.push((slot, col, misfit(&self.specs[col], b.len())));
                }
                Err(e) => {
                    to.fill(0);
                    failed.push((slot, col, e.into()));
                }
            }
        }
        failed
    }
}

/// The pinned regions the steps are read into, each free again when its upload is done.
struct Regions {
    ctx: Arc<CudaContext>,
    bytes: usize,
    free: Vec<PinnedRegion>,
    uploading: VecDeque<(CudaEvent, PinnedRegion)>,
    spare: Vec<CudaEvent>,
}

impl Regions {
    fn new(ctx: &Arc<CudaContext>, bytes: usize) -> Regions {
        Regions {
            ctx: ctx.clone(),
            bytes: bytes.max(1),
            free: Vec::new(),
            uploading: VecDeque::new(),
            spare: Vec::new(),
        }
    }

    /// Take back the regions whose uploads are done, waiting for the oldest beyond `keep`.
    fn retire(&mut self, keep: usize) {
        while let Some((ev, _)) = self.uploading.front() {
            if !ev.is_complete() {
                if self.uploading.len() <= keep {
                    break;
                }
                let _ = ev.synchronize();
            }
            if let Some((ev, r)) = self.uploading.pop_front() {
                self.spare.push(ev);
                self.free.push(r);
            }
        }
    }

    fn take(&mut self) -> Result<PinnedRegion> {
        self.retire(2);
        match self.free.pop() {
            Some(r) => Ok(r),
            None => Ok(PinnedRegion::new(Some(&self.ctx), self.bytes)?),
        }
    }

    /// Keep `r` until the work now on `stream` is done.
    fn uploading(&mut self, stream: &Arc<CudaStream>, r: PinnedRegion) -> Result<()> {
        let ev = match self.spare.pop() {
            Some(ev) => ev,
            None => self.ctx.new_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            ))?,
        };
        ev.record(stream)?;
        self.uploading.push_back((ev, r));
        Ok(())
    }
}

impl Drop for Regions {
    fn drop(&mut self) {
        self.retire(0);
    }
}

fn upload(stream: &Arc<CudaStream>, to: u64, from: *const u8, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: the callers pass `bytes` of a pinned region that `Regions` keeps until the copy is done, and a
    // destination in a device buffer of at least that size.
    let r = unsafe { sys::cuMemcpyHtoDAsync_v2(to, from.cast(), bytes, stream.cu_stream()) };
    match r {
        sys::CUresult::CUDA_SUCCESS => Ok(()),
        r => Err(Error::Other(format!("H2D: {r:?}"))),
    }
}

/// Every row's columns in device memory.
struct Pool {
    /// Per column, its rows one after another, and the kernel that gathers them with its element's bytes.
    columns: Vec<(CudaSlice<u8>, Kernel, usize)>,
    /// The step's row numbers on the device.
    index: CudaSlice<u8>,
    /// The items that could not be loaded, by (row, column).
    failed: std::collections::HashMap<(u64, usize), Why>,
}

impl Pool {
    /// Load every row (in the order they are stored, so that neighbours are read together).
    async fn load(
        rows: &Rows,
        slots: usize,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
    ) -> Result<Pool> {
        let _span = forebay_core::trace::span(c"tensor.pool.load");
        let n = rows.locs.len();
        let mut columns = Vec::with_capacity(rows.specs.len());
        for s in &rows.specs {
            let (kernel, element) = match s.bytes() % 4 {
                0 => ("rows_gather_i32", 4),
                _ => ("rows_gather_u8", 1),
            };
            // SAFETY: every row is written below before a step gathers it.
            let data = unsafe { stream.alloc::<u8>((n * s.bytes()).max(1)) }?;
            columns.push((data, forebay_gpu::triton::load(ctx, kernel)?, element));
        }
        let each = (LOAD / rows.row_bytes().max(1)).clamp(1, n.max(1));
        let mut regions = Regions::new(ctx, each * rows.row_bytes());
        let mut failed = std::collections::HashMap::new();
        let numbers: Vec<u64> = (0..n as u64).collect();
        for part in numbers.chunks(each) {
            let region = regions.take()?;
            // SAFETY: a region just taken is this load's alone.
            for (slot, col, why) in unsafe { rows.read(part, &region) }.await {
                failed.insert((part[slot], col), why);
            }
            let mut at = 0;
            for (s, (data, ..)) in rows.specs.iter().zip(&columns) {
                let bytes = part.len() * s.bytes();
                let to = data.device_ptr(stream).0 + part[0] * s.bytes() as u64;
                // SAFETY: inside the region, which holds `each` rows of every column.
                upload(stream, to, unsafe { region.as_ptr().add(at) }, bytes)?;
                at += bytes;
            }
            regions.uploading(stream, region)?;
        }
        Ok(Pool {
            columns,
            // SAFETY: each step writes its rows before its kernels read them.
            index: unsafe { stream.alloc::<u8>(8 * slots.max(1)) }?,
            failed,
        })
    }

    /// Gather `rows` into the batch buffers `to`, and return the items that were never loaded.
    fn gather(
        &self,
        rows: &[u64],
        specs: &[TensorSpec],
        to: &[u64],
        stream: &Arc<CudaStream>,
        region: &PinnedRegion,
    ) -> Result<Failed> {
        assert!(8 * rows.len() <= region.len().min(self.index.len()));
        // SAFETY: the region is this step's, and holds the rows' 8-byte numbers (asserted).
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr().cast(), region.as_ptr(), 8 * rows.len())
        };
        let index = self.index.device_ptr(stream).0;
        upload(stream, index, region.as_ptr(), 8 * rows.len())?;
        for ((data, kernel, element), (s, &to)) in self.columns.iter().zip(specs.iter().zip(to)) {
            let n = s.bytes() / element;
            if n == 0 {
                continue;
            }
            let grid = (
                (n as u32).div_ceil(kernel.meta.block.max(1)),
                rows.len() as u32,
                1,
            );
            // SAFETY: rows_gather(pool, index, out, n): the index holds `rows.len()` rows of the pool (uploaded
            // above on this stream), and `out` is the column's batch buffer of as many slots of `n` elements.
            unsafe {
                kernel.launch_raw(
                    stream.cu_stream(),
                    grid,
                    &[
                        Arg::Ptr(data.device_ptr(stream).0),
                        Arg::Ptr(index),
                        Arg::Ptr(to),
                        Arg::I64(n as i64),
                    ],
                )
            }
            .map_err(Error::Other)?;
        }
        let mut failed = Vec::new();
        if !self.failed.is_empty() {
            for (slot, &row) in rows.iter().enumerate() {
                for col in 0..specs.len() {
                    if let Some(why) = self.failed.get(&(row, col)) {
                        failed.push((slot, col, why.clone()));
                    }
                }
            }
        }
        Ok(failed)
    }
}

/// What the packed steps are made from.
pub(crate) struct Packed<F> {
    pub rows: Arc<Rows>,
    pub feed: F,
    pub plan: Arc<Plan<PerSample>>,
    pub global_batch: u64,
    pub start: u64,
    /// Items a step, on this rank.
    pub slots: usize,
    /// Steps read ahead.
    pub ahead: usize,
    /// Keep every row in device memory.
    pub pool: bool,
    pub outs: Outs,
    /// The disk cache of a remote dataset, told which reads are planned.
    pub disk: Option<LaneCache>,
}

/// The items that failed: (slot, column, why).
type Failed = Vec<(usize, usize, Why)>;

/// A step on its way to the GPU.
enum Reading {
    /// Gathered from the pool: nothing to read.
    Pooled(Delivered, PinnedRegion),
    Task(tokio::task::JoinHandle<(Delivered, PinnedRegion, Failed)>),
}

/// Make the steps and hand them to `done`, until the lane closes or a step cannot be made (`copier`'s fault).
pub(crate) async fn run<F>(p: Packed<F>, copier: &mut Copier, done: Finished)
where
    F: Feed<Selection = RowSelection>,
    F::Error: std::fmt::Display,
{
    if let Err(e) = steps(p, copier, &done).await {
        copier.stop(e);
    }
}

async fn steps<F>(p: Packed<F>, copier: &mut Copier, done: &Finished) -> Result<()>
where
    F: Feed<Selection = RowSelection>,
    F::Error: std::fmt::Display,
{
    let (ctx, stream) = copier.device();
    ctx.bind_to_thread()?;
    let rows = &p.rows;
    let pool = match p.pool {
        true => Some(Pool::load(rows, p.slots, &ctx, &stream).await?),
        false => None,
    };
    let bytes = match &pool {
        Some(_) => 8 * p.slots,
        None => p.slots * rows.row_bytes(),
    };
    let regions = RefCell::new(Regions::new(&ctx, bytes));
    let (plan, global_batch, slots) = (&p.plan, p.global_batch, p.slots);
    let (disk, pooled, regions) = (&p.disk, pool.is_some(), &regions);
    let mut feed = p.feed;
    let read = futures::stream::iter(p.start..).map(move |step| {
        let group = feed
            .take_group()
            .map_err(|e| Error::Other(e.to_string()))
            .and_then(|h| {
                let g: &Group<RowSelection> = h.borrow();
                debug_assert_eq!(g.step, step, "the feed's groups are the engine's steps");
                let d = Delivered::of(g, None, plan, global_batch);
                match d.rows.len() == slots {
                    true => Ok((d, regions.borrow_mut().take()?)),
                    false => Err(Error::Other(format!(
                        "tensor engine: step {step} holds {} items, not {slots}",
                        d.rows.len()
                    ))),
                }
            });
        // (past the planned positions: a read's next use is one after them)
        if let Some(dc) = disk {
            dc.advance((step + 1) * slots as u64);
        }
        // (the steps are read beside each other, on the runtime's threads)
        let reading = group.map(|(d, region)| match pooled {
            true => Reading::Pooled(d, region),
            false => {
                let rows = rows.clone();
                Reading::Task(tokio::spawn(async move {
                    // SAFETY: a region just taken is this step's alone.
                    let failed = unsafe { rows.read(&d.rows, &region) }.await;
                    (d, region, failed)
                }))
            }
        });
        async move {
            let (d, region, failed) = match reading? {
                Reading::Pooled(d, region) => (d, region, Vec::new()),
                Reading::Task(t) => t.await.map_err(|e| Error::Other(e.to_string()))?,
            };
            Ok::<_, Error>((step, d, region, failed))
        }
    });
    let mut read = std::pin::pin!(read.buffered(p.ahead));
    while let Some(r) = read.next().await {
        let (step, delivered, region, mut failed) = r?;
        // (blocks until the consumer releases a batch: the reads go on without this thread)
        let Ok(outs) = p.outs.get() else {
            return Ok(());
        };
        let _span = forebay_core::trace::span(c"tensor.h2d").arg("step", step);
        let numbers = delivered.rows.clone();
        let to = copier.begin(step, outs, delivered)?;
        match &pool {
            Some(pool) => failed = pool.gather(&numbers, &rows.specs, &to, &stream, &region)?,
            None => {
                let mut at = 0;
                for (s, &to) in rows.specs.iter().zip(&to) {
                    let bytes = slots * s.bytes();
                    // SAFETY: inside the region, which holds the step's columns one after another.
                    upload(&stream, to, unsafe { region.as_ptr().add(at) }, bytes)?;
                    at += bytes;
                }
            }
        }
        regions.borrow_mut().uploading(&stream, region)?;
        if !copier.finish_packed(step, failed, done)? {
            return Ok(());
        }
    }
    Ok(())
}
