//! Host memory arena: one large region (pinned when it comes from `forebay-cuda`), carved into
//! variable-size allocations with a best-fit, coalescing allocator.
//!
//! The arena's capacity *is* the byte budget of everything in flight: allocation waits (FIFO, so a
//! large request cannot be starved by small ones) until enough memory is freed. That is the
//! backpressure between IO and the consumers.
//!
//! **Cache-domain hot lists.** A freed block first goes to a short LIFO list belonging to the L3
//! domain (CCX/CCD) that allocated it, and an allocation of the same size on that domain takes it
//! back from there. Buffers are then rewritten while still in the domain's L3 instead of pulling dirty
//! lines over from another domain (cached file reads: ~17 -> ~23 GB/s on a 2-CCX Ryzen; notes
//! results-m3/d2-runtime.txt). Hot lists are bounded by the L3 size and never hold memory anyone is
//! waiting for: a free goes straight to the pool when allocations are queued, and an allocation the
//! pool cannot serve flushes every hot list back into the pool first.
//!
//! [`BufMut`] is a unique, writable handle to (part of) an allocation; it can be split into disjoint
//! pieces that are filled concurrently, glued back with [`BufMut::unsplit`], and frozen into a shared,
//! sliceable [`Buf`]. The allocation returns to the arena when its last handle is dropped.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

/// Allocation granule and alignment (page size: O_DIRECT / DMA friendly).
pub const GRANULE: usize = 4096;

/// A contiguous block of host memory that backs an [`Arena`].
///
/// # Safety
/// `as_ptr()..as_ptr()+len()` must be valid for reads and writes for as long as the region lives, must
/// never move, must be aligned to [`GRANULE`], and must not be accessed by anything except through the
/// arena that owns the region.
pub unsafe trait Region: Send + Sync + 'static {
    fn as_ptr(&self) -> *mut u8;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// True when the memory is page-locked and registered with the GPU driver (DMA-able directly).
    fn is_pinned(&self) -> bool {
        false
    }
    /// Short description for stats/debug output.
    fn kind(&self) -> &'static str {
        "region"
    }
}

/// Ordinary (pageable) heap memory, pre-faulted so the first use does not pay page faults.
pub struct HeapRegion {
    ptr: NonNull<u8>,
    layout: std::alloc::Layout,
}

// SAFETY: the region is a plain heap allocation; all access goes through the arena's bookkeeping.
unsafe impl Send for HeapRegion {}
// SAFETY: as above.
unsafe impl Sync for HeapRegion {}

impl HeapRegion {
    /// Allocate `len` bytes (rounded up to [`GRANULE`]) and touch every page.
    pub fn new(len: usize) -> Self {
        let len = round_up(len.max(GRANULE));
        let layout = std::alloc::Layout::from_size_align(len, GRANULE).expect("layout");
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        // alloc_zeroed may hand back untouched calloc pages; write one byte per page to fault them in.
        for off in (0..len).step_by(GRANULE) {
            // SAFETY: off < len, inside the allocation.
            unsafe { ptr.as_ptr().add(off).write_volatile(0) };
        }
        HeapRegion { ptr, layout }
    }
}

impl Drop for HeapRegion {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

// SAFETY: the allocation is GRANULE-aligned, fixed, and owned by this value.
unsafe impl Region for HeapRegion {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    fn len(&self) -> usize {
        self.layout.size()
    }
    fn kind(&self) -> &'static str {
        "heap"
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllocError {
    /// The request can never be satisfied: it is larger than the whole arena.
    TooLarge { requested: usize, capacity: usize },
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllocError::TooLarge {
                requested,
                capacity,
            } => write!(
                f,
                "allocation of {requested} B exceeds arena capacity {capacity} B"
            ),
        }
    }
}

impl std::error::Error for AllocError {}

/// Snapshot of arena usage.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArenaStats {
    pub capacity: usize,
    pub used: usize,
    pub peak_used: usize,
    pub allocs: u64,
    /// Allocations that had to wait for memory (backpressure events).
    pub waits: u64,
    pub waiting_now: usize,
    /// Free blocks in the pool (excluding hot lists).
    pub free_blocks: usize,
    /// Freed blocks parked in cache-domain hot lists, and their bytes.
    pub hot_blocks: usize,
    pub hot_bytes: usize,
    /// Allocations served from the caller's domain hot list.
    pub hot_reuses: u64,
}

/// Recently freed blocks of one L3 domain, most recent last.
#[derive(Default)]
struct HotList {
    blocks: VecDeque<(usize, usize)>,
    bytes: usize,
}

/// Most blocks one hot list keeps (it is scanned linearly).
const HOT_MAX_BLOCKS: usize = 64;

struct State {
    /// start -> len of free blocks.
    by_addr: BTreeMap<usize, usize>,
    /// (len, start) of free blocks, for best fit.
    by_size: BTreeSet<(usize, usize)>,
    used: usize,
    peak_used: usize,
    allocs: u64,
    waits: u64,
    /// FIFO of waiting allocations: (ticket, rounded size, waker).
    waiters: VecDeque<(u64, usize, Waker)>,
    /// One per L3 domain.
    hot: Vec<HotList>,
    /// Byte bound of one hot list (0 disables them).
    hot_cap: usize,
    hot_reuses: u64,
}

impl State {
    /// Allocate `size` (rounded) bytes, preferring a hot block of `domain`.
    fn take(&mut self, size: usize, domain: usize) -> Option<usize> {
        if let Some(h) = self.hot.get_mut(domain)
            && let Some(i) = h.blocks.iter().rposition(|&(_, l)| l == size)
        {
            let (start, _) = h.blocks.remove(i).expect("index from rposition");
            h.bytes -= size;
            self.hot_reuses += 1;
            return Some(self.mark_used(start, size));
        }
        if let Some(start) = self.take_pool(size) {
            return Some(start);
        }
        // The pool is short: hand back everything parked in hot lists, then retry.
        if self.flush_hot() {
            return self.take_pool(size);
        }
        None
    }

    fn mark_used(&mut self, start: usize, size: usize) -> usize {
        self.used += size;
        self.peak_used = self.peak_used.max(self.used);
        self.allocs += 1;
        start
    }

    fn flush_hot(&mut self) -> bool {
        let mut any = false;
        for i in 0..self.hot.len() {
            let blocks = std::mem::take(&mut self.hot[i].blocks);
            self.hot[i].bytes = 0;
            for (start, len) in blocks {
                self.insert_free(start, len);
                any = true;
            }
        }
        any
    }

    /// Return a block: to its domain's hot list when nobody is waiting, else to the pool.
    fn release(&mut self, start: usize, size: usize, domain: usize) {
        self.used -= size;
        let cap = self.hot_cap;
        if self.waiters.is_empty()
            && size <= cap
            && let Some(h) = self.hot.get_mut(domain)
        {
            h.blocks.push_back((start, size));
            h.bytes += size;
            let mut evicted = Vec::new();
            while h.bytes > cap || h.blocks.len() > HOT_MAX_BLOCKS {
                let (s, l) = h.blocks.pop_front().expect("non-empty");
                h.bytes -= l;
                evicted.push((s, l));
            }
            for (s, l) in evicted {
                self.insert_free(s, l);
            }
            return;
        }
        self.insert_free(start, size);
    }

    fn take_pool(&mut self, size: usize) -> Option<usize> {
        let &(len, start) = self.by_size.range((size, 0)..).next()?;
        self.by_size.remove(&(len, start));
        self.by_addr.remove(&start);
        if len > size {
            self.by_addr.insert(start + size, len - size);
            self.by_size.insert((len - size, start + size));
        }
        Some(self.mark_used(start, size))
    }

    /// Put a block back into the pool, coalescing with its neighbours.
    fn insert_free(&mut self, mut start: usize, mut len: usize) {
        if let Some((&ps, &pl)) = self.by_addr.range(..start).next_back()
            && ps + pl == start
        {
            self.by_addr.remove(&ps);
            self.by_size.remove(&(pl, ps));
            start = ps;
            len += pl;
        }
        if let Some(&nl) = self.by_addr.get(&(start + len)) {
            self.by_addr.remove(&(start + len));
            self.by_size.remove(&(nl, start + len));
            len += nl;
        }
        self.by_addr.insert(start, len);
        self.by_size.insert((len, start));
    }

    fn wake_head(&mut self) {
        if let Some((_, _, w)) = self.waiters.front() {
            w.wake_by_ref();
        }
    }
}

struct Inner {
    region: Box<dyn Region>,
    base: *mut u8,
    capacity: usize,
    state: Mutex<State>,
    next_ticket: AtomicU64,
}

// SAFETY: `base` points into `region`, which is Send + Sync; mutation of the bookkeeping is behind the
// mutex and the bytes themselves are only reachable through unique BufMut / shared read-only Buf handles.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

/// A host memory arena. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct Arena(Arc<Inner>);

fn round_up(n: usize) -> usize {
    n.div_ceil(GRANULE) * GRANULE
}

impl Arena {
    pub fn new(region: impl Region) -> Self {
        let region: Box<dyn Region> = Box::new(region);
        let base = region.as_ptr();
        let capacity = region.len() / GRANULE * GRANULE;
        assert!(capacity > 0, "empty region");
        assert_eq!(base as usize % GRANULE, 0, "region must be GRANULE-aligned");
        let mut by_addr = BTreeMap::new();
        let mut by_size = BTreeSet::new();
        by_addr.insert(0, capacity);
        by_size.insert((capacity, 0));
        Arena(Arc::new(Inner {
            region,
            base,
            capacity,
            state: Mutex::new(State {
                by_addr,
                by_size,
                used: 0,
                peak_used: 0,
                allocs: 0,
                waits: 0,
                waiters: VecDeque::new(),
                hot: (0..crate::topology::cache_domains())
                    .map(|_| HotList::default())
                    .collect(),
                // A domain's L3 worth (blocks older than that are no longer hot), and at most a
                // quarter of the arena across all domains.
                hot_cap: match crate::topology::cache_domain_bytes() {
                    0 => 16 << 20,
                    b => b,
                }
                .min(capacity / 4 / crate::topology::cache_domains()),
                hot_reuses: 0,
            }),
            next_ticket: AtomicU64::new(0),
        }))
    }

    /// Pageable heap arena of `bytes` (tests, CPU-only consumers).
    pub fn heap(bytes: usize) -> Self {
        Arena::new(HeapRegion::new(bytes))
    }

    pub fn capacity(&self) -> usize {
        self.0.capacity
    }

    pub fn is_pinned(&self) -> bool {
        self.0.region.is_pinned()
    }

    pub fn kind(&self) -> &'static str {
        self.0.region.kind()
    }

    pub fn stats(&self) -> ArenaStats {
        let s = self.0.state.lock().unwrap();
        ArenaStats {
            capacity: self.0.capacity,
            used: s.used,
            peak_used: s.peak_used,
            allocs: s.allocs,
            waits: s.waits,
            waiting_now: s.waiters.len(),
            free_blocks: s.by_addr.len(),
            hot_blocks: s.hot.iter().map(|h| h.blocks.len()).sum(),
            hot_bytes: s.hot.iter().map(|h| h.bytes).sum(),
            hot_reuses: s.hot_reuses,
        }
    }

    /// Bound each cache-domain hot list to `bytes` (0 disables hot lists). The default is one L3 of
    /// the domain, at most a quarter of the arena across domains. Changing it flushes the lists.
    pub fn set_hot_list_bytes(&self, bytes: usize) {
        let mut s = self.0.state.lock().unwrap();
        s.flush_hot();
        s.hot_cap = bytes;
        s.wake_head();
    }

    fn check(&self, len: usize) -> Result<usize, AllocError> {
        let size = round_up(len.max(1));
        if size > self.0.capacity {
            return Err(AllocError::TooLarge {
                requested: len,
                capacity: self.0.capacity,
            });
        }
        Ok(size)
    }

    fn make(&self, start: usize, size: usize, len: usize, domain: usize) -> BufMut {
        BufMut {
            alloc: Arc::new(Alloc {
                arena: self.clone(),
                start,
                size,
                domain,
            }),
            off: 0,
            len,
        }
    }

    /// Allocate without waiting. `None` when the arena is (currently) too full or others are queued.
    pub fn try_alloc(&self, len: usize) -> Result<Option<BufMut>, AllocError> {
        let size = self.check(len)?;
        let domain = crate::topology::current_cache_domain();
        let mut s = self.0.state.lock().unwrap();
        if !s.waiters.is_empty() {
            return Ok(None);
        }
        Ok(s.take(size, domain).map(|start| {
            drop(s);
            self.make(start, size, len, domain)
        }))
    }

    /// Allocate `len` bytes, waiting (FIFO) until memory is available.
    pub fn alloc(&self, len: usize) -> AllocFuture {
        AllocFuture {
            arena: self.clone(),
            size: self.check(len),
            len,
            ticket: None,
        }
    }

    /// Blocking variant of [`Arena::alloc`] for non-async callers.
    pub fn alloc_blocking(&self, len: usize) -> Result<BufMut, AllocError> {
        block_on(self.alloc(len))
    }

    fn free(&self, start: usize, size: usize, domain: usize) {
        let mut s = self.0.state.lock().unwrap();
        s.release(start, size, domain);
        s.wake_head();
    }
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.stats();
        write!(
            f,
            "Arena({}, {} of {} B used)",
            self.kind(),
            s.used,
            s.capacity
        )
    }
}

/// Future returned by [`Arena::alloc`].
pub struct AllocFuture {
    arena: Arena,
    size: Result<usize, AllocError>,
    len: usize,
    ticket: Option<u64>,
}

impl Future for AllocFuture {
    type Output = Result<BufMut, AllocError>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let size = match &this.size {
            Ok(s) => *s,
            Err(e) => return Poll::Ready(Err(e.clone())),
        };
        let inner = &this.arena.0;
        let domain = crate::topology::current_cache_domain();
        let mut s = inner.state.lock().unwrap();
        let is_head = match this.ticket {
            None => s.waiters.is_empty(),
            Some(t) => s.waiters.front().is_some_and(|w| w.0 == t),
        };
        if is_head && let Some(start) = s.take(size, domain) {
            if this.ticket.take().is_some() {
                s.waiters.pop_front();
                // The next waiter may fit in what is left.
                s.wake_head();
            }
            drop(s);
            return Poll::Ready(Ok(this.arena.make(start, size, this.len, domain)));
        }
        match this.ticket {
            None => {
                let t = inner.next_ticket.fetch_add(1, Ordering::Relaxed);
                this.ticket = Some(t);
                s.waits += 1;
                s.waiters.push_back((t, size, cx.waker().clone()));
            }
            Some(t) => {
                if let Some(w) = s.waiters.iter_mut().find(|w| w.0 == t) {
                    w.2.clone_from(cx.waker());
                }
            }
        }
        Poll::Pending
    }
}

impl Drop for AllocFuture {
    fn drop(&mut self) {
        if let Some(t) = self.ticket {
            let mut s = self.arena.0.state.lock().unwrap();
            let was_head = s.waiters.front().is_some_and(|w| w.0 == t);
            s.waiters.retain(|w| w.0 != t);
            if was_head {
                s.wake_head();
            }
        }
    }
}

struct Alloc {
    arena: Arena,
    start: usize,
    size: usize,
    /// L3 domain that allocated (and most likely wrote) the block: where it is reused.
    domain: usize,
}

impl Drop for Alloc {
    fn drop(&mut self) {
        self.arena.free(self.start, self.size, self.domain);
    }
}

impl Alloc {
    fn ptr(&self, off: usize) -> *mut u8 {
        // SAFETY: start + off is within the region (callers keep off <= size).
        unsafe { self.arena.0.base.add(self.start + off) }
    }
}

/// Unique, writable view of part of an allocation. Pieces produced by [`BufMut::split_off`] /
/// [`BufMut::split_to`] never overlap, so they can be filled from different threads.
pub struct BufMut {
    alloc: Arc<Alloc>,
    off: usize,
    len: usize,
}

// SAFETY: a BufMut is the only handle that can touch its byte range.
unsafe impl Send for BufMut {}
// SAFETY: shared access only yields &[u8].
unsafe impl Sync for BufMut {}

impl BufMut {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.alloc.ptr(self.off)
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.alloc.ptr(self.off)
    }
    pub fn is_pinned(&self) -> bool {
        self.alloc.arena.is_pinned()
    }
    pub fn arena(&self) -> &Arena {
        &self.alloc.arena
    }

    /// Lend this buffer's bytes to foreign code that fills them in place (e.g. a C client's buffer
    /// pool). The [`Loan`] keeps the allocation alive on its own, so this buffer may be dropped while
    /// the loan is out; the [`LoanWatch`] reports when every loan has been dropped.
    ///
    /// # Safety
    /// Until `watch.returned()`, the caller must not read or write this buffer's bytes: the loan holder
    /// may be writing them concurrently.
    pub unsafe fn loan(&mut self) -> (Loan, LoanWatch) {
        let token = Arc::new(());
        (
            Loan {
                _alloc: self.alloc.clone(),
                ptr: self.as_mut_ptr(),
                len: self.len,
                _token: token.clone(),
            },
            LoanWatch(token),
        )
    }

    /// Split into `[0, at)` (kept in self) and `[at, len)` (returned).
    pub fn split_off(&mut self, at: usize) -> BufMut {
        assert!(at <= self.len, "split_off out of bounds");
        let tail = BufMut {
            alloc: self.alloc.clone(),
            off: self.off + at,
            len: self.len - at,
        };
        self.len = at;
        tail
    }

    /// Split into `[0, at)` (returned) and `[at, len)` (kept in self).
    pub fn split_to(&mut self, at: usize) -> BufMut {
        assert!(at <= self.len, "split_to out of bounds");
        let head = BufMut {
            alloc: self.alloc.clone(),
            off: self.off,
            len: at,
        };
        self.off += at;
        self.len -= at;
        head
    }

    /// Re-join a piece that directly follows this one in the same allocation.
    pub fn unsplit(&mut self, next: BufMut) -> Result<(), BufMut> {
        if Arc::ptr_eq(&self.alloc, &next.alloc) && self.off + self.len == next.off {
            self.len += next.len;
            Ok(())
        } else {
            Err(next)
        }
    }

    /// Shrink to the first `len` bytes (the rest stays allocated until the allocation is freed).
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Make the bytes shared and read-only.
    pub fn freeze(self) -> Buf {
        Buf {
            alloc: self.alloc,
            off: self.off,
            len: self.len,
        }
    }
}

impl Deref for BufMut {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: the range is inside the allocation and no other handle can write to it.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }
}

impl DerefMut for BufMut {
    fn deref_mut(&mut self) -> &mut [u8] {
        let len = self.len;
        // SAFETY: as above; &mut self guarantees exclusive access to this range.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }
}

impl fmt::Debug for BufMut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BufMut({} B @ {})",
            self.len,
            self.alloc.start + self.off
        )
    }
}

/// Writable alias of a [`BufMut`]'s bytes handed to foreign code; see [`BufMut::loan`].
pub struct Loan {
    _alloc: Arc<Alloc>,
    ptr: *mut u8,
    len: usize,
    _token: Arc<()>,
}

// SAFETY: the lender promised (BufMut::loan) not to touch the bytes while the loan is out, so the
// loan is the only accessor and can move between threads.
unsafe impl Send for Loan {}

impl Loan {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl AsMut<[u8]> for Loan {
    fn as_mut(&mut self) -> &mut [u8] {
        // SAFETY: the range is inside the live allocation and the lender does not access it.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl fmt::Debug for Loan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Loan({} B)", self.len)
    }
}

/// Reports whether the [`Loan`] from [`BufMut::loan`] has been dropped.
#[derive(Debug)]
pub struct LoanWatch(Arc<()>);

impl LoanWatch {
    pub fn returned(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
}

/// Shared, read-only, cheaply cloneable and sliceable view of arena memory.
#[derive(Clone)]
pub struct Buf {
    alloc: Arc<Alloc>,
    off: usize,
    len: usize,
}

// SAFETY: read-only after freeze.
unsafe impl Send for Buf {}
// SAFETY: read-only after freeze.
unsafe impl Sync for Buf {}

impl Buf {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.alloc.ptr(self.off)
    }
    pub fn is_pinned(&self) -> bool {
        self.alloc.arena.is_pinned()
    }
    /// Sub-range, sharing the allocation.
    pub fn slice(&self, r: std::ops::Range<usize>) -> Buf {
        assert!(r.start <= r.end && r.end <= self.len, "slice out of bounds");
        Buf {
            alloc: self.alloc.clone(),
            off: self.off + r.start,
            len: r.end - r.start,
        }
    }
    /// Turn back into a writable buffer if this is the only handle to the allocation.
    pub fn try_mut(self) -> Result<BufMut, Buf> {
        if Arc::strong_count(&self.alloc) == 1 {
            Ok(BufMut {
                alloc: self.alloc,
                off: self.off,
                len: self.len,
            })
        } else {
            Err(self)
        }
    }
}

impl Deref for Buf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: frozen memory is never written while a Buf exists.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }
}

impl AsRef<[u8]> for Buf {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl fmt::Debug for Buf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Buf({} B @ {})", self.len, self.alloc.start + self.off)
    }
}

struct ThreadWaker(std::thread::Thread);
impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Minimal executor for blocking on a single future from a plain thread.
pub fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn loan_keeps_memory_until_returned() {
        let a = super::Arena::heap(1 << 20);
        let mut b = a.try_alloc(8192).unwrap().unwrap();
        // SAFETY: b's bytes are not touched until the watch reports the loan returned.
        let (mut loan, watch) = unsafe { b.loan() };
        assert!(!watch.returned());
        drop(b); // the loan alone keeps the allocation
        assert_eq!(a.stats().used, 8192);
        loan.as_mut().fill(7);
        drop(loan);
        assert!(watch.returned());
        assert_eq!(a.stats().used, 0);
        let mut b = a.try_alloc(4096).unwrap().unwrap();
        // SAFETY: as above.
        let (mut loan, watch) = unsafe { b.loan() };
        loan.as_mut()[0] = 42;
        drop(loan);
        assert!(watch.returned());
        assert_eq!(b[0], 42);
    }

    use super::*;
    use std::time::Duration;

    #[test]
    fn alloc_free_coalesce() {
        let a = Arena::heap(16 * GRANULE);
        // The pool itself (hot lists are machine-dependent; see hot_list_bounds).
        a.set_hot_list_bytes(0);
        let x = a.try_alloc(GRANULE).unwrap().unwrap();
        let y = a.try_alloc(3 * GRANULE + 1).unwrap().unwrap();
        let z = a.try_alloc(GRANULE).unwrap().unwrap();
        assert_eq!(a.stats().used, 6 * GRANULE);
        drop(y);
        assert_eq!(a.stats().free_blocks, 2);
        drop(x);
        drop(z);
        assert_eq!(a.stats().used, 0);
        // Whole arena available again (hot blocks are flushed back into the pool on demand).
        assert!(a.try_alloc(16 * GRANULE).unwrap().is_some());
        let s = a.stats();
        assert_eq!((s.used, s.free_blocks, s.hot_blocks), (0, 1, 0));
    }

    #[test]
    fn hot_list_bounds() {
        let a = Arena::heap(16 * GRANULE);
        a.set_hot_list_bytes(2 * GRANULE);
        let x = a.try_alloc(GRANULE).unwrap().unwrap();
        let y = a.try_alloc(4 * GRANULE).unwrap().unwrap();
        let z = a.try_alloc(GRANULE).unwrap().unwrap();
        drop(y); // larger than the bound: straight to the pool
        assert_eq!((a.stats().hot_blocks, a.stats().free_blocks), (0, 2));
        drop(x);
        drop(z); // both fit (2 granules) if they share a domain; at most 2 parked either way
        let s = a.stats();
        assert_eq!(s.used, 0);
        assert!(s.hot_bytes <= 2 * 2 * GRANULE * crate::topology::cache_domains());
        assert!(a.try_alloc(16 * GRANULE).unwrap().is_some());
        assert_eq!(a.stats().hot_blocks, 0);
    }

    /// Pin the calling thread to the CPU it is on, so its cache domain cannot change.
    #[cfg(target_os = "linux")]
    fn pin_here() {
        // SAFETY: plain libc calls on a zeroed cpu_set_t for the current thread.
        unsafe {
            let cpu = libc::sched_getcpu();
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu as usize, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn freed_block_is_reused_on_its_domain() {
        let a = Arena::heap(64 << 20);
        std::thread::spawn(move || {
            pin_here();
            let _keep = a.try_alloc(1 << 20).unwrap().unwrap();
            let p = a.try_alloc(1 << 20).unwrap().unwrap().as_ptr();
            // Freed (dropped above) into this domain's hot list; a different size skips it.
            let q = a.try_alloc(2 << 20).unwrap().unwrap();
            assert_ne!(q.as_ptr(), p);
            drop(q);
            assert_eq!(a.try_alloc(1 << 20).unwrap().unwrap().as_ptr(), p);
            assert!(a.stats().hot_reuses >= 1);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn hot_lists_never_hold_memory_a_waiter_needs() {
        // Fill the arena with small blocks, free them all (they park in hot lists where they fit),
        // then a whole-arena request must still succeed without waiting.
        let a = Arena::heap(64 << 20);
        let bufs: Vec<_> = (0..64)
            .map(|_| a.try_alloc(1 << 20).unwrap().unwrap())
            .collect();
        drop(bufs);
        assert!(a.stats().hot_blocks > 0 || crate::topology::cache_domain_bytes() == 0);
        let all = a.alloc_blocking(64 << 20).unwrap();
        assert_eq!(a.stats().waits, 0);
        drop(all);
        // And a blocked waiter is served from frees, not starved by hot lists.
        let held: Vec<_> = (0..64)
            .map(|_| a.try_alloc(1 << 20).unwrap().unwrap())
            .collect();
        let a2 = a.clone();
        let t = std::thread::spawn(move || a2.alloc_blocking(8 << 20).map(|b| b.len()));
        while a.stats().waiting_now == 0 {
            std::thread::yield_now();
        }
        drop(held);
        assert_eq!(t.join().unwrap().unwrap(), 8 << 20);
    }

    #[test]
    fn too_large_is_error() {
        let a = Arena::heap(4 * GRANULE);
        assert!(matches!(
            a.try_alloc(5 * GRANULE),
            Err(AllocError::TooLarge { .. })
        ));
        assert!(a.alloc_blocking(5 * GRANULE).is_err());
    }

    #[test]
    fn split_write_unsplit_freeze_slice() {
        let a = Arena::heap(1 << 20);
        let mut b = a.alloc_blocking(10_000).unwrap();
        let mut tail = b.split_off(4000);
        let mid = tail.split_to(3000);
        let parts = [b, mid, tail];
        let parts: Vec<BufMut> = std::thread::scope(|s| {
            let hs: Vec<_> = parts
                .into_iter()
                .enumerate()
                .map(|(i, mut p)| {
                    s.spawn(move || {
                        p.fill(i as u8 + 1);
                        p
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut it = parts.into_iter();
        let mut whole = it.next().unwrap();
        for p in it {
            whole.unsplit(p).unwrap();
        }
        assert_eq!(whole.len(), 10_000);
        let f = whole.freeze();
        assert!(f[..4000].iter().all(|&v| v == 1));
        assert!(f[4000..7000].iter().all(|&v| v == 2));
        assert!(f[7000..].iter().all(|&v| v == 3));
        let s = f.slice(3990..4010);
        assert_eq!(s.len(), 20);
        assert_eq!((s[0], s[19]), (1, 2));
        drop(f);
        assert!(a.stats().used > 0, "slice keeps the allocation alive");
        let m = s.try_mut().unwrap();
        drop(m);
        assert_eq!(a.stats().used, 0);
    }

    #[test]
    fn unsplit_rejects_non_adjacent() {
        let a = Arena::heap(1 << 20);
        let mut b = a.alloc_blocking(100).unwrap();
        let mut c = b.split_off(10);
        let d = c.split_off(10);
        assert!(b.unsplit(d).is_err());
    }

    #[test]
    fn backpressure_fifo() {
        let a = Arena::heap(8 * GRANULE);
        let big = a.alloc_blocking(8 * GRANULE).unwrap();
        let base = big.as_ptr() as usize;
        let mut hs = Vec::new();
        for (i, n) in [6usize, 1, 1].into_iter().enumerate() {
            let a2 = a.clone();
            hs.push(std::thread::spawn(move || {
                let b = a2.alloc_blocking(n * GRANULE).unwrap();
                let at = b.as_ptr() as usize;
                std::thread::sleep(Duration::from_millis(20));
                drop(b);
                at
            }));
            // make queue order deterministic
            while a.stats().waiting_now < i + 1 {
                std::thread::yield_now();
            }
        }
        assert!(
            a.try_alloc(GRANULE).unwrap().is_none(),
            "queued => no barging"
        );
        drop(big);
        let at: Vec<usize> = hs.into_iter().map(|h| h.join().unwrap() - base).collect();
        // The freed 8 granules go to the queue in order: the large head request is carved first,
        // at the start of the arena (logging order after allocation would race between threads).
        assert_eq!(at[0], 0, "large head request served first: offsets {at:?}");
        let s = a.stats();
        assert_eq!((s.used, s.waits, s.waiting_now), (0, 3, 0));
    }

    #[test]
    fn dropped_waiter_unblocks_queue() {
        let a = Arena::heap(4 * GRANULE);
        let held = a.alloc_blocking(4 * GRANULE).unwrap();
        let mut f = Box::pin(a.alloc(4 * GRANULE));
        let waker = Waker::noop();
        assert!(
            f.as_mut()
                .poll(&mut Context::from_waker(waker))
                .is_pending()
        );
        assert_eq!(a.stats().waiting_now, 1);
        drop(f);
        assert_eq!(a.stats().waiting_now, 0);
        drop(held);
        assert!(a.try_alloc(GRANULE).unwrap().is_some());
    }

    #[test]
    fn random_stress() {
        let a = Arena::heap(64 * GRANULE);
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut live: Vec<(BufMut, u8)> = Vec::new();
        for i in 0..20_000u32 {
            if live.is_empty() || rnd() % 2 == 0 {
                let n = 1 + (rnd() % (8 * GRANULE as u64)) as usize;
                if let Ok(Some(mut b)) = a.try_alloc(n) {
                    let tag = i as u8;
                    b.fill(tag);
                    live.push((b, tag));
                }
            } else {
                let k = (rnd() as usize) % live.len();
                let (b, tag) = live.swap_remove(k);
                assert!(b.iter().all(|&v| v == tag), "overlap detected");
            }
        }
        for (b, tag) in &live {
            assert!(b.iter().all(|&v| v == *tag));
        }
        live.clear();
        assert_eq!(a.stats().used, 0);
        let cap = a.capacity();
        assert!(a.try_alloc(cap).unwrap().is_some(), "{:?}", a.stats());
        let s = a.stats();
        assert_eq!((s.used, s.free_blocks, s.hot_blocks), (0, 1, 0));
    }
}
