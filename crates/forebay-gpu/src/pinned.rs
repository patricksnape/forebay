//! Page-locked host memory for [`forebay_core::Arena`]: the one host copy of every byte that goes to
//! the GPU lives here, so H2D copies are DMA straight from the arena (no staging copy in the driver).
use cudarc::driver::{CudaContext, DriverError, sys};
use forebay_core::{Arena, HeapRegion, Region};
use std::sync::Arc;

/// GRANULE-aligned staging memory: `cuMemHostAlloc`'d (page-locked, portable: usable from every
/// context) for lanes that upload to a GPU, or plain host memory ([`PinnedRegion::host`]) for lanes
/// that run without CUDA (the CPU path: batches stay in host memory).
pub struct PinnedRegion {
    /// What cuMemHostAlloc / std::alloc returned (freed on drop).
    base: *mut u8,
    /// `base` rounded up to GRANULE.
    ptr: *mut u8,
    len: usize,
    /// The context of a pinned allocation; None: plain host memory from std::alloc.
    ctx: Option<Arc<CudaContext>>,
}

// SAFETY: plain host memory; access is mediated by the owning arena.
unsafe impl Send for PinnedRegion {}
// SAFETY: as above.
unsafe impl Sync for PinnedRegion {}

impl PinnedRegion {
    pub fn alloc(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, DriverError> {
        let g = forebay_core::GRANULE;
        let len = len.div_ceil(g) * g;
        ctx.bind_to_thread()?;
        let mut p = std::ptr::null_mut();
        // cuMemHostAlloc is not always page-aligned (after other pinned regions were freed it
        // returned base % 4096 == 512 here): allocate a granule more and align ourselves.
        // SAFETY: valid out-pointer; the context is current.
        unsafe { sys::cuMemHostAlloc(&mut p, len + g, sys::CU_MEMHOSTALLOC_PORTABLE) }.result()?;
        let base = p as *mut u8;
        let off = (g - base as usize % g) % g;
        Ok(PinnedRegion {
            base,
            // SAFETY: off < g and the allocation holds len + g bytes.
            ptr: unsafe { base.add(off) },
            len,
            ctx: Some(ctx.clone()),
        })
    }

    /// Plain (pageable) host memory of the same shape: GRANULE-aligned, `len` rounded up to
    /// GRANULE, no CUDA context involved. Panics like `Vec` if the allocation fails.
    pub fn host(len: usize) -> Self {
        let g = forebay_core::GRANULE;
        let len = (len.div_ceil(g) * g).max(g);
        let layout = Self::host_layout(len);
        // SAFETY: the layout has a non-zero size (len >= GRANULE).
        let base = unsafe { std::alloc::alloc(layout) };
        if base.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        PinnedRegion {
            base,
            ptr: base,
            len,
            ctx: None,
        }
    }

    /// A pinned region for `ctx`'s GPU, or plain host memory without a context.
    pub fn new(ctx: Option<&Arc<CudaContext>>, len: usize) -> Result<Self, DriverError> {
        match ctx {
            Some(c) => Self::alloc(c, len),
            None => Ok(Self::host(len)),
        }
    }

    fn host_layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(len, forebay_core::GRANULE)
            .expect("GRANULE-aligned layout")
    }
}

impl Drop for PinnedRegion {
    fn drop(&mut self) {
        match &self.ctx {
            Some(ctx) => {
                let _ = ctx.bind_to_thread();
                // SAFETY: allocated by cuMemHostAlloc in `alloc`; no handles remain (the arena owns
                // us).
                let _ = unsafe { sys::cuMemFreeHost(self.base as *mut _) };
            }
            // SAFETY: allocated by std::alloc in `host` with this layout; no handles remain.
            None => unsafe { std::alloc::dealloc(self.base, Self::host_layout(self.len)) },
        }
    }
}

// SAFETY: fixed, page-aligned allocation owned by this value.
unsafe impl Region for PinnedRegion {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
    fn is_pinned(&self) -> bool {
        self.ctx.is_some()
    }
    fn kind(&self) -> &'static str {
        if self.ctx.is_some() { "pinned" } else { "host" }
    }
}

/// Existing heap memory page-locked with `cuMemHostRegister`; keeps the pages' NUMA placement, so
/// combined with [`numa_heap_region`] it gives a GPU-local pinned arena.
pub struct RegisteredRegion {
    heap: HeapRegion,
    ctx: Arc<CudaContext>,
}

impl RegisteredRegion {
    pub fn new(ctx: &Arc<CudaContext>, heap: HeapRegion) -> Result<Self, DriverError> {
        ctx.bind_to_thread()?;
        // SAFETY: the heap region is valid for its whole length and outlives the registration.
        unsafe {
            sys::cuMemHostRegister_v2(
                heap.as_ptr() as *mut _,
                heap.len(),
                sys::CU_MEMHOSTREGISTER_PORTABLE,
            )
        }
        .result()?;
        Ok(RegisteredRegion {
            heap,
            ctx: ctx.clone(),
        })
    }
}

impl Drop for RegisteredRegion {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: registered in `new`.
        let _ = unsafe { sys::cuMemHostUnregister(self.heap.as_ptr() as *mut _) };
    }
}

// SAFETY: delegates to the owned heap region, which never moves.
unsafe impl Region for RegisteredRegion {
    fn as_ptr(&self) -> *mut u8 {
        self.heap.as_ptr()
    }
    fn len(&self) -> usize {
        self.heap.len()
    }
    fn is_pinned(&self) -> bool {
        true
    }
    fn kind(&self) -> &'static str {
        "registered"
    }
}

/// Parse a sysfs cpulist such as `0-5,12-17`.
fn parse_cpulist(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let mut it = part.splitn(2, '-').map(|x| x.parse::<usize>());
        match (it.next(), it.next()) {
            (Some(Ok(a)), None) => v.push(a),
            (Some(Ok(a)), Some(Ok(b))) => v.extend(a..=b),
            _ => {}
        }
    }
    v
}

/// Heap region whose pages are first touched by a thread pinned to the CPUs of `node`, so Linux
/// first-touch placement puts them on that node. Falls back to a plain allocation when the node or
/// affinity is unavailable.
pub fn numa_heap_region(len: usize, node: Option<usize>) -> HeapRegion {
    let cpus = node
        .and_then(|n| {
            std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/cpulist")).ok()
        })
        .map(|s| parse_cpulist(&s))
        .unwrap_or_default();
    if cpus.is_empty() {
        return HeapRegion::new(len);
    }
    std::thread::spawn(move || {
        #[cfg(target_os = "linux")]
        // SAFETY: cpu_set_t is plain data; CPU_SET only writes inside it; pid 0 = this thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in &cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cpus; // (no /sys elsewhere: `cpus` is empty, so this is not reached)
        HeapRegion::new(len)
    })
    .join()
    .expect("numa alloc thread")
}

/// NUMA node of a CUDA device (from sysfs via its PCI bus id), if the platform reports one.
pub fn device_numa_node(ctx: &CudaContext) -> Option<usize> {
    let mut id = [0 as std::ffi::c_char; 32]; // (c_char: i8 on x86_64, u8 on aarch64 Linux)
    // SAFETY: buffer of the advertised length; device ordinal is valid for this context.
    unsafe { sys::cuDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, ctx.cu_device()) }
        .result()
        .ok()?;
    // SAFETY: NUL-terminated by the driver.
    let id = unsafe { std::ffi::CStr::from_ptr(id.as_ptr()) }
        .to_str()
        .ok()?
        .to_lowercase();
    let n: i64 = std::fs::read_to_string(format!("/sys/bus/pci/devices/{id}/numa_node"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    (n >= 0).then_some(n as usize)
}

/// A pinned arena of `bytes` for `ctx`'s GPU.
pub fn pinned_arena(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Arena, DriverError> {
    Ok(Arena::new(PinnedRegion::alloc(ctx, bytes)?))
}

/// Pinned arena placed on the GPU's NUMA node when the platform reports one.
pub fn local_pinned_arena(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Arena, DriverError> {
    match device_numa_node(ctx) {
        Some(n) => Ok(Arena::new(RegisteredRegion::new(
            ctx,
            numa_heap_region(bytes, Some(n)),
        )?)),
        None => pinned_arena(ctx, bytes),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn host_region() {
        use forebay_core::Region;
        let r = super::PinnedRegion::host(10);
        assert_eq!(r.len(), forebay_core::GRANULE);
        assert_eq!(r.as_ptr() as usize % forebay_core::GRANULE, 0);
        assert!(!r.is_pinned());
        assert_eq!(r.kind(), "host");
        // SAFETY: the region holds len bytes, ours alone.
        unsafe { std::ptr::write_bytes(r.as_ptr(), 7, r.len()) };
    }

    #[test]
    fn cpulist() {
        assert_eq!(super::parse_cpulist("0-2,5,7-8\n"), vec![0, 1, 2, 5, 7, 8]);
        assert!(super::parse_cpulist("").is_empty());
    }
}
