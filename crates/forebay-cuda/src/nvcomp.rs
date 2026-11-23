//! GPU zstd decompression with NVIDIA nvCOMP (batched low-level API), loaded at run time.
//!
//! nvCOMP is not bundled: the library comes from the `nvidia-libnvcomp-cu13` (or `-cu12`) wheel,
//! whose path the caller passes, or from the dynamic loader's search path. One zstd frame per
//! chunk; nvCOMP parallelises across chunks, so data meant for it is stored as many small
//! independent frames (32 KiB uncompressed decodes at ~16 GB/s on an RTX 2060 SUPER with 24 x 110
//! chunks per call, ~6 GB/s with 6 x 110; whole 3.6 MB frames only ~0.9 GB/s).
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use forebay_core::arena::Region;

type Status = i32;

#[repr(C)]
#[derive(Clone, Copy)]
struct DecompressOpts {
    backend: i32,
    reserved: [u8; 60],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Alignments {
    input: usize,
    output: usize,
    temp: usize,
}

type GetAlignments = unsafe extern "C" fn(DecompressOpts, *mut Alignments) -> Status;
type GetTempSize =
    unsafe extern "C" fn(usize, usize, DecompressOpts, *mut usize, usize, *mut c_void) -> Status;
#[allow(clippy::type_complexity)]
type DecompressAsync = unsafe extern "C" fn(
    *const *const c_void,
    *const usize,
    *const usize,
    *mut usize,
    usize,
    *mut c_void,
    usize,
    *const *mut c_void,
    DecompressOpts,
    *mut Status,
    *mut c_void,
) -> Status;

/// The loaded library.
pub struct Nvcomp {
    _lib: libloading::Library,
    get_alignments: GetAlignments,
    get_temp_size: GetTempSize,
    decompress: DecompressAsync,
    pub alignments: (usize, usize, usize),
}

const DEFAULT_OPTS: DecompressOpts = DecompressOpts {
    backend: 0,
    reserved: [0; 60],
};

impl Nvcomp {
    /// Load libnvcomp from `path` (e.g. site-packages/nvidia/libnvcomp/lib64/libnvcomp.so.6), or
    /// from the loader's search path when None.
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        let name = path.map_or_else(
            || std::ffi::OsString::from("libnvcomp.so.6"),
            |p| p.as_os_str().to_owned(),
        );
        // SAFETY: loading a shared library runs its initialisers; nvCOMP's are benign.
        let lib = unsafe { libloading::Library::new(&name) }.map_err(|e| {
            format!(
                "nvCOMP not found ({}): pip install nvidia-libnvcomp-cu13 (CUDA 13) or -cu12: {e}",
                name.to_string_lossy()
            )
        })?;
        // SAFETY: the symbols have the C signatures declared above (nvcomp/zstd.h, nvCOMP 5-6).
        unsafe {
            let get_alignments = *lib
                .get::<GetAlignments>(b"nvcompBatchedZstdDecompressGetRequiredAlignments\0")
                .map_err(|e| e.to_string())?;
            let get_temp_size = *lib
                .get::<GetTempSize>(b"nvcompBatchedZstdDecompressGetTempSize\0")
                .map_err(|e| e.to_string())?;
            let decompress = *lib
                .get::<DecompressAsync>(b"nvcompBatchedZstdDecompressAsync\0")
                .map_err(|e| e.to_string())?;
            let mut a = Alignments::default();
            let s = get_alignments(DEFAULT_OPTS, &mut a);
            if s != 0 {
                return Err(format!(
                    "nvcompBatchedZstdDecompressGetRequiredAlignments: {s}"
                ));
            }
            Ok(Arc::new(Nvcomp {
                _lib: lib,
                get_alignments,
                get_temp_size,
                decompress,
                alignments: (a.input.max(1), a.output.max(1), a.temp.max(1)),
            }))
        }
    }
}

/// A reusable batched zstd decompressor on one stream: device arrays for the chunk tables, temp
/// space, and per-chunk statuses checked one call later (copied to pinned memory with an event, so
/// checking never stalls the stream).
pub struct ZstdBatch {
    nv: Arc<Nvcomp>,
    ctx: Arc<CudaContext>,
    max_chunks: usize,
    temp: CudaSlice<u8>,
    temp_bytes: usize,
    /// [in ptrs | in sizes | out caps | out sizes | out ptrs] as u64 words, max_chunks each.
    tables: CudaSlice<u64>,
    statuses: CudaSlice<i32>,
    host_status: crate::pinned::PinnedRegion,
    pending: Option<(CudaEvent, usize)>,
    _stage: Vec<u64>,
}

impl ZstdBatch {
    pub fn new(
        nv: Arc<Nvcomp>,
        ctx: Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        max_chunks: usize,
        max_chunk_bytes: usize,
    ) -> Result<Self, String> {
        let max_chunks = max_chunks.max(1);
        let mut temp_bytes = 0usize;
        // SAFETY: plain size query (no stream work for these arguments).
        let s = unsafe {
            (nv.get_temp_size)(
                max_chunks,
                max_chunk_bytes,
                DEFAULT_OPTS,
                &mut temp_bytes,
                max_chunks * max_chunk_bytes,
                stream.cu_stream() as *mut c_void,
            )
        };
        if s != 0 {
            return Err(format!("nvcompBatchedZstdDecompressGetTempSize: {s}"));
        }
        let e = |e: cudarc::driver::DriverError| e.to_string();
        let temp = stream
            .alloc_zeros::<u8>(temp_bytes.max(1) + nv.alignments.2)
            .map_err(e)?;
        let tables = stream.alloc_zeros::<u64>(5 * max_chunks).map_err(e)?;
        let statuses = stream.alloc_zeros::<i32>(max_chunks).map_err(e)?;
        let host_status = crate::pinned::PinnedRegion::alloc(&ctx, 4 * max_chunks).map_err(e)?;
        Ok(ZstdBatch {
            nv,
            ctx,
            max_chunks,
            temp,
            temp_bytes,
            tables,
            statuses,
            host_status,
            pending: None,
            _stage: Vec::new(),
        })
    }

    pub fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    /// Result of the previous call's chunks, once its event completed (Ok if still running).
    fn check_previous(&mut self) -> Result<(), String> {
        if let Some((ev, n)) = &self.pending {
            ev.synchronize().map_err(|e| e.to_string())?;
            // SAFETY: the pinned region holds `n` statuses written by the completed copy.
            let st =
                unsafe { std::slice::from_raw_parts(self.host_status.as_ptr() as *const i32, *n) };
            if let Some((i, s)) = st.iter().enumerate().find(|(_, s)| **s != 0) {
                let n = *n;
                self.pending = None;
                return Err(format!("nvCOMP zstd: chunk {i} of {n} failed (status {s})"));
            }
            self.pending = None;
        }
        Ok(())
    }

    /// Decompress `chunks` (compressed device pointer + length, output device pointer + capacity)
    /// on `stream`. Errors from the previous call (its per-chunk statuses) are reported here.
    pub fn decompress(
        &mut self,
        stream: &Arc<CudaStream>,
        chunks: &[(u64, usize, u64, usize)],
    ) -> Result<(), String> {
        self.check_previous()?;
        let n = chunks.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.max_chunks {
            return Err(format!(
                "{n} chunks > the decompressor's {}",
                self.max_chunks
            ));
        }
        let m = self.max_chunks;
        let mut t = vec![0u64; 5 * m];
        for (i, &(ip, il, op, oc)) in chunks.iter().enumerate() {
            t[i] = ip;
            t[m + i] = il as u64;
            t[2 * m + i] = oc as u64;
            t[4 * m + i] = op;
        }
        let e = |e: cudarc::driver::DriverError| e.to_string();
        stream.memcpy_htod(&t, &mut self.tables).map_err(e)?;
        let (base, _g) = self.tables.device_ptr(stream);
        let w = 8u64;
        let (tp, _g2) = self.temp.device_ptr_mut(stream);
        let al = self.nv.alignments.2 as u64;
        let temp_ptr = tp.div_ceil(al) * al;
        let (sp, _g3) = self.statuses.device_ptr_mut(stream);
        // SAFETY: the tables hold n valid entries (device pointers into live buffers the caller
        // keeps until the stream passes this work); temp and statuses are sized for max_chunks.
        let s = unsafe {
            (self.nv.decompress)(
                base as *const *const c_void,
                (base + w * m as u64) as *const usize,
                (base + 2 * w * m as u64) as *const usize,
                (base + 3 * w * m as u64) as *mut usize,
                n,
                temp_ptr as *mut c_void,
                self.temp_bytes,
                (base + 4 * w * m as u64) as *const *mut c_void,
                DEFAULT_OPTS,
                sp as *mut Status,
                stream.cu_stream() as *mut c_void,
            )
        };
        if s != 0 {
            return Err(format!("nvcompBatchedZstdDecompressAsync: {s}"));
        }
        // Statuses to pinned memory, checked at the next call.
        // SAFETY: n statuses from device to the pinned region (>= 4 * max_chunks bytes), on the
        // stream after the decompression.
        let r = unsafe {
            cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                self.host_status.as_ptr() as *mut c_void,
                sp,
                4 * n,
                stream.cu_stream(),
            )
        };
        if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("status copy: {r:?}"));
        }
        let ev = self.ctx.new_event(None).map_err(e)?;
        ev.record(stream).map_err(e)?;
        self.pending = Some((ev, n));
        let _ = &self.nv.get_alignments;
        Ok(())
    }
}
