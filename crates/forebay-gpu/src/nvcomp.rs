//! GPU zstd decompression with NVIDIA nvCOMP (batched low-level API), loaded at run time.
//!
//! nvCOMP is not bundled: the library comes from the `nvidia-libnvcomp-cu13` (or `-cu12`) wheel,
//! whose path the caller passes, or from the dynamic loader's search path. One zstd frame per
//! chunk; nvCOMP parallelises across chunks, so data meant for it is stored as many small
//! independent frames (32 KiB uncompressed decodes at ~16 GB/s on an RTX 2060 SUPER with 24 x 110
//! chunks per call, ~6 GB/s with 6 x 110; whole 3.6 MB frames only ~0.9 GB/s).
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtrMut};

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
    /// Load libnvcomp from `path` (e.g. site-packages/nvidia/libnvcomp/lib64/libnvcomp.so.6; Windows:
    /// bin/nvcomp64_6.dll), or from the loader's search path when None.
    pub fn load(path: Option<&std::path::Path>) -> Result<Arc<Self>, String> {
        let name = path.map_or_else(
            || std::ffi::OsString::from(crate::dylib::NVCOMP),
            |p| p.as_os_str().to_owned(),
        );
        // SAFETY: loading a shared library runs its initialisers; nvCOMP's are benign.
        let lib = unsafe { crate::dylib::open(&name) }.map_err(|e| {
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

/// A reusable batched zstd decompressor: the temp space for up to `max_chunks` chunks. The chunk
/// tables and statuses live in caller memory (typically the batch's own staging, uploaded with it),
/// so a call queues work without any host synchronisation.
pub struct ZstdBatch {
    nv: Arc<Nvcomp>,
    max_chunks: usize,
    temp: CudaSlice<u8>,
    temp_bytes: usize,
}

/// u64 words of the chunk tables for `chunks` (compressed device pointer + length, output device
/// pointer + capacity): [in ptrs | in sizes | out caps | out sizes (written) | out ptrs], n each.
pub fn table_words(chunks: &[(u64, usize, u64, usize)]) -> Vec<u64> {
    let n = chunks.len();
    let mut t = vec![0u64; 5 * n];
    for (i, &(ip, il, op, oc)) in chunks.iter().enumerate() {
        t[i] = ip;
        t[n + i] = il as u64;
        t[2 * n + i] = oc as u64;
        t[4 * n + i] = op;
    }
    t
}

impl ZstdBatch {
    pub fn new(
        nv: Arc<Nvcomp>,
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
        let temp = stream
            .alloc_zeros::<u8>(temp_bytes.max(1) + nv.alignments.2)
            .map_err(|e| e.to_string())?;
        Ok(ZstdBatch {
            nv,
            max_chunks,
            temp,
            temp_bytes,
        })
    }

    pub fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    /// Queue the decompression of `n` chunks on `stream`. `tables` is the device address of
    /// [`table_words`] for them (8-byte aligned), `statuses` of n i32 the per-chunk results (0 =
    /// success), both written by nvCOMP / read once the stream passes this work.
    pub fn decompress(
        &mut self,
        stream: &Arc<CudaStream>,
        n: usize,
        tables: u64,
        statuses: u64,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        if n > self.max_chunks {
            return Err(format!(
                "{n} chunks > the decompressor's {}",
                self.max_chunks
            ));
        }
        let w = 8 * n as u64;
        let (tp, _g) = self.temp.device_ptr_mut(stream);
        let al = self.nv.alignments.2 as u64;
        let temp_ptr = tp.div_ceil(al) * al;
        // SAFETY: `tables` holds n valid entries (device pointers into buffers the caller keeps
        // until the stream passes this work); temp is sized for max_chunks; statuses holds n i32.
        let s = unsafe {
            (self.nv.decompress)(
                tables as *const *const c_void,
                (tables + w) as *const usize,
                (tables + 2 * w) as *const usize,
                (tables + 3 * w) as *mut usize,
                n,
                temp_ptr as *mut c_void,
                self.temp_bytes,
                (tables + 4 * w) as *const *mut c_void,
                DEFAULT_OPTS,
                statuses as *mut Status,
                stream.cu_stream() as *mut c_void,
            )
        };
        if s != 0 {
            return Err(format!("nvcompBatchedZstdDecompressAsync: {s}"));
        }
        let _ = &self.nv.get_alignments;
        Ok(())
    }
}
