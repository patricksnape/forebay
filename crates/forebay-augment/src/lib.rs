//! forebay's built-in augment stages, on the CPU and their GPU executors.
//!
//! On the GPU, run from Rust: the fused augment stage ([`augment_exec`]), the geometric targets
//! ([`geometric_exec`]) and declarative Triton launches ([`kernel_exec`]), and the offsets' uploads ([`offsets`]).
//!
//! On the CPU: the fused augment pass (with RandAugment), the geometric targets, Mixup / CutMix, Mosaic and the
//! landmark heatmaps, with the GPU kernels' semantics (forebay.kernels.*) and the same draws (forebay_plan::augment,
//! plus the kernels' per-pixel hashes in [`rand`]).
//!
//! Each stage runs over the batch's images with rayon (one image per task) and plain loops over
//! rows that the compiler vectorises; on x86-64 the per-image bodies are compiled twice, for the
//! baseline and for AVX2 + FMA, picked at run time. Where the Triton kernels contract a multiply
//! and an add into a fused multiply-add, this code uses an explicit `mul_add` in the association
//! the GPU code uses for most pixels (`a b + c d` -> fma(a, b, c d)), so the integer / uint8-rounded
//! outputs equal the GPU's (bar rare rounding ties); float outputs differ by rounding (the GPU's
//! division and exp / log / cos are approximate).
//!
//! Arrays are host slices with element strides ([`Planes`]); outputs are written into
//! caller-provided contiguous slices.
pub mod augment;
pub mod augment_exec;
pub mod elem;
mod exec_buf;
pub mod geometric;
pub mod geometric_exec;
pub mod heatmap;
pub mod kernel_exec;
pub mod mixup;
pub mod mosaic;
pub mod offsets;
pub mod rand;
pub mod randaugment;
pub mod sampling;

pub use elem::{AugElem, FloatElem, WarpElem};
pub use exec_buf::quiesce;
pub use half;

/// A CPU stage error (the bindings raise it as a Python exception).
pub type Result<T> = std::result::Result<T, String>;

/// A GPU executor's error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cuda: {0}")]
    Cuda(#[from] cudarc::driver::DriverError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
    /// The runtime services' error (batch delivery).
    #[error(transparent)]
    Runtime(#[from] forebay_runtime::Error),
}

/// A GPU executor's result.
pub type ExecResult<T> = std::result::Result<T, Error>;

/// A dense host array read as `[N, C, H, W]` through element strides (non-negative); `data`
/// starts at element `[0, 0, 0, 0]` and holds every element the strides reach.
#[derive(Clone, Copy, Debug)]
pub struct Planes<'a, T> {
    pub data: &'a [T],
    /// N, C, H, W.
    pub dims: [usize; 4],
    /// Element strides of N, C, H, W.
    pub strides: [usize; 4],
}

impl<'a, T: Copy> Planes<'a, T> {
    /// A contiguous `[N, C, H, W]` array.
    pub fn contiguous(data: &'a [T], dims: [usize; 4]) -> Result<Self> {
        let [_, c, h, w] = dims;
        Planes::new(data, dims, [c * h * w, h * w, w, 1])
    }

    /// `data` read as `dims` through `strides`; fails if an element lies outside `data`.
    pub fn new(data: &'a [T], dims: [usize; 4], strides: [usize; 4]) -> Result<Self> {
        let last: usize = dims
            .iter()
            .zip(&strides)
            .map(|(&d, &s)| d.saturating_sub(1) * s)
            .sum();
        if dims.contains(&0) || last < data.len() {
            Ok(Planes {
                data,
                dims,
                strides,
            })
        } else {
            Err(format!(
                "array {dims:?} (strides {strides:?}) reaches element {last}, beyond its {} elements",
                data.len()
            ))
        }
    }

    /// Element `[n, c, y, x]`.
    #[inline(always)]
    pub fn at(&self, n: usize, c: usize, y: usize, x: usize) -> T {
        let [sn, sc, sh, sw] = self.strides;
        self.data[n * sn + c * sc + y * sh + x * sw]
    }

    /// Whether the elements are contiguous in N, C, H, W order.
    pub fn is_contiguous(&self) -> bool {
        let [_, c, h, w] = self.dims;
        self.strides == [c * h * w, h * w, w, 1]
    }
}

/// A pool of worker threads the stages run on (each pipeline owns one, sized by its tuning, so
/// two pipelines in a process do not share rayon's global pool).
pub struct Pool(rayon::ThreadPool);

impl Pool {
    /// A pool of `threads` workers (at least 1).
    pub fn new(threads: usize) -> Result<Self> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("forebay-cpu-{i}"))
            .build()
            .map(Pool)
            .map_err(|e| format!("cpu stage pool: {e}"))
    }

    /// Run `f` on the pool's workers (rayon calls inside `f` use them).
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.0.install(f)
    }

    /// The number of workers.
    pub fn threads(&self) -> usize {
        self.0.current_num_threads()
    }
}
