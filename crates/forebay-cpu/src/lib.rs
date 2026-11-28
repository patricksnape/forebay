//! forebay's built-in augment stages on the CPU: the fused augment pass (with RandAugment), the
//! geometric targets, Mixup / CutMix, Mosaic and the landmark heatmaps, with the GPU kernels'
//! semantics (forebay.kernels.*) and the same draws (forebay_plan::augment, plus the kernels'
//! per-pixel hashes in [`rand`]).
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
pub mod elem;
pub mod geometric;
pub mod heatmap;
pub mod mixup;
pub mod mosaic;
pub mod rand;
pub mod randaugment;
mod simd;

pub use elem::{FloatElem, WarpElem};
pub use half;

/// A stage error (the bindings raise it as a Python exception).
pub type Result<T> = std::result::Result<T, String>;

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

/// Run `f` on `threads` worker threads (a pool of its own), or on rayon's global pool (one worker
/// per core) for `None`.
pub struct Pool(Option<rayon::ThreadPool>);

impl Pool {
    /// A pool of `threads` workers; `None`: rayon's global pool.
    pub fn new(threads: Option<usize>) -> Result<Self> {
        match threads {
            None => Ok(Pool(None)),
            Some(n) => rayon::ThreadPoolBuilder::new()
                .num_threads(n.max(1))
                .thread_name(|i| format!("forebay-cpu-{i}"))
                .build()
                .map(|p| Pool(Some(p)))
                .map_err(|e| format!("cpu stage pool: {e}")),
        }
    }

    /// Run `f` on the pool's workers.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.0 {
            Some(p) => p.install(f),
            None => f(),
        }
    }

    /// The number of workers.
    pub fn threads(&self) -> usize {
        self.0
            .as_ref()
            .map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
    }
}
