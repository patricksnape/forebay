//! Memory arenas and refcounted buffers, measurement helpers, the CPU cache topology and the run-time selection of
//! CPU code's instruction set.
pub mod arena;
pub mod simd;
pub mod stats;
pub mod topology;

pub use arena::{
    AllocError, Arena, ArenaStats, Buf, BufMut, GRANULE, HeapRegion, Loan, LoanWatch, Region,
};
