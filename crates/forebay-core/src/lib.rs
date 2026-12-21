//! Memory arenas and refcounted buffers, a fast hash for integer-keyed maps ([`fxhash`]), measurement helpers, tracing spans ([`trace`]), the CPU cache topology and the
//! run-time selection of CPU code's instruction set.
pub mod arena;
pub mod fxhash;
pub mod simd;
pub mod stats;
pub mod topology;
pub mod trace;

pub use arena::{
    AllocError, Arena, ArenaStats, Buf, BufMut, GRANULE, HeapRegion, Loan, LoanWatch, Region,
};
