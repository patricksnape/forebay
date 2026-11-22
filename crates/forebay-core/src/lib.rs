//! Pinned arenas, refcounted buffers, stage graph executor, backpressure and stats.
pub mod arena;
pub mod stats;

pub use arena::{
    AllocError, Arena, ArenaStats, Buf, BufMut, GRANULE, HeapRegion, Loan, LoanWatch, Region,
};
