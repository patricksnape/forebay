//! Memory arenas and refcounted buffers, measurement helpers and the CPU cache topology.
pub mod arena;
pub mod stats;
pub mod topology;

pub use arena::{
    AllocError, Arena, ArenaStats, Buf, BufMut, GRANULE, HeapRegion, Loan, LoanWatch, Region,
};
