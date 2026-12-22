//! Memory arenas and refcounted buffers, a fast hash for integer-keyed maps ([`fxhash`]), measurement helpers, tracing spans ([`trace`]), the logger ([`logger`]), the CPU cache topology and the
//! run-time selection of CPU code's instruction set.
pub mod arena;
pub mod fxhash;
pub mod logger;
pub mod simd;
pub mod stats;
pub mod topology;
pub mod trace;

pub use arena::{
    AllocError, Arena, ArenaStats, Buf, BufMut, GRANULE, HeapRegion, Loan, LoanWatch, Region,
};

/// Run `f`, the decode of one item, turning a panic into an error with its message: a panic that ends a decode thread
/// leaves the item's step waiting for ever.
///
/// What `f` was writing is as a failed decode leaves it, so the caller treats it as one.
pub fn caught<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|e| {
        let m = e
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| e.downcast_ref::<&str>().copied())
            .unwrap_or("no message");
        format!("the decoder or a stage panicked, which is a bug in it: {m}")
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_panic_is_an_error_with_its_message() {
        assert_eq!(super::caught(|| 3), Ok(3));
        let e = super::caught(|| -> u8 { panic!("index {}", 7) }).unwrap_err();
        assert!(e.ends_with("index 7"), "{e}");
    }
}
