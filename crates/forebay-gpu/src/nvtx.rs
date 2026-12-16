//! NVTX ranges (domain "forebay") for Nsight Systems timelines. Active only when a tool is attached
//! (nsys sets NVTX_INJECTION64_PATH); otherwise `push`/`pop` return at once.
use std::ffi::CStr;
use std::sync::OnceLock;

#[cfg(not(forebay_no_nvtx))]
unsafe extern "C" {
    fn forebay_nvtx_init();
    fn forebay_nvtx_push(name: *const std::ffi::c_char);
    fn forebay_nvtx_pop();
}

/// Whether a tool is collecting NVTX ranges.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(not(forebay_no_nvtx)) && std::env::var_os("NVTX_INJECTION64_PATH").is_some();
        #[cfg(not(forebay_no_nvtx))]
        if on {
            // SAFETY: creates the domain once, before any push (OnceLock serialises callers).
            unsafe { forebay_nvtx_init() };
        }
        on
    })
}

/// Open a range on this thread (close it with [`pop`] on the same thread).
pub fn push(name: &CStr) {
    #[cfg(not(forebay_no_nvtx))]
    if enabled() {
        // SAFETY: `name` is a valid NUL-terminated string for the call; the domain exists (enabled()).
        unsafe { forebay_nvtx_push(name.as_ptr()) };
    }
    #[cfg(forebay_no_nvtx)]
    let _ = name;
}

/// Close this thread's innermost range.
pub fn pop() {
    #[cfg(not(forebay_no_nvtx))]
    if enabled() {
        // SAFETY: pairs with a push on this thread (the caller's contract).
        unsafe { forebay_nvtx_pop() };
    }
}
