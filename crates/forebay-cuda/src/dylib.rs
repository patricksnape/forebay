//! Loading NVIDIA's run-time libraries (NVDEC, nvJPEG, nvCOMP), which forebay never links.

/// The driver's NVDEC library, by the platform's name.
pub const NVCUVID: &[&str] = if cfg!(windows) {
    &["nvcuvid.dll"]
} else {
    &["libnvcuvid.so.1", "libnvcuvid.so"]
};

/// nvJPEG of CUDA 13, then 12, by the platform's names (the CUDA toolkit's, or NVIDIA's wheels').
pub const NVJPEG: &[&str] = if cfg!(windows) {
    &["nvjpeg64_13.dll", "nvjpeg64_12.dll"]
} else {
    &["libnvjpeg.so.13", "libnvjpeg.so.12", "libnvjpeg.so"]
};

/// nvJPEG2000 0.x, by the platform's names (NVIDIA's wheel or the loader's path).
pub const NVJPEG2K: &[&str] = if cfg!(windows) {
    &["nvjpeg2k_0.dll"]
} else {
    &["libnvjpeg2k.so.0", "libnvjpeg2k.so"]
};

/// nvTIFF 0.x, by the platform's names (NVIDIA's wheel or the loader's path).
pub const NVTIFF: &[&str] = if cfg!(windows) {
    &["nvtiff_0.dll"]
} else {
    &["libnvtiff.so.0", "libnvtiff.so"]
};

/// nvCOMP 6, by the platform's name.
pub const NVCOMP: &str = if cfg!(windows) {
    "nvcomp64_6.dll"
} else {
    "libnvcomp.so.6"
};

/// Load the library `name`: a file name from the loader's search path, or a path. On Windows a path's own
/// directory is searched for the libraries it depends on (as the dynamic loader's `$ORIGIN` does elsewhere).
///
/// # Safety
/// Loading a library runs its initialisers (NVIDIA's have no preconditions).
pub unsafe fn open(name: &std::ffi::OsStr) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
        };
        if std::path::Path::new(name).is_absolute() {
            // SAFETY: the caller's.
            return unsafe {
                Library::load_with_flags(
                    name,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            }
            .map(Into::into);
        }
    }
    // SAFETY: the caller's.
    unsafe { libloading::Library::new(name) }
}
