//! Host memory where there is no /proc (forebay.host reads /proc and cgroups on Linux).
use pyo3::prelude::*;

/// `(available physical RAM, this process's resident set)` in bytes; `None` for what this platform does not
/// report here (Linux: forebay.host reads /proc).
#[pyfunction]
fn host_memory() -> (Option<u64>, Option<u64>) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: both structs are plain data, zeroed then sized as the calls require; the process handle is
        // the current process's pseudo-handle.
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            let avail = (GlobalMemoryStatusEx(&mut m) != 0).then_some(m.ullAvailPhys);
            let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            let rss = (K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0)
                .then_some(c.WorkingSetSize as u64);
            (avail, rss)
        }
    }
    #[cfg(not(windows))]
    {
        (None, None)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(host_memory, m)?)?;
    Ok(())
}
