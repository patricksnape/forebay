//! Host memory where there is no /proc: Windows and macOS (forebay.host reads /proc and cgroups on Linux).
use pyo3::prelude::*;

/// `(available physical RAM, this process's resident set)` in bytes, on Windows and macOS; `None` for what this
/// platform does not report here (Linux: forebay.host reads /proc).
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
    #[cfg(target_os = "macos")]
    // SAFETY: both structs are plain data, zeroed and passed with their sizes in natural_t / integer_t units, as the
    // Mach calls require; the host and task ports are this process's own. (mach_host_self is marked deprecated in
    // libc in favour of the mach2 crate; the call itself is current.)
    #[allow(deprecated)]
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE).max(0) as u64;
        let mut vm: libc::vm_statistics64 = std::mem::zeroed();
        let mut n = libc::HOST_VM_INFO64_COUNT;
        let vm_ok = libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&mut vm as *mut libc::vm_statistics64).cast(),
            &mut n,
        ) == libc::KERN_SUCCESS;
        // (free plus inactive pages: what the kernel can hand out without paging, as Activity Monitor counts it)
        let avail = vm_ok.then(|| (vm.free_count as u64 + vm.inactive_count as u64) * page);
        let mut t: libc::mach_task_basic_info = std::mem::zeroed();
        let mut m = libc::MACH_TASK_BASIC_INFO_COUNT;
        let task_ok = libc::task_info(
            libc::mach_task_self(),
            libc::MACH_TASK_BASIC_INFO,
            (&mut t as *mut libc::mach_task_basic_info).cast(),
            &mut m,
        ) == libc::KERN_SUCCESS;
        (avail, task_ok.then_some(t.resident_size))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        (None, None)
    }
}

/// The CPUs that share the calling thread's last-level cache (empty where the platform does not say).
#[pyfunction]
fn cache_domain_cpus() -> Vec<usize> {
    forebay_core::topology::current_cache_domain_cpus()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(host_memory, m)?)?;
    m.add_function(wrap_pyfunction!(cache_domain_cpus, m)?)?;
    Ok(())
}
