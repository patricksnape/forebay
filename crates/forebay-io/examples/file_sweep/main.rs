//! Local POSIX files through the scheduler (`FileTransport`) vs a plain `pread` baseline: N threads,
//! each `pread`ing into its own preallocated buffer, pulling from a shared queue of random ranges.
//! `--cold` evicts the files from the page cache (`posix_fadvise(DONTNEED)`) before every cell, so
//! cold cells measure the device; warm cells measure page cache -> arena copies. `--direct` uses
//! `O_DIRECT` for both (raw threads get 4 KiB-aligned buffers; the scheduler `FileTransport::direct`).
//! Extra baselines: `tokio` (spawn per read + plain pread, pooled buffers), `xport` (spawn per read +
//! arena alloc + `FileTransport::get`, no scheduler) and `xport-m` (the same, but allocating on the
//! caller before spawning, as the scheduler does: every queued read holds a buffer).
//!
//!   file_sweep <dir> [--create-mb 4096] [--read-kb 64,256,1024,4096,16384,65536] [--conc 1,4,16,64]
//!              [--total-mb 2048] [--cold] [--direct] [--inline] [--fixed-limit N] [--arena-mb 1024] [--modes raw,tokio,xport,xport-m,sched]
//!
//! Linux only.
#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("file_sweep: Linux only (pread, O_DIRECT, posix_fadvise)");
}
