//! forebay's stage executors: the fused augment stage ([`augment_exec`]), the geometric targets
//! ([`geometric_exec`]) and declarative Triton launches ([`kernel_exec`]) run from Rust on the GPU, and the
//! offsets' uploads ([`offsets`]).
pub mod augment_exec;
mod exec_buf;
pub mod geometric_exec;
pub mod kernel_exec;
pub mod offsets;

pub use exec_buf::quiesce;
pub use forebay_core::Buf;
pub use forebay_plan::Align;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cuda: {0}")]
    Cuda(#[from] cudarc::driver::DriverError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("read: {0}")]
    Read(String),
    #[error("{0}")]
    Other(String),
    /// The source interface's error; a lost step reads as a read error.
    #[error("{}{}", if matches!(.0, forebay_source::Error::Lost { .. }) { "read: " } else { "" }, .0)]
    Source(#[from] forebay_source::Error),
    /// The runtime services' error (reads, plans, the dataset's manifest).
    #[error(transparent)]
    Runtime(#[from] forebay_runtime::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
