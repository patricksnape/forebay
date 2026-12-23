//! forebay's token format: the token lane ([`tokens`]: fixed-length windows of token shards, or packed documents,
//! as `int32` batches on the device or the host, for LLM pretraining).
pub mod tokens;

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
    /// The source interface's error: a step whose every sample failed.
    #[error("{0}")]
    Source(#[from] forebay_source::Error),
    /// The runtime services' error (reads, plans, the dataset's manifest, batch delivery).
    #[error(transparent)]
    Runtime(#[from] forebay_runtime::Error),
}

impl From<String> for Error {
    fn from(e: String) -> Self {
        Error::Other(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
