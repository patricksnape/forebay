//! forebay's tensor formats: the tensor lane ([`tensor`]: precomputed tensors such as latents, embeddings and
//! features, read from blob columns into device or host batches) and the `npy` decoder ([`npy`]: one NumPy `.npy`
//! array per row, on the CPU decoder extension point).
pub mod npy;
pub mod tensor;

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
    /// The runtime services' error (reads, plans, the dataset's manifest, batch delivery).
    #[error(transparent)]
    Runtime(#[from] forebay_runtime::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
