//! forebay's image formats: the image lane ([`image`]: encoded images decoded, cropped and resized into device or
//! host batches) and the `chat_images` decoder ([`decode`]: a conversation's images as patches and resized whole, on the CPU
//! decoder extension point).
#[doc(hidden)]
pub mod decode;
pub mod image;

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

/// (a message: a pipeline stage's error, or a delivery thread's panic)
impl From<String> for Error {
    fn from(m: String) -> Self {
        Error::Other(m)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
