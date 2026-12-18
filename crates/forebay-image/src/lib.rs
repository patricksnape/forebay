//! forebay's image formats: the image lane ([`image`]: encoded images decoded, cropped and resized into device or
//! host batches), the patch lane ([`patch`]: 3D patches cut from volumes) and the `image_tiles` decoder
//! ([`decode`]: an image as tiles, on the CPU decoder extension point).
#[doc(hidden)]
pub mod decode;
pub mod image;
pub mod patch;
mod px_resize;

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
