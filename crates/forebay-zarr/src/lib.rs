//! forebay's chunked-array format: the window lane ([`zarr`]: fixed-size windows over a Zarr v3 store indexed by
//! `forebay.index.zarr`, cut from the decoded chunks they overlap).
#[doc(hidden)]
pub mod zarr;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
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
