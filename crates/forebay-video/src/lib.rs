//! forebay's video format: the video lane ([`video`]: clips read through the forebay-io scheduler, decoded on NVDEC
//! or on libavcodec CPU workers and handed out as device batches with their audio), one clip's decode
//! ([`video_clip`]) and the colour conversion of decoded frames on the CPU ([`video_color`]).
pub mod video;
pub mod video_clip;
pub mod video_color;
mod video_cpu;
pub(crate) mod video_pool;
mod video_source;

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
