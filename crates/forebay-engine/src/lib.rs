//! forebay lanes: everything that feeds one GPU. A lane pulls the planner's items ahead of time,
//! reads their bytes through the forebay-io scheduler, decodes on its own CPU threads and GPU
//! stream, and hands out finished device batches that carry a ready event (no host sync).
//!
//! v0 has the image lane ([`image::ImageLane`]); the video lane follows the same shape.
pub mod augment_exec;
#[doc(hidden)]
pub mod decode;
mod exec_buf;
pub mod geometric_exec;
pub mod image;
pub mod kernel_exec;
pub mod offsets;
pub mod patch;
mod px_resize;
pub mod video;
pub mod video_clip;
pub mod video_color;
mod video_cpu;
pub(crate) mod video_pool;
mod video_source;

pub use exec_buf::quiesce;
pub use forebay_core::Buf;
pub use forebay_plan::Align;
pub use image::{
    CenterResize, CropMode, Extra, ExtraCodec, ImageBatch, ImageClips, ImageConfig, ImageLane,
    Interp, JpegDecode, Resize, Source,
};
pub use video::{
    AudioOut, Crops, Facts, FeatOut, Short, SourceKind, Spacing, VideoBatch, VideoConfig,
    VideoLane, VideoUnits,
};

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
