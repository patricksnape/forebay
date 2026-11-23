//! forebay lanes: everything that feeds one GPU. A lane pulls the planner's items ahead of time,
//! reads their bytes through the forebay-io scheduler, decodes on its own CPU threads and GPU
//! stream, and hands out finished device batches that carry a ready event (no host sync).
//!
//! v0 has the image lane ([`image::ImageLane`]); video and tensor lanes follow the same shape.
pub mod device;
pub mod image;
pub mod pack;
pub mod tensor;
pub mod video;

pub use device::{DType, DeviceTensor};
pub use image::{ImageBatch, ImageConfig, ImageLane, Resize, Source};
pub use tensor::{TensorBatch, TensorConfig, TensorLane, TensorSpec};
pub use video::{AudioOut, Spacing, VideoBatch, VideoConfig, VideoLane};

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
}

pub type Result<T> = std::result::Result<T, Error>;
