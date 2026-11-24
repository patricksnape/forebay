//! forebay lanes: everything that feeds one GPU. A lane pulls the planner's items ahead of time,
//! reads their bytes through the forebay-io scheduler, decodes on its own CPU threads and GPU
//! stream, and hands out finished device batches that carry a ready event (no host sync).
//!
//! v0 has the image lane ([`image::ImageLane`]); video and tensor lanes follow the same shape.
pub mod audio;
pub mod decoded_pool;
pub mod device;
pub mod image;
pub mod pack;
pub mod patch;
pub mod tensor;
pub mod trace;
pub mod video;
mod video_cpu;
mod video_source;
pub mod window_io;

pub use device::{DType, DeviceTensor};
pub use forebay_plan::Align;
pub use image::{
    CenterResize, CropMode, Extra, ExtraCodec, ImageBatch, ImageClips, ImageConfig, ImageLane,
    Resize, Source,
};
pub use tensor::{TensorBatch, TensorConfig, TensorLane, TensorSpec};
pub use video::{
    AudioOut, Crops, Facts, Short, SourceKind, Spacing, VideoBatch, VideoConfig, VideoLane,
    VideoUnits,
};

/// This lane's data-parallel slice: rank `rank` of `size` reads `local` consecutive items of every
/// global step (the planner's global batch is `local * size`; world-size invariant sharding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank {
    pub size: u64,
    pub rank: u64,
}

impl Default for Rank {
    fn default() -> Self {
        Rank { size: 1, rank: 0 }
    }
}

impl Rank {
    /// Planner position of the `q`th item of this rank's stream (`local` items per step).
    pub fn position(&self, local: u64, q: u64) -> u64 {
        (q / local) * local * self.size + self.rank * local + q % local
    }
}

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
