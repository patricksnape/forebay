//! forebay lanes: everything that feeds one GPU. A lane pulls the planner's items ahead of time,
//! reads their bytes through the forebay-io scheduler, decodes on its own CPU threads and GPU
//! stream, and hands out finished device batches that carry a ready event (no host sync).
//!
//! v0 has the image lane ([`image::ImageLane`]); video and tensor lanes follow the same shape.
pub mod audio;
pub mod augment_exec;
pub mod debug;
pub mod decoded_pool;
pub mod device;
mod exec_buf;
pub mod geometric_exec;
pub mod image;
pub mod kernel_exec;
pub mod pack;
pub mod patch;
pub mod rows;
pub mod tensor;
pub mod trace;
pub mod tuning;
pub mod video;
mod video_cpu;
pub use video_cpu::{decode_avif_planes_only, decode_avif_rgb};
pub(crate) mod video_pool;
mod video_source;
pub mod window_io;

pub use device::{BatchTensor, DType, Device, DeviceTensor, HostTensor, Imported, Memory, View};
pub use exec_buf::quiesce;
pub use forebay_core::Buf;
pub use forebay_plan::Align;
pub use image::{
    CenterResize, CropMode, Extra, ExtraCodec, ImageBatch, ImageClips, ImageConfig, ImageLane,
    Interp, JpegDecode, Resize, Source,
};
pub use tensor::{TensorBatch, TensorConfig, TensorLane, TensorSpec};
pub use tuning::Tuning;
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

/// First global step of epoch `e`: a window plan's own epoch start, else (classic plans: one
/// continuous stream, a step may straddle an epoch boundary) the first step whose first item is in
/// epoch `e`, i.e. ceil(first position of the epoch / global batch).
pub fn epoch_first_step(
    window: Option<&forebay_plan::WindowPlan>,
    classic_epoch_start: impl FnOnce(u32) -> u64,
    global_batch: u64,
    e: u32,
) -> u64 {
    match window {
        Some(wp) => wp.epoch_start(e),
        None => classic_epoch_start(e).div_ceil(global_batch.max(1)),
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
