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
#[doc(hidden)]
pub mod zarr;
pub use video_cpu::{decode_avif_planes_only, decode_avif_rgb};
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

/// The two columns that hold blob column `column`'s per-row `(width, height)`: `<column>_width` and
/// `<column>_height` when the dataset has both, else `width` and `height` when it has both (the names a dataset
/// with one sized column uses), else `None`. `has` says whether the dataset has a column.
pub fn size_columns(column: &str, has: impl Fn(&str) -> bool) -> Option<(String, String)> {
    let own = (format!("{column}_width"), format!("{column}_height"));
    if has(&own.0) && has(&own.1) {
        return Some(own);
    }
    (has("width") && has("height")).then(|| ("width".to_string(), "height".to_string()))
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
    /// The source interface's error; a lost step reads as a read error.
    #[error("{}{}", if matches!(.0, forebay_source::Error::Lost { .. }) { "read: " } else { "" }, .0)]
    Source(#[from] forebay_source::Error),
    /// The runtime services' error (reads, plans, the dataset's manifest).
    #[error(transparent)]
    Runtime(#[from] forebay_runtime::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
