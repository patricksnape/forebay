//! forebay lanes: everything that feeds one GPU. A lane pulls the planner's items ahead of time,
//! reads their bytes through the forebay-io scheduler, decodes on its own CPU threads and GPU
//! stream, and hands out finished device batches that carry a ready event (no host sync).
//!
//! v0 has the image lane ([`image::ImageLane`]); video and tensor lanes follow the same shape.
pub mod audio;
pub mod augment_exec;
pub mod debug;
#[doc(hidden)]
pub mod decode;
pub mod decoded_pool;
pub mod device;
mod exec_buf;
pub mod footprint;
pub mod geometric_exec;
#[doc(hidden)]
pub mod group;
pub mod image;
#[doc(hidden)]
pub mod join;
pub mod kernel_exec;
pub mod offsets;
pub mod pack;
pub mod patch;
pub mod plan_cache;
mod px_resize;
pub mod rows;
pub mod tensor;
pub mod tokens;
pub mod trace;
pub mod tuning;
pub mod video;
mod video_cpu;
#[doc(hidden)]
pub mod zarr;
pub use video_cpu::{decode_avif_planes_only, decode_avif_rgb};
pub(crate) mod video_pool;
mod video_source;
pub mod window_io;

pub use device::gather_fields;
pub use device::{
    BatchTensor, DType, Device, DeviceTensor, FieldColumn, FieldList, HostTensor, Imported, Memory,
    View,
};
pub use exec_buf::quiesce;
pub use forebay_core::Buf;
pub use forebay_plan::Align;
pub use image::{
    CenterResize, CropMode, Extra, ExtraCodec, ImageBatch, ImageClips, ImageConfig, ImageLane,
    Interp, JpegDecode, Resize, Source,
};
pub use tensor::{PreparedTensor, TensorBatch, TensorCodec, TensorConfig, TensorLane, TensorSpec};
pub use tuning::{CacheStore, Tuning};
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

/// First global step of epoch `e`: a window plan's own epoch start, else the classic plan's
/// ([`forebay_plan::Plan::epoch_first_step`]: with `Last::Wrap` one continuous stream, a step may
/// straddle an epoch boundary and belongs to the epoch of its first item).
pub fn epoch_first_step(
    window: Option<&forebay_plan::WindowPlan>,
    classic_first_step: impl FnOnce(u32) -> u64,
    e: u32,
) -> u64 {
    match window {
        Some(wp) => wp.epoch_start(e),
        None => classic_first_step(e),
    }
}

/// Step `s` was delivered: a window plan frees the batches before it ([`forebay_plan::WindowPlan::
/// release_before`]), so a long epoch keeps only the steps between delivery and read-ahead.
pub fn release_delivered(window: Option<&forebay_plan::WindowPlan>, s: u64) {
    if let Some(wp) = window {
        wp.release_before(s);
    }
}

/// This rank's real items in step `s` (all of its local batch but in a `Last::Partial` epoch's
/// last step, whose padding the consumer trims).
pub fn valid_items(
    window: Option<&forebay_plan::WindowPlan>,
    classic_valid: impl FnOnce(u64, u64, u64) -> u64,
    rank: Rank,
    s: u64,
) -> u64 {
    match window {
        Some(wp) => wp.valid(s, rank.size, rank.rank),
        None => classic_valid(s, rank.size, rank.rank),
    }
}

/// The epoch of each stream position (a batch's `positions`): a window plan's step epoch, else the
/// classic plan's ([`forebay_plan::Plan::epoch_of`]).
pub fn epochs_of(
    window: Option<&forebay_plan::WindowPlan>,
    classic_epoch_of: impl Fn(u64) -> u32,
    global_batch: u64,
    positions: &[u64],
) -> Vec<u32> {
    match window {
        Some(wp) => positions
            .iter()
            .map(|&p| wp.locate(p / global_batch.max(1)).0)
            .collect(),
        None => positions.iter().map(|&p| classic_epoch_of(p)).collect(),
    }
}

/// A lane's plan and window plan, kept to report each batch's epochs and real items (the batch carries them, so
/// the consumer asks no planner of its own).
pub(crate) struct BatchEpochs<U: forebay_plan::Units> {
    pub plan: std::sync::Arc<forebay_plan::Plan<U>>,
    pub window: Option<std::sync::Arc<forebay_plan::WindowPlan>>,
    /// Items per step over every rank.
    pub global_batch: u64,
    pub rank: Rank,
}

impl<U: forebay_plan::Units> BatchEpochs<U> {
    /// The epoch of each stream position.
    pub fn epochs(&self, positions: &[u64]) -> Vec<u32> {
        epochs_of(
            self.window.as_deref(),
            |p| self.plan.epoch_of(p),
            self.global_batch,
            positions,
        )
    }

    /// Step `s` was delivered (see [`release_delivered`]).
    pub fn delivered(&self, s: u64) {
        release_delivered(self.window.as_deref(), s);
    }

    /// This rank's real items in step `s`.
    pub fn valid(&self, s: u64) -> u64 {
        valid_items(
            self.window.as_deref(),
            |s, d, r| self.plan.valid(s, d, r),
            self.rank,
            s,
        )
    }
}

/// The plan positions of dataset row `row` in each of `epochs`: the uses of every unit of the row
/// (the units whose sample it is), in order, as (epoch, position). The inverse of the plan's
/// position -> item, O(1) per use. None: the plan is not a function of the position (an explicit
/// order); callers with their own batch making (window plans, buckets, budgets) do not ask.
pub fn row_positions<U: forebay_plan::Units>(
    plan: &forebay_plan::Plan<U>,
    row: u64,
    epochs: &[u32],
) -> Option<Vec<(u32, u64)>> {
    let units = plan.units();
    let of_row: Vec<u64> = (0..units.len())
        .filter(|&u| units.unit(u).sample == row)
        .collect();
    let mut out = Vec::new();
    for &e in epochs {
        let mut ps = Vec::new();
        for &u in &of_row {
            ps.extend(plan.positions_of(u, e)?);
        }
        ps.sort_unstable();
        out.extend(ps.into_iter().map(|p| (e, p)));
    }
    Some(out)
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
    /// The source interface's error; a lost step reads as a read error.
    #[error("{}{}", if matches!(.0, forebay_source::Error::Lost { .. }) { "read: " } else { "" }, .0)]
    Source(#[from] forebay_source::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
