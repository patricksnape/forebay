//! Deterministic planner: what every data-parallel rank reads at every step, as a pure function of
//! (config, step, rank). See `plan` for the stream/sharding model, `items` for what an epoch is made
//! of (per sample, segments, weighted, tables), `shuffle` for the block + buffer shuffle, `sampler`
//! for clips and frames, `keys` for the Philox draws behind every random choice.
pub mod augment;
pub mod blend;
pub mod bucket;
pub mod budget;
pub mod cost;
pub mod feistel;
pub mod items;
pub mod kernel;
pub mod keys;
pub mod media;
pub mod mesh;
pub mod order;
pub mod packing;
pub mod philox;
pub mod plan;
pub mod prime;
mod recent;
pub mod sampler;
pub mod sets;
pub mod shuffle;
pub mod text;
pub mod tokens;
#[cfg(feature = "arrow")]
pub mod trace;
pub mod window;

pub use blend::{Blend, Spread};
pub use bucket::{BucketBatch, BucketCursor};
pub use budget::{BatchBudget, BudgetBatch};
pub use cost::{CostRule, Fill, Oversized, Quantity};
pub use items::{BySample, PerSample, Repeats, Segments, Table, Unit, Units, buckets_by_edges};
pub use keys::{Draws, ItemKeys, Op, draw_key};
pub use mesh::Mesh;
pub use order::{EpochSeq, Order};
pub use plan::{Config, GroupSpec, Item, Last, Plan};
pub use sampler::{Align, NeedKeyframes, Pick, Resolved, Sampler, Selection};
pub use shuffle::Shuffle;
pub use window::{EpochStats, Layout, Policy, Rule, Use, WindowBatch, WindowConfig, WindowPlan};
