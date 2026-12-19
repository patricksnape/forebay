//! forebay's box engine: each sample is a box cut from a chunked array, and one engine serves every kind of box.
//!
//! - A [`store::ChunkStore`] says how an array is chunked and stored: where each chunk's bytes are, how they decode,
//!   and what an unstored chunk holds. Two stores exist: [`volumes`] (FBVI volumes written by
//!   `forebay.tools.ingest_volumes`: an image and a label array per row, FBZC chunks) and [`zarr`] (one Zarr v3 array
//!   indexed in place by `forebay.index.zarr`).
//! - A [`unit::BoxUnit`] says where each sample's box is: [`unit::BoxUnit::Boxes`] draws it in its row's volume (a
//!   centre by the label classes' odds), [`unit::BoxUnit::Grid`] takes the window its row names.
//! - The engine ([`engine`]) plans the steps as every rows-family engine does (a plan over the dataset's rows, or a
//!   window plan), reads each step's chunks once however many of its boxes overlap them, keeps decoded chunks for
//!   later steps in a pool, decodes and cuts the boxes on its worker threads into the batch's staging, and delivers
//!   host batches or device batches (decompressed on the GPU when the store's chunks allow it). It takes its groups
//!   from a feed and reports its failures to a join ([`forebay_source::Reports`]), so a box source joins the other
//!   sources of its unit.
#[doc(hidden)]
pub mod engine;
mod gpu;
pub mod model;
pub mod store;
pub mod unit;
pub mod volumes;
pub mod zarr;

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
