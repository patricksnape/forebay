//! Transport trait and read scheduler for object stores: part splitting, coalescing, in-flight budget,
//! AIMD, hedging.
pub mod inflate;
pub mod plan_cache;
pub mod scheduler;
pub mod sim;
pub mod transport;

pub use inflate::InflateTransport;
pub use plan_cache::{
    FileStore, MemStore, NextUse, PlanCache, Store, View as PlanCacheView, object_hash,
};
pub use scheduler::{
    Cache, Chunk, Config, HedgeConfig, Read, Retry, Scheduler, StatsSnapshot, StreamOpts,
    WeakScheduler, coalesce, coalesce_disjoint,
};
pub use transport::{
    Cancel, ChunkSink, Error, ErrorKind, Failed, FileStats, FileTransport, Filled, GetResult,
    Sizes, StreamDone, StreamFailed, StreamResult, Transport, cancelled_error,
};
#[cfg(feature = "crt")]
pub use transport::{CrtStats, CrtTransport};
#[cfg(feature = "object-store")]
pub use transport::{ObjectStoreTransport, Remote, remote_store, retry_brief, s3_store};
