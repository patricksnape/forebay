//! Transport trait and read scheduler for object stores: part splitting, coalescing, in-flight budget,
//! AIMD, hedging.
pub mod scheduler;
pub mod sim;
pub mod transport;

pub use scheduler::{
    Cache, Chunk, Config, HedgeConfig, Read, Scheduler, StatsSnapshot, StreamOpts,
};
#[cfg(feature = "crt")]
pub use transport::{CrtStats, CrtTransport};
pub use transport::{
    Error, ErrorKind, Failed, FileStats, FileTransport, Filled, GetResult, Transport,
};
#[cfg(feature = "object-store")]
pub use transport::{ObjectStoreTransport, s3_store};
