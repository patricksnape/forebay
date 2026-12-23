//! Runtime IO tuning shared by every lane. The right values depend on the machine (cores, L3 size,
//! DRAM and PCIe bandwidth, NIC, store latency), so they are settings, never compiled in: `None`
//! keeps the lane's default; `forebay.tune(pipe)` measures a machine's best on a real pipeline and
//! `Pipeline.explain()` shows what is in effect.

/// IO knobs (None: the lane's default).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tuning {
    /// Worker threads of the lane's IO runtime (page-cache copies and transfers run on them).
    pub io_threads: Option<usize>,
    /// Reads larger than this are split into parallel parts.
    pub part_size: Option<usize>,
    /// Streaming chunk size (tensor lane).
    pub chunk: Option<usize>,
    /// Bytes staged in flight for local files (small: staged chunks stay in L3) and remote stores
    /// (latency x bandwidth); tensor lane.
    pub local_staged: Option<usize>,
    pub remote_staged: Option<usize>,
    /// Chunks in flight per streamed read, local / remote (tensor lane).
    pub local_window: Option<usize>,
    pub remote_window: Option<usize>,
    /// Tensor lane on a GPU: the pinned memory (bytes) its compressed items decoded on the CPU go into, for their
    /// upload (default 256 MiB; past it an item decodes into pageable memory and is copied once more).
    pub tensor_pinned: Option<usize>,
    /// Tensor lane on a GPU: device memory (bytes) for every row of its raw columns, used when they all fit.
    pub gpu_pool: Option<usize>,
    /// Poll single-part reads once on the caller's task first (sequential readers).
    pub inline_first: Option<bool>,
    /// Cap on bytes requested but not yet received.
    pub max_inflight_bytes: Option<usize>,
    /// Merge reads of one object at most this many bytes apart into one request, for every lane
    /// (default: the transport's, `forebay_io::Transport::coalesce_gap`).
    pub coalesce_gap: Option<u64>,
    /// How reads that fail are sent again.
    pub retry: forebay_io::Retry,
    /// Image lane: pinned staging regions (batches between IO and upload at once; default 6).
    pub staging_buffers: Option<usize>,
    /// Image lane: decode jobs a decode thread takes per pull from the shared queue (default 1). Each
    /// pull takes the queue's lock once; larger chunks cut that contention at high thread counts at
    /// the cost of a few items of tail per batch.
    pub decode_chunk: Option<usize>,
    /// Image lane, JpegDecode::Hardware: images per batched nvJPEG call (default 64; short chunks are
    /// padded to it) and batched workers (default 4).
    pub hw_jpeg_batch: Option<usize>,
    pub hw_jpeg_workers: Option<usize>,
    /// Image lane, JpegDecode::Gpu: images above this many pixels run the Huffman decode on the GPU (default
    /// 1,000,000); smaller ones decode it on the decode thread.
    pub gpu_huffman_px: Option<u64>,
    /// Every lane's read arena (bytes; default: the lane's own: image and audio item reads 2 x the
    /// bytes of the batches in flight, 32 MiB to 256 MiB; otherwise the lane's `arena_bytes`, and for
    /// window plans at least the window reader's).
    pub read_arena: Option<usize>,
    /// Video lane (hybrid): nice value of the CPU decode workers relative to the NVDEC sessions
    /// (default 5): sessions need a little CPU (parsing, feeding) to keep the decoder busy, and
    /// lose it to a full set of CPU decoders otherwise. 0 = same priority.
    pub cpu_decode_nice: Option<i32>,
    /// Video lane (hybrid): device memory (MiB) for the extra output batches CPU workers decode
    /// ahead into (default 1024; whole-video 222^2 batches: ~1.2 GB of a hybrid lane's ~2 GB).
    pub hybrid_extra_mb: Option<usize>,
    /// Cache of a remote dataset's reads, bytes (None / 0: off), where it keeps them, and its
    /// directory for the stores on disk (default `~/.cache/forebay/data`).
    pub cache: Option<u64>,
    pub cache_store: CacheStore,
    pub cache_dir: Option<String>,
    /// Fetch the plan's coming reads into the cache while the lane's own reads leave the store
    /// idle (default on with a cache).
    pub cache_prefetch: Option<bool>,
}

/// Where the cache of a remote dataset's reads keeps them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CacheStore {
    /// Files on local disk, found again by later runs.
    #[default]
    Disk,
    /// Host memory of the process, for this run only.
    Ram,
    /// Files on local disk, which the tensor lane reads straight into the batch on the GPU with
    /// GPUDirect Storage (cuFile; through host memory where the platform has no direct path).
    /// Other lanes read them as `Disk`.
    GpuDirect,
}

impl std::str::FromStr for CacheStore {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "disk" => Ok(CacheStore::Disk),
            "ram" => Ok(CacheStore::Ram),
            "gpu-direct" => Ok(CacheStore::GpuDirect),
            _ => Err(format!("cache store {s:?}: disk, ram or gpu-direct")),
        }
    }
}

impl Tuning {
    /// The lane's IO runtime: `io_threads` workers, else `default_threads`.
    pub fn runtime(&self, default_threads: usize) -> std::io::Result<tokio::runtime::Runtime> {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(self.io_threads.unwrap_or(default_threads).max(1))
            .enable_all()
            .build()
    }

    /// The coalescing gap of a lane's reads through `transport`: `coalesce_gap`, else the
    /// transport's (what the lane's scheduler uses; for plans that count merged reads).
    pub fn gap(&self, transport: &dyn forebay_io::Transport) -> u64 {
        self.io(forebay_io::Config::default()).gap(transport)
    }

    /// `c` with the scheduler knobs set here applied.
    pub fn io(&self, mut c: forebay_io::Config) -> forebay_io::Config {
        if let Some(v) = self.part_size {
            c.part_size = v.max(forebay_core::GRANULE);
        }
        if let Some(v) = self.inline_first {
            c.inline_first = v;
        }
        if let Some(v) = self.max_inflight_bytes {
            c.max_inflight_bytes = v;
        }
        if let Some(v) = self.coalesce_gap {
            c.coalesce_gap = Some(v);
        }
        c.retry = self.retry.clone();
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gap_is_the_transports_unless_tuned() {
        let file = forebay_io::FileTransport::new("/");
        assert_eq!(Tuning::default().gap(&file), 16 << 10);
        assert_eq!(
            Tuning::default()
                .io(forebay_io::Config::default())
                .coalesce_gap,
            None
        );
        let t = Tuning {
            coalesce_gap: Some(0),
            ..Default::default()
        };
        assert_eq!(t.gap(&file), 0);
        assert_eq!(t.io(forebay_io::Config::default()).coalesce_gap, Some(0));
    }
}
