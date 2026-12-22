//! The cache of remote reads (forebay_io::PlanCache) attached to a lane: its store and directory
//! from the tuning and the dataset's manifest version, the plan's next uses for its eviction, and
//! fetching ahead.
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use forebay_io::{
    FileStore, MemStore, NextUse, PlanCache, PlanCacheView, Read, Store, object_hash,
    plan_cache::Key,
};

use crate::dataset::Dataset;
use crate::{CacheStore, Tuning};

/// A lane's handle on a cache: its view (the clock: `advance`), and where and whether it fetches
/// ahead.
#[derive(Clone)]
pub struct LaneCache {
    view: Arc<PlanCacheView>,
    rt: tokio::runtime::Handle,
    prefetch: bool,
}

impl std::ops::Deref for LaneCache {
    type Target = PlanCacheView;
    fn deref(&self) -> &PlanCacheView {
        &self.view
    }
}

/// A lane's handle on the cache of the remote dataset `ds` (None: off, or a local dataset), returning hits in
/// `arena` and fetching ahead on `rt`. Each dataset and manifest version gets its own directory under the tuning's
/// (default `~/.cache/forebay/data`; older versions' directories are removed), or for `CacheStore::Ram` its own
/// cache in memory: the version is the one `ds` was opened at. The first lane to open a dataset version's cache in a
/// process chooses its store.
pub fn for_dataset(
    tuning: &Tuning,
    ds: &Dataset,
    arena: forebay_core::Arena,
    rt: &tokio::runtime::Handle,
) -> Option<LaneCache> {
    let cap = tuning.cache.filter(|&c| c > 0)?;
    let uri = ds.uri.as_str();
    if !uri.contains("://") || uri.starts_with("file://") {
        return None;
    }
    let uri = uri.trim_end_matches('/');
    let version = ds.version()?;
    let root = match &tuning.cache_dir {
        Some(d) => PathBuf::from(d),
        None => std::env::home_dir()
            .map(|h| h.join(".cache").join("forebay").join("data"))
            .unwrap_or_else(|| std::env::temp_dir().join("forebay-data")),
    };
    let base = root.join(format!("{:016x}", object_hash(uri)));
    let dir = base.join(version);
    let store = tuning.cache_store;
    // (a dataset written again: the entries of its older versions, and of an earlier write of this version
    // number, are never read again; a newer version's directory belongs to a reader opened later)
    if store != CacheStore::Ram
        && let Some(own) = version_number(version)
        && let Ok(rd) = std::fs::read_dir(&base)
    {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name != version && version_number(&name).is_some_and(|v| v <= own) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
    // (the key of a cache in memory: never a directory)
    let key = match store {
        CacheStore::Ram => dir.join("\0ram"),
        _ => dir.clone(),
    };
    let make = || -> std::io::Result<Arc<dyn Store>> {
        Ok(match store {
            CacheStore::Disk => Arc::new(FileStore::open(&dir)?),
            CacheStore::Ram => Arc::new(MemStore::default()),
            CacheStore::GpuDirect => Arc::new(GpuDirectStore::open(&dir)?),
        })
    };
    match PlanCache::shared(&key, cap, make) {
        Ok(c) => {
            forebay_core::info_once!(
                "remote reads are cached in {} ({store:?}, up to {} MB)",
                dir.display(),
                cap >> 20
            );
            if store == CacheStore::Ram {
                // (a cache in memory lives with the process: the next pipeline over the dataset finds
                // it, as a later run finds files)
                static KEPT: Mutex<Vec<Arc<PlanCache>>> = Mutex::new(Vec::new());
                let mut k = KEPT.lock().unwrap();
                if !k.iter().any(|x| Arc::ptr_eq(x, &c)) {
                    k.push(c.clone());
                }
            }
            Some(LaneCache {
                view: c.view(arena),
                rt: rt.clone(),
                prefetch: tuning.cache_prefetch != Some(false),
            })
        }
        Err(e) => {
            log::warn!(
                "the cache {} could not be opened, so reads go without it: {e}",
                dir.display()
            );
            None
        }
    }
}

/// The number of a manifest version's directory (`v00000003-penstock`: 3), None for other names.
fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?.get(..8)?;
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Files on local disk ([`FileStore`]) that are also read straight into device memory with cuFile
/// (GPUDirect Storage; where the platform has no direct path, cuFile's compatibility mode reads
/// through host memory). Without libcufile, entries are read as files.
struct GpuDirectStore {
    files: FileStore,
}

/// The process's cuFile driver (None: no libcufile, or it would not open). Opening it takes about
/// half a second, so it opens on the first read into device memory.
fn cufile() -> Option<&'static Arc<cudarc::cufile::Cufile>> {
    static DRIVER: OnceLock<Option<Arc<cudarc::cufile::Cufile>>> = OnceLock::new();
    DRIVER
        .get_or_init(|| {
            // SAFETY: loads the library or reports that it cannot.
            if !unsafe { cudarc::cufile::sys::is_culib_present() } {
                return None;
            }
            cudarc::cufile::Cufile::new()
                .map_err(|e| {
                    log::warn!(
                        "GPUDirect Storage is not available, so the cache is read as files: {e:?}"
                    )
                })
                .ok()
        })
        .as_ref()
}

impl GpuDirectStore {
    fn open(dir: &Path) -> std::io::Result<Self> {
        Ok(GpuDirectStore {
            files: FileStore::open(dir)?,
        })
    }
}

impl Store for GpuDirectStore {
    fn scan(&self) -> Vec<(Option<std::time::SystemTime>, Key)> {
        self.files.scan()
    }
    fn write(&self, k: Key, data: &[u8]) -> bool {
        self.files.write(k, data)
    }
    fn read(&self, k: Key, dst: &mut [u8]) -> bool {
        self.files.read(k, dst)
    }
    fn remove(&self, k: Key) {
        self.files.remove(k)
    }
    fn reads_device(&self) -> bool {
        cufile().is_some()
    }
    unsafe fn read_device(&self, k: Key, dst: u64) -> bool {
        let Some(driver) = cufile() else {
            return false;
        };
        let path = self.files.path(k);
        // O_DIRECT where the file system takes it (the direct path needs it), else a plain open.
        let mut direct = std::fs::OpenOptions::new();
        direct.read(true);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            direct.custom_flags(libc::O_DIRECT);
        }
        let Ok(file) = direct.open(&path).or_else(|_| std::fs::File::open(&path)) else {
            return false;
        };
        let Ok(h) = driver.register(file) else {
            return false;
        };
        // Whole 4 KiB units into a 4 KiB-aligned destination, as cuFile requires (its
        // compatibility path stages them through host buffers of that unit); the file ends at k.2.
        let len = k.2.next_multiple_of(forebay_io::plan_cache::DEVICE_ALIGN);
        // SAFETY: the caller's contract: `dst` is 4 KiB-aligned device memory of `len` bytes in
        // the current context, used by nothing else meanwhile.
        let n = unsafe {
            cudarc::cufile::result::read(h.cu(), dst as *mut std::ffi::c_void, len as usize, 0, 0)
        };
        matches!(n, Ok(n) if n as u64 == k.2)
    }
}

/// The reads at a rank-local stream position (or step).
pub type ReadsAt = Arc<dyn Fn(u64) -> Vec<Read> + Send + Sync>;

/// The reads of the positions (or steps) from the one given, in order: for plans whose steps are
/// made by a cursor (budget and bucket batches).
pub type ReadsFrom = Arc<dyn Fn(u64) -> Box<dyn Iterator<Item = Vec<Read>>> + Send + Sync>;

/// One block's reads: each read's positions, and each object's reads in byte order.
#[derive(Default)]
struct Block {
    uses: HashMap<(u64, u64, u64), Vec<u64>>,
    by_object: HashMap<u64, Vec<(u64, u64)>>,
    /// Every read in position order (for fetching ahead): (position, key).
    by_pos: Vec<(u64, (u64, u64, u64))>,
    names: HashMap<u64, Arc<str>>,
}

/// The reads of one block of positions: each position with its reads (positions with none may be
/// left out). For plans whose clock is sparse (window plans: an epoch per block).
pub type ReadsIn = Arc<dyn Fn(u64) -> Vec<(u64, Vec<Read>)> + Send + Sync>;

/// A lane's next uses from its plan: the reads of each position, indexed `block` positions at a
/// time (the current block and the next: a range read no sooner counts as not read again). The
/// lane's `advance` prepares the next block on a background thread.
pub struct PlanNextUse {
    of_block: ReadsIn,
    block: u64,
    blocks: Mutex<HashMap<u64, Arc<Block>>>,
    /// Blocks being built in the background.
    building: Mutex<Vec<u64>>,
    me: Weak<PlanNextUse>,
}

impl PlanNextUse {
    /// `at` gives a position's reads; `block` positions are indexed at once (about an epoch).
    pub fn new(at: ReadsAt, block: u64) -> Arc<Self> {
        Self::from_stream(
            Arc::new(move |q0| {
                let at = at.clone();
                Box::new((q0..).map(move |q| at(q)))
            }),
            block,
        )
    }

    /// As [`PlanNextUse::new`], from the reads of the positions from a given one, in order.
    pub fn from_stream(from: ReadsFrom, block: u64) -> Arc<Self> {
        let block = block.max(1024);
        Self::by_block(
            Arc::new(move |b| (b * block..(b + 1) * block).zip(from(b * block)).collect()),
            block,
        )
    }

    /// From each block's reads (`of_block(b)`: the positions `b * block..(b + 1) * block`).
    pub fn by_block(of_block: ReadsIn, block: u64) -> Arc<Self> {
        Arc::new_cyclic(|me| PlanNextUse {
            of_block,
            block: block.max(1),
            blocks: Mutex::new(HashMap::new()),
            building: Mutex::new(Vec::new()),
            me: me.clone(),
        })
    }

    fn build(&self, b: u64) -> Block {
        let mut blk = Block::default();
        for (q, reads) in (self.of_block)(b) {
            for rd in reads {
                let h = object_hash(&rd.object);
                let k = (h, rd.range.start, rd.range.end - rd.range.start);
                let v = blk.uses.entry(k).or_default();
                if v.is_empty() {
                    blk.by_object.entry(h).or_default().push((k.1, k.2));
                }
                v.push(q);
                blk.by_pos.push((q, k));
                blk.names.entry(h).or_insert(rd.object);
            }
        }
        for v in blk.by_object.values_mut() {
            v.sort_unstable();
        }
        for v in blk.uses.values_mut() {
            v.sort_unstable();
        }
        blk.by_pos.sort_unstable();
        blk
    }

    fn index(&self, b: u64) -> Arc<Block> {
        if let Some(u) = self.blocks.lock().unwrap().get(&b) {
            return u.clone();
        }
        let blk = Arc::new(self.build(b));
        let mut bl = self.blocks.lock().unwrap();
        bl.retain(|&k, _| k + 1 >= b); // (the block before stays for reads still in flight)
        bl.entry(b).or_insert(blk).clone()
    }
}

/// The reads a lane's plan makes ahead, for fetching them into the cache early.
pub trait Ahead: Send + Sync + 'static {
    /// The reads at the first `positions` positions in `from..to` that have reads, in position
    /// order.
    fn ahead(&self, from: u64, to: u64, positions: usize) -> Vec<(u64, Read)>;
}

impl Ahead for PlanNextUse {
    fn ahead(&self, from: u64, to: u64, positions: usize) -> Vec<(u64, Read)> {
        let mut out: Vec<(u64, Read)> = Vec::new();
        let mut seen = 0;
        let mut b = from / self.block;
        while b.saturating_mul(self.block) < to {
            let ix = self.index(b);
            let i = ix.by_pos.partition_point(|&(q, _)| q < from);
            for &(q, k) in ix.by_pos[i..].iter().take_while(|&&(q, _)| q < to) {
                if out.last().is_none_or(|x| x.0 != q) {
                    if seen == positions {
                        return out;
                    }
                    seen += 1;
                }
                out.push((q, Read::new(ix.names[&k.0].clone(), k.1..k.1 + k.2)));
            }
            b += 1;
        }
        out
    }
}

impl NextUse for PlanNextUse {
    fn next_use(&self, object: u64, start: u64, len: u64, now: u64) -> u64 {
        let b = now / self.block;
        for blk in [b, b + 1] {
            if let Some(v) = self.index(blk).uses.get(&(object, start, len)) {
                let i = v.partition_point(|&q| q <= now);
                if let Some(&q) = v.get(i) {
                    return q;
                }
            }
        }
        u64::MAX
    }

    fn within(&self, object: u64, span: Range<u64>, now: u64) -> Vec<(u64, u64)> {
        let b = now / self.block;
        let mut out = Vec::new();
        for blk in [b, b + 1] {
            let ix = self.index(blk);
            let Some(v) = ix.by_object.get(&object) else {
                continue;
            };
            let i = v.partition_point(|&(a, _)| a < span.start);
            for &(a, n) in v[i..].iter().take_while(|&&(a, _)| a < span.end) {
                if a + n <= span.end && ix.uses[&(object, a, n)].iter().any(|&q| q > now) {
                    out.push((a, n));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn prepare(&self, now: u64) {
        let b = now / self.block;
        self.index(b);
        let next = b + 1;
        if self.blocks.lock().unwrap().contains_key(&next) {
            return;
        }
        {
            let mut bd = self.building.lock().unwrap();
            if bd.contains(&next) {
                return;
            }
            bd.push(next);
        }
        let me = self.me.clone();
        let _ = std::thread::Builder::new()
            .name("forebay-cache-plan".into())
            .spawn(move || {
                if let Some(p) = me.upgrade() {
                    p.index(next);
                    p.building.lock().unwrap().retain(|&x| x != next);
                }
            });
    }
}

/// Positions fetched ahead per round, at most.
const AHEAD_STEP: usize = 256;

/// Attach `disk` to the lane's scheduler `sched`, evicting by `plan`, and (unless the tuning turns it
/// off) fetch ahead: see [`prefetch`].
pub fn attach<P: NextUse + Ahead>(
    sched: &forebay_io::Scheduler,
    disk: &LaneCache,
    plan: Arc<P>,
    lead: u64,
    horizon: u64,
) {
    sched.set_cache(disk.view.clone());
    disk.view.set_next_use(plan.clone());
    if disk.prefetch {
        prefetch(&disk.rt, sched, &disk.view, plan, lead, horizon);
    }
}

/// Fetch what the plan reads from `lead` positions past the lane's to `horizon` past it into the
/// disk cache, while the scheduler has no read of the lane's waiting and uses under half its limit:
/// the store's idle time becomes later hits. Only reads the cache would keep are fetched (a full cache of reads needed sooner
/// fetches nothing), a round at a time, at most an eighth of the scheduler's arena at once. Runs on
/// `rt` until the lane drops its scheduler.
pub fn prefetch(
    rt: &tokio::runtime::Handle,
    sched: &forebay_io::Scheduler,
    disk: &Arc<PlanCacheView>,
    plan: Arc<dyn Ahead>,
    lead: u64,
    horizon: u64,
) {
    let (ws, wd) = (sched.downgrade(), Arc::downgrade(disk));
    let budget = (sched.arena().capacity() as u64 / 8).max(1);
    rt.spawn(async move {
        let idle = || tokio::time::sleep(std::time::Duration::from_millis(20));
        let mut cur = 0u64;
        loop {
            let (Some(s), Some(d)) = (ws.upgrade(), wd.upgrade()) else {
                return;
            };
            let now = d.now();
            cur = cur.max(now + lead);
            let end = now + horizon;
            let st = s.stats();
            if cur >= end || st.queued > 0 || st.inflight as f64 >= st.limit / 2.0 {
                drop((s, d));
                idle().await;
                continue;
            }
            let p = plan.clone();
            let round = tokio::task::spawn_blocking(move || p.ahead(cur, end, AHEAD_STEP)).await;
            let Ok(reads) = round else {
                return;
            };
            // The round covers up to its last position (all of `end` when the plan has fewer
            // positions with reads left before it).
            let distinct = 1 + reads.windows(2).filter(|w| w[0].0 != w[1].0).count();
            let to = match reads.last() {
                Some(&(q, _)) if distinct == AHEAD_STEP => q + 1,
                _ => end,
            };
            // This round: the reads the cache would keep, up to the byte budget (the round
            // ends before the position that would pass it).
            let (mut want, mut bytes) = (Vec::new(), 0u64);
            let mut next = to;
            for (q, r) in reads {
                let n = r.range.end - r.range.start;
                if !d.wants(&r.object, r.range.clone()) {
                    continue;
                }
                if bytes > 0 && bytes + n > budget {
                    next = q;
                    break;
                }
                bytes += n;
                want.push(r);
            }
            cur = next.max(cur + 1);
            if want.is_empty() {
                continue;
            }
            drop(d);
            // (offered to the cache as they arrive; the bytes are not kept here)
            drop(s.read_many(want).await);
        }
    });
}

/// The `chunk`-byte pieces of `span` (aligned to its start; the last may be shorter) that cover
/// `r`, a range inside it.
pub fn chunk_cover(span: Range<u64>, r: Range<u64>, chunk: u64) -> Vec<Range<u64>> {
    let chunk = chunk.max(1);
    let first = (r.start.max(span.start) - span.start) / chunk;
    let last = (r.end.min(span.end).saturating_sub(span.start)).div_ceil(chunk);
    (first..last)
        .map(|k| span.start + k * chunk..(span.start + (k + 1) * chunk).min(span.end))
        .collect()
}

/// Next uses of the chunks of larger planned reads (see [`chunk_cover`]): a chunk counts as read
/// whenever the planned read that holds it is. For video, whose clips' byte ranges are known only
/// once a video is indexed: the plan names each clip's whole video, and clips are read as chunks.
pub struct Chunked {
    inner: Arc<PlanNextUse>,
    /// Each object's planned spans, `(start, len)` by start.
    spans: HashMap<u64, Vec<(u64, u64)>>,
    chunk: u64,
}

impl Chunked {
    /// `spans`: every read `inner` plans (disjoint within an object).
    pub fn new(
        inner: Arc<PlanNextUse>,
        spans: impl IntoIterator<Item = Read>,
        chunk: u64,
    ) -> Arc<Self> {
        let mut by: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
        for r in spans {
            by.entry(object_hash(&r.object))
                .or_default()
                .push((r.range.start, r.range.end - r.range.start));
        }
        for v in by.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        Arc::new(Chunked {
            inner,
            spans: by,
            chunk: chunk.max(1),
        })
    }

    /// The planned span holding `object[start..start + len]`.
    fn span_of(&self, object: u64, start: u64, len: u64) -> Option<(u64, u64)> {
        let v = self.spans.get(&object)?;
        let &(a, n) = v.get(v.partition_point(|&(a, _)| a <= start).checked_sub(1)?)?;
        (start + len <= a + n).then_some((a, n))
    }
}

impl Ahead for Chunked {
    fn ahead(&self, from: u64, to: u64, positions: usize) -> Vec<(u64, Read)> {
        self.inner
            .ahead(from, to, positions)
            .into_iter()
            .flat_map(|(q, r)| {
                chunk_cover(r.range.clone(), r.range.clone(), self.chunk)
                    .into_iter()
                    .map(move |c| (q, Read::new(r.object.clone(), c)))
            })
            .collect()
    }
}

impl NextUse for Chunked {
    fn next_use(&self, object: u64, start: u64, len: u64, now: u64) -> u64 {
        match self.span_of(object, start, len) {
            Some((a, n)) => self.inner.next_use(object, a, n, now),
            None => u64::MAX,
        }
    }

    fn within(&self, object: u64, span: Range<u64>, now: u64) -> Vec<(u64, u64)> {
        let Some(v) = self.spans.get(&object) else {
            return Vec::new();
        };
        let i = v.partition_point(|&(a, n)| a + n <= span.start);
        let mut out = Vec::new();
        for &(a, n) in v[i..].iter().take_while(|&&(a, _)| a < span.end) {
            if self.inner.next_use(object, a, n, now) == u64::MAX {
                continue;
            }
            for c in chunk_cover(a..a + n, span.clone(), self.chunk) {
                if c.start >= span.start && c.end <= span.end {
                    out.push((c.start, c.end - c.start));
                }
            }
        }
        out
    }

    fn prepare(&self, now: u64) {
        self.inner.prepare(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every range is read again at position 1.
    struct ReadAgain;
    impl NextUse for ReadAgain {
        fn next_use(&self, _object: u64, _start: u64, _len: u64, _now: u64) -> u64 {
            1
        }
    }

    #[test]
    fn two_versions_of_a_dataset_open_at_once_keep_their_own_caches() {
        // Two readers of one remote dataset at different manifest versions (a pipeline built while a new version
        // is published, or two built at once), interleaved: both open before either attaches its cache, and the
        // older version's reader attaches last.
        let root = std::env::temp_dir().join(format!("fb-versions-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (v1, v2) = (
            root.join("manifests").join("v00000001-penstock"),
            root.join("manifests").join("v00000002-penstock"),
        );
        std::fs::create_dir_all(&v1).unwrap();
        std::fs::create_dir_all(&v2).unwrap();
        // (never contacted: the test reads and writes the cache alone)
        let uri = "http://127.0.0.1:9/fb-versions";
        let rt = tokio::runtime::Runtime::new().unwrap();
        let ds1 = Dataset::open(uri, None, "us-east-1", Some(&v1), &rt).unwrap();
        let ds2 = Dataset::open(uri, None, "us-east-1", Some(&v2), &rt).unwrap();
        assert_eq!((&ds1.manifest, &ds2.manifest), (&v1, &v2));
        assert_eq!(
            (ds1.version(), ds2.version()),
            (Some("v00000001-penstock"), Some("v00000002-penstock"))
        );
        let tuning = Tuning {
            cache: Some(1 << 20),
            cache_dir: Some(root.join("cache").to_string_lossy().into_owned()),
            ..Default::default()
        };
        let open = |ds: &Dataset| {
            let c =
                for_dataset(&tuning, ds, forebay_core::Arena::heap(1 << 20), rt.handle()).unwrap();
            c.set_next_use(Arc::new(ReadAgain));
            c
        };
        // The same object range holds different bytes in each version: each reader gets its own.
        use forebay_io::Cache;
        let object = "data/part-00000.arrow";
        let got = |c: &LaneCache| {
            let t = std::time::Instant::now();
            loop {
                if let Some(buf) = c.get(object, 0..4) {
                    return buf.to_vec();
                }
                assert!(t.elapsed().as_secs() < 10, "entry never read back");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        let b = open(&ds2);
        b.put(object, 0, b"two2");
        assert_eq!(got(&b), b"two2");
        let a = open(&ds1);
        assert!(
            !Arc::ptr_eq(a.cache(), b.cache()),
            "the two versions share one cache"
        );
        a.put(object, 0, b"one1");
        assert_eq!(got(&a), b"one1");
        // (the older version's reader left the newer version's entries in place)
        assert_eq!(got(&b), b"two2");
        drop((a, b));
        rt.shutdown_timeout(std::time::Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_dataset_written_again_at_one_version_drops_the_earlier_writes_entries() {
        // Two writes of one version number: the mirrors differ by the manifest's hash. Opening the later one
        // removes the earlier one's cache directory, which no reader of the dataset reads again.
        let root = std::env::temp_dir().join(format!("fb-rewrite-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (w1, w2) = (
            root.join("manifests")
                .join("v00000001-00000000000000aa-penstock"),
            root.join("manifests")
                .join("v00000001-00000000000000bb-penstock"),
        );
        std::fs::create_dir_all(&w1).unwrap();
        std::fs::create_dir_all(&w2).unwrap();
        let uri = "http://127.0.0.1:9/fb-rewrite";
        let rt = tokio::runtime::Runtime::new().unwrap();
        let tuning = Tuning {
            cache: Some(1 << 20),
            cache_dir: Some(root.join("cache").to_string_lossy().into_owned()),
            ..Default::default()
        };
        let base = root
            .join("cache")
            .join(format!("{:016x}", object_hash(uri)));
        let ds1 = Dataset::open(uri, None, "us-east-1", Some(&w1), &rt).unwrap();
        let a = for_dataset(
            &tuning,
            &ds1,
            forebay_core::Arena::heap(1 << 20),
            rt.handle(),
        );
        assert!(a.is_some());
        drop(a);
        assert!(base.join("v00000001-00000000000000aa-penstock").is_dir());
        let ds2 = Dataset::open(uri, None, "us-east-1", Some(&w2), &rt).unwrap();
        let b = for_dataset(
            &tuning,
            &ds2,
            forebay_core::Arena::heap(1 << 20),
            rt.handle(),
        );
        assert!(b.is_some());
        assert!(!base.join("v00000001-00000000000000aa-penstock").exists());
        assert!(base.join("v00000001-00000000000000bb-penstock").is_dir());
        drop(b);
        rt.shutdown_timeout(std::time::Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn version_directories_are_numbered() {
        assert_eq!(version_number("v00000003-penstock"), Some(3));
        assert_eq!(version_number("v00000012"), Some(12));
        assert_eq!(version_number("_forebay"), None);
        assert_eq!(version_number("v0000003-penstock"), None);
    }

    #[test]
    fn chunks_cover_a_range_aligned_to_the_span() {
        assert_eq!(
            chunk_cover(100..350, 120..230, 100),
            vec![100..200, 200..300]
        );
        assert_eq!(chunk_cover(100..350, 300..350, 100), vec![300..350]);
        assert_eq!(
            chunk_cover(100..350, 100..100, 100),
            Vec::<Range<u64>>::new()
        );
    }

    #[test]
    fn prefetch_fills_the_cache_ahead_and_the_lane_then_hits() {
        use forebay_io::sim::{SimConfig, SimStore};
        let dir = std::env::temp_dir().join(format!("fb-prefetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rt = tokio::runtime::Runtime::new().unwrap();
        let store = Arc::new(SimStore::new(SimConfig {
            rtt: std::time::Duration::from_millis(1),
            ..Default::default()
        }));
        let sched = forebay_io::Scheduler::new(
            store.clone(),
            forebay_core::Arena::heap(8 << 20),
            forebay_io::Config::default(),
        );
        // Position q reads 4 KiB at 64 KiB * q, every epoch of 100 positions.
        let read = |q: u64| Read::new(Arc::from("o"), (q % 100) << 16..((q % 100) << 16) + 4096);
        let at: ReadsAt = Arc::new(move |q| vec![read(q)]);
        let cache = PlanCache::open(&dir, 1 << 20).unwrap();
        let disk = LaneCache {
            view: cache.view(sched.arena().clone()),
            rt: rt.handle().clone(),
            prefetch: true,
        };
        attach(&sched, &disk, PlanNextUse::new(at, 100), 10, 100);
        // The lane stays at 0: positions 10..100 are fetched ahead and written.
        let t = std::time::Instant::now();
        while cache.counters().2 < 90 * 4096 && t.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(cache.counters().2, 90 * 4096);
        let fetched = store
            .counters
            .requests
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(fetched > 0);
        // The lane's own reads of them are hits.
        let got = rt.block_on(sched.read_many((10..100).map(read).collect()));
        assert!(got.iter().all(|b| b.is_ok()));
        assert_eq!(cache.counters().0, 90);
        assert_eq!(
            store
                .counters
                .requests
                .load(std::sync::atomic::Ordering::Relaxed),
            fetched
        );
        drop((sched, disk));
        rt.shutdown_timeout(std::time::Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_chunk_is_used_when_its_span_is() {
        let at: ReadsAt = Arc::new(|q| match q {
            3 | 9 => vec![Read::new(Arc::from("a"), 1000..5000)],
            5 => vec![Read::new(Arc::from("b"), 0..100)],
            _ => Vec::new(),
        });
        let spans = [
            Read::new(Arc::from("a"), 1000..5000),
            Read::new(Arc::from("b"), 0..100),
        ];
        let c = Chunked::new(PlanNextUse::new(at, 16), spans, 1024);
        let a = object_hash("a");
        assert_eq!(c.next_use(a, 2024, 1024, 0), 3);
        assert_eq!(c.next_use(a, 2024, 1024, 3), 9);
        assert_eq!(c.next_use(a, 2024, 1024, 9), u64::MAX);
        // (not inside a planned span)
        assert_eq!(c.next_use(a, 4500, 1024, 0), u64::MAX);
        // A merged read's whole chunks inside it, of spans read again.
        assert_eq!(c.within(a, 1500..4100, 0), vec![(2024, 1024), (3048, 1024)]);
        assert!(c.within(a, 1500..4100, 9).is_empty());
    }
}
