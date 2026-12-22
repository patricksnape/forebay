//! A local cache of remote reads, evicted by next use.
//!
//! The scheduler looks each request up before coalescing and offers each fetched request after
//! (`Cache`), so an entry is one row's read, `object[start..start + len]`, whatever it was merged
//! with. Entries are written by one background thread into a [`Store`]: files named by the object's
//! hash and the range ([`FileStore`], found again by a later run), or host memory ([`MemStore`]).
//! A store may also read an entry straight into device memory ([`View::read_device`]). The
//! directory names the dataset and its manifest version, so a dataset written again at the same
//! location is not read from an older version's entries.
//!
//! Eviction follows the plan: each lane reads through its own [`View`], sets the position it has
//! reached (`advance`) and gives a [`NextUse`] that says when a range is read next. A full cache
//! drops the entries needed furthest ahead (the earliest next use of any lane counts), and does not
//! keep a range needed later than all of those. A merged read's other bytes are offered too: the
//! items in them that the plan reads soon are kept, at no extra request. Without a `NextUse` the
//! cache drops the least recently used. Only speed depends on the cache: a missing or unreadable
//! entry is a miss.
//!
//! The cache decides what to keep; the store only holds the bytes. One cache per directory per
//! process ([`PlanCache::shared`]), holding at most its `cap`. Several processes may share a directory (each counts its own entries against its own
//! `cap`, and an entry another process removed is a miss).
use forebay_core::logger::Throttle;
use std::collections::{BTreeSet, HashMap};
use std::io::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use forebay_core::arena::{Arena, Buf};

use crate::scheduler::Cache;

/// When a range is read next, from the plan.
pub trait NextUse: Send + Sync + 'static {
    /// The position of the next read of `[start, start + len)` of the object whose
    /// [`object_hash`] is `object`, after position `now`; `u64::MAX` when the plan reads it no more.
    fn next_use(&self, object: u64, start: u64, len: u64, now: u64) -> u64;

    /// The reads the plan makes after `now` that lie inside `object[span]`, as `(start, len)`.
    fn within(&self, object: u64, span: Range<u64>, now: u64) -> Vec<(u64, u64)> {
        let _ = (object, span, now);
        Vec::new()
    }

    /// Get ready to answer about positions from `now` (called by the lane, outside the cache's
    /// lock: an index built here does not stall other lanes' reads).
    fn prepare(&self, now: u64) {
        let _ = now;
    }
}

/// Where a [`PlanCache`] keeps its entries' bytes. The cache decides what to keep and when to drop it;
/// a store only writes, reads and removes entries by key, and lists the ones it already holds.
pub trait Store: Send + Sync + 'static {
    /// The entries held when the cache opens (left by an earlier run), each with when it was
    /// written (newest are kept first within the cap).
    fn scan(&self) -> Vec<(Option<std::time::SystemTime>, Key)>;
    /// Write an entry (on the cache's writer thread). False: not written.
    fn write(&self, k: Key, data: &[u8]) -> bool;
    /// Read an entry into `dst`, which is exactly its length. False: missing or unreadable.
    fn read(&self, k: Key, dst: &mut [u8]) -> bool;
    /// Remove an entry (missing: nothing to do).
    fn remove(&self, k: Key);
    /// Whether [`Store::read_device`] can succeed.
    fn reads_device(&self) -> bool {
        false
    }
    /// Read an entry into device memory at `dst`. False: not done (the caller reads it another
    /// way).
    ///
    /// # Safety
    /// `dst` is 4 KiB-aligned device memory (GPUDirect Storage's unit) of at least the entry's
    /// length rounded up to 4 KiB, which nothing else uses meanwhile, in the context current on
    /// the calling thread.
    unsafe fn read_device(&self, k: Key, dst: u64) -> bool {
        let _ = (k, dst);
        false
    }
}

/// A [`Store`] in the host memory of the process (for this run only).
#[derive(Default)]
pub struct MemStore(Mutex<HashMap<Key, Vec<u8>>>);

impl Store for MemStore {
    fn scan(&self) -> Vec<(Option<std::time::SystemTime>, Key)> {
        self.0.lock().unwrap().keys().map(|&k| (None, k)).collect()
    }
    fn write(&self, k: Key, data: &[u8]) -> bool {
        self.0.lock().unwrap().insert(k, data.to_vec());
        true
    }
    fn read(&self, k: Key, dst: &mut [u8]) -> bool {
        match self.0.lock().unwrap().get(&k) {
            Some(v) if v.len() == dst.len() => {
                dst.copy_from_slice(v);
                true
            }
            _ => false,
        }
    }
    fn remove(&self, k: Key) {
        self.0.lock().unwrap().remove(&k);
    }
}

/// A [`Store`] of one file per entry in a directory: `<dir>/<first hash byte>/<hash>-<start>-<len>`,
/// written to a temporary name and renamed.
pub struct FileStore {
    dir: PathBuf,
}

impl FileStore {
    /// The store in `dir` (created if missing).
    pub fn open(dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(FileStore {
            dir: dir.to_path_buf(),
        })
    }

    /// The file of entry `k`.
    pub fn path(&self, k: Key) -> PathBuf {
        self.dir
            .join(format!("{:02x}", k.0 >> 56))
            .join(format!("{:016x}-{}-{}", k.0, k.1, k.2))
    }
}

impl Store for FileStore {
    fn scan(&self) -> Vec<(Option<std::time::SystemTime>, Key)> {
        let mut found = Vec::new();
        let Ok(subs) = std::fs::read_dir(&self.dir) else {
            return found;
        };
        for sub in subs.flatten() {
            let Ok(files) = std::fs::read_dir(sub.path()) else {
                continue;
            };
            for f in files.flatten() {
                let age = f.metadata().and_then(|m| m.modified()).ok();
                let Some(k) = parse_name(&f.file_name().to_string_lossy()) else {
                    // (a write a stopped process left; a younger one may be another's in progress)
                    let old = age
                        .and_then(|t| t.elapsed().ok())
                        .is_some_and(|d| d > STALE_TMP);
                    if old {
                        let _ = std::fs::remove_file(f.path());
                    }
                    continue;
                };
                found.push((age, k));
            }
        }
        found
    }

    fn write(&self, k: Key, data: &[u8]) -> bool {
        write_file(&self.path(k), data).is_ok()
    }

    fn read(&self, k: Key, dst: &mut [u8]) -> bool {
        std::fs::File::open(self.path(k))
            .and_then(|mut f| std::io::Read::read_exact(&mut f, dst))
            .is_ok()
    }

    fn remove(&self, k: Key) {
        let _ = std::fs::remove_file(self.path(k));
    }
}

/// The 64-bit FNV-1a hash of an object name: the key a [`NextUse`] is asked about.
pub fn object_hash(object: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in object.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The largest entry: at most an eighth of the cache and 256 MiB (a streamed read is gathered in
/// memory before it is offered).
const MAX_ENTRY: u64 = 256 << 20;
/// Writes queued at once; an offer that finds the queue full is not cached (and evicts nothing).
const QUEUE: usize = 256;
/// Stale entries (their recorded next use has passed) refreshed per offer.
const REFRESH: usize = 256;
/// A temporary file older than this is a write a stopped process left (younger: in progress).
const STALE_TMP: std::time::Duration = std::time::Duration::from_secs(3600);

/// The alignment and size unit of reads into device memory ([`Store::read_device`]).
pub const DEVICE_ALIGN: u64 = 4096;

/// An entry's key: (object hash ([`object_hash`]), start, len).
pub type Key = (u64, u64, u64);

struct Entry {
    /// Next use (the eviction order: the largest goes first).
    next: u64,
    /// Written: readable.
    ready: bool,
}

#[derive(Default)]
struct State {
    map: HashMap<Key, Entry>,
    by_next: BTreeSet<(u64, Key)>,
    /// Bytes of the entries, written or queued.
    used: u64,
    /// Accesses so far (the least-recently-used order without a `NextUse`).
    clock: u64,
}

impl State {
    fn set_next(&mut self, k: Key, next: u64) {
        if let Some(e) = self.map.get_mut(&k) {
            self.by_next.remove(&(e.next, k));
            e.next = next;
            self.by_next.insert((next, k));
        }
    }

    fn remove(&mut self, k: Key) {
        if let Some(e) = self.map.remove(&k) {
            self.by_next.remove(&(e.next, k));
            self.used -= k.2;
        }
    }
}

/// One write: the entries it evicts (deleted first) and the new one.
struct Job {
    evict: Vec<Key>,
    key: Key,
    data: Vec<u8>,
}

/// A lane's clock and plan.
struct Lane {
    now: AtomicU64,
    plan: OnceLock<Arc<dyn NextUse>>,
}

struct Shared {
    store: Arc<dyn Store>,
    cap: u64,
    state: Mutex<State>,
    lanes: Mutex<Vec<Weak<Lane>>>,
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    written: AtomicU64,
}

impl Shared {
    /// The live lanes that have a plan.
    fn plans(&self) -> Vec<Arc<Lane>> {
        let mut ls = self.lanes.lock().unwrap();
        ls.retain(|w| w.strong_count() > 0);
        ls.iter()
            .filter_map(Weak::upgrade)
            .filter(|l| l.plan.get().is_some())
            .collect()
    }

    /// The next use of `k`: the earliest of the lanes' plans, or (without one) the access order.
    fn next_of(&self, st: &mut State, plans: &[Arc<Lane>], k: Key) -> u64 {
        if plans.is_empty() {
            st.clock += 1;
            return u64::MAX - 1 - st.clock;
        }
        plans
            .iter()
            .map(|l| {
                let p = l.plan.get().expect("filtered");
                p.next_use(k.0, k.1, k.2, l.now.load(Relaxed))
            })
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Refresh up to `REFRESH` entries whose recorded next use has passed for every lane.
    fn refresh(&self, st: &mut State, plans: &[Arc<Lane>]) {
        let Some(now) = plans.iter().map(|l| l.now.load(Relaxed)).min() else {
            return;
        };
        let stale: Vec<Key> = st
            .by_next
            .iter()
            .take_while(|(n, _)| *n < now)
            .take(REFRESH)
            .map(|x| x.1)
            .collect();
        for k in stale {
            let n = self.next_of(st, plans, k);
            st.set_next(k, n);
        }
    }
}

/// A disk cache of `cap` bytes in `dir` (see the module documentation).
pub struct PlanCache {
    shared: Arc<Shared>,
    tx: Mutex<SyncSender<Job>>,
}

/// A lane's handle on a [`PlanCache`]: its clock, its plan, and hits in its arena.
pub struct View {
    cache: Arc<PlanCache>,
    lane: Arc<Lane>,
    arena: Arena,
}

impl PlanCache {
    /// This process's cache for `dir` (opened on first use in the store `store` makes, holding at
    /// most `cap` bytes; a later call gets the open cache, whatever its `cap` and store).
    pub fn shared(
        dir: &Path,
        cap: u64,
        store: impl FnOnce() -> std::io::Result<Arc<dyn Store>>,
    ) -> std::io::Result<Arc<Self>> {
        static OPEN: Mutex<Vec<(PathBuf, Weak<PlanCache>)>> = Mutex::new(Vec::new());
        let mut open = OPEN.lock().unwrap();
        open.retain(|(_, w)| w.strong_count() > 0);
        if let Some(c) = open
            .iter()
            .find(|(d, _)| d == dir)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(c);
        }
        let c = Self::with_store(store()?, cap)?;
        open.push((dir.to_path_buf(), Arc::downgrade(&c)));
        Ok(c)
    }

    /// A lane's handle, returning hits in `arena`. The lane's plan and clock live as long as it.
    pub fn view(self: &Arc<Self>, arena: Arena) -> Arc<View> {
        let lane = Arc::new(Lane {
            now: AtomicU64::new(0),
            plan: OnceLock::new(),
        });
        self.shared
            .lanes
            .lock()
            .unwrap()
            .push(Arc::downgrade(&lane));
        Arc::new(View {
            cache: self.clone(),
            lane,
            arena,
        })
    }

    /// Open (or create) the cache in `dir` (a [`FileStore`]), holding at most `cap` bytes.
    pub fn open(dir: &Path, cap: u64) -> std::io::Result<Arc<Self>> {
        Self::with_store(Arc::new(FileStore::open(dir)?), cap)
    }

    /// A cache of at most `cap` bytes kept in `store`. Entries a previous run left are kept (the
    /// oldest dropped past `cap`), and come first out when nothing says otherwise.
    pub fn with_store(store: Arc<dyn Store>, cap: u64) -> std::io::Result<Arc<Self>> {
        let mut st = State::default();
        let mut found = store.scan();
        // Newest first: the newest are kept within `cap`.
        found.sort_by_key(|x| std::cmp::Reverse(x.0));
        let mut kept = Vec::new();
        for (_, k) in found {
            if st.used + k.2 > cap {
                store.remove(k);
                continue;
            }
            st.used += k.2;
            kept.push(k);
        }
        // Least recently used order: the oldest has the largest "next use"; entries made from now
        // on count down from below these.
        for k in kept.into_iter().rev() {
            st.clock += 1;
            let next = u64::MAX - 1 - st.clock;
            st.map.insert(k, Entry { next, ready: true });
            st.by_next.insert((next, k));
        }
        let shared = Arc::new(Shared {
            store,
            cap,
            state: Mutex::new(st),
            lanes: Mutex::new(Vec::new()),
            hits: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            written: AtomicU64::new(0),
        });
        let (tx, rx) = sync_channel::<Job>(QUEUE);
        let w = shared.clone();
        std::thread::Builder::new()
            .name("forebay-disk-cache".into())
            .spawn(move || {
                for job in rx {
                    for e in job.evict {
                        w.store.remove(e);
                    }
                    let k = job.key;
                    let ok = w.store.write(k, &job.data);
                    let mut st = w.state.lock().unwrap();
                    match (ok, st.map.get_mut(&k)) {
                        (true, Some(e)) => {
                            e.ready = true;
                            w.written.fetch_add(k.2, Relaxed);
                        }
                        (true, None) => {
                            // (evicted while queued)
                            drop(st);
                            w.store.remove(k);
                        }
                        (false, _) => {
                            st.remove(k);
                            static WARNED: Throttle = Throttle::new(60_000);
                            if let Some(n) = WARNED.pass() {
                                log::warn!(
                                    "{n} cache entries could not be written (is the disk full?); \
                                     their data is read from the store again"
                                );
                            }
                        }
                    }
                }
            })?;
        Ok(Arc::new(PlanCache {
            shared,
            tx: Mutex::new(tx),
        }))
    }

    /// (hits, bytes served from disk, bytes written).
    pub fn counters(&self) -> (u64, u64, u64) {
        let s = &self.shared;
        (
            s.hits.load(Relaxed),
            s.hit_bytes.load(Relaxed),
            s.written.load(Relaxed),
        )
    }

    /// Bytes held (written or queued).
    pub fn used(&self) -> u64 {
        self.shared.state.lock().unwrap().used
    }

    /// The largest entry kept.
    pub fn max_entry(&self) -> u64 {
        (self.shared.cap / 8).min(MAX_ENTRY)
    }

    /// `object[range]` read from its file into `arena`, if it is an entry.
    fn get_in(&self, object: &str, range: Range<u64>, arena: &Arena) -> Option<Buf> {
        let k = (object_hash(object), range.start, range.end - range.start);
        let s = &self.shared;
        if !self.touch(k) {
            return None;
        }
        let mut b = arena.try_alloc(k.2 as usize).ok().flatten()?;
        let ok = s.store.read(k, &mut b);
        if !ok {
            // (deleted by another process, or cut short: a miss, and no longer an entry)
            s.state.lock().unwrap().remove(k);
            return None;
        }
        s.hits.fetch_add(1, Relaxed);
        s.hit_bytes.fetch_add(k.2, Relaxed);
        Some(b.freeze())
    }

    /// Whether `k` is a written entry; if so, its next use is brought up to date (a read).
    fn touch(&self, k: Key) -> bool {
        let s = &self.shared;
        let plans = s.plans();
        let mut st = s.state.lock().unwrap();
        if !st.map.get(&k).is_some_and(|e| e.ready) {
            return false;
        }
        let n = s.next_of(&mut st, &plans, k);
        st.set_next(k, n);
        true
    }

    /// Offer `object[offset..offset + data.len()]`: kept when its next use comes before an
    /// entry's that can make room. `data` is copied only when it is kept.
    fn offer(&self, object: &str, offset: u64, data: Data<'_>) {
        self.offer_key((object_hash(object), offset, data.len() as u64), data);
    }

    /// Whether an offer of `k` now would be kept: not held, and needed before entries that can
    /// make room (or there is room).
    fn would_keep(&self, k: Key) -> bool {
        let s = &self.shared;
        if k.2 == 0 || k.2 > self.max_entry() {
            return false;
        }
        let plans = s.plans();
        let mut st = s.state.lock().unwrap();
        if st.map.contains_key(&k) {
            return false;
        }
        s.refresh(&mut st, &plans);
        let next = s.next_of(&mut st, &plans, k);
        if next == u64::MAX {
            return false;
        }
        let mut free = s.cap - st.used.min(s.cap);
        for &(n, e) in st.by_next.iter().rev() {
            if free >= k.2 || n <= next {
                break;
            }
            free += e.2;
        }
        free >= k.2
    }

    fn offer_key(&self, k: Key, data: Data<'_>) {
        let s = &self.shared;
        if k.2 == 0 || k.2 > self.max_entry() {
            return;
        }
        let plans = s.plans();
        let mut st = s.state.lock().unwrap();
        if st.map.contains_key(&k) {
            return;
        }
        s.refresh(&mut st, &plans);
        let next = s.next_of(&mut st, &plans, k);
        // Evict the entries needed after this one, furthest first, if that frees enough.
        let mut free = s.cap - st.used.min(s.cap);
        let mut out = Vec::new();
        for &(n, e) in st.by_next.iter().rev() {
            if free >= k.2 || n <= next {
                break;
            }
            free += e.2;
            out.push(e);
        }
        if free < k.2 {
            return;
        }
        let job = Job {
            evict: out.clone(),
            key: k,
            data: data.into_vec(),
        };
        // (one job for the evictions and the write: a full queue changes nothing)
        if self.tx.lock().unwrap().try_send(job).is_err() {
            return;
        }
        for e in out {
            st.remove(e);
        }
        st.map.insert(k, Entry { next, ready: false });
        st.by_next.insert((next, k));
        st.used += k.2;
    }
}

/// Bytes offered to the cache: borrowed (copied if kept) or owned (moved if kept).
enum Data<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl Data<'_> {
    fn len(&self) -> usize {
        match self {
            Data::Borrowed(b) => b.len(),
            Data::Owned(v) => v.len(),
        }
    }

    fn into_vec(self) -> Vec<u8> {
        match self {
            Data::Borrowed(b) => b.to_vec(),
            Data::Owned(v) => v,
        }
    }
}

impl View {
    /// Evict by this lane's plan too (set once; later calls are ignored). Entries a previous run
    /// left are placed again by their next use.
    pub fn set_next_use(&self, n: Arc<dyn NextUse>) {
        n.prepare(self.lane.now.load(Relaxed));
        if self.lane.plan.set(n).is_err() {
            return;
        }
        let s = &self.cache.shared;
        let plans = s.plans();
        let mut st = s.state.lock().unwrap();
        let keys: Vec<Key> = st.map.keys().copied().collect();
        for k in keys {
            let n = s.next_of(&mut st, &plans, k);
            st.set_next(k, n);
        }
    }

    /// The position this lane has reached (in the units its `NextUse` counts).
    pub fn advance(&self, now: u64) {
        if let Some(p) = self.lane.plan.get() {
            p.prepare(now);
        }
        self.lane.now.fetch_max(now, Relaxed);
    }

    /// The position this lane has reached.
    pub fn now(&self) -> u64 {
        self.lane.now.load(Relaxed)
    }

    /// Whether `object[range]` is worth fetching ahead into the cache: not held, read again by a
    /// plan, and kept if offered now.
    pub fn wants(&self, object: &str, range: Range<u64>) -> bool {
        self.cache
            .would_keep((object_hash(object), range.start, range.end - range.start))
    }

    /// Whether `object[range]` is a written entry.
    pub fn holds(&self, object: &str, range: Range<u64>) -> bool {
        let k = (object_hash(object), range.start, range.end - range.start);
        let st = self.cache.shared.state.lock().unwrap();
        st.map.get(&k).is_some_and(|e| e.ready)
    }

    /// Whether the cache's store reads entries straight into device memory.
    pub fn reads_device(&self) -> bool {
        self.cache.shared.store.reads_device()
    }

    /// `object[range]` read from the cache straight into device memory at `dst`, if it is an entry
    /// and the store can (a hit). False: read it another way.
    ///
    /// # Safety
    /// As [`Store::read_device`].
    pub unsafe fn read_device(&self, object: &str, range: Range<u64>, dst: u64) -> bool {
        let k = (object_hash(object), range.start, range.end - range.start);
        let s = &self.cache.shared;
        if !s.store.reads_device() || !self.cache.touch(k) {
            return false;
        }
        // SAFETY: the caller's contract.
        if !unsafe { s.store.read_device(k, dst) } {
            return false;
        }
        s.hits.fetch_add(1, Relaxed);
        s.hit_bytes.fetch_add(k.2, Relaxed);
        true
    }

    /// The shared cache.
    pub fn cache(&self) -> &Arc<PlanCache> {
        &self.cache
    }
}

impl Cache for View {
    fn get(&self, object: &str, range: Range<u64>) -> Option<Buf> {
        self.cache.get_in(object, range, &self.arena)
    }

    fn put(&self, object: &str, offset: u64, data: &[u8]) {
        self.cache.offer(object, offset, Data::Borrowed(data));
    }

    fn admits(&self, len: u64) -> bool {
        len > 0 && len <= self.cache.max_entry()
    }

    fn put_owned(&self, object: &str, offset: u64, data: Vec<u8>) {
        self.cache.offer(object, offset, Data::Owned(data));
    }

    fn offer_span(&self, object: &str, offset: u64, data: &[u8]) {
        let Some(plan) = self.lane.plan.get() else {
            return;
        };
        let h = object_hash(object);
        let end = offset + data.len() as u64;
        for (a, n) in plan.within(h, offset..end, self.lane.now.load(Relaxed)) {
            if a >= offset && a + n <= end {
                let at = (a - offset) as usize;
                self.cache
                    .offer_key((h, a, n), Data::Borrowed(&data[at..at + n as usize]));
            }
        }
    }
}

fn parse_name(name: &str) -> Option<Key> {
    let mut it = name.splitn(3, '-');
    let h = u64::from_str_radix(it.next()?, 16).ok()?;
    let start = it.next()?.parse().ok()?;
    let len = it.next()?.parse().ok()?;
    Some((h, start, len))
}

fn write_file(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "tmp{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    let res = std::fs::File::create(&tmp)
        .and_then(|mut f| f.write_all(data))
        .and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        // (a full disk, or on Windows a rename onto an entry another process has open)
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(dir: &Path, cap: u64) -> Arc<View> {
        PlanCache::open(dir, cap)
            .unwrap()
            .view(Arena::heap(1 << 20))
    }

    fn settle(c: &View) {
        for _ in 0..200 {
            if c.cache
                .shared
                .state
                .lock()
                .unwrap()
                .map
                .values()
                .all(|e| e.ready)
            {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Reads of "o": range start -> the positions that read it (4 bytes each).
    struct Plan(HashMap<u64, Vec<u64>>);
    impl NextUse for Plan {
        fn next_use(&self, _o: u64, start: u64, _len: u64, now: u64) -> u64 {
            self.0
                .get(&start)
                .and_then(|v| v.iter().copied().find(|&s| s > now))
                .unwrap_or(u64::MAX)
        }
        fn within(&self, _o: u64, span: Range<u64>, now: u64) -> Vec<(u64, u64)> {
            let mut v: Vec<(u64, u64)> = self
                .0
                .iter()
                .filter(|(a, s)| span.contains(a) && s.iter().any(|&q| q > now))
                .map(|(&a, _)| (a, 4))
                .collect();
            v.sort();
            v
        }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fb-dc-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn any_store_holds_the_entries_and_wants_follows_the_plan() {
        let store = Arc::new(MemStore::default());
        let c = PlanCache::with_store(store.clone(), 32)
            .unwrap()
            .view(Arena::heap(1 << 20));
        let uses: HashMap<u64, Vec<u64>> = (0..9u64).map(|i| (4 * i, vec![10 + i])).collect();
        c.set_next_use(Arc::new(Plan(uses)));
        assert!(c.wants("o", 0..4));
        assert!(!c.wants("o", 100..104)); // (never read)
        for i in 0..8u64 {
            c.put("o", 4 * i, &[i as u8; 4]);
        }
        settle(&c);
        assert_eq!(store.0.lock().unwrap().len(), 8);
        assert_eq!(&*c.get("o", 12..16).unwrap(), &[3; 4]);
        // Held, or needed after everything held: not wanted.
        assert!(!c.wants("o", 0..4) && !c.wants("o", 32..36));
        c.advance(14);
        // Past the reads of items 0..=4: their room goes to item 8.
        assert!(c.wants("o", 32..36));
    }

    #[test]
    fn hits_survive_a_reopen_and_lru_without_a_plan() {
        let d = dir("lru");
        let c = cache(&d, 32); // eight 4-byte entries (max entry 4)
        for i in 0..8u64 {
            c.put("o", 4 * i, &[i as u8; 4]);
        }
        settle(&c);
        assert!(c.get("o", 0..3).is_none()); // (another request: its own entry)
        assert_eq!(&*c.get("o", 0..4).unwrap(), &[0; 4]); // 0 used again: 1 is now the oldest
        c.put("o", 32, &[8; 4]);
        settle(&c);
        assert!(
            c.get("o", 4..8).is_none()
                && c.get("o", 0..4).is_some()
                && c.get("o", 32..36).is_some()
        );
        drop(c);
        let c = cache(&d, 32);
        assert_eq!(&*c.get("o", 32..36).unwrap(), &[8; 4]);
        assert_eq!(c.cache.used(), 32);
        // Entries a previous run left give way (they are not pinned).
        c.put("o", 64, &[9; 4]);
        settle(&c);
        assert!(c.get("o", 64..68).is_some() && c.cache.used() == 32);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn evicts_by_next_use_and_keeps_a_merged_read_s_items() {
        let d = dir("plan");
        let c = cache(&d, 32);
        // Nine 4-byte items, all read at 0; item i is read again at 10 + i, except item 8 at 100.
        let mut uses: HashMap<u64, Vec<u64>> =
            (0..8u64).map(|i| (4 * i, vec![0, 10 + i])).collect();
        uses.insert(32, vec![0, 100]);
        c.set_next_use(Arc::new(Plan(uses)));
        // Item 8 first, then the others: the cache fills, and item 8 (needed last) makes room.
        c.put("o", 32, &[8; 4]);
        settle(&c);
        // A merged read of items 0..8 at position 0: the plan reads all of them again.
        c.offer_span("o", 0, &[7; 32]);
        settle(&c);
        assert!((0..8u64).all(|i| c.get("o", 4 * i..4 * i + 4).is_some()));
        assert!(c.get("o", 32..36).is_none());
        // Offered again now: needed later than everything held, so not kept.
        c.put("o", 32, &[8; 4]);
        settle(&c);
        assert!(c.get("o", 32..36).is_none());
        // A second lane on the same cache with no reads of "o": the first lane's plan still counts.
        let other = c.cache().view(Arena::heap(1 << 20));
        other.set_next_use(Arc::new(Plan(HashMap::new())));
        other.advance(1000);
        assert!(c.get("o", 0..4).is_some());
        let _ = std::fs::remove_dir_all(&d);
    }
}
