//! A local disk cache of remote reads, evicted by next use.
//!
//! The scheduler looks each request up before coalescing and offers each fetched request after
//! (`Cache`), so an entry is one row's read, `object[start..start + len]`, whatever it was merged
//! with. Entries are files named by the object's hash and the range, written by one background
//! thread (to a temporary name, then renamed), and found again by a later run.
//!
//! Eviction follows the plan: lanes set the position they have reached (`advance`) and add a
//! [`NextUse`] that says when a range is read next. A full cache drops the entries needed furthest
//! ahead, and does not keep a range needed later than all of those. Without a `NextUse` it drops
//! the least recently used. Only speed depends on the cache: a missing or unreadable file is a miss.
//!
//! One cache per directory per process ([`DiskCache::shared`]): the lanes of a pipeline share it,
//! each through a [`DiskCache::view`] that returns hits in the lane's own arena.
use std::collections::{BTreeSet, HashMap};
use std::io::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};

use forebay_core::arena::{Arena, Buf};

use crate::scheduler::Cache;

/// When a range is read next, from the plan.
pub trait NextUse: Send + Sync + 'static {
    /// The step of the next read of `[start, start + len)` of the object whose [`object_hash`] is
    /// `object`, after step `now`; `u64::MAX` when the plan reads it no more.
    fn next_use(&self, object: u64, start: u64, len: u64, now: u64) -> u64;
}

/// The 64-bit FNV-1a hash of an object name: the key a [`NextUse`] is asked about.
pub fn object_hash(object: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in object.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// (object hash, start, len)
type Key = (u64, u64, u64);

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

enum Job {
    Write(Key, Vec<u8>),
    Delete(Key),
}

struct Shared {
    dir: PathBuf,
    cap: u64,
    state: Mutex<State>,
    now: AtomicU64,
    oracles: Mutex<Vec<Arc<dyn NextUse>>>,
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    written: AtomicU64,
}

impl Shared {
    fn path(&self, k: Key) -> PathBuf {
        self.dir
            .join(format!("{:02x}", k.0 >> 56))
            .join(format!("{:016x}-{}-{}", k.0, k.1, k.2))
    }

    /// The next use of `k` from now: the plans' earliest, or (without one) the access order.
    fn next_of(&self, st: &mut State, k: Key) -> u64 {
        let os = self.oracles.lock().unwrap();
        if os.is_empty() {
            st.clock += 1;
            return u64::MAX - 1 - st.clock;
        }
        let now = self.now.load(Relaxed);
        os.iter()
            .map(|o| o.next_use(k.0, k.1, k.2, now))
            .min()
            .unwrap_or(u64::MAX)
    }
}

/// A disk cache of `cap` bytes in `dir` (see the module documentation).
pub struct DiskCache {
    shared: Arc<Shared>,
    tx: Mutex<SyncSender<Job>>,
}

/// A lane's handle on a [`DiskCache`]: hits come back in its arena.
pub struct View {
    cache: Arc<DiskCache>,
    arena: Arena,
}

/// Writes queued at once; a put that finds the queue full is not cached.
const QUEUE: usize = 256;
/// Stale entries (their recorded next use has passed) refreshed per put.
const REFRESH: usize = 256;

impl DiskCache {
    /// This process's cache in `dir` (opened on first use, holding at most `cap` bytes; a later
    /// call with another `cap` gets the open cache).
    pub fn shared(dir: &Path, cap: u64) -> std::io::Result<Arc<Self>> {
        static OPEN: Mutex<Vec<(PathBuf, std::sync::Weak<DiskCache>)>> = Mutex::new(Vec::new());
        let mut open = OPEN.lock().unwrap();
        open.retain(|(_, w)| w.strong_count() > 0);
        if let Some(c) = open
            .iter()
            .find(|(d, _)| d == dir)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(c);
        }
        let c = Self::open(dir, cap)?;
        open.push((dir.to_path_buf(), Arc::downgrade(&c)));
        Ok(c)
    }

    /// The lane's handle, returning hits in `arena`.
    pub fn view(self: &Arc<Self>, arena: Arena) -> Arc<View> {
        Arc::new(View {
            cache: self.clone(),
            arena,
        })
    }

    /// Open (or create) the cache in `dir`, holding at most `cap` bytes. Entries a previous run
    /// left are kept, the oldest dropped past `cap`.
    pub fn open(dir: &Path, cap: u64) -> std::io::Result<Arc<Self>> {
        std::fs::create_dir_all(dir)?;
        let mut st = State::default();
        let mut found = Vec::new();
        for sub in std::fs::read_dir(dir)?.flatten() {
            let Ok(files) = std::fs::read_dir(sub.path()) else {
                continue;
            };
            for f in files.flatten() {
                let name = f.file_name();
                let Some(k) = parse_name(&name.to_string_lossy()) else {
                    let _ = std::fs::remove_file(f.path()); // (a write a stopped run left)
                    continue;
                };
                let age = f.metadata().and_then(|m| m.modified()).ok();
                found.push((age, k, f.path()));
            }
        }
        found.sort_by_key(|x| std::cmp::Reverse(x.0));
        for (i, (_, k, p)) in found.into_iter().enumerate() {
            if st.used + k.2 > cap {
                let _ = std::fs::remove_file(p);
                continue;
            }
            // Least recently written first out, until a plan says otherwise (`set_next_use`).
            let next = u64::MAX / 2 + i as u64;
            st.map.insert(k, Entry { next, ready: true });
            st.by_next.insert((next, k));
            st.used += k.2;
        }
        let shared = Arc::new(Shared {
            dir: dir.to_path_buf(),
            cap,
            state: Mutex::new(st),
            now: AtomicU64::new(0),
            oracles: Mutex::new(Vec::new()),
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
                    match job {
                        Job::Write(k, data) => {
                            let ok = write_file(&w.path(k), &data).is_ok();
                            let mut st = w.state.lock().unwrap();
                            match (ok, st.map.get_mut(&k)) {
                                (true, Some(e)) => {
                                    e.ready = true;
                                    w.written.fetch_add(k.2, Relaxed);
                                }
                                (true, None) => {
                                    // (evicted while queued)
                                    drop(st);
                                    let _ = std::fs::remove_file(w.path(k));
                                }
                                (false, _) => st.remove(k),
                            }
                        }
                        Job::Delete(k) => {
                            let _ = std::fs::remove_file(w.path(k));
                        }
                    }
                }
            })?;
        Ok(Arc::new(DiskCache {
            shared,
            tx: Mutex::new(tx),
        }))
    }

    /// Evict by this plan's next uses too (a lane's: the earliest of all the lanes' counts). Every
    /// entry, those a previous run left included, is placed again by its next use.
    pub fn add_next_use(&self, n: Arc<dyn NextUse>) {
        self.shared.oracles.lock().unwrap().push(n);
        let mut st = self.shared.state.lock().unwrap();
        let keys: Vec<Key> = st.map.keys().copied().collect();
        for k in keys {
            let n = self.shared.next_of(&mut st, k);
            st.set_next(k, n);
        }
    }

    /// The position the lanes have reached (in the units their `NextUse` counts).
    pub fn advance(&self, step: u64) {
        self.shared.now.fetch_max(step, Relaxed);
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

    /// Refresh up to `REFRESH` entries whose recorded next use has passed.
    fn refresh(&self, st: &mut State) {
        let now = self.shared.now.load(Relaxed);
        if self.shared.oracles.lock().unwrap().is_empty() {
            return;
        }
        let stale: Vec<(u64, Key)> = st
            .by_next
            .iter()
            .take_while(|(n, _)| *n < now)
            .take(REFRESH)
            .copied()
            .collect();
        for (_, k) in stale {
            let n = self.shared.next_of(st, k);
            st.set_next(k, n);
        }
    }
}

impl Cache for View {
    fn get(&self, object: &str, range: Range<u64>) -> Option<Buf> {
        self.cache.get_in(object, range, &self.arena)
    }

    fn put(&self, object: &str, offset: u64, data: &[u8]) {
        self.cache.put(object, offset, data);
    }
}

impl DiskCache {
    /// `object[range]` read from its file into `arena`, if it is an entry.
    pub fn get_in(&self, object: &str, range: Range<u64>, arena: &Arena) -> Option<Buf> {
        let k = (object_hash(object), range.start, range.end - range.start);
        let s = &self.shared;
        {
            let mut st = s.state.lock().unwrap();
            if !st.map.get(&k).is_some_and(|e| e.ready) {
                return None;
            }
            let n = s.next_of(&mut st, k);
            st.set_next(k, n);
        }
        let mut b = arena.try_alloc(k.2 as usize).ok().flatten()?;
        let ok = std::fs::File::open(s.path(k))
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b))
            .is_ok();
        if !ok {
            // (deleted by another process, or cut short: a miss, and no longer an entry)
            s.state.lock().unwrap().remove(k);
            return None;
        }
        s.hits.fetch_add(1, Relaxed);
        s.hit_bytes.fetch_add(k.2, Relaxed);
        Some(b.freeze())
    }

    /// Offer `object[offset..offset + data.len()]`: kept when its next use comes before an
    /// entry's that can make room.
    pub fn put(&self, object: &str, offset: u64, data: &[u8]) {
        let s = &self.shared;
        let k = (object_hash(object), offset, data.len() as u64);
        if k.2 == 0 || k.2 > s.cap {
            return;
        }
        let mut st = s.state.lock().unwrap();
        if st.map.contains_key(&k) {
            return;
        }
        self.refresh(&mut st);
        let next = s.next_of(&mut st, k);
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
        let tx = self.tx.lock().unwrap();
        for e in out {
            st.remove(e);
            let _ = tx.try_send(Job::Delete(e));
        }
        match tx.try_send(Job::Write(k, data.to_vec())) {
            Ok(()) => {
                st.map.insert(k, Entry { next, ready: false });
                st.by_next.insert((next, k));
                st.used += k.2;
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {}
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
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(data)?;
    drop(f);
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(dir: &Path, cap: u64) -> Arc<View> {
        DiskCache::open(dir, cap)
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

    /// Reads of "o": range start -> the steps that read it.
    struct Plan(HashMap<u64, Vec<u64>>);
    impl NextUse for Plan {
        fn next_use(&self, _o: u64, start: u64, _len: u64, now: u64) -> u64 {
            self.0
                .get(&start)
                .and_then(|v| v.iter().copied().find(|&s| s > now))
                .unwrap_or(u64::MAX)
        }
    }

    #[test]
    fn hits_survive_a_reopen_and_lru_without_a_plan() {
        let d = std::env::temp_dir().join(format!("fb-dc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let c = cache(&d, 8);
        c.put("o", 0, &[1, 2, 3, 4]);
        settle(&c);
        assert_eq!(&*c.get("o", 0..4).unwrap(), &[1, 2, 3, 4]);
        assert!(c.get("o", 0..3).is_none()); // (another request: its own entry)
        c.put("o", 4, &[5, 6, 7, 8]);
        settle(&c);
        assert!(c.get("o", 0..4).is_some()); // 0 used last: 4 is the least recently used
        c.put("o", 8, &[9, 9, 9, 9]);
        settle(&c);
        assert!(c.get("o", 4..8).is_none() && c.get("o", 0..4).is_some());
        drop(c);
        let c = cache(&d, 8);
        assert_eq!(&*c.get("o", 8..12).unwrap(), &[9, 9, 9, 9]);
        assert_eq!(c.cache.used(), 8);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn evicts_by_next_use() {
        let d = std::env::temp_dir().join(format!("fb-dc-plan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let c = cache(&d, 8);
        // Step 0 reads 0 and 4, step 1 reads 8; then 0 at step 2, 8 at step 3, 4 at step 9.
        let uses = HashMap::from([(0, vec![0, 2]), (4, vec![0, 9]), (8, vec![1, 3])]);
        c.cache.add_next_use(Arc::new(Plan(uses)));
        c.put("o", 0, &[0; 4]);
        c.put("o", 4, &[4; 4]);
        settle(&c);
        c.cache.advance(1);
        c.put("o", 8, &[8; 4]); // evicts 4 (step 9), keeps 0 (step 2)
        settle(&c);
        assert!(c.get("o", 0..4).is_some() && c.get("o", 8..12).is_some());
        assert!(c.get("o", 4..8).is_none());
        c.cache.advance(2);
        // 0's next use (step 2) has passed: refreshed, it is read no more and goes; 4 (step 9) is kept.
        c.cache.advance(3);
        c.put("o", 4, &[4; 4]);
        settle(&c);
        assert!(c.get("o", 4..8).is_some() && c.get("o", 0..4).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
