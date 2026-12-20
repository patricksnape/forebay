//! GPU decoded pool for window plans: a unit read once is decoded once (whole, full resolution)
//! into device memory and every further use of that read is cut from it (fresh crop / flip from
//! the use's own keys), skipping the read and the decode.
//!
//! Placement is decided by the lane's IO task in step order, from the plan and the images' sizes
//! (header only), so which uses hit the pool is a pure function of (plan, data, pool size): runs
//! repeat exactly, and the planner's model runs the same placement for plan_view. Pixels never
//! depend on it: in pool mode every image is decoded whole at full resolution, hit or miss. With the
//! images' sizes known ahead (the manifest's width and height), eviction is by next use (Belady);
//! otherwise entries are freed when the IO task reaches the window after the next. The lane stream
//! orders the copies into a freed range after every kernel that read it.
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A pooled image: producer decode outcome (set by the decode worker before its batch is uploaded).
#[derive(Debug, Default)]
pub struct Entry {
    pub failed: AtomicBool,
}

/// What a slot of a batch does with the pool.
#[derive(Debug, Clone)]
pub enum Role {
    /// Cut from the pooled image (offset in the pool, width, height).
    Hit(u64, u32, u32, Arc<Entry>),
    /// Decode whole and copy into the pool at this offset (expected decoded bytes).
    Fill(u64, usize, Arc<Entry>),
    /// Decode whole, not pooled (pool full or the image's size unknown).
    Miss,
}

/// A use's pool key: (epoch, read index in the epoch, unit).
pub type Key = (u32, u32, u64);
/// A pooled image: (offset in the pool, width, height, decode outcome).
type Slot = (u64, u32, u32, Arc<Entry>);

/// Free ranges of a pool of `cap` bytes, allocated first fit from the lowest address (deterministic).
#[derive(Debug)]
struct FreeList {
    align: u64,
    /// Free ranges, start -> length, never adjacent (freeing coalesces).
    free: std::collections::BTreeMap<u64, u64>,
}

impl FreeList {
    fn new(cap: u64, align: u64) -> Self {
        let mut free = std::collections::BTreeMap::new();
        if cap > 0 {
            free.insert(0, cap);
        }
        FreeList {
            align: align.max(1),
            free,
        }
    }

    fn size(&self, len: u64) -> u64 {
        len.div_ceil(self.align) * self.align
    }

    fn alloc(&mut self, len: u64) -> Option<u64> {
        let len = self.size(len);
        let (&start, &n) = self.free.iter().find(|(_, n)| **n >= len)?;
        self.free.remove(&start);
        if n > len {
            self.free.insert(start + len, n - len);
        }
        Some(start)
    }

    fn release(&mut self, start: u64, len: u64) {
        let (mut start, mut len) = (start, self.size(len));
        if let Some((&ps, &pn)) = self.free.range(..start).next_back()
            && ps + pn == start
        {
            self.free.remove(&ps);
            (start, len) = (ps, pn + len);
        }
        if let Some(&nn) = self.free.get(&(start + len)) {
            self.free.remove(&(start + len));
            len += nn;
        }
        self.free.insert(start, len);
    }
}

/// The pool's placement state (owned by the lane's IO task, and run the same way by the planner's model).
///
/// With the stream of uses ahead (each use's key and decoded bytes, in step order) it evicts by next use
/// (Belady): a full pool drops the entries needed furthest in the future, and an image needed later than all
/// of them is not kept. Without it, entries belong to the window whose read brought them in and are freed when
/// placement reaches the window after next. Either way the entries used by the batch being placed are kept
/// until the next batch: the lane's stream runs a batch's copies into the pool before its kernels, so a range
/// freed and refilled within one batch would be overwritten before the batch read it.
pub struct Placement {
    cap: u64,
    alloc: FreeList,
    map: HashMap<Key, Slot>,
    /// Window mode: windows seen, in order, and the keys placed for each.
    windows: VecDeque<((u32, u32), Vec<Key>)>,
    /// Next-use mode: the uses ahead, each resident key's next use and its order by next use.
    ahead: Option<NextUse<Key>>,
    next: HashMap<Key, (u64, u64)>,
    by_next: std::collections::BTreeSet<(u64, u64, Key)>,
    count: u64,
    /// Keys used by the batch being placed (not evicted until the next batch).
    pinned: std::collections::HashSet<Key>,
}

impl Placement {
    /// A pool of `cap` bytes; with `uses`, the same uses in the same order as the calls to `place`.
    pub fn new(cap: u64, uses: Option<UseStream<Key>>) -> Self {
        Placement {
            cap,
            alloc: FreeList::new(cap, 256),
            map: HashMap::new(),
            windows: VecDeque::new(),
            ahead: uses.filter(|_| cap > 0).map(|src| NextUse {
                src,
                buf: VecDeque::new(),
                base: 0,
                bytes: 0,
                last: HashMap::new(),
                done: false,
            }),
            next: HashMap::new(),
            by_next: Default::default(),
            count: 0,
            pinned: Default::default(),
        }
    }

    fn evict(&mut self, key: &Key) {
        if let Some((off, w, h, _)) = self.map.remove(key) {
            self.alloc.release(off, w as u64 * h as u64 * 3);
            if let Some((nx, s)) = self.next.remove(key) {
                self.by_next.remove(&(nx, s, *key));
            }
        }
    }

    fn set_next(&mut self, key: Key, next: u64) {
        let s = match self.next.get(&key) {
            Some(&(old, s)) => {
                self.by_next.remove(&(old, s, key));
                s
            }
            None => {
                self.count += 1;
                self.count
            }
        };
        self.next.insert(key, (next, s));
        self.by_next.insert((next, s, key));
    }

    /// Start placing a batch of window (e, w) (call before placing its uses, in step order). Window mode
    /// frees the entries of windows before the previous one.
    pub fn enter(&mut self, e: u32, w: u32) {
        self.pinned.clear();
        if self.ahead.is_some() || self.windows.back().is_some_and(|x| x.0 == (e, w)) {
            return;
        }
        self.windows.push_back(((e, w), Vec::new()));
        while self.windows.len() > 2 {
            let (_, keys) = self.windows.pop_front().unwrap();
            for k in keys {
                self.evict(&k);
            }
        }
    }

    /// The role of a use: (epoch, read, unit) and, when not pooled yet, its image's size.
    pub fn place(&mut self, key: Key, size: Option<(u32, u32)>) -> Role {
        let next = self
            .ahead
            .as_mut()
            .map(|a| a.take(&key, self.cap.saturating_mul(POOLS_AHEAD)));
        if let Some(&(off, w, h, ref e)) = self.map.get(&key) {
            let e = e.clone();
            if let Some(nx) = next {
                self.set_next(key, nx);
            }
            self.pinned.insert(key);
            return Role::Hit(off, w, h, e);
        }
        let Some((w, h)) = size else {
            return Role::Miss;
        };
        let bytes = w as u64 * h as u64 * 3;
        if self.alloc.size(bytes) > self.cap {
            return Role::Miss;
        }
        let mut off = self.alloc.alloc(bytes);
        if off.is_none()
            && let Some(nx) = next
        {
            // Evict entries needed after this image, furthest first, until it fits (not the batch's own).
            if nx == u64::MAX {
                return Role::Miss;
            }
            let victims: Vec<Key> = self
                .by_next
                .iter()
                .rev()
                .take_while(|(n, _, _)| *n > nx)
                .map(|x| x.2)
                .filter(|k| !self.pinned.contains(k))
                .collect();
            for k in victims {
                self.evict(&k);
                off = self.alloc.alloc(bytes);
                if off.is_some() {
                    break;
                }
            }
        }
        let Some(off) = off else {
            return Role::Miss;
        };
        let e = Arc::new(Entry::default());
        self.map.insert(key, (off, w, h, e.clone()));
        match next {
            Some(nx) => self.set_next(key, nx),
            None => {
                if let Some(win) = self.windows.back_mut() {
                    win.1.push(key);
                }
            }
        }
        self.pinned.insert(key);
        Role::Fill(off, bytes as usize, e)
    }

    pub fn used(&self) -> u64 {
        self.cap - self.alloc.free.values().sum::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_list_first_fit_and_coalesce() {
        let mut f = FreeList::new(1000, 1);
        assert_eq!(f.alloc(400), Some(0));
        assert_eq!(f.alloc(400), Some(400));
        assert_eq!(f.alloc(300), None); // 200 left
        f.release(0, 400);
        assert_eq!(f.alloc(300), Some(0)); // first fit, from the lowest address
        f.release(400, 400);
        f.release(0, 300); // coalesces with [400, 800) and [800, 1000) into one range
        assert_eq!(f.alloc(1000), Some(0));
    }

    #[test]
    fn placement_hits_and_frees_by_window() {
        let mut p = Placement::new(10_000, None);
        p.enter(0, 0);
        assert!(matches!(
            p.place((0, 0, 7), Some((10, 10))),
            Role::Fill(0, 300, _)
        ));
        assert!(matches!(p.place((0, 0, 7), None), Role::Hit(0, 10, 10, _)));
        assert!(matches!(p.place((0, 1, 7), None), Role::Miss)); // another read of the unit
        p.enter(0, 1);
        assert!(matches!(p.place((0, 0, 7), None), Role::Hit(..))); // carried into the next window
        p.enter(0, 2);
        assert!(matches!(p.place((0, 0, 7), None), Role::Miss)); // freed two windows later
        assert_eq!(p.used(), 0);
        // Too large for the pool.
        assert!(matches!(p.place((0, 5, 1), Some((100, 100))), Role::Miss));
    }

    /// The uses of `steps` as a use stream (each image 10 x 10: 300 bytes).
    fn stream(steps: &[&[u64]]) -> UseStream<Key> {
        let v: Vec<StepUses<Key>> = steps
            .iter()
            .map(|s| s.iter().map(|&u| ((0, 0, u), 300)).collect())
            .collect();
        Box::new(v.into_iter())
    }

    #[test]
    fn placement_evicts_by_next_use() {
        // Room for two images (each 300 bytes, 512 aligned). Uses: 1 2 | 3 1 | 1 2: 3 is needed never again.
        let steps: &[&[u64]] = &[&[1, 2], &[3, 1], &[1, 2]];
        let mut p = Placement::new(1024, Some(stream(steps)));
        let mut roles = Vec::new();
        for s in steps {
            p.enter(0, 0);
            for &u in *s {
                roles.push(p.place((0, 0, u), Some((10, 10))));
            }
        }
        let kind = |r: &Role| match r {
            Role::Hit(..) => 'h',
            Role::Fill(..) => 'f',
            Role::Miss => 'm',
        };
        // 3 is not kept (no next use) and 1 is hit twice; 2 stays resident for its next use.
        assert_eq!(roles.iter().map(kind).collect::<String>(), "ffmhhh");
    }

    #[test]
    fn placement_keeps_the_batch_s_own_entries() {
        // Room for one image; 1 then 2 in the same batch: 1 needed again soon, but it is the batch's, so 2 is a
        // miss rather than overwrite it before the batch's kernels read it.
        let steps: &[&[u64]] = &[&[1, 2], &[1]];
        let mut p = Placement::new(512, Some(stream(steps)));
        p.enter(0, 0);
        assert!(matches!(p.place((0, 0, 1), Some((10, 10))), Role::Fill(..)));
        assert!(matches!(p.place((0, 0, 2), Some((10, 10))), Role::Miss));
        p.enter(0, 0);
        assert!(matches!(p.place((0, 0, 1), None), Role::Hit(..)));
    }
}

// ---------------------------------------------------------------------------------------------
// Host decoded pools (audio: a row's resampled planes; patches: decompressed chunks).
//
// The IO task places every use in step order: the first use of a key that is kept fills it, later
// uses while it is resident hit it and wait for the fill; jobs reach the workers in that order, so
// a fill is always taken before the hits that wait on it (no deadlock). Eviction is by next use
// (Belady): the plan gives every use ahead, so a full pool drops the entries needed furthest in the
// future, and a value needed later than all of those is not kept. The hits are a pure function of
// (plan, sizes, pool size): the planners run the same placement (`HostPlacement<_, ()>`) over the
// same use stream for plan_view / estimate. Outputs never depend on the pool (the pooled value is
// exactly what a miss computes).

/// A pooled value, set once by its fill (None: the fill failed or was dropped).
pub struct HostCell<T> {
    v: std::sync::Mutex<Option<Option<Arc<T>>>>,
    cv: std::sync::Condvar,
}

impl<T> HostCell<T> {
    fn new() -> Arc<Self> {
        Arc::new(HostCell {
            v: std::sync::Mutex::new(None),
            cv: std::sync::Condvar::new(),
        })
    }

    fn put(&self, v: Option<Arc<T>>) {
        let mut g = self.v.lock().unwrap();
        if g.is_none() {
            *g = Some(v);
            self.cv.notify_all();
        }
    }

    /// The fill failed (it was dropped unset); false while it is pending.
    fn failed(&self) -> bool {
        matches!(*self.v.lock().unwrap(), Some(None))
    }

    /// The fill's value (blocks until it is set).
    pub fn wait(&self) -> Option<Arc<T>> {
        let mut g = self.v.lock().unwrap();
        let _span = g
            .is_none()
            .then(|| forebay_core::trace::span(c"pool.decoded.wait"));
        while g.is_none() {
            g = self.cv.wait(g).unwrap();
        }
        g.as_ref().unwrap().clone()
    }
}

/// A fill's handle: `put` the value; dropped unset (a failed decode, a stopped lane) it fails the
/// cell, so its hits never wait forever.
pub struct Filler<T>(Arc<HostCell<T>>);

impl<T> Filler<T> {
    pub fn put(self, v: Arc<T>) {
        self.0.put(Some(v));
    }
}

impl<T> Drop for Filler<T> {
    fn drop(&mut self) {
        self.0.put(None);
    }
}

/// What a use does with a host pool.
pub enum HostUse<T> {
    /// Compute it (not pooled: pool off, or too large).
    Miss,
    /// Compute it and put it in the pool.
    Fill(Filler<T>),
    /// Take the pooled value (wait for its fill).
    Hit(Arc<HostCell<T>>),
}

impl<T> HostUse<T> {
    pub fn is_hit(&self) -> bool {
        matches!(self, HostUse::Hit(_))
    }
}

/// One step's uses, in placement order: each key and the bytes its value takes.
pub type StepUses<K> = Vec<(K, u64)>;

/// The use stream a placement reads ahead: the lane's (or planner's) steps, in order.
pub type UseStream<K> = Box<dyn Iterator<Item = StepUses<K>> + Send>;

/// Read-ahead bound: uses whose bytes add up to this many pools (next uses further away count
/// as none; measured hit rates level off by 16 pools), and at most `MAX_AHEAD` uses.
const POOLS_AHEAD: u64 = 16;
const MAX_AHEAD: usize = 1 << 22;

/// Each use's next use, from the stream of the uses ahead.
struct NextUse<K> {
    src: UseStream<K>,
    /// Buffered uses from index `base`: key, bytes and the index of its next use (`u64::MAX`:
    /// none buffered).
    buf: VecDeque<(K, u64, u64)>,
    base: u64,
    /// Bytes of the buffered uses.
    bytes: u64,
    /// Each buffered key's last buffered use.
    last: HashMap<K, u64>,
    done: bool,
}

impl<K: std::hash::Hash + Eq + Clone> NextUse<K> {
    fn fill(&mut self, ahead: u64) {
        while !self.done && self.bytes < ahead && self.buf.len() < MAX_AHEAD {
            let Some(step) = self.src.next() else {
                self.done = true;
                break;
            };
            for (k, n) in step {
                let i = self.base + self.buf.len() as u64;
                if let Some(j) = self.last.insert(k.clone(), i) {
                    self.buf[(j - self.base) as usize].2 = i;
                }
                self.buf.push_back((k, n, u64::MAX));
                self.bytes += n;
            }
        }
    }

    /// The use of `key` placed now: the index of its next use (`u64::MAX`: none ahead). A key
    /// that is not the stream's next use (a stream that does not match the placements) gets none.
    fn take(&mut self, key: &K, ahead: u64) -> u64 {
        self.fill(ahead);
        let Some((k, n, next)) = self.buf.pop_front() else {
            return u64::MAX;
        };
        let i = self.base;
        self.base += 1;
        self.bytes -= n;
        if self.last.get(&k) == Some(&i) {
            self.last.remove(&k);
        }
        debug_assert!(k == *key, "the use stream does not match the placements");
        if k == *key { next } else { u64::MAX }
    }
}

/// Next-use (Belady) placement of a host pool of `cap` bytes (0: off). Without a use stream (the
/// video clip pool, whose keys need each clip's packet index) it evicts the oldest entry first.
pub struct HostPlacement<K, T> {
    cap: u64,
    used: u64,
    /// Resident keys: cell, bytes and next use.
    map: HashMap<K, (Arc<HostCell<T>>, u64, u64)>,
    /// Resident keys by next use (ties by insertion), furthest last.
    by_next: std::collections::BTreeSet<(u64, u64, K)>,
    /// The key's insertion number in `by_next`.
    seq: HashMap<K, u64>,
    count: u64,
    ahead: Option<NextUse<K>>,
}

impl<K: std::hash::Hash + Eq + Ord + Clone, T> HostPlacement<K, T> {
    /// A pool of `cap` bytes placing the uses of `uses`, the same steps in the same order as the
    /// calls to `place` (`None`: oldest first).
    pub fn new(cap: u64, uses: Option<UseStream<K>>) -> Self {
        HostPlacement {
            cap,
            used: 0,
            map: HashMap::new(),
            by_next: Default::default(),
            seq: HashMap::new(),
            count: 0,
            ahead: uses.filter(|_| cap > 0).map(|src| NextUse {
                src,
                buf: VecDeque::new(),
                base: 0,
                bytes: 0,
                last: HashMap::new(),
                done: false,
            }),
        }
    }

    fn remove(&mut self, key: &K) {
        if let Some((_, bytes, next)) = self.map.remove(key) {
            let s = self.seq.remove(key).expect("resident");
            self.by_next.remove(&(next, s, key.clone()));
            self.used -= bytes;
        }
    }

    fn set_next(&mut self, key: &K, next: u64) {
        let e = self.map.get_mut(key).expect("resident");
        let s = self.seq[key];
        self.by_next.remove(&(e.2, s, key.clone()));
        e.2 = next;
        self.by_next.insert((next, s, key.clone()));
    }

    /// Pass over the next use, of `key`, without placing it (a use that is not pooled: its item
    /// could not be planned): the read-ahead stays in step with the placements.
    pub fn skip(&mut self, key: &K) {
        if self.cap == 0 {
            return;
        }
        if let Some(a) = self.ahead.as_mut() {
            let next = a.take(key, self.cap.saturating_mul(POOLS_AHEAD));
            if self.map.contains_key(key) {
                self.set_next(key, next);
            }
        }
    }

    /// Place the next use, of `key`, whose value takes `bytes`.
    pub fn place(&mut self, key: K, bytes: u64) -> HostUse<T> {
        if self.cap == 0 {
            return HostUse::Miss;
        }
        // Oldest first: a new entry's "next use" falls with its insertion, so the oldest is the
        // furthest, and a hit keeps its place.
        let fifo = self.ahead.is_none();
        let next = match self.ahead.as_mut() {
            Some(a) => a.take(&key, self.cap.saturating_mul(POOLS_AHEAD)),
            None => u64::MAX - 1 - self.count,
        };
        if let Some((c, _, _)) = self.map.get(&key) {
            let c = c.clone();
            if c.failed() {
                // (a failed fill is not a value: placed again, as a new fill)
                self.remove(&key);
            } else {
                if !fifo {
                    self.set_next(&key, next);
                }
                return HostUse::Hit(c);
            }
        }
        if bytes > self.cap || (next == u64::MAX && self.used + bytes > self.cap) {
            return HostUse::Miss;
        }
        // Evict the entries needed after this one, furthest first, if that frees enough.
        let mut free = self.cap - self.used;
        let mut out = Vec::new();
        for (nx, s, k) in self.by_next.iter().rev() {
            if free >= bytes || *nx <= next {
                break;
            }
            free += self.map[k].1;
            out.push((*nx, *s, k.clone()));
        }
        if free < bytes {
            return HostUse::Miss;
        }
        for e in out {
            self.by_next.remove(&e);
            self.seq.remove(&e.2);
            self.used -= self.map.remove(&e.2).expect("resident").1;
        }
        let c = HostCell::new();
        let s = self.count;
        self.count += 1;
        self.map.insert(key.clone(), (c.clone(), bytes, next));
        self.seq.insert(key.clone(), s);
        self.by_next.insert((next, s, key));
        self.used += bytes;
        HostUse::Fill(Filler(c))
    }
}

impl<K: std::hash::Hash + Eq + Ord + Clone> HostPlacement<K, ()> {
    /// [`HostPlacement::place`] for a planner's model of the pool (plan_view): whether the use hits.
    /// A fill is completed at once, as the lane's would be.
    pub fn place_planned(&mut self, key: K, bytes: u64) -> bool {
        match self.place(key, bytes) {
            HostUse::Hit(_) => true,
            HostUse::Fill(f) => {
                f.put(Arc::new(()));
                false
            }
            HostUse::Miss => false,
        }
    }
}

#[cfg(test)]
mod host_tests {
    use super::*;

    /// A fill whose value is put (a dropped fill fails, and is placed again).
    fn filled(u: HostUse<u32>) -> bool {
        match u {
            HostUse::Fill(f) => {
                f.put(Arc::new(0));
                true
            }
            _ => false,
        }
    }

    /// A placement over the given steps of (key, bytes).
    fn pool(cap: u64, steps: &[&[(u32, u64)]]) -> HostPlacement<u32, u32> {
        let v: Vec<StepUses<u32>> = steps.iter().map(|s| s.to_vec()).collect();
        HostPlacement::new(cap, Some(Box::new(v.into_iter())))
    }

    #[test]
    fn evicts_by_next_use() {
        // Uses: 1 2 3 1 3 2 (sizes 4, 4, 4; pool 8). At 3, 1 is needed next (step 3) and 2 last
        // (step 5): 2 is evicted. FIFO would evict 1 and miss it.
        let mut p = pool(
            8,
            &[
                &[(1, 4)],
                &[(2, 4)],
                &[(3, 4)],
                &[(1, 4)],
                &[(3, 4)],
                &[(2, 4)],
            ],
        );
        assert!(filled(p.place(1, 4)));
        assert!(filled(p.place(2, 4)));
        assert!(filled(p.place(3, 4))); // evicts 2
        assert!(p.place(1, 4).is_hit());
        assert!(p.place(3, 4).is_hit());
        assert!(matches!(p.place(2, 4), HostUse::Miss)); // no next use: not kept when full
    }

    #[test]
    fn a_skipped_use_keeps_the_read_ahead_in_step() {
        // Uses: 1 2 1 2 (pool 4: one entry). The first 2 is not pooled (skipped): 1 stays, its next
        // use is the third, and the second 2 is not kept (none ahead, the pool full).
        let mut p = pool(4, &[&[(1, 4)], &[(2, 4)], &[(1, 4)], &[(2, 4)]]);
        assert!(filled(p.place(1, 4)));
        p.skip(&2);
        assert!(p.place(1, 4).is_hit());
        assert!(matches!(p.place(2, 4), HostUse::Miss));
    }

    #[test]
    fn keeps_what_is_needed_sooner_than_the_newcomer() {
        // Uses: 1 2 3 2 1 3 (pool 8): at 3, both residents are needed before 3's next use, so 3
        // is not kept, and 1 and 2 both hit.
        let mut p = pool(
            8,
            &[&[(1, 4), (2, 4)], &[(3, 4), (2, 4)], &[(1, 4), (3, 4)]],
        );
        assert!(filled(p.place(1, 4)));
        assert!(filled(p.place(2, 4)));
        assert!(matches!(p.place(3, 4), HostUse::Miss));
        assert!(p.place(2, 4).is_hit());
        assert!(p.place(1, 4).is_hit());
        assert!(matches!(p.place(3, 4), HostUse::Miss));
        // Too large, or off.
        let mut q = pool(8, &[&[(9, 9)]]);
        assert!(matches!(q.place(9, 9), HostUse::Miss));
        let mut off = pool(0, &[&[(1, 1)], &[(1, 1)]]);
        assert!(matches!(off.place(1, 1), HostUse::Miss));
        assert!(matches!(off.place(1, 1), HostUse::Miss));
    }

    #[test]
    fn without_a_use_stream_evicts_the_oldest() {
        let mut p: HostPlacement<u32, u32> = HostPlacement::new(10, None);
        assert!(filled(p.place(1, 4)));
        assert!(p.place(1, 4).is_hit());
        assert!(filled(p.place(2, 6)));
        assert!(matches!(p.place(3, 11), HostUse::Miss));
        assert!(filled(p.place(3, 3))); // evicts 1
        assert!(!p.place(1, 4).is_hit()); // refilled: evicts 2
        assert!(p.place(3, 3).is_hit());
        assert!(!p.place(2, 6).is_hit());
    }

    #[test]
    fn hits_wait_for_fills_and_dropped_fills_fail() {
        let mut p = pool(10, &[&[(1, 1), (1, 1), (2, 1), (2, 1)]]);
        let HostUse::Fill(f) = p.place(1, 1) else {
            panic!()
        };
        let HostUse::Hit(h) = p.place(1, 1) else {
            panic!()
        };
        let t = std::thread::spawn(move || h.wait().map(|v| *v));
        std::thread::sleep(std::time::Duration::from_millis(20));
        f.put(Arc::new(7));
        assert_eq!(t.join().unwrap(), Some(7));
        let HostUse::Fill(f) = p.place(2, 1) else {
            panic!()
        };
        let HostUse::Hit(h) = p.place(2, 1) else {
            panic!()
        };
        drop(f);
        assert_eq!(h.wait().map(|v| *v), None);
        // A failed fill is placed again as a fill, not served as a hit.
        let mut p = pool(10, &[&[(1, 1), (1, 1)]]);
        let HostUse::Fill(f) = p.place(1, 1) else {
            panic!()
        };
        drop(f);
        assert!(filled(p.place(1, 1)));
    }
}
