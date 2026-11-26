//! GPU decoded pool for window plans: a unit read once is decoded once (whole, full resolution)
//! into device memory and every further use of that read is cut from it (fresh crop / flip from
//! the use's own keys), skipping the read and the decode.
//!
//! Placement is decided by the lane's IO task in step order, from the plan and the images' sizes
//! (header only), so which uses hit the pool is a pure function of (plan, data, pool size): runs
//! repeat exactly. Pixels never depend on it: in pool mode every image is decoded whole at full
//! resolution, hit or miss. Entries belong to the window whose read brought them in and are freed
//! when the IO task reaches the window after next (window plans carry uses at most one window), so
//! the device ring is reused in window order; the lane stream orders the copies into a freed range
//! after every kernel that read it.
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A pooled image: producer decode outcome (set by the decode worker before its batch is uploaded).
#[derive(Debug, Default)]
pub struct Entry {
    pub failed: AtomicBool,
}

/// Contiguous ranges of a ring of `cap` bytes, allocated and freed in FIFO order of `gen`.
#[derive(Debug)]
pub struct Ring {
    cap: u64,
    align: u64,
    /// Live allocations (start, len, gen), oldest first.
    live: VecDeque<(u64, u64, u64)>,
}

impl Ring {
    pub fn new(cap: u64, align: u64) -> Self {
        Ring {
            cap,
            align: align.max(1),
            live: VecDeque::new(),
        }
    }

    /// `len` bytes for generation `gen` (gens must not decrease), or None when they do not fit.
    pub fn alloc(&mut self, len: u64, generation: u64) -> Option<u64> {
        let len = len.div_ceil(self.align) * self.align;
        if len == 0 || len > self.cap {
            return None;
        }
        let Some(&(fs, _, _)) = self.live.front() else {
            self.live.push_back((0, len, generation));
            return Some(0);
        };
        let &(bs, bl, _) = self.live.back().unwrap();
        let head = bs + bl;
        let start = if bs >= fs {
            // Not wrapped: [fs, head) live; space at the end, else at the start before fs.
            if head + len <= self.cap {
                head
            } else if len <= fs {
                0
            } else {
                return None;
            }
        } else {
            // Wrapped: free space is [head, fs).
            if head + len <= fs {
                head
            } else {
                return None;
            }
        };
        self.live.push_back((start, len, generation));
        Some(start)
    }

    /// Free every allocation of generations below `generation`.
    pub fn free_below(&mut self, generation: u64) {
        while self.live.front().is_some_and(|x| x.2 < generation) {
            self.live.pop_front();
        }
    }

    pub fn used(&self) -> u64 {
        self.live.iter().map(|x| x.1).sum()
    }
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

/// The pool's placement state (owned by the lane's IO task).
pub struct Placement {
    ring: Ring,
    /// (epoch, read, unit) -> (offset, width, height, entry).
    map: HashMap<Key, Slot>,
    /// Windows seen, in order: ((epoch, window), generation) and the keys placed for each.
    windows: VecDeque<((u32, u32), u64, Vec<Key>)>,
    next_gen: u64,
}

impl Placement {
    pub fn new(cap: u64) -> Self {
        Placement {
            ring: Ring::new(cap, 256),
            map: HashMap::new(),
            windows: VecDeque::new(),
            next_gen: 0,
        }
    }

    /// Enter window (e, w) (call before placing its batches' uses, in step order): frees the
    /// entries of windows before the previous one.
    pub fn enter(&mut self, e: u32, w: u32) {
        if self.windows.back().is_some_and(|x| x.0 == (e, w)) {
            return;
        }
        let g = self.next_gen;
        self.next_gen += 1;
        self.windows.push_back(((e, w), g, Vec::new()));
        while self.windows.len() > 2 {
            let (_, _, keys) = self.windows.pop_front().unwrap();
            for k in keys {
                self.map.remove(&k);
            }
        }
        let keep = self.windows.front().map_or(g, |x| x.1);
        self.ring.free_below(keep);
    }

    /// The role of a use: (epoch, read, unit) and, when not pooled yet, its image's size.
    pub fn place(&mut self, key: Key, size: Option<(u32, u32)>) -> Role {
        if let Some((off, w, h, e)) = self.map.get(&key) {
            return Role::Hit(*off, *w, *h, e.clone());
        }
        let Some((w, h)) = size else {
            return Role::Miss;
        };
        let bytes = w as usize * h as usize * 3;
        let generation = self.windows.back().map_or(0, |x| x.1);
        match self.ring.alloc(bytes as u64, generation) {
            Some(off) => {
                let e = Arc::new(Entry::default());
                self.map.insert(key, (off, w, h, e.clone()));
                if let Some(win) = self.windows.back_mut() {
                    win.2.push(key);
                }
                Role::Fill(off, bytes, e)
            }
            None => Role::Miss,
        }
    }

    pub fn used(&self) -> u64 {
        self.ring.used()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_fifo_wraps() {
        let mut r = Ring::new(1000, 1);
        assert_eq!(r.alloc(400, 0), Some(0));
        assert_eq!(r.alloc(400, 0), Some(400));
        assert_eq!(r.alloc(400, 1), None); // 800 used, 200 left at the end
        r.free_below(1);
        assert_eq!(r.used(), 0);
        assert_eq!(r.alloc(300, 1), Some(0)); // empty again: from the start
        assert_eq!(r.alloc(300, 1), Some(300));
        assert_eq!(r.alloc(300, 2), Some(600));
        r.free_below(2); // frees [0, 600)
        assert_eq!(r.alloc(200, 2), Some(0)); // wraps: 100 left at the end
        assert_eq!(r.alloc(300, 3), Some(200));
        assert_eq!(r.alloc(200, 3), None); // [500, 600) free only
        assert_eq!(r.alloc(100, 3), Some(500));
    }

    #[test]
    fn placement_hits_and_frees_by_window() {
        let mut p = Placement::new(10_000);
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
}

// ---------------------------------------------------------------------------------------------
// Host decoded pools (audio: a row's resampled planes; patches: decompressed chunks).
//
// The IO task places every use in step order (FIFO by bytes): the first use of a key that fits
// fills it, later uses while it is resident hit it and wait for the fill; jobs reach the workers
// in that order, so a fill is always taken before the hits that wait on it (no deadlock), and the
// hits are a pure function of (plan, sizes, pool size): the planners run the same placement
// (`HostPlacement<_, ()>`) for plan_view / estimate. Outputs never depend on the pool (the pooled
// value is exactly what a miss computes).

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

    /// The fill's value (blocks until it is set).
    pub fn wait(&self) -> Option<Arc<T>> {
        let mut g = self.v.lock().unwrap();
        let _span = g
            .is_none()
            .then(|| crate::trace::span(c"pool.decoded.wait"));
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

/// FIFO-by-bytes placement of a host pool of `cap` bytes (0: off).
pub struct HostPlacement<K, T> {
    cap: u64,
    used: u64,
    map: HashMap<K, (Arc<HostCell<T>>, u64)>,
    order: VecDeque<K>,
}

impl<K: std::hash::Hash + Eq + Clone, T> HostPlacement<K, T> {
    pub fn new(cap: u64) -> Self {
        HostPlacement {
            cap,
            used: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Place one use of `key` whose value takes `bytes`.
    pub fn place(&mut self, key: K, bytes: u64) -> HostUse<T> {
        if let Some((c, _)) = self.map.get(&key) {
            return HostUse::Hit(c.clone());
        }
        if self.cap == 0 || bytes > self.cap {
            return HostUse::Miss;
        }
        while self.used + bytes > self.cap {
            let k = self.order.pop_front().expect("used > 0 means entries");
            self.used -= self.map.remove(&k).expect("ordered keys are mapped").1;
        }
        let c = HostCell::new();
        self.map.insert(key.clone(), (c.clone(), bytes));
        self.order.push_back(key);
        self.used += bytes;
        HostUse::Fill(Filler(c))
    }
}

#[cfg(test)]
mod host_tests {
    use super::*;

    #[test]
    fn fifo_by_bytes() {
        let mut p: HostPlacement<u32, u32> = HostPlacement::new(10);
        assert!(matches!(p.place(1, 4), HostUse::Fill(_)));
        assert!(p.place(1, 4).is_hit());
        assert!(matches!(p.place(2, 6), HostUse::Fill(_)));
        assert!(matches!(p.place(3, 11), HostUse::Miss));
        assert!(matches!(p.place(3, 3), HostUse::Fill(_))); // evicts 1
        assert!(!p.place(1, 4).is_hit()); // refilled: evicts 2
        assert!(p.place(3, 3).is_hit());
        assert!(!p.place(2, 6).is_hit());
    }

    #[test]
    fn hits_wait_for_fills_and_dropped_fills_fail() {
        let mut p: HostPlacement<u32, u32> = HostPlacement::new(10);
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
    }
}
