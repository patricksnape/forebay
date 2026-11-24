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
