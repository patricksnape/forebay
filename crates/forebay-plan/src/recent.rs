//! The most recent epochs of each source, kept by a planner that derives something per (source, epoch).
//!
//! A planner asks for the same few (source, epoch) pairs for every sample, so a short list searched in order
//! answers without hashing.
use std::sync::Arc;

/// Up to `keep` epochs per source, each with its value.
pub(crate) struct Recent<T> {
    keep: usize,
    items: Vec<(u32, u64, Arc<T>)>,
}

impl<T> Recent<T> {
    pub(crate) fn new(keep: usize) -> Self {
        Recent {
            keep,
            items: Vec::new(),
        }
    }

    /// The value of epoch `e` of source `s`, if kept.
    pub(crate) fn get(&self, s: u32, e: u64) -> Option<Arc<T>> {
        self.items
            .iter()
            .find(|(ks, ke, _)| *ks == s && *ke == e)
            .map(|(_, _, v)| v.clone())
    }

    /// Keep `v` as epoch `e` of source `s` (replacing a value kept for it), and drop the source's oldest epochs
    /// past `keep`.
    pub(crate) fn insert(&mut self, s: u32, e: u64, v: Arc<T>) {
        self.items.retain(|(ks, ke, _)| !(*ks == s && *ke == e));
        self.items.push((s, e, v));
        let mut mine: Vec<u64> = self
            .items
            .iter()
            .filter(|(ks, _, _)| *ks == s)
            .map(|(_, ke, _)| *ke)
            .collect();
        if mine.len() > self.keep {
            mine.sort_unstable();
            let old = &mine[..mine.len() - self.keep];
            self.items
                .retain(|(ks, ke, _)| *ks != s || !old.contains(ke));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Recent;
    use std::sync::Arc;

    /// Each source keeps its newest epochs; another source's are left alone.
    #[test]
    fn keeps_the_newest_epochs_of_each_source() {
        let mut r = Recent::new(2);
        for e in 0..4 {
            r.insert(0, e, Arc::new(e));
        }
        r.insert(1, 0, Arc::new(10));
        assert!(r.get(0, 0).is_none() && r.get(0, 1).is_none());
        assert_eq!((*r.get(0, 2).unwrap(), *r.get(0, 3).unwrap()), (2, 3));
        assert_eq!(*r.get(1, 0).unwrap(), 10);
        r.insert(0, 3, Arc::new(30));
        assert_eq!(*r.get(0, 3).unwrap(), 30);
    }
}
