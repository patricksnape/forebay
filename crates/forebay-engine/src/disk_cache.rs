//! The disk cache of remote reads (forebay_io::DiskCache) attached to a lane: its directory from
//! the tuning, and the plan's next uses for its eviction.
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use forebay_io::{DiskCache, NextUse, Read, object_hash};

use crate::Tuning;

/// The disk cache for the remote dataset `uri` (None: off, or a local dataset). Each dataset gets
/// its own directory under the tuning's (default `~/.cache/forebay/data`).
pub fn for_dataset(tuning: &Tuning, uri: &str) -> Option<Arc<DiskCache>> {
    let cap = tuning.disk_cache.filter(|&c| c > 0)?;
    if !uri.contains("://") || uri.starts_with("file://") {
        return None;
    }
    let root = match &tuning.disk_cache_dir {
        Some(d) => PathBuf::from(d),
        None => std::env::home_dir()
            .map(|h| h.join(".cache").join("forebay").join("data"))
            .unwrap_or_else(|| std::env::temp_dir().join("forebay-data")),
    };
    let dir = root.join(format!("{:016x}", object_hash(uri.trim_end_matches('/'))));
    match DiskCache::shared(&dir, cap) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!(
                "forebay: disk cache {} not opened ({e}); reading without it",
                dir.display()
            );
            None
        }
    }
}

/// The reads at a rank-local stream position (or step).
pub type ReadsAt = Arc<dyn Fn(u64) -> Vec<Read> + Send + Sync>;

/// The reads of the positions (or steps) from the one given, in order: for plans whose steps are
/// made by a cursor (budget and bucket batches).
pub type ReadsFrom = Arc<dyn Fn(u64) -> Box<dyn Iterator<Item = Vec<Read>>> + Send + Sync>;

/// A lane's next uses from its plan: the reads of each position, indexed `block` positions at a
/// time (the current block and the next: a range read no sooner counts as not read again).
pub struct PlanNextUse {
    from: ReadsFrom,
    block: u64,
    /// Block -> (object hash, start, len) -> the positions that read it, ascending.
    blocks: Mutex<HashMap<u64, Arc<Uses>>>,
}

type Uses = HashMap<(u64, u64, u64), Vec<u64>>;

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
        Arc::new(PlanNextUse {
            from,
            block: block.max(1024),
            blocks: Mutex::new(HashMap::new()),
        })
    }

    fn index(&self, b: u64) -> Arc<Uses> {
        if let Some(u) = self.blocks.lock().unwrap().get(&b) {
            return u.clone();
        }
        let r: Range<u64> = b * self.block..(b + 1) * self.block;
        let mut uses: Uses = HashMap::new();
        for (q, reads) in r.zip((self.from)(b * self.block)) {
            for rd in reads {
                let k = (
                    object_hash(&rd.object),
                    rd.range.start,
                    rd.range.end - rd.range.start,
                );
                uses.entry(k).or_default().push(q);
            }
        }
        let uses = Arc::new(uses);
        let mut bl = self.blocks.lock().unwrap();
        bl.retain(|&k, _| k + 1 >= b); // (the block before stays for reads still in flight)
        bl.insert(b, uses.clone());
        uses
    }
}

impl NextUse for PlanNextUse {
    fn next_use(&self, object: u64, start: u64, len: u64, now: u64) -> u64 {
        let b = now / self.block;
        for blk in [b, b + 1] {
            if let Some(v) = self.index(blk).get(&(object, start, len)) {
                let i = v.partition_point(|&q| q <= now);
                if let Some(&q) = v.get(i) {
                    return q;
                }
            }
        }
        u64::MAX
    }
}
