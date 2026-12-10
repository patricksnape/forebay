//! The disk cache of remote reads (forebay_io::DiskCache) attached to a lane: its directory from
//! the tuning and the dataset's manifest version, and the plan's next uses for its eviction.
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use forebay_io::{DiskCache, DiskCacheView, NextUse, Read, object_hash};

use crate::Tuning;

/// Each remote dataset's manifest version, as `open_store` opened it (the cache directory names it).
static VERSIONS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Record the manifest version `version` opened for the remote dataset `uri`.
pub(crate) fn note_version(uri: &str, version: &str) {
    let uri = uri.trim_end_matches('/').to_string();
    let mut v = VERSIONS.lock().unwrap();
    v.retain(|(u, _)| *u != uri);
    v.push((uri, version.to_string()));
}

/// A lane's handle on the disk cache of the remote dataset `uri` (None: off, a local dataset, or
/// no manifest version known). Each dataset and manifest version gets its own directory under the
/// tuning's (default `~/.cache/forebay/data`); older versions' directories are removed.
pub fn for_dataset(
    tuning: &Tuning,
    uri: &str,
    arena: forebay_core::Arena,
) -> Option<Arc<DiskCacheView>> {
    let cap = tuning.disk_cache.filter(|&c| c > 0)?;
    if !uri.contains("://") || uri.starts_with("file://") {
        return None;
    }
    let uri = uri.trim_end_matches('/');
    let version = VERSIONS
        .lock()
        .unwrap()
        .iter()
        .find(|(u, _)| u == uri)
        .map(|(_, v)| v.clone())?;
    let root = match &tuning.disk_cache_dir {
        Some(d) => PathBuf::from(d),
        None => std::env::home_dir()
            .map(|h| h.join(".cache").join("forebay").join("data"))
            .unwrap_or_else(|| std::env::temp_dir().join("forebay-data")),
    };
    let base = root.join(format!("{:016x}", object_hash(uri)));
    let dir = base.join(&version);
    // (a dataset written again: its older versions' entries are never read again)
    if let Ok(rd) = std::fs::read_dir(&base) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy() != version {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
    match DiskCache::shared(&dir, cap) {
        Ok(c) => Some(c.view(arena)),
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

/// One block's reads: each read's positions, and each object's reads in byte order.
#[derive(Default)]
struct Block {
    uses: HashMap<(u64, u64, u64), Vec<u64>>,
    by_object: HashMap<u64, Vec<(u64, u64)>>,
}

/// A lane's next uses from its plan: the reads of each position, indexed `block` positions at a
/// time (the current block and the next: a range read no sooner counts as not read again). The
/// lane's `advance` prepares the next block on a background thread.
pub struct PlanNextUse {
    from: ReadsFrom,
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
        Arc::new_cyclic(|me| PlanNextUse {
            from,
            block: block.max(1024),
            blocks: Mutex::new(HashMap::new()),
            building: Mutex::new(Vec::new()),
            me: me.clone(),
        })
    }

    fn build(&self, b: u64) -> Block {
        let r: Range<u64> = b * self.block..(b + 1) * self.block;
        let mut blk = Block::default();
        for (q, reads) in r.zip((self.from)(b * self.block)) {
            for rd in reads {
                let h = object_hash(&rd.object);
                let k = (h, rd.range.start, rd.range.end - rd.range.start);
                let v = blk.uses.entry(k).or_default();
                if v.is_empty() {
                    blk.by_object.entry(h).or_default().push((k.1, k.2));
                }
                v.push(q);
            }
        }
        for v in blk.by_object.values_mut() {
            v.sort_unstable();
        }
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
