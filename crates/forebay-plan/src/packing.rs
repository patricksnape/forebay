//! Document packing: whole documents of token streams packed into samples of a fixed capacity (supervised
//! fine-tuning), shuffled with locality and blended across sources.
//!
//! Each source is a list of documents (consecutive token ranges of its stream). Documents are grouped into chunks
//! of `chunk` consecutive documents (one read each); every epoch permutes the chunks, consecutive runs of `pool`
//! permuted chunks form a pool, the documents of a pool are packed into bins of the cost rule's capacity in tokens
//! (best fit, longest first; a document longer than the capacity fills a bin of its own and is cut to it: a packed
//! rule that cuts oversized samples, [`crate::cost`]), and the pool's
//! bins are permuted. A sample is a bin. Sources are blended by weight as in [`crate::tokens`] ([`Blend`]), each
//! source running through its own epochs.
//!
//! An epoch's bins depend on its packing, so a source's epochs are packed when first needed (all of an epoch at
//! once: O(documents log documents)) and the most recent are kept.
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::blend::Blend;
use crate::cost::{CostRule, Fill, Oversized, Quantity};
use crate::feistel::Feistel;

/// A packing plan's settings.
#[derive(Debug, Clone)]
pub struct DocConfig {
    /// Per source: its documents' bounds in its stream, 0 first and its last token's end last (documents + 1
    /// entries, increasing).
    pub bounds: Vec<Vec<u64>>,
    pub weights: Vec<f64>,
    /// The cost rule: tokens, packed, with oversized documents cut; its limit is the tokens per sample
    /// (`seq + 1`).
    pub rule: CostRule,
    /// Documents per chunk (one read).
    pub chunk: u64,
    /// Chunks per pool.
    pub pool: u64,
    /// Sample positions per mixture block.
    pub block: u64,
    pub seed: u64,
    /// Storage order: no chunk or bin permutation.
    pub ordered: bool,
}

/// A sample: its source, stream index, epoch and bin, and the documents packed into it, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bin {
    pub source: u32,
    /// The sample's index in its source's stream (all epochs).
    pub index: u64,
    pub epoch: u64,
    /// The bin's number within its epoch.
    pub bin: u64,
    pub docs: Vec<u64>,
    /// The source-stream index where its pool ends (exclusive): its documents' chunks are not read again before it.
    pub pool_end: u64,
}

/// One epoch of a source, packed.
struct Epoch {
    /// The bins' documents, flat, with each bin's start (`bins + 1` entries).
    docs: Vec<u64>,
    starts: Vec<usize>,
    /// Each bin's pool end, within the epoch.
    pool_end: Vec<u64>,
}

/// Epochs kept per source.
const KEEP: usize = 3;

pub struct DocPlan {
    cfg: DocConfig,
    blend: Blend,
    /// Per source: the bins before each packed epoch (0 first).
    before: Mutex<Vec<Vec<u64>>>,
    cache: Mutex<crate::recent::Recent<Epoch>>,
    /// Source epochs packed so far, and those packed again (after leaving the kept ones).
    packs: AtomicU64,
    repacks: AtomicU64,
    /// Every (source, epoch) packed so far: a pack of one of them is a repack.
    packed: Mutex<std::collections::HashSet<(u32, u64)>>,
}

impl DocPlan {
    /// # Panics
    /// No source, a source with no document, weights of another length, a rule that is not packed tokens cut to
    /// a capacity of at least one, or a zero `chunk`, `pool` or `block`.
    pub fn new(cfg: DocConfig) -> Self {
        assert!(
            !cfg.bounds.is_empty() && cfg.weights.len() == cfg.bounds.len(),
            "a weight per source"
        );
        assert!(
            cfg.rule.capacity() > 0 && cfg.chunk > 0 && cfg.pool > 0 && cfg.block > 0,
            "positive sizes"
        );
        assert!(
            cfg.rule.quantity == Quantity::Tokens
                && cfg.rule.fill == Fill::Packed
                && cfg.rule.oversized == Oversized::Cut,
            "packing packs tokens and cuts oversized documents"
        );
        for (s, b) in cfg.bounds.iter().enumerate() {
            assert!(b.len() >= 2, "source {s} holds no document");
        }
        let blend = Blend::new(&cfg.weights, cfg.block);
        let n = cfg.bounds.len();
        DocPlan {
            cfg,
            blend,
            before: Mutex::new(vec![vec![0]; n]),
            cache: Mutex::new(crate::recent::Recent::new(KEEP)),
            packs: AtomicU64::new(0),
            repacks: AtomicU64::new(0),
            packed: Mutex::new(Default::default()),
        }
    }

    pub fn config(&self) -> &DocConfig {
        &self.cfg
    }

    pub fn shares(&self) -> &[u64] {
        self.blend.shares()
    }

    /// The blend of the sources over sample positions.
    pub fn blend(&self) -> &Blend {
        &self.blend
    }

    /// The same plan with the sources blended by `blend` (phases, placement) instead of the weights alone.
    pub fn with_blend(mut self, blend: Blend) -> Self {
        assert_eq!(
            blend.shares().len(),
            self.cfg.bounds.len(),
            "a blend of every source"
        );
        self.blend = blend;
        self
    }

    /// Each source's documents.
    pub fn documents(&self) -> Vec<u64> {
        self.cfg.bounds.iter().map(|b| b.len() as u64 - 1).collect()
    }

    /// Each source's bins in its first epoch.
    pub fn bins(&self) -> Vec<u64> {
        (0..self.cfg.bounds.len() as u32)
            .map(|s| self.epoch(s, 0).pool_end.len() as u64)
            .collect()
    }

    /// Document `d` of source `s`: its tokens `[first, end)` in the source's stream.
    pub fn doc(&self, s: u32, d: u64) -> (u64, u64) {
        let b = &self.cfg.bounds[s as usize];
        (b[d as usize], b[d as usize + 1])
    }

    /// Chunk `c` of source `s`: its tokens `[first, end)`, its documents' whole span.
    pub fn chunk_tokens(&self, s: u32, c: u64) -> (u64, u64) {
        let b = &self.cfg.bounds[s as usize];
        let n = b.len() as u64 - 1;
        let (lo, hi) = (c * self.cfg.chunk, ((c + 1) * self.cfg.chunk).min(n));
        (b[lo as usize], b[hi as usize])
    }

    /// The chunk holding document `d`.
    pub fn chunk_of(&self, d: u64) -> u64 {
        d / self.cfg.chunk
    }

    /// The sample at global position `p`.
    pub fn sample(&self, p: u64) -> Bin {
        let (s, i) = self.blend.source_of(p);
        self.sample_of(s, i)
    }

    /// Sample `i` of source `s`'s stream.
    pub fn sample_of(&self, s: u32, i: u64) -> Bin {
        let (e, first) = self.epoch_of(s, i);
        let ep = self.epoch(s, e);
        let r = (i - first) as usize;
        Bin {
            source: s,
            index: i,
            epoch: e,
            bin: r as u64,
            docs: ep.docs[ep.starts[r]..ep.starts[r + 1]].to_vec(),
            pool_end: first + ep.pool_end[r],
        }
    }

    /// The epoch holding stream index `i` of source `s`, and the epoch's first index.
    fn epoch_of(&self, s: u32, i: u64) -> (u64, u64) {
        loop {
            {
                let before = self.before.lock().unwrap();
                let b = &before[s as usize];
                let k = b.partition_point(|&x| x <= i);
                if k < b.len() {
                    return ((k - 1) as u64, b[k - 1]);
                }
            }
            // (pack the next epoch, which records its bins)
            let next = self.before.lock().unwrap()[s as usize].len() as u64 - 1;
            self.epoch(s, next);
        }
    }

    /// Epoch `e` of source `s`, packed (cached).
    fn epoch(&self, s: u32, e: u64) -> Arc<Epoch> {
        if let Some(ep) = self.cache.lock().unwrap().get(s, e) {
            return ep;
        }
        let ep = Arc::new(self.pack(s, e));
        {
            // (callers reach epochs in order, through epoch_of: record this one's bins once)
            let mut before = self.before.lock().unwrap();
            let b = &mut before[s as usize];
            if b.len() as u64 == e + 1 {
                let next = b[e as usize] + ep.pool_end.len() as u64;
                b.push(next);
            }
        }
        self.cache.lock().unwrap().insert(s, e, ep.clone());
        ep
    }

    /// The source epochs packed so far.
    pub fn packs(&self) -> u64 {
        self.packs.load(Ordering::Relaxed)
    }

    /// The source epochs packed again: reached after they left the kept ones.
    pub fn repacks(&self) -> u64 {
        self.repacks.load(Ordering::Relaxed)
    }

    /// Pack epoch `e` of source `s`.
    fn pack(&self, s: u32, e: u64) -> Epoch {
        self.packs.fetch_add(1, Ordering::Relaxed);
        if !self.packed.lock().unwrap().insert((s, e)) {
            self.repacks.fetch_add(1, Ordering::Relaxed);
        }
        let c = &self.cfg;
        let bounds = &c.bounds[s as usize];
        let n = bounds.len() as u64 - 1;
        let chunks = n.div_ceil(c.chunk);
        let perm = Feistel::new(chunks, [c.seed as u32 ^ 0x6463_686b, key(s, e)]);
        let mut out = Epoch {
            docs: Vec::new(),
            starts: vec![0],
            pool_end: Vec::new(),
        };
        for q in 0..chunks.div_ceil(c.pool) {
            let mut docs: Vec<(u64, u64)> = Vec::new();
            for j in q * c.pool..(q + 1).saturating_mul(c.pool).min(chunks) {
                let ch = if c.ordered { j } else { perm.apply(j) };
                for d in ch * c.chunk..((ch + 1) * c.chunk).min(n) {
                    let len = bounds[d as usize + 1] - bounds[d as usize];
                    docs.push((c.rule.kept(len), d));
                }
            }
            // Best fit, longest first: each document into the fullest bin it fits.
            docs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut free: BTreeSet<(u64, usize)> = BTreeSet::new();
            let mut bins: Vec<Vec<u64>> = Vec::new();
            for (len, d) in docs {
                match free.range((len, 0)..).next().copied() {
                    Some((room, k)) => {
                        free.remove(&(room, k));
                        bins[k].push(d);
                        if room > len {
                            free.insert((room - len, k));
                        }
                    }
                    None => {
                        bins.push(vec![d]);
                        if c.rule.capacity() > len {
                            free.insert((c.rule.capacity() - len, bins.len() - 1));
                        }
                    }
                }
            }
            for b in &mut bins {
                b.sort_unstable();
            }
            let nb = bins.len() as u64;
            let order = Feistel::new(
                nb,
                [
                    c.seed as u32 ^ 0x6462_696e,
                    key(s, e) ^ (q as u32).rotate_left(16),
                ],
            );
            let end = out.pool_end.len() as u64 + nb;
            for k in 0..nb {
                let b = &bins[if c.ordered { k } else { order.apply(k) } as usize];
                out.docs.extend_from_slice(b);
                out.starts.push(out.docs.len());
                out.pool_end.push(end);
            }
        }
        out
    }
}

/// The epoch key of source `s` (as the token plan's).
fn key(s: u32, epoch: u64) -> u32 {
    (epoch as u32).wrapping_mul(0x9E37_79B1) ^ s.rotate_left(24) ^ (epoch >> 32) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn cfg(lens: &[Vec<u64>], weights: Vec<f64>) -> DocConfig {
        DocConfig {
            bounds: lens
                .iter()
                .map(|l| {
                    std::iter::once(0)
                        .chain(l.iter().scan(0, |a, &x| {
                            *a += x;
                            Some(*a)
                        }))
                        .collect()
                })
                .collect(),
            weights,
            rule: CostRule::new(Quantity::Tokens, 100.0, Fill::Packed, Oversized::Cut).unwrap(),
            chunk: 8,
            pool: 4,
            block: 16,
            seed: 3,
            ordered: false,
        }
    }

    fn lens(n: usize, seed: u64) -> Vec<u64> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                5 + x % 150
            })
            .collect()
    }

    #[test]
    fn every_document_once_per_epoch_in_bins_that_fit() {
        let l = lens(300, 1);
        let p = DocPlan::new(cfg(std::slice::from_ref(&l), vec![1.0]));
        let mut i = 0;
        for e in 0..3u64 {
            let mut seen = HashSet::new();
            loop {
                let b = p.sample_of(0, i);
                if b.epoch != e {
                    break;
                }
                let used: u64 = b.docs.iter().map(|&d| l[d as usize].min(100)).sum();
                assert!(used <= 100, "bin over capacity: {used}");
                assert!(b.docs.iter().all(|d| seen.insert(*d)), "a document twice");
                i += 1;
            }
            assert_eq!(seen.len(), 300, "epoch {e}");
        }
    }

    #[test]
    fn packing_is_tight_and_epochs_differ() {
        let l = lens(2000, 2);
        let p = DocPlan::new(cfg(std::slice::from_ref(&l), vec![1.0]));
        let tokens: u64 = l.iter().map(|&x| x.min(100)).sum();
        let bins = p.bins()[0];
        assert!(
            (bins as f64) < 1.1 * (tokens as f64 / 100.0),
            "{bins} bins for {tokens} tokens"
        );
        assert_ne!(p.sample_of(0, 0).docs, p.sample_of(0, bins).docs);
    }

    #[test]
    fn a_pools_bins_use_only_its_chunks_and_the_plan_is_pure() {
        let l = lens(500, 3);
        let p = DocPlan::new(cfg(std::slice::from_ref(&l), vec![1.0]));
        let q = DocPlan::new(cfg(std::slice::from_ref(&l), vec![1.0]));
        let mut i = 0;
        while i < p.bins()[0] {
            let b = p.sample_of(0, i);
            let chunks: HashSet<u64> = (i..b.pool_end)
                .flat_map(|k| p.sample_of(0, k).docs)
                .map(|d| d / 8)
                .collect();
            assert!(chunks.len() <= 4);
            i = b.pool_end;
        }
        // Out of order: a late position first, then an early one.
        assert_eq!(q.sample(5000), p.sample(5000));
        assert_eq!(q.sample(3), p.sample(3));
    }

    #[test]
    fn sources_blend_and_long_documents_get_bins_of_their_own() {
        let p = DocPlan::new(cfg(&[vec![500, 20, 20], lens(100, 4)], vec![1.0, 3.0]));
        let a: Vec<u32> = (0..16).map(|k| p.sample(k).source).collect();
        assert_eq!(a.iter().filter(|&&s| s == 0).count(), 4);
        let long = (0..4)
            .map(|i| p.sample_of(0, i))
            .find(|b| b.docs.contains(&0))
            .unwrap();
        assert_eq!(long.docs, vec![0]);
    }
}
