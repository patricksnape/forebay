//! Token plans: fixed-length windows of token streams, shuffled with locality and blended across sources.
//!
//! Each source is one stream of tokens: its shards' tokens in order (a shard's end is a document's). Window `j` of a
//! source is tokens `[j * seq, j * seq + seq + 1)` (inputs and next-token targets), so a source of `n` tokens has
//! `(n - 1) / seq` windows; a window may cross from one shard into the next.
//!
//! Shuffling keeps reads large: a source's windows are grouped into chunks of `chunk` consecutive windows (one read
//! each); every epoch permutes the chunks, consecutive runs of `pool` permuted chunks form a pool, and the windows
//! of a pool are permuted among themselves. A batch draws its windows from a pool's chunks, which the lane reads once.
//!
//! Sources are blended by weight: the weights are rounded to integers over a block of `block` sample positions, and
//! each block interleaves the sources by smooth weighted round robin, so every prefix of every block is near its
//! proportions and every block is exact. A source's stream index at any position is closed-form (its blocks'
//! counts plus its count in the block so far), so each source runs its own epochs, and any position is computed on
//! its own: a plan is a pure function of its arguments.
//!
//! With `documents`, each epoch first shuffles the order of a source's documents and cuts the windows from the
//! documents in that order (as Megatron-LM's GPT dataset does): the stream of epoch `e` is the source's documents
//! permuted by the seed, the source and `e`, so the documents that share a window change from epoch to epoch. A
//! window's tokens `[w * seq, w * seq + seq + 1)` are then in that epoch's stream, and [`TokenPlan::ranges`] maps
//! them to the stored stream. Each source keeps the documents' starts of its most recent epochs (8 bytes a
//! document).
//!
//! State is O(sources x block + shards) (and the documents of a few epochs with `documents`): nothing grows with the
//! number of windows or tokens.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::feistel::Feistel;

/// One source of a token plan: its shards' token counts, in stream order.
#[derive(Debug, Clone)]
pub struct Source {
    pub shards: Vec<u64>,
}

/// A token plan's settings.
#[derive(Debug, Clone)]
pub struct TokenConfig {
    pub sources: Vec<Source>,
    /// Each source's weight (any positive scale; normalised).
    pub weights: Vec<f64>,
    /// Tokens per window step: a window holds `seq + 1` tokens.
    pub seq: u64,
    /// Windows per chunk (one read).
    pub chunk: u64,
    /// Chunks per pool.
    pub pool: u64,
    /// Sample positions per mixture block.
    pub block: u64,
    pub seed: u64,
    /// Storage order: no chunk or window permutation (every epoch reads each source front to back).
    pub ordered: bool,
    /// Per source: its documents' bounds in its stored stream (0 first, the stream's end last), when every epoch
    /// shuffles the order of the documents before cutting windows. `None`: windows of the stored stream.
    pub documents: Option<Vec<Vec<u64>>>,
}

/// Where a window is: its source, its source-stream index and epoch, and its tokens in the source's stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub source: u32,
    /// The window's index in its source's stream of windows (all epochs).
    pub index: u64,
    pub epoch: u64,
    /// The window's number within its epoch's order (0 .. windows): with `epoch`, the draw key of its augmentations.
    pub window: u64,
    /// The chunk it is read with (in the source's chunk numbering).
    pub chunk: u64,
    /// Its first token in the source's stream.
    pub token: u64,
    /// The source-stream index where its pool ends (exclusive): its chunk is not read again before it.
    pub pool_end: u64,
}

/// A token span in one shard: `(shard, first token in the shard, tokens)`.
pub type Span = (u32, u64, u64);

struct SourcePlan {
    /// Prefix sums of the shards' tokens: shard `i` holds tokens `[starts[i], starts[i + 1])`.
    starts: Vec<u64>,
    windows: u64,
    chunks: u64,
    /// Windows of the last chunk (`chunk` unless the stream ends mid-chunk).
    last: u64,
}

/// Sources blended by weight: each block of `block` positions holds each source's share (the weights rounded by
/// largest remainder), interleaved by smooth weighted round robin.
#[derive(Debug, Clone)]
pub struct Blend {
    block: u64,
    /// The block's sources, position by position.
    order: Vec<u32>,
    /// Per source: its count among the block's first `i` positions (`block + 1` entries).
    counts: Vec<Vec<u64>>,
    /// Per source: its positions in a block.
    per_block: Vec<u64>,
}

impl Blend {
    /// # Panics
    /// A weight that is not positive, or more sources than `block` positions.
    pub fn new(weights: &[f64], block: u64) -> Self {
        let per_block = block_shares(weights, block);
        let order = interleave(&per_block);
        let mut counts = vec![vec![0u64; order.len() + 1]; weights.len()];
        for (i, &s) in order.iter().enumerate() {
            for (t, c) in counts.iter_mut().enumerate() {
                c[i + 1] = c[i] + u64::from(t == s as usize);
            }
        }
        Blend {
            block,
            order,
            counts,
            per_block,
        }
    }

    /// Each source's positions per block.
    pub fn shares(&self) -> &[u64] {
        &self.per_block
    }

    /// How many of the positions `[0, p)` source `s` takes.
    pub fn count_before(&self, s: u32, p: u64) -> u64 {
        let (k, r) = (p / self.block, (p % self.block) as usize);
        k * self.per_block[s as usize] + self.counts[s as usize][r]
    }

    /// The source of global sample position `p`, and its index in that source's stream (how many earlier positions
    /// the source took).
    pub fn source_of(&self, p: u64) -> (u32, u64) {
        let (k, r) = (p / self.block, (p % self.block) as usize);
        let s = self.order[r];
        (
            s,
            k * self.per_block[s as usize] + self.counts[s as usize][r],
        )
    }
}

pub struct TokenPlan {
    cfg: TokenConfig,
    src: Vec<SourcePlan>,
    blend: Blend,
    /// With `documents`: each (source, epoch)'s document order, the most recent [`KEEP`] epochs per source.
    orders: Mutex<HashMap<(u32, u64), Arc<DocOrder>>>,
}

/// Epochs of document order kept per source.
const KEEP: usize = 4;

/// One epoch's order of a source's documents: its stream is the documents `perm(0), perm(1), ...`, and `starts[k]`
/// is where the `k`-th of them starts in it (documents + 1 entries).
struct DocOrder {
    perm: Feistel,
    starts: Vec<u64>,
}

impl TokenPlan {
    /// The plan of `cfg`.
    ///
    /// # Panics
    /// No source, a source with no window, weights of another length, or a zero `seq`, `chunk`, `pool` or `block`.
    pub fn new(cfg: TokenConfig) -> Self {
        assert!(
            !cfg.sources.is_empty() && cfg.weights.len() == cfg.sources.len(),
            "a weight per source"
        );
        assert!(
            cfg.seq > 0 && cfg.chunk > 0 && cfg.pool > 0 && cfg.block > 0,
            "seq, chunk, pool and block > 0"
        );
        let src: Vec<SourcePlan> = cfg
            .sources
            .iter()
            .map(|s| {
                let mut starts = Vec::with_capacity(s.shards.len() + 1);
                let mut at = 0u64;
                starts.push(0);
                for &n in &s.shards {
                    at += n;
                    starts.push(at);
                }
                let windows = at.saturating_sub(1) / cfg.seq;
                assert!(
                    windows > 0,
                    "a source of {at} tokens holds no window of {} tokens",
                    cfg.seq + 1
                );
                let chunks = windows.div_ceil(cfg.chunk);
                let last = windows - (chunks - 1) * cfg.chunk;
                SourcePlan {
                    starts,
                    windows,
                    chunks,
                    last,
                }
            })
            .collect();
        if let Some(docs) = &cfg.documents {
            assert_eq!(docs.len(), cfg.sources.len(), "document bounds per source");
            for (s, (b, sp)) in docs.iter().zip(&src).enumerate() {
                assert!(
                    b.len() >= 2 && b[0] == 0 && b.last() == sp.starts.last(),
                    "source {s}: document bounds from 0 to the stream's end"
                );
            }
        }
        let blend = Blend::new(&cfg.weights, cfg.block);
        TokenPlan {
            cfg,
            src,
            blend,
            orders: Mutex::new(HashMap::new()),
        }
    }

    /// The blend of the sources over sample positions.
    pub fn blend(&self) -> &Blend {
        &self.blend
    }

    /// Whether every epoch shuffles the documents before cutting windows.
    pub fn shuffles_documents(&self) -> bool {
        self.cfg.documents.is_some()
    }

    /// Epoch `e`'s document order of source `s` (cached).
    fn order(&self, s: u32, e: u64) -> Arc<DocOrder> {
        if let Some(o) = self.orders.lock().unwrap().get(&(s, e)) {
            return o.clone();
        }
        let b = &self.cfg.documents.as_ref().expect("document bounds")[s as usize];
        let n = b.len() as u64 - 1;
        let perm = Feistel::new(n, [self.cfg.seed as u32 ^ 0x646f_6373, key(s, e)]);
        let mut starts = Vec::with_capacity(n as usize + 1);
        let mut at = 0u64;
        starts.push(0);
        for k in 0..n {
            let d = perm.apply(k) as usize;
            at += b[d + 1] - b[d];
            starts.push(at);
        }
        let o = Arc::new(DocOrder { perm, starts });
        let mut orders = self.orders.lock().unwrap();
        orders.insert((s, e), o.clone());
        let mut mine: Vec<u64> = orders.keys().filter(|k| k.0 == s).map(|k| k.1).collect();
        if mine.len() > KEEP {
            mine.sort_unstable();
            for old in &mine[..mine.len() - KEEP] {
                orders.remove(&(s, *old));
            }
        }
        o
    }

    /// The stored stream's token ranges `[first, end)` that hold tokens `[first, end)` of source `s`'s stream in
    /// epoch `e`, in order (one range unless the epoch shuffles documents; adjacent ranges merged).
    pub fn ranges(&self, s: u32, e: u64, first: u64, end: u64) -> Vec<(u64, u64)> {
        if self.cfg.documents.is_none() {
            return vec![(first, end)];
        }
        let o = self.order(s, e);
        let b = &self.cfg.documents.as_ref().expect("document bounds")[s as usize];
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut k = o.starts.partition_point(|&x| x <= first) - 1;
        let mut at = first;
        while at < end {
            let d = o.perm.apply(k as u64) as usize;
            let to = end.min(o.starts[k + 1]);
            let lo = b[d] + (at - o.starts[k]);
            let hi = lo + (to - at);
            match out.last_mut() {
                Some(r) if r.1 == lo => r.1 = hi,
                _ => out.push((lo, hi)),
            }
            at = to;
            k += 1;
        }
        out
    }

    /// The document starts inside `(first, end)` of source `s`'s stream in epoch `e`, when the epoch shuffles
    /// documents (`None` otherwise: the stored stream's own).
    pub fn doc_starts(&self, s: u32, e: u64, first: u64, end: u64) -> Option<Vec<u64>> {
        self.cfg.documents.as_ref()?;
        let o = self.order(s, e);
        let lo = o.starts.partition_point(|&x| x <= first);
        let hi = o.starts.partition_point(|&x| x < end);
        Some(o.starts[lo..hi].to_vec())
    }

    /// Where token `t` of source `s`'s stream in epoch `e` is in the stored stream.
    pub fn stored_token(&self, s: u32, e: u64, t: u64) -> u64 {
        self.ranges(s, e, t, t + 1)[0].0
    }

    pub fn config(&self) -> &TokenConfig {
        &self.cfg
    }

    /// Each source's windows per epoch.
    pub fn windows(&self) -> Vec<u64> {
        self.src.iter().map(|s| s.windows).collect()
    }

    /// Each source's positions per block (its share of every `block` samples).
    pub fn shares(&self) -> &[u64] {
        self.blend.shares()
    }

    /// The source of global sample position `p`, and its index in that source's stream (how many earlier positions
    /// the source took).
    pub fn source_of(&self, p: u64) -> (u32, u64) {
        self.blend.source_of(p)
    }

    /// The window at global sample position `p`.
    pub fn window(&self, p: u64) -> Window {
        let (s, i) = self.source_of(p);
        self.window_of(s, i)
    }

    /// Window `i` of source `s`'s stream.
    pub fn window_of(&self, s: u32, i: u64) -> Window {
        let sp = &self.src[s as usize];
        let (epoch, r) = (i / sp.windows, i % sp.windows);
        let (k, cpool) = (self.cfg.chunk, self.cfg.pool);
        let chunks = Feistel::new(
            sp.chunks,
            [self.cfg.seed as u32 ^ 0x746f_6b6e, key(s, epoch)],
        );
        // The short last chunk's place in this epoch's order, and how many windows it lacks.
        let short_at = if self.cfg.ordered {
            sp.chunks - 1
        } else {
            chunks.invert(sp.chunks - 1)
        };
        let short = k - sp.last;
        let pool_windows = cpool * k;
        // (windows of the pools before pool q: every pool holds pool x chunk, but the one holding the short chunk)
        let before = |q: u64| q * pool_windows - if short_at / cpool < q { short } else { 0 };
        let pools = sp.chunks.div_ceil(cpool);
        let mut q = (r / pool_windows).min(pools - 1);
        while q > 0 && r < before(q) {
            q -= 1;
        }
        while q + 1 < pools && r >= before(q + 1) {
            q += 1;
        }
        let first = q * cpool;
        let n_chunks = cpool.min(sp.chunks - first);
        let size = n_chunks * k - if short_at / cpool == q { short } else { 0 };
        let rel = r - before(q);
        let within = if self.cfg.ordered {
            rel
        } else {
            Feistel::new(
                size,
                [
                    self.cfg.seed as u32 ^ 0x706f_6f6c,
                    key(s, epoch) ^ (q as u32).rotate_left(16),
                ],
            )
            .apply(rel)
        };
        // Its chunk within the pool (the short chunk, at `short_at - first`, holds `last` windows).
        let jq = short_at.checked_sub(first).filter(|&j| j < n_chunks);
        let start_of = |j: u64| j * k - jq.filter(|&s| s < j).map_or(0, |_| short);
        let mut j = (within / k).min(n_chunks - 1);
        while j > 0 && within < start_of(j) {
            j -= 1;
        }
        while j + 1 < n_chunks && within >= start_of(j + 1) {
            j += 1;
        }
        let chunk = if self.cfg.ordered {
            first + j
        } else {
            chunks.apply(first + j)
        };
        let w = chunk * k + (within - start_of(j));
        let end = if q + 1 < pools {
            before(q + 1)
        } else {
            sp.windows
        };
        Window {
            source: s,
            index: i,
            epoch,
            window: r,
            chunk,
            token: w * self.cfg.seq,
            pool_end: epoch * sp.windows + end,
        }
    }

    /// A chunk's tokens in source `s`'s stream: `[first, end)`, the tokens its windows read.
    pub fn chunk_tokens(&self, s: u32, chunk: u64) -> (u64, u64) {
        let sp = &self.src[s as usize];
        let first = chunk * self.cfg.chunk;
        let n = self.cfg.chunk.min(sp.windows - first);
        (first * self.cfg.seq, (first + n) * self.cfg.seq + 1)
    }

    /// The shard spans of source `s`'s tokens `[first, end)`, in order.
    pub fn spans(&self, s: u32, first: u64, end: u64) -> Vec<Span> {
        let st = &self.src[s as usize].starts;
        let mut out = Vec::new();
        let mut at = first;
        let mut i = st.partition_point(|&x| x <= at) - 1;
        while at < end {
            let (lo, hi) = (st[i], st[i + 1]);
            let n = hi.min(end) - at;
            if n > 0 {
                out.push((i as u32, at - lo, n));
            }
            at += n;
            i += 1;
        }
        out
    }
}

/// The epoch key of source `s`.
fn key(s: u32, epoch: u64) -> u32 {
    (epoch as u32).wrapping_mul(0x9E37_79B1) ^ s.rotate_left(24) ^ (epoch >> 32) as u32
}

/// Each source's positions per block of `block`: the weights' shares, rounded by largest remainder (each source with
/// a positive weight gets at least one).
fn block_shares(weights: &[f64], block: u64) -> Vec<u64> {
    assert!(
        weights.iter().all(|w| w.is_finite() && *w > 0.0),
        "weights must be positive: {weights:?}"
    );
    assert!(
        weights.len() as u64 <= block,
        "a block of {block} holds fewer positions than {} sources",
        weights.len()
    );
    let total: f64 = weights.iter().sum();
    let exact: Vec<f64> = weights.iter().map(|w| w / total * block as f64).collect();
    let mut n: Vec<u64> = exact.iter().map(|x| (x.floor() as u64).max(1)).collect();
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| {
        (exact[b] - exact[b].floor())
            .total_cmp(&(exact[a] - exact[a].floor()))
            .then(a.cmp(&b))
    });
    let mut have: u64 = n.iter().sum();
    let mut i = 0;
    while have < block {
        n[order[i % order.len()]] += 1;
        have += 1;
        i += 1;
    }
    while have > block {
        // (more than the block from the at-least-one floors: take from the largest)
        let j = (0..n.len()).max_by_key(|&j| n[j]).unwrap();
        n[j] -= 1;
        have -= 1;
    }
    n
}

/// A block's positions, interleaved by smooth weighted round robin: each source as evenly spread as its share allows.
fn interleave(shares: &[u64]) -> Vec<u32> {
    let total: i64 = shares.iter().sum::<u64>() as i64;
    let mut current = vec![0i64; shares.len()];
    (0..total)
        .map(|_| {
            for (c, &w) in current.iter_mut().zip(shares) {
                *c += w as i64;
            }
            let s = (0..shares.len())
                .max_by(|&a, &b| current[a].cmp(&current[b]).then(b.cmp(&a)))
                .unwrap();
            current[s] -= total;
            s as u32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn cfg(shards: Vec<Vec<u64>>, weights: Vec<f64>) -> TokenConfig {
        TokenConfig {
            sources: shards.into_iter().map(|shards| Source { shards }).collect(),
            weights,
            seq: 8,
            chunk: 4,
            pool: 3,
            block: 100,
            seed: 7,
            ordered: false,
            documents: None,
        }
    }

    #[test]
    fn every_window_once_per_epoch_whatever_the_chunk_tail() {
        // 3 shards, 403 tokens: 50 windows of 9 tokens at stride 8; chunks of 4 (the last holds 2), pools of 3 chunks.
        let p = TokenPlan::new(cfg(vec![vec![100, 203, 100]], vec![1.0]));
        assert_eq!(p.windows(), vec![50]);
        for epoch in 0..3 {
            let got: HashSet<u64> = (epoch * 50..(epoch + 1) * 50)
                .map(|i| p.window_of(0, i).token / 8)
                .collect();
            assert_eq!(got, (0..50).collect(), "epoch {epoch}");
        }
        let a: Vec<u64> = (0..50).map(|i| p.window_of(0, i).token).collect();
        let b: Vec<u64> = (50..100).map(|i| p.window_of(0, i).token).collect();
        assert_ne!(a, b, "a fresh order each epoch");
    }

    #[test]
    fn a_pools_windows_come_from_its_chunks() {
        let p = TokenPlan::new(cfg(vec![vec![1000]], vec![1.0]));
        // Pools of 3 chunks x 4 windows: each run of 12 consecutive windows (one pool) touches at most 3 chunks.
        let w = p.windows()[0];
        for q in 0..(w / 12) {
            let chunks: HashSet<u64> = (q * 12..q * 12 + 12)
                .map(|i| p.window_of(0, i).chunk)
                .collect();
            assert!(chunks.len() <= 3, "pool {q}: {chunks:?}");
        }
    }

    #[test]
    fn sources_blend_by_weight_exactly_per_block() {
        let p = TokenPlan::new(cfg(
            vec![vec![10_000], vec![500], vec![3000]],
            vec![0.7, 0.2, 0.1],
        ));
        assert_eq!(p.shares(), &[70, 20, 10]);
        let mut n = [0u64; 3];
        for pos in 0..1000 {
            let (s, i) = p.source_of(pos);
            assert_eq!(
                i, n[s as usize],
                "stream index = earlier positions of the source"
            );
            n[s as usize] += 1;
        }
        assert_eq!(n, [700, 200, 100]);
        // (the small source cycles its epochs: 62 windows, 200 uses)
        assert_eq!(p.window(999).source, p.source_of(999).0);
    }

    #[test]
    fn spans_cross_shards() {
        let p = TokenPlan::new(cfg(vec![vec![10, 5, 20]], vec![1.0]));
        assert_eq!(p.spans(0, 8, 17), vec![(0, 8, 2), (1, 0, 5), (2, 0, 2)]);
        assert_eq!(p.chunk_tokens(0, 0), (0, 33));
    }

    #[test]
    fn a_position_is_computed_on_its_own() {
        let p = TokenPlan::new(cfg(vec![vec![5000], vec![900]], vec![3.0, 1.0]));
        let q = TokenPlan::new(cfg(vec![vec![5000], vec![900]], vec![3.0, 1.0]));
        for pos in [0u64, 1, 99, 100, 12_345, 1 << 30] {
            assert_eq!(p.window(pos), q.window(pos));
        }
    }

    #[test]
    fn coverage_holds_for_every_tail_and_pool_size() {
        for tokens in [17u64, 50, 129, 1000, 4097] {
            for chunk in [1u64, 3, 4, 7] {
                for pool in [1u64, 2, 5] {
                    let p = TokenPlan::new(TokenConfig {
                        chunk,
                        pool,
                        ..cfg(vec![vec![tokens]], vec![1.0])
                    });
                    let w = p.windows()[0];
                    for epoch in 0..2 {
                        let got: HashSet<u64> = (epoch * w..(epoch + 1) * w)
                            .map(|i| p.window_of(0, i).token / 8)
                            .collect();
                        assert_eq!(
                            got.len() as u64,
                            w,
                            "tokens {tokens} chunk {chunk} pool {pool} epoch {epoch}"
                        );
                        assert!(got.iter().all(|&x| x < w));
                    }
                }
            }
        }
    }

    #[test]
    fn ordered_reads_each_source_front_to_back() {
        let p = TokenPlan::new(TokenConfig {
            ordered: true,
            ..cfg(vec![vec![403]], vec![1.0])
        });
        let got: Vec<u64> = (0..100).map(|i| p.window_of(0, i).token / 8).collect();
        let want: Vec<u64> = (0..100).map(|i| i % 50).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn blend_counts_positions_before() {
        let b = Blend::new(&[0.7, 0.2, 0.1], 100);
        let mut n = [0u64; 3];
        for p in 0..1234u64 {
            for s in 0..3u32 {
                assert_eq!(b.count_before(s, p), n[s as usize], "p {p} s {s}");
            }
            n[b.source_of(p).0 as usize] += 1;
        }
    }

    /// Documents of 5, 9, 1, 30, 12, 7, 20 and 16 tokens (100 in all).
    fn doc_bounds() -> Vec<u64> {
        let mut b = vec![0u64];
        for n in [5u64, 9, 1, 30, 12, 7, 20, 16] {
            b.push(b.last().unwrap() + n);
        }
        b
    }

    #[test]
    fn shuffled_documents_permute_whole_documents_per_epoch() {
        let b = doc_bounds();
        let p = TokenPlan::new(TokenConfig {
            documents: Some(vec![b.clone()]),
            ..cfg(vec![vec![40, 60]], vec![1.0])
        });
        let docs = |e: u64| -> Vec<(u64, u64)> {
            // (the epoch's stream, document by document)
            let mut out = Vec::new();
            let mut at = 0;
            let starts = p.doc_starts(0, e, 0, 100).unwrap();
            for &x in starts.iter().chain(std::iter::once(&100)) {
                if x > at {
                    let r = p.ranges(0, e, at, x);
                    assert_eq!(r.len(), 1, "a document is one stored range");
                    out.push(r[0]);
                }
                at = x;
            }
            out
        };
        let mut want: Vec<(u64, u64)> = b.windows(2).map(|w| (w[0], w[1])).collect();
        want.sort_unstable();
        let mut orders = Vec::new();
        for e in 0..4 {
            let mut d = docs(e);
            orders.push(d.clone());
            d.sort_unstable();
            assert_eq!(d, want, "epoch {e}: every document once, whole");
            // The epoch's whole stream is every stored token once.
            let mut all: Vec<u64> = p
                .ranges(0, e, 0, 100)
                .iter()
                .flat_map(|&(a, z)| a..z)
                .collect();
            all.sort_unstable();
            assert_eq!(all, (0..100).collect::<Vec<_>>());
        }
        assert!(
            orders.windows(2).any(|w| w[0] != w[1]),
            "a fresh order each epoch"
        );
        // A window's ranges are its tokens in the epoch's stream.
        let e = 2;
        let stream: Vec<u64> = p
            .ranges(0, e, 0, 100)
            .iter()
            .flat_map(|&(a, z)| a..z)
            .collect();
        for w in 0..p.windows()[0] {
            let got: Vec<u64> = p
                .ranges(0, e, w * 8, w * 8 + 9)
                .iter()
                .flat_map(|&(a, z)| a..z)
                .collect();
            assert_eq!(got, stream[(w * 8) as usize..(w * 8 + 9) as usize]);
            assert_eq!(p.stored_token(0, e, w * 8), stream[(w * 8) as usize]);
        }
    }

    #[test]
    fn stored_order_is_one_range() {
        let p = TokenPlan::new(cfg(vec![vec![100]], vec![1.0]));
        assert_eq!(p.ranges(0, 3, 17, 26), vec![(17, 26)]);
        assert_eq!(p.doc_starts(0, 3, 0, 100), None);
    }
}
