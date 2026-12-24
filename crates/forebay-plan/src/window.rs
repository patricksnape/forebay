//! Window plans: a read schedule of storage blocks plus a composition schedule of batches built from
//! the units those blocks bring into memory, so a unit read once can be used several times while it
//! is resident. A pure function of (config, layout, seed): any batch of any epoch, its reads and its
//! composition can be computed without reading data, and resuming needs no saved pool state.
//!
//! Per epoch:
//! 1. Uses: unit `u` is used `c_u` times (its copies from [`Repeats`]).
//! 2. Reads: block `b` (a contiguous run of units in storage) is read
//!    `m_b = ceil(max_{u in b} c_u / reuse)` times; unit `u`'s uses are split as evenly as possible
//!    over its block's reads (a keyed offset spreads the remainders). `reuse = 1` with one unit per
//!    block is the classic plan: every use is its own read.
//! 3. Read order: a keyed permutation of all the epoch's block reads. Consecutive reads form windows
//!    whose blocks fit `pool_bytes` (at least one read per window).
//! 4. Composition: a window's uses (plus uses carried from the previous window) are ordered by a
//!    keyed phase: the i-th of a unit's k uses in the window gets a key in [i/k, (i+1)/k), so repeated
//!    uses of one unit spread evenly across the window instead of clustering. Batches are then formed
//!    greedily under the batch rule; uses a window cannot place follow the rule's policy.
//! 5. The last partial batch of an epoch is completed with recently placed uses (at most G - 1
//!    extra uses), so every epoch is independent of the others ([`Last::Wrap`]); [`Last::Drop`]
//!    leaves it out, [`Last::Partial`] marks the extra uses as padding ([`WindowPlan::valid`]).
//!
//! Batches are global (all data-parallel ranks): rank r of dp takes the contiguous slice
//! [r * G / dp, (r + 1) * G / dp), so the batches do not depend on the world size.
use crate::items::Repeats;
use crate::philox::{key, philox4x32_10, unit_f64};
use crate::plan::Last;
use forebay_core::fxhash::{FastBuild, FastMap, FastSet};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

/// Where units live: block `b` holds units `starts[b]..starts[b + 1]` and is `bytes[b]` long.
#[derive(Debug, Clone)]
pub struct Layout {
    starts: Vec<u64>,
    bytes: Vec<u64>,
}

impl Layout {
    /// Blocks from their first units (ascending, starting at 0) and the total unit count.
    pub fn new(mut starts: Vec<u64>, units: u64, bytes: Vec<u64>) -> Self {
        assert!(
            !starts.is_empty() && starts[0] == 0,
            "blocks start at unit 0"
        );
        assert!(
            starts.windows(2).all(|w| w[0] < w[1]),
            "block starts must ascend"
        );
        assert!(*starts.last().unwrap() < units, "every block holds a unit");
        assert_eq!(bytes.len(), starts.len(), "one size per block");
        starts.push(units);
        Layout { starts, bytes }
    }

    /// One unit per block (the classic plan's layout).
    pub fn per_unit(bytes: Vec<u64>) -> Self {
        let n = bytes.len() as u64;
        Layout::new((0..n).collect(), n, bytes)
    }

    /// Runs of `k` consecutive units per block.
    pub fn runs(units: u64, k: u64, unit_bytes: &[u64]) -> Self {
        let k = k.max(1);
        let starts: Vec<u64> = (0..units).step_by(k as usize).collect();
        let bytes = starts
            .iter()
            .map(|&s| {
                unit_bytes[s as usize..(s + k).min(units) as usize]
                    .iter()
                    .sum()
            })
            .collect();
        Layout::new(starts, units, bytes)
    }

    pub fn blocks(&self) -> usize {
        self.bytes.len()
    }

    pub fn units(&self) -> u64 {
        *self.starts.last().unwrap()
    }

    /// The units of block `b`.
    pub fn block_units(&self, b: usize) -> std::ops::Range<u64> {
        self.starts[b]..self.starts[b + 1]
    }

    pub fn block_bytes(&self, b: usize) -> u64 {
        self.bytes[b]
    }

    /// The block holding unit `u`.
    pub fn block_of(&self, u: u64) -> usize {
        self.starts.partition_point(|&s| s <= u) - 1
    }
}

/// What to do with uses a window cannot place under the batch rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Move them to the next window. At the epoch's end, a group's remainder of at least half a
    /// batch (Homogeneous) or half of k (PerBatch) is topped up with repeats of that group's own
    /// uses (at most doubling it; counted as filled); smaller remainders are relaxed. Groups much
    /// smaller than a batch cannot be well-formed cheaply: plan_view shows the share.
    Carry,
    /// Place them anyway in batches that break the rule (marked not well-formed).
    Relax,
    /// Drop them (counted).
    Strict,
}

/// Constraints on what one global batch may contain. `groups[u]` is unit u's group (an attribute
/// value: subject, video, bucket, ...).
#[derive(Debug, Clone)]
pub enum Rule {
    /// No constraint.
    None,
    /// Every batch from a single group (buckets: shapes, durations, tasks).
    Homogeneous {
        groups: Arc<Vec<u32>>,
        policy: Policy,
    },
    /// At most one use per group in a batch (e.g. one clip per video).
    Distinct {
        groups: Arc<Vec<u32>>,
        policy: Policy,
    },
    /// `G / k` groups with `k` uses each (P x K batches for metric learning).
    PerBatch {
        groups: Arc<Vec<u32>>,
        k: u32,
        policy: Policy,
    },
}

#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub seed: u64,
    /// Units per global batch.
    pub global_batch: u64,
    /// Most uses of one unit per read of its block (1: reads are never reused).
    pub reuse: u32,
    /// Resident bytes per window (the blocks of one window; the next prefetches alongside).
    pub pool_bytes: u64,
    pub rule: Rule,
    /// Windows a use may be carried past the one that read it (the reader keeps that many earlier
    /// windows resident). A use that still cannot be placed then goes into a relaxed batch, so the
    /// plan never references bytes the reader has released (no hidden re-reads).
    pub carry_windows: u32,
}

/// One use of a unit in a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Use {
    pub unit: u64,
    /// Which of the unit's uses this epoch (0-based; keys its augmentation).
    pub copy: u32,
    /// The block read that brought it in (index into the epoch's read schedule).
    pub read: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowBatch {
    pub step: u64,
    pub epoch: u32,
    /// The window its uses were read in (for a carried use: the window it was placed in).
    pub window: u32,
    pub uses: Vec<Use>,
    /// The batch satisfies the rule.
    pub well_formed: bool,
    /// Real uses (a prefix of `uses`; the rest are a Partial epoch end's padding).
    pub real: usize,
}

/// Per-epoch summary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EpochStats {
    pub steps: u64,
    pub windows: u32,
    pub reads: u64,
    pub read_bytes: u64,
    pub uses: u64,
    /// Uses added to complete the last batch, and uses dropped by a strict rule.
    pub filled: u64,
    pub dropped: u64,
    pub well_formed: u64,
    /// Uses that were carried to a later window.
    pub carried: u64,
    /// Uses placed in relaxed batches because carrying them further would outlive their window's
    /// residency (see WindowConfig::carry_windows).
    pub forced: u64,
}

struct Epoch {
    /// (block, read index within the block) in read order.
    reads: Vec<(u32, u32)>,
    /// Window w = reads[window_starts[w]..window_starts[w + 1]].
    window_starts: Vec<u32>,
    /// The batches composed so far, window by window: a step needs only the windows up to its own
    /// (a 10^7-sample epoch was composed whole before its first batch); counting the epoch's steps
    /// or its statistics composes the rest (WindowPlan::epoch_steps / epoch_stats).
    progress: Mutex<Progress>,
}

/// An epoch's composition state between windows.
#[derive(Default)]
struct Progress {
    batches: Vec<(u32, Vec<Use>, bool)>,
    stats: EpochStats,
    /// Uses carried into the next window.
    carry: Vec<Use>,
    /// Uses the previous window placed, by group (top-up donors).
    prev_placed: BTreeMap<u32, Vec<Use>>,
    /// The epoch's first uses (a batch for a strict epoch that dropped everything).
    first: Vec<Use>,
    /// (batch index, real uses) of a Partial epoch's padded last batch.
    padded: Option<(usize, usize)>,
    /// Each unit's next copy index this epoch, by unit (zero-allocated when the first window is composed: the
    /// pages of units no window reaches stay unbacked, as with sparse weights).
    copy_next: Vec<u32>,
    /// Batches before this one were released (their uses freed): see WindowPlan::release_before.
    released: usize,
    next_window: u32,
    done: bool,
}

impl Progress {
    /// Free the uses of the batches before `k`; false if `k` is behind what was released already.
    fn release(&mut self, k: usize) -> bool {
        if k < self.released {
            return false;
        }
        let k = k.min(self.batches.len());
        for b in &mut self.batches[self.released.min(k)..k] {
            b.1 = Vec::new();
        }
        self.released = self.released.max(k);
        true
    }
}

/// Composed batches (with their well-formed flag), the uses left over, and the uses added as fill.
type Composed = (Vec<(Vec<Use>, bool)>, Vec<Use>, u64);

pub struct WindowPlan {
    cfg: WindowConfig,
    layout: Layout,
    repeats: Repeats,
    /// First global step of epoch e (grown on demand).
    starts: Mutex<Vec<u64>>,
    /// The epochs being composed, newest last: readers of one epoch (the consumer) and read-ahead into the next
    /// (the IO task) share them; one slot made each evict the other's epoch, which was then composed again.
    cache: Mutex<std::collections::VecDeque<(u32, Arc<Epoch>)>>,
    /// The epoch of a second pass, composed again from its start: its reader asks for steps that `cache` released.
    replay: Mutex<Option<(u32, Arc<Epoch>)>>,
    last: Last,
}

impl std::fmt::Debug for WindowPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowPlan")
            .field("seed", &self.cfg.seed)
            .field("global_batch", &self.cfg.global_batch)
            .field("reuse", &self.cfg.reuse)
            .field("units", &self.layout.units())
            .field("last", &self.last)
            .finish_non_exhaustive()
    }
}

/// Epochs kept composed: the one being delivered, the next one read ahead, and the one before for late readers.
const EPOCHS_KEPT: usize = 3;

fn bits(seed: u64, a: u32, b: u32, c: u32, tag: u32) -> [u32; 4] {
    philox4x32_10([a, b, c, tag], key(seed))
}

/// Keyed Fisher-Yates.
fn shuffle<T>(v: &mut [T], seed: u64, a: u32, b: u32, tag: u32) {
    for i in (1..v.len()).rev() {
        let r = bits(seed, a, b, i as u32, tag);
        let j = (((r[0] as u64) << 32 | r[1] as u64) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

impl WindowPlan {
    pub fn new(cfg: WindowConfig, layout: Layout, repeats: Repeats) -> Self {
        assert_eq!(
            layout.units(),
            repeats.units(),
            "layout and repeats cover the same units"
        );
        assert!(cfg.global_batch > 0, "global batch must be > 0");
        if let Rule::PerBatch { k, .. } = &cfg.rule {
            assert!(
                *k > 0 && cfg.global_batch.is_multiple_of(*k as u64),
                "PerBatch: k must divide the global batch"
            );
        }
        WindowPlan {
            cfg,
            layout,
            repeats,
            starts: Mutex::new(vec![0]),
            cache: Mutex::new(std::collections::VecDeque::new()),
            replay: Mutex::new(None),
            last: Last::Wrap,
        }
    }

    /// The same plan with epoch ends handled by `last` (before any batch is composed).
    pub fn with_last(mut self, last: Last) -> Self {
        self.last = last;
        self
    }

    pub fn config(&self) -> &WindowConfig {
        &self.cfg
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    fn copies(&self, e: u32, u: u64) -> u64 {
        self.repeats.copies(self.cfg.seed, e, u)
    }

    /// Unit `u` is never used (weight 0): block reads skip it.
    pub fn excluded(&self, u: u64) -> bool {
        self.repeats.excluded(u)
    }

    /// The units a read of block `b` fetches (its units but the excluded ones).
    pub fn read_units(&self, b: usize) -> impl Iterator<Item = u64> + '_ {
        self.layout
            .block_units(b)
            .filter(move |&u| !self.excluded(u))
    }

    /// Steps in epoch `e`: its composed batches (fills, drops and rules change the count, so it
    /// comes from building the epoch; counts are cached).
    pub fn epoch_steps(&self, e: u32) -> u64 {
        let ep = self.epoch(e);
        let mut p = ep.progress.lock().unwrap();
        self.complete(e, &ep, &mut p);
        p.stats.steps
    }

    /// Compose epoch `e` until it has batch `k` (true) or is complete without one (false).
    fn ensure(&self, e: u32, ep: &Epoch, p: &mut Progress, k: usize) -> bool {
        while p.batches.len() <= k && !p.done {
            self.advance(e, ep, p);
        }
        p.batches.len() > k
    }

    /// Compose the rest of epoch `e` (every window and the leftovers).
    fn complete(&self, e: u32, ep: &Epoch, p: &mut Progress) {
        while !p.done {
            self.advance(e, ep, p);
        }
    }

    fn advance(&self, e: u32, ep: &Epoch, p: &mut Progress) {
        if p.next_window < p.stats.windows {
            self.compose_window(e, ep, p);
        } else {
            self.finish(p);
        }
    }

    /// (epoch, step within the epoch) of global step `s`. Locating a later epoch builds the
    /// earlier ones once (planning only, no IO) to count their steps.
    pub fn locate(&self, s: u64) -> (u32, u64) {
        loop {
            let (last, k) = {
                let st = self.starts.lock().unwrap();
                if *st.last().unwrap() > s {
                    let e = st.partition_point(|&x| x <= s) - 1;
                    return (e as u32, s - st[e]);
                }
                (*st.last().unwrap(), (st.len() - 1) as u32)
            };
            // Step s is in epoch k if k has more than s - last batches: compose only that far.
            let ep = self.epoch(k);
            let n = {
                let mut p = ep.progress.lock().unwrap();
                if self.ensure(k, &ep, &mut p, (s - last) as usize) {
                    return (k, s - last);
                }
                p.stats.steps
            };
            let mut st = self.starts.lock().unwrap();
            if st.len() - 1 == k as usize {
                st.push(last + n);
            }
        }
    }

    fn epoch(&self, e: u32) -> Arc<Epoch> {
        let mut c = self.cache.lock().unwrap();
        if let Some((_, ep)) = c.iter().find(|(ce, _)| *ce == e) {
            return ep.clone();
        }
        let ep = Arc::new(self.prologue(e));
        if c.len() == EPOCHS_KEPT {
            // (the lowest epoch: readers move forward, so it is the one least likely to be asked for again)
            let i = (0..c.len()).min_by_key(|&i| c[i].0).unwrap();
            c.remove(i);
        }
        c.push_back((e, ep.clone()));
        ep
    }

    /// Epoch `e` composed again, for a reader of step `k`, which `cache` released. One is kept, so that a second
    /// pass composes the epoch once and not for every step.
    fn replayed(&self, e: u32, k: usize) -> Arc<Epoch> {
        let mut r = self.replay.lock().unwrap();
        if let Some((re, ep)) = &*r
            && *re == e
            && k >= ep.progress.lock().unwrap().released
        {
            return ep.clone();
        }
        let ep = Arc::new(self.prologue(e));
        *r = Some((e, ep.clone()));
        ep
    }

    /// Free the uses of the batches before step `s`, and the epochs before its own: every step before `s` has been
    /// delivered, so only a replay asks for them again (and recomposes them). Keeps a long epoch's memory to the
    /// steps between delivery and read-ahead instead of all of its batches.
    pub fn release_before(&self, s: u64) {
        let (e, k) = self.locate(s);
        let k = k as usize;
        let ep = {
            let mut c = self.cache.lock().unwrap();
            c.retain(|(ce, _)| *ce >= e);
            c.iter().find(|(ce, _)| *ce == e).map(|(_, ep)| ep.clone())
        };
        let Some(ep) = ep else { return };
        if ep.progress.lock().unwrap().release(k) {
            return;
        }
        // (behind what was released already: the reader of a second pass)
        if let Some((re, ep)) = &*self.replay.lock().unwrap()
            && *re == e
        {
            ep.progress.lock().unwrap().release(k);
        }
    }

    /// The global batch of step `s`.
    pub fn batch(&self, s: u64) -> WindowBatch {
        let _span = forebay_core::trace::span(c"plan.window.batch");
        let (e, k) = self.locate(s);
        let mut ep = self.epoch(e);
        let (window, uses, well_formed, real) = loop {
            let mut p = ep.progress.lock().unwrap();
            if (k as usize) < p.released {
                // (a released step asked for again; the check and the read are under one lock, so a
                // release cannot come between them)
                drop(p);
                ep = self.replayed(e, k as usize);
                continue;
            }
            assert!(
                self.ensure(e, &ep, &mut p, k as usize),
                "step {s} located in epoch {e}"
            );
            let (w, u, ok) = p.batches[k as usize].clone();
            let real = match p.padded {
                Some((i, r)) if i == k as usize => r,
                _ => u.len(),
            };
            break (w, u, ok, real);
        };
        WindowBatch {
            step: s,
            epoch: e,
            window,
            uses,
            well_formed,
            real,
        }
    }

    /// Data-parallel rank `rank` of `dp`'s slice of step `s`.
    pub fn rank_batch(&self, s: u64, dp: u64, rank: u64) -> WindowBatch {
        let g = self.cfg.global_batch;
        assert!(
            dp > 0 && g.is_multiple_of(dp) && rank < dp,
            "dp size must divide the batch"
        );
        let mut b = self.batch(s);
        let n = (g / dp) as usize;
        b.uses = b.uses[rank as usize * n..(rank as usize + 1) * n].to_vec();
        b.real = b.real.saturating_sub(rank as usize * n).min(n);
        b
    }

    /// Real (not padding) uses of rank `rank` of `dp` in step `s` (see [`WindowBatch::real`]).
    pub fn valid(&self, s: u64, dp: u64, rank: u64) -> u64 {
        self.rank_batch(s, dp, rank).real as u64
    }

    /// Block reads of epoch `e`'s window `w`: (block, read index within the block).
    pub fn window_reads(&self, e: u32, w: u32) -> Vec<(u32, u32)> {
        let ep = self.epoch(e);
        let (a, b) = (
            ep.window_starts[w as usize],
            ep.window_starts[w as usize + 1],
        );
        ep.reads[a as usize..b as usize].to_vec()
    }

    /// Read indices of epoch `e`'s window `w` (index into the epoch's read schedule).
    pub fn window_read_range(&self, e: u32, w: u32) -> std::ops::Range<u32> {
        let ep = self.epoch(e);
        ep.window_starts[w as usize]..ep.window_starts[w as usize + 1]
    }

    /// The window of epoch `e` that read `read` belongs to.
    pub fn window_of_read(&self, e: u32, read: u32) -> u32 {
        let ep = self.epoch(e);
        (ep.window_starts.partition_point(|&a| a <= read) - 1) as u32
    }

    /// Windows in epoch `e`.
    pub fn windows(&self, e: u32) -> u32 {
        (self.epoch(e).window_starts.len() - 1) as u32
    }

    /// First global step of epoch `e`.
    pub fn epoch_start(&self, e: u32) -> u64 {
        loop {
            let (len, last) = {
                let st = self.starts.lock().unwrap();
                if st.len() > e as usize {
                    return st[e as usize];
                }
                (st.len(), *st.last().unwrap())
            };
            let n = self.epoch_steps((len - 1) as u32);
            let mut st = self.starts.lock().unwrap();
            if st.len() == len {
                st.push(last + n);
            }
        }
    }

    /// Epoch `e`'s statistics: composes the whole epoch (iteration composes only what it reads).
    /// The real uses epoch `e` delivers over every rank (a `Last::Partial` end's padding left out).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        (self.epoch_start(e)..self.epoch_start(e + 1))
            .map(|s| self.valid(s, 1, 0))
            .sum()
    }

    pub fn epoch_stats(&self, e: u32) -> EpochStats {
        let ep = self.epoch(e);
        let mut p = ep.progress.lock().unwrap();
        self.complete(e, &ep, &mut p);
        p.stats.clone()
    }

    /// Epoch `e`'s read schedule and windows (cheap: a pass over the blocks); its batches are
    /// composed on demand, window by window (Epoch::progress).
    fn prologue(&self, e: u32) -> Epoch {
        let _span = forebay_core::trace::span(c"plan.window.epoch");
        let (cfg, lay) = (&self.cfg, &self.layout);
        let (seed, g) = (cfg.seed, cfg.global_batch as usize);
        let r = cfg.reuse.max(1) as u64;
        // Reads per block.
        let mut reads: Vec<(u32, u32)> = Vec::new();
        for b in 0..lay.blocks() {
            let m = lay
                .block_units(b)
                .map(|u| self.copies(e, u))
                .max()
                .unwrap_or(0)
                .div_ceil(r);
            reads.extend((0..m as u32).map(|j| (b as u32, j)));
        }
        shuffle(&mut reads, seed, e, 0, 0x7265_6164);
        let mut stats = EpochStats {
            reads: reads.len() as u64,
            ..Default::default()
        };
        // Windows by pool bytes, each holding at least a global batch of uses: with sparse weights
        // (most units excluded) a pool-sized window can hold fewer uses than one batch, and its
        // leftovers would be carried window after window, past residency.
        let uses_of = |b: u32, j: u32| -> u64 {
            let units = lay.block_units(b as usize);
            let m = units
                .clone()
                .map(|u| self.copies(e, u))
                .max()
                .unwrap_or(0)
                .div_ceil(r)
                .max(1);
            units
                .map(|u| {
                    let c = self.copies(e, u);
                    let off = bits(seed, e, u as u32, (u >> 32) as u32, 0x6f66_6673)[0] as u64 % m;
                    let jj = (j as u64 + off) % m;
                    c / m + u64::from(jj < c % m)
                })
                .sum()
        };
        let mut window_starts = vec![0u32];
        let (mut acc, mut acc_uses) = (0u64, 0u64);
        for (i, &(b, j)) in reads.iter().enumerate() {
            let sz = lay.block_bytes(b as usize);
            stats.read_bytes += sz;
            if acc > 0 && acc + sz > cfg.pool_bytes && acc_uses >= g as u64 {
                window_starts.push(i as u32);
                acc = 0;
                acc_uses = 0;
            }
            acc += sz;
            acc_uses += uses_of(b, j);
        }
        window_starts.push(reads.len() as u32);
        stats.windows = (window_starts.len() - 1) as u32;
        Epoch {
            reads,
            window_starts,
            progress: Mutex::new(Progress {
                stats,
                ..Default::default()
            }),
        }
    }

    /// Compose epoch `e`'s next window into `p` (its batches appended; uses carried on).
    fn compose_window(&self, e: u32, ep: &Epoch, p: &mut Progress) {
        let _span = forebay_core::trace::span(c"plan.window.compose");
        let (cfg, lay) = (&self.cfg, &self.layout);
        let (seed, g) = (cfg.seed, cfg.global_batch as usize);
        let r = cfg.reuse.max(1) as u64;
        let (reads, window_starts) = (&ep.reads, &ep.window_starts);
        let w = p.next_window;
        p.next_window += 1;
        let Progress {
            batches,
            stats,
            carry,
            prev_placed,
            first,
            copy_next,
            ..
        } = p;
        let (a, z) = (window_starts[w as usize], window_starts[w as usize + 1]);
        if copy_next.is_empty() {
            *copy_next = vec![0; lay.units() as usize];
        }
        // The window's uses.
        let mut uses: Vec<Use> = Vec::new();
        for ri in a..z {
            let (b, j) = reads[ri as usize];
            let units = lay.block_units(b as usize);
            let m = units
                .clone()
                .map(|u| self.copies(e, u))
                .max()
                .unwrap_or(0)
                .div_ceil(r);
            for u in units {
                let c = self.copies(e, u);
                // c uses over m reads: read j gets floor or ceil, remainders at keyed offsets.
                let off = bits(seed, e, u as u32, (u >> 32) as u32, 0x6f66_6673)[0] as u64 % m;
                let jj = (j as u64 + off) % m;
                let n = c / m + u64::from(jj < c % m);
                for _ in 0..n {
                    let cp = &mut copy_next[u as usize];
                    uses.push(Use {
                        unit: u,
                        copy: *cp,
                        read: ri,
                    });
                    *cp += 1;
                }
            }
        }
        stats.uses += uses.len() as u64;
        // Phase keys: a unit's uses spread evenly over the window.
        let mut count: FastMap<u64, u32> =
            FastMap::with_capacity_and_hasher(uses.len(), Default::default());
        for x in &uses {
            *count.entry(x.unit).or_insert(0) += 1;
        }
        let mut seen: FastMap<u64, u32> =
            FastMap::with_capacity_and_hasher(count.len(), Default::default());
        let mut keyed: Vec<(f64, Use)> = uses
            .into_iter()
            .map(|x| {
                let k = count[&x.unit] as f64;
                let i = seen.entry(x.unit).or_insert(0);
                let bb = bits(
                    seed,
                    e,
                    x.unit as u32,
                    x.copy,
                    0x7068_6173 ^ (x.unit >> 32) as u32,
                );
                let key = (*i as f64 + unit_f64(bb[0], bb[1])) / k;
                *i += 1;
                (key, x)
            })
            .collect();
        keyed.sort_by(|p, q| p.0.total_cmp(&q.0));
        // Carried uses first.
        let mut order: Vec<Use> = std::mem::take(carry);
        stats.carried += order.len() as u64;
        order.extend(keyed.into_iter().map(|(_, x)| x));
        let last = w + 1 == stats.windows;
        let window_of = |r: u32| (window_starts.partition_point(|&a| a <= r) - 1) as u32;
        // Top-up donors: uses placed in the previous window whose reads are still resident
        // (that window's own reads; not the uses carried into it from the window before, which
        // the IO has evicted by now) and, for stale remainders, this window's too.
        for v in prev_placed.values_mut() {
            v.retain(|x| window_of(x.read) + cfg.carry_windows >= w);
        }
        prev_placed.retain(|_, v| !v.is_empty());
        let (made, rest, filled) = self.compose(order, g, last, prev_placed);
        stats.filled += filled;
        let mut donors: BTreeMap<u32, Vec<Use>> = prev_placed.clone();
        let mut cur_placed: BTreeMap<u32, Vec<Use>> = BTreeMap::new();
        if let Some(groups) = self.rule_groups() {
            for (uses, _) in &made {
                for x in uses {
                    donors.entry(groups[x.unit as usize]).or_default().push(*x);
                    cur_placed
                        .entry(groups[x.unit as usize])
                        .or_default()
                        .push(*x);
                }
            }
        }
        for (uses, ok) in made {
            if first.len() < g {
                first.extend(uses.iter().take(g - first.len()));
            }
            stats.well_formed += u64::from(ok);
            batches.push((w, uses, ok));
        }
        // Uses whose window would leave residency before the next window: place them now, in
        // relaxed batches (with the freshest leftovers completing the last one).
        let (stale, mut fresh): (Vec<Use>, Vec<Use>) = rest
            .into_iter()
            .partition(|x| window_of(x.read) + cfg.carry_windows <= w);
        let strict = matches!(
            &cfg.rule,
            Rule::Homogeneous {
                policy: Policy::Strict,
                ..
            } | Rule::Distinct {
                policy: Policy::Strict,
                ..
            } | Rule::PerBatch {
                policy: Policy::Strict,
                ..
            }
        );
        if strict {
            stats.dropped += stale.len() as u64;
        } else if !stale.is_empty() {
            // As at the epoch's end: top up groups' remainders (Homogeneous / PerBatch), relax
            // the rest; a remainder shorter than a batch is completed by the freshest uses.
            // Groups are first completed from fresh uses of the same group (still resident:
            // other rows), so repeats of the stale uses themselves are the last resort.
            let n_stale = stale.len() as u64;
            let mut stale = stale;
            self.borrow_fresh(&mut stale, &mut fresh, g);
            let (made, rest, filled) = self.compose(stale, g, true, &donors);
            stats.filled += filled;
            for (uses, ok) in made {
                stats.well_formed += u64::from(ok);
                batches.push((w, uses, ok));
            }
            let mut forced = rest;
            let pad = (g - forced.len() % g) % g;
            if !forced.is_empty() {
                let take = pad.min(fresh.len());
                forced.extend(fresh.drain(..take));
            }
            let mut it = forced.chunks_exact(g);
            for c in it.by_ref() {
                let ok = self.well_formed(c);
                stats.well_formed += u64::from(ok);
                batches.push((w, c.to_vec(), ok));
            }
            stats.forced += n_stale;
            fresh.splice(0..0, it.remainder().iter().cloned());
        }
        *carry = fresh;
        *prev_placed = cur_placed;
    }

    /// Epoch `e`'s end (after its last window): the leftovers' batches; the epoch is complete.
    fn finish(&self, p: &mut Progress) {
        let (cfg, g) = (&self.cfg, self.cfg.global_batch as usize);
        let Progress {
            batches,
            stats,
            carry,
            first,
            padded,
            ..
        } = &mut *p;
        // Leftovers of the last window: a partial batch, completed from the most recent full batch
        // (its reads are still resident; the epoch's first uses were read windows ago), or from the
        // leftovers themselves when the epoch made no batch.
        let recent: Vec<Use> = batches.last().map(|b| b.1.clone()).unwrap_or_default();
        let mut rest = std::mem::take(carry);
        match &cfg.rule {
            Rule::None => {}
            Rule::Homogeneous { policy, .. }
            | Rule::Distinct { policy, .. }
            | Rule::PerBatch { policy, .. }
                if *policy == Policy::Strict =>
            {
                stats.dropped += rest.len() as u64;
                rest.clear();
            }
            _ => {}
        }
        while !rest.is_empty() {
            let take = rest.len().min(g);
            let mut b: Vec<Use> = rest.drain(..take).collect();
            let need = g - b.len();
            if need > 0 && self.last == Last::Drop && !batches.is_empty() {
                stats.dropped += b.len() as u64;
                continue;
            }
            if need > 0 && self.last == Last::Partial {
                *padded = Some((batches.len(), b.len()));
            }
            if need > 0 {
                stats.filled += need as u64;
                let src = if recent.is_empty() {
                    b.clone()
                } else {
                    recent.clone()
                };
                b.extend(src.iter().cycle().take(need));
            }
            let ok = self.well_formed(&b);
            stats.well_formed += u64::from(ok);
            batches.push((stats.windows.saturating_sub(1), b, ok));
        }
        if batches.is_empty() {
            // Strict dropped everything: one batch from the epoch's first uses keeps steps defined.
            let b: Vec<Use> = first.iter().cycle().take(g).cloned().collect();
            batches.push((0, b, false));
        }
        stats.steps = batches.len() as u64;
        p.done = true;
    }

    /// Move into `stale` the fresh uses that complete its groups (Homogeneous: to a multiple of
    /// the batch, PerBatch: of k), preferring rows the group's stale uses do not have.
    fn borrow_fresh(&self, stale: &mut Vec<Use>, fresh: &mut Vec<Use>, g: usize) {
        let (groups, unit) = match &self.cfg.rule {
            Rule::Homogeneous { groups, .. } => (groups, g),
            Rule::PerBatch { groups, k, .. } => (groups, *k as usize),
            _ => return,
        };
        let mut need: BTreeMap<u32, usize> = BTreeMap::new();
        let mut have: BTreeMap<u32, std::collections::BTreeSet<u64>> = BTreeMap::new();
        for x in stale.iter() {
            let gr = groups[x.unit as usize];
            *need.entry(gr).or_insert(0) += 1;
            have.entry(gr).or_default().insert(x.unit);
        }
        for n in need.values_mut() {
            *n = (unit - *n % unit) % unit;
        }
        // Two passes: rows the group lacks first, then any (a repeat of a fresh use is still a
        // different use).
        for pass in 0..2 {
            let mut keep = Vec::with_capacity(fresh.len());
            for x in fresh.drain(..) {
                let gr = groups[x.unit as usize];
                let new_row = have.get(&gr).is_none_or(|h| !h.contains(&x.unit));
                match need.get_mut(&gr) {
                    Some(n) if *n > 0 && (pass == 1 || new_row) => {
                        *n -= 1;
                        have.entry(gr).or_default().insert(x.unit);
                        stale.push(x);
                    }
                    _ => keep.push(x),
                }
            }
            *fresh = keep;
        }
    }

    /// Does `b` satisfy the rule?
    fn well_formed(&self, b: &[Use]) -> bool {
        match &self.cfg.rule {
            Rule::None => true,
            Rule::Homogeneous { groups, .. } => b
                .iter()
                .all(|x| groups[x.unit as usize] == groups[b[0].unit as usize]),
            Rule::Distinct { groups, .. } => {
                let mut s = std::collections::BTreeSet::new();
                b.iter().all(|x| s.insert(groups[x.unit as usize]))
            }
            Rule::PerBatch { groups, k, .. } => {
                let mut c: BTreeMap<u32, u32> = BTreeMap::new();
                for x in b {
                    *c.entry(groups[x.unit as usize]).or_insert(0) += 1;
                }
                c.values().all(|&n| n == *k)
            }
        }
    }

    /// Batches from `order` under the rule; returns (batches, leftovers). The last window of an epoch
    /// relaxes Carry (nothing to carry into); Relax places leftovers in rule-breaking batches; Strict
    /// returns them as leftovers (dropped by the caller at the epoch's end, carried before it).
    /// Groups of the rule's attribute (Homogeneous / PerBatch), else None.
    fn rule_groups(&self) -> Option<&Arc<Vec<u32>>> {
        match &self.cfg.rule {
            Rule::Homogeneous { groups, .. } | Rule::PerBatch { groups, .. } => Some(groups),
            _ => None,
        }
    }

    /// `need` uses to top up `part` (a group's remainder): uses of other rows of the group placed
    /// this window (`placed`, then `donors`), each row once; repeats of `part` only if those run out.
    fn top_up(
        part: &[Use],
        need: usize,
        placed: Option<&Vec<Use>>,
        donors: Option<&Vec<Use>>,
    ) -> Vec<Use> {
        let mut have: std::collections::BTreeSet<u64> = part.iter().map(|x| x.unit).collect();
        let mut top = Vec::with_capacity(need);
        for x in placed
            .into_iter()
            .chain(donors)
            .flat_map(|v| v.iter().rev())
        {
            if top.len() == need {
                break;
            }
            if have.insert(x.unit) {
                top.push(*x);
            }
        }
        let short = need - top.len();
        top.extend(part.iter().cycle().take(short).cloned());
        top
    }

    fn compose(
        &self,
        order: Vec<Use>,
        g: usize,
        last: bool,
        donors: &BTreeMap<u32, Vec<Use>>,
    ) -> Composed {
        let mut out: Vec<(Vec<Use>, bool)> = Vec::new();
        // Uses placed by this call, by group (top-up donors).
        let mut placed: BTreeMap<u32, Vec<Use>> = BTreeMap::new();
        match &self.cfg.rule {
            Rule::None => {
                let mut it = order.chunks_exact(g);
                for c in it.by_ref() {
                    out.push((c.to_vec(), true));
                }
                (out, it.remainder().to_vec(), 0)
            }
            Rule::Homogeneous { groups, policy } => {
                let mut q: BTreeMap<u32, Vec<Use>> = BTreeMap::new();
                // Batches emitted as groups fill, in fill order.
                for x in order {
                    let v = q.entry(groups[x.unit as usize]).or_default();
                    v.push(x);
                    if v.len() >= g {
                        // g different rows when the group has them (else the oldest g).
                        let mut d: VecDeque<Use> = std::mem::take(v).into();
                        let b = if distinct_units(&d) >= g {
                            take_distinct(&mut d, g)
                        } else {
                            d.drain(..g).collect()
                        };
                        *v = d.into();
                        placed
                            .entry(groups[b[0].unit as usize])
                            .or_default()
                            .extend(b.iter().copied());
                        out.push((b, true));
                    }
                }
                let mut filled = 0u64;
                if last && *policy == Policy::Carry {
                    // Top each group's remainder up to a batch from its own uses.
                    for (gr, v) in q
                        .iter_mut()
                        .filter(|(_, v)| !v.is_empty() && 2 * v.len() >= g)
                    {
                        let need = g - v.len();
                        let top = Self::top_up(v, need, placed.get(gr), donors.get(gr));
                        filled += need as u64;
                        v.extend(top);
                        out.push((std::mem::take(v), true));
                    }
                }
                let rest: Vec<Use> = q.into_values().flatten().collect();
                let (out, rest) = self.leftovers(out, rest, g, *policy, last);
                (out, rest, filled)
            }
            Rule::Distinct { groups, policy } => {
                let mut pending: VecDeque<Use> = order.into();
                loop {
                    let mut b = Vec::with_capacity(g);
                    let mut used = std::collections::BTreeSet::new();
                    let mut skipped = VecDeque::new();
                    while b.len() < g {
                        let Some(x) = pending.pop_front() else { break };
                        if used.insert(groups[x.unit as usize]) {
                            b.push(x);
                        } else {
                            skipped.push_back(x);
                        }
                    }
                    // Skipped uses go first next time.
                    skipped.extend(pending);
                    pending = skipped;
                    if b.len() < g {
                        let mut rest: Vec<Use> = b;
                        rest.extend(pending);
                        let (out, rest) = self.leftovers(out, rest, g, *policy, last);
                        return (out, rest, 0);
                    }
                    out.push((b, true));
                }
            }
            Rule::PerBatch { groups, k, policy } => {
                let (k, p) = (*k as usize, g / *k as usize);
                // Per group, its pending uses; groups ready once they hold k.
                let mut q: BTreeMap<u32, VecDeque<Use>> = BTreeMap::new();
                let mut first_seen: BTreeMap<u32, usize> = BTreeMap::new();
                for (i, x) in order.into_iter().enumerate() {
                    let gr = groups[x.unit as usize];
                    first_seen.entry(gr).or_insert(i);
                    q.entry(gr).or_default().push_back(x);
                }
                // Each group's distinct pending rows, kept current from per-unit counts as uses
                // are taken (recounting every group per batch made composing a 10^7-sample epoch
                // of 500 labels take 53 s before the first batch).
                let mut counts: BTreeMap<u32, FastMap<u64, u32>> = BTreeMap::new();
                for (&gr, v) in &q {
                    let c = counts.entry(gr).or_default();
                    for x in v {
                        *c.entry(x.unit).or_insert(0) += 1;
                    }
                }
                let mut distinct: BTreeMap<u32, usize> =
                    counts.iter().map(|(&gr, c)| (gr, c.len())).collect();
                loop {
                    // The p ready groups (k distinct rows pending) whose oldest use came first.
                    let mut ready: Vec<(usize, u32)> = distinct
                        .iter()
                        .filter(|&(_, &d)| d >= k)
                        .map(|(&gr, _)| (first_seen[&gr], gr))
                        .collect();
                    if ready.len() < p {
                        break;
                    }
                    ready.sort();
                    let mut b = Vec::with_capacity(g);
                    for &(_, gr) in ready.iter().take(p) {
                        let v = q.get_mut(&gr).unwrap();
                        // k different rows (a read's several uses would otherwise sit together).
                        let part = take_distinct(v, k);
                        let c = counts.get_mut(&gr).unwrap();
                        for x in &part {
                            let n = c.get_mut(&x.unit).unwrap();
                            *n -= 1;
                            if *n == 0 {
                                c.remove(&x.unit);
                            }
                        }
                        distinct.insert(gr, c.len());
                        placed.entry(gr).or_default().extend(part.iter().copied());
                        b.extend(part);
                        // Re-age the group: its next uses wait behind other groups.
                        first_seen.insert(gr, usize::MAX / 2 + out.len());
                    }
                    out.push((b, true));
                }
                let mut filled = 0u64;
                if last && *policy == Policy::Carry {
                    // Top up groups short of k, then batch p groups at a time: a remainder of at
                    // least half of k, or any remainder whose group has enough other resident rows
                    // placed (the top-up is then other rows, not repeats).
                    let others = |gr: &u32, v: &VecDeque<Use>| {
                        let have: std::collections::BTreeSet<u64> =
                            v.iter().map(|x| x.unit).collect();
                        let mut s = std::collections::BTreeSet::new();
                        placed
                            .get(gr)
                            .into_iter()
                            .chain(donors.get(gr))
                            .flatten()
                            .filter(|x| !have.contains(&x.unit) && s.insert(x.unit))
                            .count()
                    };
                    // Rounds: a group's second copy of a row cannot join the batch its first
                    // copy went to; it waits for the next round's batch.
                    loop {
                        let mut progressed = false;
                        let mut ready: Vec<(usize, u32)> = q
                            .iter()
                            .filter(|(gr, v)| {
                                !v.is_empty()
                                    && (2 * distinct_units(v) >= k
                                        || others(gr, v) >= k - distinct_units(v).min(k))
                            })
                            .map(|(&gr, _)| (first_seen[&gr], gr))
                            .collect();
                        ready.sort();
                        // A last chunk of fewer than p groups is completed with whole groups of other
                        // resident rows (k each, counted as filled), so it is well-formed too.
                        let short = ready.len() % p;
                        let mut extra: Vec<u32> = Vec::new();
                        if short > 0 {
                            let in_chunk: std::collections::BTreeSet<u32> =
                                ready[ready.len() - short..].iter().map(|x| x.1).collect();
                            let mut cands: Vec<u32> =
                                placed.keys().chain(donors.keys()).copied().collect();
                            cands.sort_unstable();
                            cands.dedup();
                            for gr in cands {
                                if extra.len() + short == p {
                                    break;
                                }
                                if in_chunk.contains(&gr) {
                                    continue;
                                }
                                let rows = Self::top_up(&[], k, placed.get(&gr), donors.get(&gr));
                                let distinct: std::collections::BTreeSet<u64> =
                                    rows.iter().map(|x| x.unit).collect();
                                if rows.len() == k && distinct.len() == k {
                                    extra.push(gr);
                                }
                            }
                        }
                        let complete = extra.len() + short == p;
                        for chunk in ready.chunks(p).filter(|c| c.len() == p || complete) {
                            let mut b = Vec::with_capacity(g);
                            for &(_, gr) in chunk {
                                let v = q.get_mut(&gr).unwrap();
                                // Its distinct rows (a second copy of a row waits), then the top-up.
                                let take = distinct_units(v).min(k);
                                let mut part: Vec<Use> = take_distinct(v, take);
                                let need = k - part.len();
                                let top =
                                    Self::top_up(&part, need, placed.get(&gr), donors.get(&gr));
                                filled += need as u64;
                                part.extend(top);
                                b.extend(part);
                            }
                            if chunk.len() < p {
                                for gr in &extra {
                                    b.extend(Self::top_up(&[], k, placed.get(gr), donors.get(gr)));
                                    filled += k as u64;
                                }
                            }
                            out.push((b, true));
                            progressed = true;
                        }
                        if !progressed {
                            break;
                        }
                    }
                }
                let rest: Vec<Use> = q.into_values().flatten().collect();
                let (out, rest) = self.leftovers(out, rest, g, *policy, last);
                (out, rest, filled)
            }
        }
    }

    fn leftovers(
        &self,
        mut out: Vec<(Vec<Use>, bool)>,
        rest: Vec<Use>,
        g: usize,
        policy: Policy,
        last: bool,
    ) -> (Vec<(Vec<Use>, bool)>, Vec<Use>) {
        let relax = policy == Policy::Relax || (policy == Policy::Carry && last);
        if !relax {
            return (out, rest);
        }
        let mut it = rest.chunks_exact(g);
        for c in it.by_ref() {
            let ok = self.well_formed(c);
            out.push((c.to_vec(), ok));
        }
        (out, it.remainder().to_vec())
    }
}

/// Distinct units among pending uses.
fn distinct_units(v: &VecDeque<Use>) -> usize {
    let mut s = FastSet::with_capacity_and_hasher(v.len(), FastBuild::default());
    v.iter().filter(|x| s.insert(x.unit)).count()
}

/// The first `k` uses of distinct units, removed from `v` (the others keep their order); the
/// caller made sure `v` has `k` distinct units.
fn take_distinct(v: &mut VecDeque<Use>, k: usize) -> Vec<Use> {
    // Scan only until k distinct units are found (usually near the front), then remove those
    // positions in place: rebuilding the whole queue per batch dominated window composition.
    // (Small k: a scan of the taken uses beats hashing.)
    let mut seen =
        FastSet::with_capacity_and_hasher(if k > 16 { k } else { 0 }, FastBuild::default());
    let mut at: Vec<usize> = Vec::with_capacity(k);
    for (i, x) in v.iter().enumerate() {
        if at.len() == k {
            break;
        }
        let new = if k > 16 {
            seen.insert(x.unit)
        } else {
            !at.iter().any(|&j| v[j].unit == x.unit)
        };
        if new {
            at.push(i);
        }
    }
    let take: Vec<Use> = at.iter().map(|&i| v[i]).collect();
    for &i in at.iter().rev() {
        v.remove(i);
    }
    take
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(
        n: u64,
        block: u64,
        weights: Option<Vec<f64>>,
        reuse: u32,
        pool: u64,
        rule: Rule,
    ) -> WindowPlan {
        let layout = Layout::runs(n, block, &vec![1u64 << 20; n as usize]);
        let repeats = match weights {
            Some(w) => Repeats::weighted(&w),
            None => Repeats::once(n),
        };
        WindowPlan::new(
            WindowConfig {
                seed: 7,
                global_batch: 16,
                reuse,
                pool_bytes: pool << 20,
                rule,
                carry_windows: 1,
            },
            layout,
            repeats,
        )
    }

    fn epoch_uses(p: &WindowPlan, e: u32) -> Vec<Use> {
        let start: u64 = (0..e).map(|k| p.epoch_steps(k)).sum();
        (start..start + p.epoch_steps(e))
            .flat_map(|s| p.batch(s).uses)
            .collect()
    }

    /// Composing windows on demand (iteration) gives the batches a fully composed epoch has, also
    /// across epochs and when statistics are asked for midway.
    #[test]
    fn lazy_composition_equals_complete() {
        let groups = Arc::new((0..3000u32).map(|u| u / 37 % 25).collect::<Vec<_>>());
        for rule in [
            Rule::None,
            Rule::PerBatch {
                groups: groups.clone(),
                k: 4,
                policy: Policy::Carry,
            },
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Carry,
            },
        ] {
            let mk = || plan(3000, 40, None, 2, 64, rule.clone());
            let full = mk();
            let n = full.epoch_steps(0) + full.epoch_steps(1);
            let want: Vec<_> = (0..n).map(|s| full.batch(s)).collect();
            // Lazy: steps in order, nothing counted first.
            let lazy = mk();
            for (s, w) in want.iter().enumerate() {
                let b = lazy.batch(s as u64);
                assert_eq!(
                    (b.epoch, b.window, &b.uses, b.well_formed),
                    (w.epoch, w.window, &w.uses, w.well_formed)
                );
            }
            // Midway statistics, then the rest.
            let mid = mk();
            for (s, w) in want.iter().enumerate().take(want.len() / 3) {
                assert_eq!(mid.batch(s as u64).uses, w.uses);
            }
            assert_eq!(mid.epoch_stats(0).steps, full.epoch_stats(0).steps);
            for (s, w) in want.iter().enumerate().skip(want.len() / 3) {
                assert_eq!(mid.batch(s as u64).uses, w.uses);
            }
            // A step's batch needs only its windows: step 0 composes less than the whole epoch.
            let first = mk();
            first.batch(0);
            let ep = first.epoch(0);
            let p = ep.progress.lock().unwrap();
            assert!(
                !p.done && p.next_window < p.stats.windows,
                "step 0 composed the whole epoch"
            );
        }
    }

    /// Readers of the next epoch (read-ahead) do not evict the epoch being delivered: going back to it finds its
    /// composition where it was, instead of composing it again.
    #[test]
    fn read_ahead_into_the_next_epoch_keeps_this_one() {
        let p = plan(3000, 40, None, 2, 64, Rule::None);
        let e1 = p.epoch_start(1);
        p.batch(0);
        let ep0 = p.epoch(0);
        let windows0 = ep0.progress.lock().unwrap().next_window;
        assert!(windows0 > 0);
        for s in [e1, e1 + 1, 1, e1 + 2, 2] {
            p.batch(s);
        }
        assert!(Arc::ptr_eq(&ep0, &p.epoch(0)), "epoch 0 was composed again");
        assert!(ep0.progress.lock().unwrap().next_window >= windows0);
        // (Three epochs kept: reading a fourth evicts the lowest.)
        let e3 = p.epoch_start(3);
        p.batch(e3);
        assert!(!Arc::ptr_eq(&ep0, &p.epoch(0)));
    }

    /// Releasing delivered steps frees their uses; asking for one again recomposes the same batch.
    #[test]
    fn released_steps_recompose_the_same_batches() {
        let full = plan(3000, 40, None, 2, 64, Rule::None);
        let n = full.epoch_steps(0) + full.epoch_steps(1);
        let want: Vec<_> = (0..n).map(|s| full.batch(s).uses).collect();
        let p = plan(3000, 40, None, 2, 64, Rule::None);
        for s in 0..n {
            assert_eq!(p.batch(s).uses, want[s as usize]);
            if s >= 3 {
                p.release_before(s - 2);
            }
        }
        let ep = p.epoch(1);
        let pr = ep.progress.lock().unwrap();
        assert!(pr.released > 0 && pr.batches[..pr.released].iter().all(|b| b.1.is_empty()));
        drop(pr);
        for s in [0, 5, n / 2] {
            assert_eq!(p.batch(s).uses, want[s as usize], "step {s} after release");
        }
    }

    /// A second pass composes the epoch again once, not for every step, and frees what it delivered.
    #[test]
    fn a_second_pass_composes_the_epoch_once() {
        let p = plan(3000, 40, None, 2, 64, Rule::None);
        let n = p.epoch_steps(0);
        assert!(n > 20);
        let first: Vec<_> = (0..n)
            .map(|s| {
                p.release_before(s);
                p.batch(s).uses
            })
            .collect();
        let replay = || p.replay.lock().unwrap().as_ref().map(|(_, ep)| ep.clone());
        assert!(replay().is_none());
        assert_eq!(p.batch(0).uses, first[0]);
        let ep = replay().expect("the second pass has an epoch of its own");
        for s in 1..n - 1 {
            p.release_before(s);
            assert_eq!(p.batch(s).uses, first[s as usize], "step {s}");
            assert!(
                Arc::ptr_eq(&ep, &replay().unwrap()),
                "composed again at step {s}"
            );
        }
        assert!(ep.progress.lock().unwrap().released > 10);
        // A third pass starts behind the second.
        assert_eq!(p.batch(0).uses, first[0]);
        assert!(!Arc::ptr_eq(&ep, &replay().unwrap()));
    }

    /// Every use of a batch was read in its window or the one before (the reader keeps two).
    #[test]
    fn uses_stay_within_carry_with_sparse_weights() {
        // 50k units, 1 in 50 kept (where=), blocks of 36 units, windows of 16 blocks, reuse 2.
        let n = 50_000u64;
        let w: Vec<f64> = (0..n)
            .map(|u| if (u * 7919) % 50 == 0 { 1.0 } else { 0.0 })
            .collect();
        for reuse in [1u32, 2] {
            let p = plan(n, 36, Some(w.clone()), reuse, 16 * 36, Rule::None);
            for e in 0..3 {
                let start = p.epoch_start(e);
                for s in start..start + p.epoch_steps(e) {
                    let b = p.batch(s);
                    for x in &b.uses {
                        let rw = p.window_of_read(b.epoch, x.read);
                        assert!(
                            rw + 1 >= b.window && rw <= b.window,
                            "reuse {reuse} epoch {e} step {s}: use of unit {} read {} in window {rw}, batch window {}",
                            x.unit,
                            x.read,
                            b.window
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn classic_layout_uses_every_unit_once() {
        let p = plan(1000, 1, None, 1, 64, Rule::None);
        let st = p.epoch_stats(0);
        assert_eq!(st.reads, 1000);
        assert_eq!(st.uses, 1000);
        let mut units: Vec<u64> = epoch_uses(&p, 0).iter().map(|x| x.unit).collect();
        assert_eq!(units.len() as u64, 63 * 16); // 1000 -> 63 batches; 8 filled from the start
        units.sort();
        units.dedup();
        assert_eq!(units.len(), 1000);
        assert_eq!(st.filled, 8);
    }

    #[test]
    fn deterministic_and_query_order_free() {
        let w: Vec<f64> = (0..500)
            .map(|i| if i % 50 == 0 { 8.0 } else { 1.0 })
            .collect();
        let a = plan(500, 10, Some(w.clone()), 4, 32, Rule::None);
        let b = plan(500, 10, Some(w), 4, 32, Rule::None);
        let n = a.epoch_steps(0) + a.epoch_steps(1);
        // a forwards, b backwards (cache reset between epochs): identical.
        let fa: Vec<_> = (0..n).map(|s| a.batch(s)).collect();
        let fb: Vec<_> = (0..n)
            .rev()
            .map(|s| b.batch(s))
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        assert_eq!(fa, fb);
    }

    #[test]
    fn reuse_cuts_reads_and_keeps_copies_exact() {
        // 10 heavily oversampled units (8 copies) in blocks of 10 units.
        let w: Vec<f64> = (0..500)
            .map(|i| if i % 50 == 0 { 8.0 } else { 1.0 })
            .collect();
        for reuse in [1u32, 2, 4, 8] {
            let p = plan(500, 10, Some(w.clone()), reuse, 32, Rule::None);
            let st = p.epoch_stats(0);
            let reads_expected: u64 = (0..50)
                .map(|b| {
                    if b % 5 == 0 {
                        8u64.div_ceil(reuse as u64)
                    } else {
                        1
                    }
                })
                .sum();
            assert_eq!(st.reads, reads_expected, "reuse {reuse}");
            assert_eq!(st.uses, 10 * 8 + 490);
            // Every use of the epoch (before fill) appears once: copies exact.
            let uses = epoch_uses(&p, 0);
            let mut c: BTreeMap<u64, u64> = BTreeMap::new();
            for x in &uses[..st.uses as usize] {
                *c.entry(x.unit).or_insert(0) += 1;
            }
            for u in 0..500u64 {
                let want = if u % 50 == 0 { 8 } else { 1 };
                assert_eq!(
                    c.get(&u).copied().unwrap_or(0),
                    want,
                    "unit {u} reuse {reuse}"
                );
            }
        }
    }

    #[test]
    fn windows_fit_the_pool() {
        let p = plan(400, 8, None, 1, 64, Rule::None);
        let st = p.epoch_stats(0);
        for w in 0..st.windows {
            let bytes: u64 = p
                .window_reads(0, w)
                .iter()
                .map(|&(b, _)| p.layout().block_bytes(b as usize))
                .sum();
            assert!(bytes <= 64 << 20, "window {w}: {bytes}");
        }
    }

    #[test]
    fn repeated_uses_spread_across_the_window() {
        // One unit with 8 copies, read once (reuse 8), in a big window: its uses land in 8 different
        // batches, roughly evenly spaced.
        let mut w = vec![1.0; 256];
        w[0] = 8.0;
        let p = plan(256, 16, Some(w), 8, 1 << 10, Rule::None);
        let steps: Vec<u64> = (0..p.epoch_steps(0))
            .filter(|&s| p.batch(s).uses.iter().any(|x| x.unit == 0))
            .collect();
        assert_eq!(steps.len(), 8, "{steps:?}");
        let gaps: Vec<u64> = steps.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.iter().all(|&g| g >= 1), "{gaps:?}");
    }

    /// Every use of every batch reads a resident window: the batch's own or the one before.
    fn assert_resident(p: &WindowPlan) {
        for s in 0..p.epoch_steps(0) {
            let b = p.batch(s);
            for x in &b.uses {
                let rw = p.window_of_read(0, x.read);
                assert!(
                    rw <= b.window && rw + 1 >= b.window,
                    "step {s}: a read of window {rw} in a batch of window {}",
                    b.window
                );
            }
        }
    }

    #[test]
    fn perbatch_uses_stay_resident_with_clustered_groups_and_heavy_reuse() {
        // The metric-learning bench's shape: 1000 classes stored contiguously (class folders),
        // ~150 rows each, Balance x large epoch (~13 uses per row, reuse 8), P x K = 64 x 4.
        let n = 150_000u64;
        let groups: Arc<Vec<u32>> = Arc::new((0..n).map(|u| (u / 150) as u32).collect());
        let w: Vec<f64> = (0..n).map(|u| 13.0 + (u % 7) as f64 / 7.0).collect();
        let layout = Layout::runs(n, 90, &vec![180_000u64; n as usize]);
        let p = WindowPlan::new(
            WindowConfig {
                seed: 0,
                global_batch: 256,
                reuse: 8,
                pool_bytes: 256 << 20,
                rule: Rule::PerBatch {
                    groups,
                    k: 4,
                    policy: Policy::Carry,
                },
                carry_windows: 1,
            },
            layout,
            Repeats::weighted(&w),
        );
        assert_resident(&p);
    }

    #[test]
    fn perbatch_batches_hold_distinct_rows() {
        // 1000 groups x 50 units, interleaved; 4% oversampled (two uses of a unit sit together in
        // its window); P x K = 16 x 4. A batch takes k different rows per group, and remainders are
        // topped up from other resident rows of the group, not repeats of the remainder.
        let n = 50_000u64;
        let groups: Arc<Vec<u32>> = Arc::new((0..n as u32).map(|u| (u * 7919) % 1000).collect());
        let w: Vec<f64> = (0..n)
            .map(|u| if u % 25 == 0 { 2.0 } else { 1.0 })
            .collect();
        let layout = Layout::runs(n, 16, &vec![50_000u64; n as usize]);
        let p = WindowPlan::new(
            WindowConfig {
                seed: 7,
                global_batch: 64,
                reuse: 8,
                pool_bytes: 256 << 20,
                rule: Rule::PerBatch {
                    groups,
                    k: 4,
                    policy: Policy::Carry,
                },
                carry_windows: 1,
            },
            layout,
            Repeats::weighted(&w),
        );
        let st = p.epoch_stats(0);
        let mut dups = 0;
        for s in 0..p.epoch_steps(0) {
            let b = p.batch(s);
            let mut seen = std::collections::BTreeSet::new();
            dups += b.uses.iter().filter(|x| !seen.insert(x.unit)).count();
            // Every use's read is resident: the batch's window or the one before (the IO keeps
            // two; a top-up donor carried from older windows panicked the window IO).
            for x in &b.uses {
                let rw = p.window_of_read(0, x.read);
                assert!(
                    rw <= b.window && rw + 1 >= b.window,
                    "step {s}: read of window {rw} in window {}",
                    b.window
                );
            }
        }
        // (Was 1,897 repeated rows from 1,888 top-ups, 98% well-formed; what remains comes from
        // forced uses at window boundaries and the epoch's end.)
        assert!(
            dups * 1000 < st.uses as usize,
            "{dups} repeated rows ({st:?})"
        );
        assert!(st.well_formed * 100 >= st.steps * 99, "{st:?}");
    }

    #[test]
    fn rules_hold_for_most_batches() {
        let groups: Arc<Vec<u32>> = Arc::new((0..2000u32).map(|u| u / 40).collect()); // 50 groups of 40
        for rule in [
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Carry,
            },
            Rule::Distinct {
                groups: groups.clone(),
                policy: Policy::Carry,
            },
            Rule::PerBatch {
                groups: groups.clone(),
                k: 4,
                policy: Policy::Carry,
            },
        ] {
            // Groups aligned to blocks (as a primed dataset lays them out) and a pool holding more groups than
            // a batch needs (Distinct: 16, PerBatch: 4): rules hold within residency.
            let p = plan(2000, 40, None, 1, 1024, rule.clone());
            let st = p.epoch_stats(0);
            let share = st.well_formed as f64 / st.steps as f64;
            assert!(share > 0.9, "{rule:?}: {share} ({st:?})");
        }
    }

    #[test]
    fn strict_drops_and_relax_marks() {
        let groups: Arc<Vec<u32>> = Arc::new((0..300u32).map(|u| u % 7).collect());
        let strict = plan(
            300,
            10,
            None,
            1,
            64,
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Strict,
            },
        );
        let relax = plan(
            300,
            10,
            None,
            1,
            64,
            Rule::Homogeneous {
                groups,
                policy: Policy::Relax,
            },
        );
        let (s, r) = (strict.epoch_stats(0), relax.epoch_stats(0));
        assert!(s.dropped > 0 && s.well_formed == s.steps, "{s:?}");
        assert!(r.dropped == 0 && r.well_formed < r.steps, "{r:?}");
    }

    #[test]
    fn steps_cover_composed_batches_across_epochs() {
        // PerBatch strict (drops) changes the step count from uses / G; global steps must still map
        // one-to-one onto each epoch's composed batches, in order.
        let groups: Arc<Vec<u32>> = Arc::new((0..900u32).map(|u| (u * 7919) % 37).collect());
        let p = plan(
            900,
            10,
            None,
            1,
            64,
            Rule::PerBatch {
                groups,
                k: 4,
                policy: Policy::Strict,
            },
        );
        let q = plan(
            900,
            10,
            None,
            1,
            64,
            Rule::PerBatch {
                groups: Arc::new((0..900u32).map(|u| (u * 7919) % 37).collect()),
                k: 4,
                policy: Policy::Strict,
            },
        );
        let (n0, n1) = (p.epoch_steps(0), p.epoch_steps(1));
        assert_ne!(n0, 900u64.div_ceil(16), "the rule changed the step count");
        // Query epoch 1's first step cold (forces counting epoch 0) on q.
        assert_eq!(q.batch(n0), p.batch(n0));
        for s in 0..n0 + n1 {
            let b = p.batch(s);
            assert_eq!(b.epoch, u32::from(s >= n0), "step {s}");
        }
    }

    #[test]
    fn carried_uses_never_outlive_residency() {
        // Groups clustered in storage (sorted): a window holds few groups, so Distinct must carry.
        // No batch may reference a read older than carry_windows windows before its own.
        let groups: Arc<Vec<u32>> = Arc::new((0..4000u32).map(|u| u / 100).collect());
        let p = plan(
            4000,
            100,
            None,
            1,
            8,
            Rule::Distinct {
                groups,
                policy: Policy::Carry,
            },
        );
        let st = p.epoch_stats(0);
        assert!(st.forced > 0, "{st:?}");
        for s in 0..p.epoch_steps(0) {
            let b = p.batch(s);
            for x in &b.uses {
                let w = p.window_of_read(0, x.read);
                assert!(
                    w + 1 >= b.window,
                    "step {s}: use from window {w} in window {}",
                    b.window
                );
            }
        }
    }

    #[test]
    fn rank_slices_tile_the_global_batch() {
        let p = plan(640, 8, None, 1, 64, Rule::None);
        for s in 0..5 {
            let g = p.batch(s).uses;
            let tiled: Vec<Use> = (0..4).flat_map(|r| p.rank_batch(s, 4, r).uses).collect();
            assert_eq!(g, tiled);
        }
    }

    #[test]
    fn drop_and_partial_epoch_ends() {
        // 1000 units, batches of 16: 62 whole batches + 8 left over.
        let wrap = plan(1000, 8, None, 1, 64, Rule::None);
        let drop = plan(1000, 8, None, 1, 64, Rule::None).with_last(Last::Drop);
        let part = plan(1000, 8, None, 1, 64, Rule::None).with_last(Last::Partial);
        assert_eq!(wrap.epoch_steps(0), 63);
        assert_eq!(drop.epoch_steps(0), 62);
        assert_eq!(part.epoch_steps(0), 63);
        assert_eq!(drop.epoch_stats(0).dropped, 8);
        for s in 0..62 {
            assert_eq!(drop.batch(s).uses, wrap.batch(s).uses);
            assert_eq!(part.valid(s, 1, 0), 16);
        }
        assert_eq!(part.batch(62).uses, wrap.batch(62).uses);
        assert_eq!(part.valid(62, 1, 0), 8);
        assert_eq!(wrap.valid(62, 1, 0), 16);
        assert_eq!(
            (0..4).map(|r| part.valid(62, 4, r)).collect::<Vec<_>>(),
            [4, 4, 0, 0]
        );
        // The real uses of a Partial epoch are its every use once.
        let mut units: Vec<u64> = (0..63)
            .flat_map(|s| {
                let b = part.batch(s);
                b.uses[..b.real].to_vec()
            })
            .map(|u| u.unit)
            .collect();
        units.sort();
        assert_eq!(units, (0..1000).collect::<Vec<_>>());
        assert_eq!(drop.batch(62).epoch, 1);
    }
}
