//! Reading for window plans (forebay_plan::window), shared by the lanes: a window's blocks are read
//! as one task (each block's units merged by `read_many`), the next window prefetches while the
//! current one is consumed, and the previous one stays resident for carried uses (the plan bounds
//! carrying to it: WindowConfig::carry_windows = 1). A reused unit costs no read: its bytes are a
//! shared slice of the resident buffer.
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use forebay_core::Buf;
use forebay_io::{Read, Scheduler};
use forebay_plan::{Layout, Repeats, Rule, WindowBatch, WindowConfig, WindowPlan};

use crate::plan_cache::LaneCache;
use crate::{Error, Result};

/// Window-plan settings for a lane.
#[derive(Debug, Clone)]
pub struct WindowSpec {
    /// Most uses of one unit per read of its block.
    pub reuse: u32,
    /// Resident bytes per window (compressed, host).
    pub pool_bytes: u64,
    /// Target block size: runs of storage-adjacent units up to this many bytes, read together.
    pub block_bytes: u64,
    /// Batch rule over `groups`.
    pub rule: RuleSpec,
    /// Group of each unit for the rule (an attribute's codes); None: the lane's default.
    pub groups: Option<Arc<Vec<u32>>>,
    /// Bytes of each unit to cut blocks by, instead of the lane's own: the rows' total over the columns that size
    /// the plan's windows ([`column_bytes`]), so every lane over the plan cuts the same windows whichever columns it
    /// reads.
    pub unit_bytes: Option<Arc<Vec<u64>>>,
    /// A plan another lane of the join built from this spec: the lane reads it instead of building its own, so
    /// every lane of the join takes one plan's groups.
    pub plan: Option<Arc<WindowPlan>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleSpec {
    None,
    Homogeneous(forebay_plan::Policy),
    Distinct(forebay_plan::Policy),
    PerBatch(u32, forebay_plan::Policy),
}

/// Read-arena bytes a lane needs for window plans: the reader keeps the previous and current
/// windows and prefetches the next (each up to `pool_bytes`, or one block when a block is larger),
/// so at least four pools plus two blocks of headroom (and never less than `min`). A smaller
/// arena deadlocks: the prefetch waits for memory only its own consumption would free.
pub fn arena_bytes(spec: &WindowSpec, min: usize) -> usize {
    // Four windows resident (the previous, this one, two prefetching), each up to a pool plus the
    // block straddling its end; plus two blocks of slack. With one block less per window, two
    // windows fetching at once could each hold part of a full arena and wait for the rest forever
    // (CLIP's prime with 128 MiB pools stalled at step 26).
    min.max((4 * (spec.pool_bytes + spec.block_bytes) + 2 * spec.block_bytes) as usize)
}

/// Refuse a tuned read arena too small for the window plan: the oldest window must stay resident while the next
/// ones are read, so an arena below [`arena_bytes`] cannot hold even the group being made and would stall (or
/// fail every read of a block larger than the arena). Checked when a lane opens, before anything is read.
pub fn check_arena(spec: &WindowSpec, tuned: Option<usize>) -> Result<()> {
    let need = arena_bytes(spec, 0);
    match tuned {
        Some(b) if b < need => Err(Error::Other(format!(
            "io.read_arena_mb={:.1} cannot hold this window plan's working set: the window a batch is made from \
             stays resident while the next windows are read, which needs {:.1} MiB (4 x (pool_mb + block_mb) + \
             2 x block_mb of StorageWindow(pool_mb={}, block_mb={})); raise forebay.tuning.IO(read_arena_mb=) to \
             at least {}, leave it unset, or make the StorageWindow smaller",
            b as f64 / (1 << 20) as f64,
            need as f64 / (1 << 20) as f64,
            spec.pool_bytes >> 20,
            spec.block_bytes >> 20,
            need.div_ceil(1 << 20),
        ))),
        _ => Ok(()),
    }
}

/// Each row's stored bytes over the blob columns `columns` of the manifest in `dir`: the sizes that cut a window
/// plan's blocks when the plan names the columns that size its windows.
pub fn column_bytes(dir: &std::path::Path, columns: &[String]) -> Result<Vec<u64>> {
    if columns.is_empty() {
        return Err(Error::Other(
            "a window plan sized by no column: name at least one".into(),
        ));
    }
    let m = crate::rows::open_manifest(dir)?;
    let cols: Vec<usize> = columns
        .iter()
        .map(|c| {
            m.blob(c).ok_or_else(|| {
                Error::Other(format!(
                    "window columns: the manifest has no blob column `{c}`"
                ))
            })
        })
        .collect::<Result<_>>()?;
    Ok((0..m.len())
        .map(|r| cols.iter().map(|&c| m.location_index(r, c).2 as u64).sum())
        .collect())
}

/// The plan `spec` shares (another lane of the join built it), when it has one: it must cover the lane's `units`.
pub fn shared_plan(spec: &WindowSpec, units: u64) -> Result<Option<Arc<WindowPlan>>> {
    match &spec.plan {
        Some(p) if p.layout().units() != units => Err(Error::Other(format!(
            "join: the shared window plan covers {} units, this engine {units}",
            p.layout().units()
        ))),
        p => Ok(p.clone()),
    }
}

/// A window plan over units stored in order with these byte lengths: blocks are runs of adjacent
/// units up to `spec.block_bytes`. `default_groups` gives the rule's groups when the spec has none.
pub fn build_plan(
    seed: u64,
    global_batch: u64,
    spec: &WindowSpec,
    lens: &[u64],
    repeats: Repeats,
    default_groups: impl FnOnce() -> Arc<Vec<u32>>,
) -> Result<WindowPlan> {
    let lens: &[u64] = match &spec.unit_bytes {
        Some(u) if u.len() != lens.len() => {
            return Err(Error::Other(format!(
                "window unit_bytes: {} values for {} units",
                u.len(),
                lens.len()
            )));
        }
        Some(u) => u,
        None => lens,
    };
    let n = lens.len() as u64;
    if n == 0 {
        return Err(Error::Other("window plan over no units".into()));
    }
    // Units never used (weight 0, e.g. filtered by `where`) are not read: they take no block bytes.
    let lens: Vec<u64> = (0..n)
        .map(|u| {
            if repeats.excluded(u) {
                0
            } else {
                lens[u as usize]
            }
        })
        .collect();
    let mut starts = vec![0u64];
    let mut bytes = vec![0u64];
    for (u, &len) in lens.iter().enumerate() {
        let last = bytes.last_mut().unwrap();
        if *last > 0 && len > 0 && *last + len > spec.block_bytes.max(1) {
            starts.push(u as u64);
            bytes.push(0);
        }
        *bytes.last_mut().unwrap() += len;
    }
    let layout = Layout::new(starts, n, bytes);
    if let Some(g) = &spec.groups
        && g.len() as u64 != n
    {
        return Err(Error::Other(format!(
            "groups: {} values for {n} units",
            g.len()
        )));
    }
    let groups = || spec.groups.clone().unwrap_or_else(default_groups);
    let rule = match spec.rule {
        RuleSpec::None => Rule::None,
        RuleSpec::Homogeneous(policy) => Rule::Homogeneous {
            groups: groups(),
            policy,
        },
        RuleSpec::Distinct(policy) => Rule::Distinct {
            groups: groups(),
            policy,
        },
        RuleSpec::PerBatch(k, policy) => {
            if k == 0 || !global_batch.is_multiple_of(k as u64) {
                return Err(Error::Other(
                    "PerBatch: k must divide the global batch".into(),
                ));
            }
            Rule::PerBatch {
                groups: groups(),
                k,
                policy,
            }
        }
    };
    Ok(WindowPlan::new(
        WindowConfig {
            seed,
            global_batch,
            reuse: spec.reuse.max(1),
            pool_bytes: spec.pool_bytes,
            rule,
            carry_windows: 1,
        },
        layout,
        repeats,
    ))
}

/// The reads of one unit (one per part: an image's blob, a row's tensors, ...).
pub type UnitReads = Arc<dyn Fn(u64) -> Vec<Read> + Send + Sync>;

/// A block's reads as the window readers fetch them: its units' reads merged where adjacent (within
/// the scheduler's gap), one request (and one disk cache entry) per merged run, whatever window
/// the block falls in.
struct BlockReads {
    /// The merged runs.
    runs: Vec<Read>,
    /// Each unit of the block (excluded ones too, with no parts), each part: (run, its range).
    parts: Vec<Vec<(usize, std::ops::Range<u64>)>>,
}

/// How `sched` merges reads: (gap, largest merged read).
fn merge_of(sched: &Scheduler) -> (u64, usize) {
    (sched.coalesce_gap(), sched.config().max_coalesced)
}

fn block_reads(
    plan: &WindowPlan,
    reads: &UnitReads,
    b: usize,
    (gap, max): (u64, usize),
) -> BlockReads {
    let mut reqs = Vec::new();
    let mut counts = Vec::new();
    for u in plan.layout().block_units(b) {
        let r = if plan.excluded(u) {
            Vec::new()
        } else {
            reads(u)
        };
        counts.push(r.len());
        reqs.extend(r);
    }
    let groups = forebay_io::coalesce(&reqs, gap, max);
    let mut run_of = vec![0; reqs.len()];
    for (g, (_, members)) in groups.iter().enumerate() {
        for &i in members {
            run_of[i] = g;
        }
    }
    let mut k = 0;
    let parts = counts
        .into_iter()
        .map(|n| {
            let v = (k..k + n)
                .map(|i| (run_of[i], reqs[i].range.clone()))
                .collect();
            k += n;
            v
        })
        .collect();
    BlockReads {
        runs: groups.into_iter().map(|(g, _)| g).collect(),
        parts,
    }
}

/// The disk cache's clock for window plans: epoch `e`'s window `w` (an epoch per index block).
fn clock(e: u32, w: u32) -> u64 {
    (e as u64) << 32 | w as u64
}

/// Attach `disk` (a remote dataset's disk cache) to `sched`, the scheduler a window reader reads
/// through, evicting by the plan's window order: each block's merged runs are entries, used again
/// in the windows that read the block. Windows are fetched ahead into it from past the ones the
/// reader holds and prefetches (the previous, this one and two more) to the end of the next epoch.
fn attach_disk(
    sched: &Scheduler,
    plan: &Arc<WindowPlan>,
    reads: &UnitReads,
    disk: Option<LaneCache>,
) -> Option<LaneCache> {
    let dc = disk?;
    let (p, rd, merge) = (plan.clone(), reads.clone(), merge_of(sched));
    let of_epoch: crate::plan_cache::ReadsIn = Arc::new(move |e| {
        let e = e as u32;
        (0..p.windows(e))
            .map(|w| {
                let runs = p
                    .window_reads(e, w)
                    .into_iter()
                    .flat_map(|(b, _)| block_reads(&p, &rd, b as usize, merge).runs)
                    .collect();
                (clock(e, w), runs)
            })
            .collect()
    });
    let plan = crate::plan_cache::PlanNextUse::by_block(of_epoch, 1 << 32);
    crate::plan_cache::attach(sched, &dc, plan, 3, 1 << 32);
    Some(dc)
}

/// A window's reads: read index -> (its block's first unit, each unit's parts).
type Win = Arc<HashMap<u32, (u64, Vec<Vec<Part>>)>>;

/// One read of a unit: its bytes, or why its block could not be read.
pub type Part = std::result::Result<Buf, Arc<str>>;

pub struct WindowReader {
    sched: Scheduler,
    plan: Arc<WindowPlan>,
    reads: UnitReads,
    wins: BTreeMap<(u32, u32), Win>,
    pending: BTreeMap<(u32, u32), tokio::task::JoinHandle<Win>>,
    /// Completion of the last fetch started: each fetch waits for it before reading (FetchChain).
    chain: FetchChain,
    disk: Option<LaneCache>,
}

/// Window fetches read one after another, in the order they were started. Concurrent fetches
/// interleave their arena allocations: two windows each held part of a full arena and waited for
/// the rest, while the batch waited for the older of them (CLIP's prime in fb.tune, ~1 run in 4:
/// 242 of 268 MiB used, 4 allocations waiting, no read in flight). In order, only the newest fetch
/// is ever partly allocated, and every older window is complete.
#[derive(Default)]
struct FetchChain(Option<tokio::sync::oneshot::Receiver<()>>);

impl FetchChain {
    /// (wait for the previous fetch, signal this one's completion by dropping it).
    fn link(
        &mut self,
    ) -> (
        Option<tokio::sync::oneshot::Receiver<()>>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        (self.0.replace(rx), tx)
    }
}

impl WindowReader {
    /// `disk`: the remote dataset's disk cache (crate::plan_cache::for_dataset), attached to
    /// `sched` here.
    pub fn new(
        sched: Scheduler,
        plan: Arc<WindowPlan>,
        reads: UnitReads,
        disk: Option<LaneCache>,
    ) -> Self {
        let disk = attach_disk(&sched, &plan, &reads, disk);
        WindowReader {
            sched,
            plan,
            reads,
            wins: BTreeMap::new(),
            pending: BTreeMap::new(),
            chain: FetchChain::default(),
            disk,
        }
    }

    fn fetch(&mut self, e: u32, w: u32) -> tokio::task::JoinHandle<Win> {
        let (sched, plan, reads) = (self.sched.clone(), self.plan.clone(), self.reads.clone());
        let disk = self.disk.clone();
        let (prev, done) = self.chain.link();
        tokio::spawn(async move {
            if let Some(p) = prev {
                let _ = p.await;
            }
            if let Some(dc) = &disk {
                dc.advance(clock(e, w));
            }
            let range = plan.window_read_range(e, w);
            let merge = merge_of(&sched);
            let mut reqs = Vec::new();
            // (read index, first unit, first run, the block's parts)
            let mut spans = Vec::new();
            for (i, (b, _)) in plan.window_reads(e, w).into_iter().enumerate() {
                let br = block_reads(&plan, &reads, b as usize, merge);
                let first = plan.layout().block_units(b as usize).start;
                spans.push((range.start + i as u32, first, reqs.len(), br.parts));
                reqs.extend(br.runs);
            }
            let bufs: Vec<Part> = sched
                .read_many(reqs.clone())
                .await
                .into_iter()
                .map(|b| b.map_err(|e| e.to_string().into()))
                .collect();
            drop(done);
            let map = spans
                .into_iter()
                .map(|(ri, first, at, parts)| {
                    let per = parts
                        .into_iter()
                        .map(|p| {
                            p.into_iter()
                                .map(|(g, r)| {
                                    let b = bufs[at + g].as_ref().map_err(Clone::clone)?;
                                    let s = reqs[at + g].range.start;
                                    Ok(b.slice((r.start - s) as usize..(r.end - s) as usize))
                                })
                                .collect()
                        })
                        .collect();
                    (ri, (first, per))
                })
                .collect();
            Arc::new(map) as Win
        })
    }

    /// Each use's parts for batch `b`: fetches the windows it needs, starts the
    /// next window's prefetch, and releases windows older than the previous one. None if a read
    /// task died (the lane is shutting down).
    pub async fn batch(&mut self, b: &WindowBatch) -> Option<Vec<Vec<Part>>> {
        let (e, w) = (b.epoch, b.window);
        let mut need: Vec<(u32, u32)> = b
            .uses
            .iter()
            .map(|x| (e, self.plan.window_of_read(e, x.read)))
            .collect();
        need.sort();
        need.dedup();
        // Release windows older than the previous one, never one this batch uses (a plan's use
        // of an older window costs a re-read here, not a missing window below), before waiting
        // for this batch's: their memory is what a window still being fetched may be waiting for.
        let keep = (e, w.saturating_sub(1));
        self.wins
            .retain(|k, _| *k >= keep || need.binary_search(k).is_ok());
        for &k in &need {
            if !self.wins.contains_key(&k) {
                let h = match self.pending.remove(&k) {
                    Some(h) => h,
                    None => self.fetch(k.0, k.1),
                };
                let win = h.await.ok()?;
                self.wins.insert(k, win);
            }
        }
        // Prefetch the next two windows: one window of lead stalled every window change when
        // reading a window took about as long as consuming it (CLIP's prime from the page cache:
        // ~100 ms per change at 1 GB windows). The arena holds the previous window (carried uses),
        // this one and two ahead (window_io::arena_bytes: 4 pools).
        let mut next = (e, w);
        for _ in 0..2 {
            next = if next.1 + 1 < self.plan.windows(next.0) {
                (next.0, next.1 + 1)
            } else {
                (next.0 + 1, 0)
            };
            if !self.wins.contains_key(&next) && !self.pending.contains_key(&next) {
                let h = self.fetch(next.0, next.1);
                self.pending.insert(next, h);
            }
        }
        Some(
            b.uses
                .iter()
                .map(|x| {
                    let win = &self.wins[&(e, self.plan.window_of_read(e, x.read))];
                    let (first, v) = &win[&x.read];
                    v[(x.unit - first) as usize].clone()
                })
                .collect(),
        )
    }
}

/// One window's bytes, by object: (start offset, bytes) runs.
type WinBytes = HashMap<Arc<str>, Vec<(u64, Buf)>>;
/// A window's bytes once fetched (shared by everyone waiting for it; driven by its own task).
type WinCell = futures::future::Shared<futures::future::BoxFuture<'static, Arc<WinBytes>>>;

/// Window reads served through a scheduler cache: wait(e, w) fetches window w of epoch e (and
/// starts the next), and any read of a range inside a resident window is then served from memory
/// (Scheduler::with_cache). For lanes whose reads are planned per item (video clips) rather than per
/// unit: their clip ranges are slices of the window's blocks.
pub struct RangeCache {
    sched: Scheduler,
    plan: Arc<WindowPlan>,
    reads: UnitReads,
    state: std::sync::Mutex<CacheState>,
    disk: Option<LaneCache>,
}

#[derive(Default)]
struct CacheState {
    wins: BTreeMap<(u32, u32), WinCell>,
    chain: FetchChain,
}

impl RangeCache {
    /// `sched` reads the windows (it must not itself use this cache); `disk`: the remote
    /// dataset's disk cache (crate::plan_cache::for_dataset), attached to `sched` here.
    pub fn new(
        sched: Scheduler,
        plan: Arc<WindowPlan>,
        reads: UnitReads,
        disk: Option<LaneCache>,
    ) -> Arc<Self> {
        let disk = attach_disk(&sched, &plan, &reads, disk);
        Arc::new(RangeCache {
            sched,
            plan,
            reads,
            state: Default::default(),
            disk,
        })
    }

    /// The scheduler the window reads go through (its stats are the plan's real reads).
    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// Window k's cell, starting its fetch (after every fetch started before it: FetchChain) if
    /// it is not resident or being fetched.
    fn start(&self, k: (u32, u32)) -> WinCell {
        use futures::FutureExt;
        let mut st = self.state.lock().unwrap();
        if let Some(c) = st.wins.get(&k) {
            return c.clone();
        }
        let (prev, done) = st.chain.link();
        let (sched, plan, reads) = (self.sched.clone(), self.plan.clone(), self.reads.clone());
        let disk = self.disk.clone();
        let cell = async move {
            if let Some(p) = prev {
                let _ = p.await;
            }
            if let Some(dc) = &disk {
                dc.advance(clock(k.0, k.1));
            }
            let win = Self::fetch(sched, plan, reads, k.0, k.1).await;
            drop(done);
            win
        }
        .boxed()
        .shared();
        st.wins.insert(k, cell.clone());
        tokio::spawn(cell.clone());
        cell
    }

    async fn fetch(
        sched: Scheduler,
        plan: Arc<WindowPlan>,
        reads: UnitReads,
        e: u32,
        w: u32,
    ) -> Arc<WinBytes> {
        // Each block's merged runs (not per-request slices): a reader that merges adjacent ranges
        // of its own (clip frames) finds its merged range inside one run, as it lies in one unit.
        let merge = merge_of(&sched);
        let runs: Vec<Read> = plan
            .window_reads(e, w)
            .into_iter()
            .flat_map(|(b, _)| block_reads(&plan, &reads, b as usize, merge).runs)
            .collect();
        let got = sched.read_many(runs.clone()).await;
        let mut map: WinBytes = HashMap::new();
        for (r, b) in runs.into_iter().zip(got) {
            if let Ok(b) = b {
                map.entry(r.object).or_default().push((r.range.start, b));
            }
        }
        Arc::new(map)
    }

    /// Make window (e, w) resident (fetching it if needed), start fetching the next, and release
    /// windows older than the previous one - first: their memory is what a window still being
    /// fetched may be waiting for.
    pub async fn wait(&self, e: u32, w: u32) {
        let next = if w + 1 < self.plan.windows(e) {
            (e, w + 1)
        } else {
            (e + 1, 0)
        };
        let keep = (e, w.saturating_sub(1));
        self.state.lock().unwrap().wins.retain(|k, _| *k >= keep);
        let cell = self.start((e, w));
        drop(self.start(next)); // (driven by its own task)
        cell.await;
    }
}

impl forebay_io::Cache for RangeCache {
    fn get(&self, object: &str, range: std::ops::Range<u64>) -> Option<Buf> {
        let st = self.state.lock().unwrap();
        for cell in st.wins.values().rev() {
            let Some(map) = cell.peek() else { continue };
            if let Some(runs) = map.get(object) {
                for (start, b) in runs {
                    if range.start >= *start && range.end <= start + b.len() as u64 {
                        return Some(
                            b.slice((range.start - start) as usize..(range.end - start) as usize),
                        );
                    }
                }
            }
        }
        None
    }

    fn put(&self, _object: &str, _offset: u64, _data: &[u8]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> WindowSpec {
        WindowSpec {
            reuse: 1,
            pool_bytes: 4,
            block_bytes: 2,
            rule: RuleSpec::None,
            groups: None,
            unit_bytes: None,
            plan: None,
        }
    }

    #[test]
    fn a_shared_plan_is_read_as_is_and_must_cover_the_lanes_units() {
        let mut s = spec();
        assert!(shared_plan(&s, 6).unwrap().is_none());
        let built = Arc::new(
            build_plan(7, 2, &s, &[1; 6], Repeats::once(6), || Arc::new(vec![0; 6])).unwrap(),
        );
        s.plan = Some(built.clone());
        assert!(Arc::ptr_eq(&shared_plan(&s, 6).unwrap().unwrap(), &built));
        assert!(shared_plan(&s, 5).is_err());
    }
}
