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
    min.max((4 * spec.pool_bytes + 2 * spec.block_bytes) as usize)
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
    let n = lens.len() as u64;
    if n == 0 {
        return Err(Error::Other("window plan over no units".into()));
    }
    let mut starts = vec![0u64];
    let mut bytes = vec![0u64];
    for (u, &len) in lens.iter().enumerate() {
        let last = bytes.last_mut().unwrap();
        if *last > 0 && *last + len > spec.block_bytes.max(1) {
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

/// A window's reads: read index -> (its block's first unit, each unit's parts).
type Win = Arc<HashMap<u32, (u64, Vec<Vec<Option<Buf>>>)>>;

pub struct WindowReader {
    sched: Scheduler,
    plan: Arc<WindowPlan>,
    reads: UnitReads,
    wins: BTreeMap<(u32, u32), Win>,
    pending: BTreeMap<(u32, u32), tokio::task::JoinHandle<Win>>,
}

impl WindowReader {
    pub fn new(sched: Scheduler, plan: Arc<WindowPlan>, reads: UnitReads) -> Self {
        WindowReader {
            sched,
            plan,
            reads,
            wins: BTreeMap::new(),
            pending: BTreeMap::new(),
        }
    }

    fn fetch(&self, e: u32, w: u32) -> tokio::task::JoinHandle<Win> {
        let (sched, plan, reads) = (self.sched.clone(), self.plan.clone(), self.reads.clone());
        tokio::spawn(async move {
            let range = plan.window_read_range(e, w);
            let mut reqs = Vec::new();
            // (read index, first unit, first request, units, parts per unit)
            let mut spans = Vec::new();
            for (i, (b, _)) in plan.window_reads(e, w).into_iter().enumerate() {
                let units = plan.layout().block_units(b as usize);
                let at = reqs.len();
                let mut parts = Vec::new();
                for u in units.clone() {
                    let r = reads(u);
                    parts.push(r.len());
                    reqs.extend(r);
                }
                spans.push((range.start + i as u32, units.start, at, parts));
            }
            let bufs = sched.read_many(reqs).await;
            let map = spans
                .into_iter()
                .map(|(ri, first, at, parts)| {
                    let mut k = at;
                    let per = parts
                        .into_iter()
                        .map(|n| {
                            let v = bufs[k..k + n]
                                .iter()
                                .map(|b| b.as_ref().ok().cloned())
                                .collect();
                            k += n;
                            v
                        })
                        .collect();
                    (ri, (first, per))
                })
                .collect();
            Arc::new(map) as Win
        })
    }

    /// Each use's parts (None: unreadable) for batch `b`: fetches the windows it needs, starts the
    /// next window's prefetch, and releases windows older than the previous one. None if a read
    /// task died (the lane is shutting down).
    pub async fn batch(&mut self, b: &WindowBatch) -> Option<Vec<Vec<Option<Buf>>>> {
        let (e, w) = (b.epoch, b.window);
        let mut need: Vec<(u32, u32)> = b
            .uses
            .iter()
            .map(|x| (e, self.plan.window_of_read(e, x.read)))
            .collect();
        need.sort();
        need.dedup();
        for k in need {
            if !self.wins.contains_key(&k) {
                let h = match self.pending.remove(&k) {
                    Some(h) => h,
                    None => self.fetch(k.0, k.1),
                };
                let win = h.await.ok()?;
                self.wins.insert(k, win);
            }
        }
        let next = if w + 1 < self.plan.windows(e) {
            (e, w + 1)
        } else {
            (e + 1, 0)
        };
        if !self.wins.contains_key(&next) && !self.pending.contains_key(&next) {
            let h = self.fetch(next.0, next.1);
            self.pending.insert(next, h);
        }
        let keep = (e, w.saturating_sub(1));
        self.wins.retain(|k, _| *k >= keep);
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
