//! The neutral interface between a pipeline and the sources it reads: groups, batches, engines, feeds, joins and the
//! stop handle at the crate root, how a step's failed examples resolve ([`example`]) and the extension point for a
//! source that decodes each item on the CPU ([`decoder`]). Nothing here names a format, a device or a planner, so a
//! format implements it without depending on the others: this crate depends on no other forebay crate but
//! forebay-core.
//!
//! **Unstable.** This interface may change in any release until forebay 0.1 freezes it.
//!
//! - A [`Group`] is one rank's selection for one step: what the step's batch holds, decided by one planner.
//! - A [`Feed`] hands a started engine its groups in order. [`ReadyFeed`] marks the feeds whose `take_group`
//!   never waits (a planner computing the group): an engine whose reader is an async task takes only those, so
//!   taking a group cannot stall the task that polls the reads freeing capacity.
//! - [`Start`] is a prepared source: options validated, data opened, plan made. `start` consumes it with a feed and
//!   returns the running [`Engine`]. Each implementation bounds the feed it takes (its selection type, ready or
//!   not); the trait leaves `F` free.
//! - An [`Engine`] returns owned batches in step order ([`Engine::next_batch`]), so a caller can hold batch *k*
//!   while it asks for *k + 1*. [`Engine::finish`] ends it and reports late errors; dropping it is the fallback.
//! - A [`Stop`] is shared between an engine and whoever may close it. `stop()` needs no access to the engine:
//!   it wakes a pending `next_batch`, buffer wait or queue send, so a closer signals every engine of a pipeline
//!   before it takes any engine's lock to `finish` it.
//!
//! - A join runs several engines over one plan's groups ([`fanout`]: each group computed once, one handle per
//!   branch). Each engine reports its failed slots without replacing them ([`Reports`], [`JoinPart`]); the
//!   coordinator settles the union of the branches' failures once and every part resolves with the same
//!   [`Decision`], drawing any memory a replacement needs from a [`Recovery`] allowance. A runtime list of joined
//!   engines is driven through the object-safe [`Branch`] ([`BranchOf`] adapts an engine): two virtual calls per
//!   branch per step.
//!
//! Previews (`item_at`, `batch_at`, plan views) read a planner's groups by step, never through a feed: a feed
//! advances, a preview does not. A feed walks its planner sequentially. An engine with readers that take strided
//! steps needs an indexed provider instead; a sequential cursor (a budget planner's) must never replay earlier
//! groups to simulate random access.

pub mod decoder;
pub mod example;

use std::borrow::Borrow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// An error of this crate's neutral code; a format's own error type wraps it (`From`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Every real example of step `step` of source `what` failed, so none can replace them, and the policy raises
    /// ([`example::FailedStep::Raise`]).
    Lost { what: &'static str, step: u64 },
    /// A `failed_step` that is neither `"raise"` nor `"deliver"` ([`example::FailedStep::parse`]).
    FailedStep(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Lost { what, step } => write!(
                f,
                "{what}: every example of step {step} failed, so none can replace them (a failed example is \
                 replaced, whole, by another example of its batch); \
                 to_torch(failed_step=forebay.FailedStep.DELIVER) delivers such a step with its failed examples \
                 zeroed; the step's items: pipe.plan_view(steps=1, start={step})"
            ),
            Error::FailedStep(s) => {
                write!(f, "failed_step={s:?}: expected \"raise\" or \"deliver\"")
            }
        }
    }
}

impl std::error::Error for Error {}

/// The examples of one rank in one step.
#[derive(Debug, Clone)]
pub struct Group<S> {
    pub step: u64,
    pub rank: u64,
    /// The rank's physical slots in the step's batch.
    pub slots: usize,
    /// Slots that hold real examples: a prefix of the slots (the rest are a `Last::Partial` epoch end's padding,
    /// never read).
    pub valid_prefix: usize,
    pub selection: S,
}

/// What every engine's batch reports: its step and how many of its slots are real examples.
pub trait Batch {
    fn step(&self) -> u64;
    fn valid(&self) -> usize;
}

/// A started source: it takes groups from its feed, schedules its own reads, decode and device work, and returns
/// owned batches in step order.
pub trait Engine {
    type Batch: Batch;
    type Error;

    /// The next step's batch. It may block until the batch is ready, and may return with device work queued
    /// (the batch's tensors carry their ready events).
    fn next_batch(&mut self) -> Result<Self::Batch, Self::Error>;

    /// Stop the engine, join its workers and report an error that arrived after the last batch was returned (a
    /// failed device copy of the final batch, a panicked worker). A second call returns `Ok`. `next_batch` after
    /// `finish` fails.
    fn finish(&mut self) -> Result<(), Self::Error>;

    /// The engine's stop handle (a clone: it outlives a lock on the engine).
    fn stop_handle(&self) -> Stop;
}

/// Where a started engine takes its groups.
pub trait Feed {
    type Selection;
    type Handle: Borrow<Group<Self::Selection>>;
    type Error;

    /// The next group, in step order.
    fn take_group(&mut self) -> Result<Self::Handle, Self::Error>;

    /// The run the groups belong to: a [`fanout`]'s, shared by every branch of a join (0: a feed of one engine).
    /// An engine stamps it into the [`GroupKey`] of each part it reports.
    fn generation(&self) -> u64 {
        0
    }
}

/// A feed whose `take_group` returns without waiting for anything outside the call (it computes the group).
pub trait ReadyFeed: Feed {}

/// A prepared source: consumed by `start` with the feed of its groups.
pub trait Start<F> {
    type Running: Engine;

    fn start(self, feed: F) -> Result<Self::Running, <Self::Running as Engine>::Error>;
}

/// Which run, rank, step and attempt a joined part holds. Every part of one joined step has the same key: the
/// coordinator refuses to combine parts whose keys differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroupKey {
    /// The run ([`Feed::generation`]): parts of an earlier run never combine with a later one's.
    pub generation: u64,
    pub rank: u64,
    pub step: u64,
    /// The try of this step (a step is read once: 0).
    pub attempt: u32,
}

/// How every part of a joined step resolves its slots, decided once over the union of the branches' failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision<'a> {
    /// No real example failed: the parts are delivered as they are.
    Keep,
    /// Slot `i` of every output becomes the example of slot `src[i]` (one donor per slot; `src[i] == i` for a slot
    /// that keeps its own): payloads, identity (row, position, epoch, draw), labels and fields alike.
    Gather(&'a [usize]),
    /// Every real example failed in some branch and the step is delivered: every slot keeps its planned identity,
    /// labels and fields (the columns read from the table), and every real slot's payload is cleared (zeros; ragged
    /// outputs empty, lengths 0), in every branch.
    ZeroAll,
}

/// The memory a joined step's recovery may allocate beside the engines' own buffers: a replacement whose outputs
/// grow (a ragged column gathered from longer donors) charges its new buffer here before it allocates it. The
/// charge lasts for the step: once delivered, the outputs are the trainer's.
#[derive(Debug, Clone)]
pub struct Recovery {
    limit: usize,
    held: usize,
    peak: usize,
}

/// A recovery that needs more memory than the allowance has left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryError {
    /// Bytes the replacement needs.
    pub needed: usize,
    /// Bytes already charged this step.
    pub held: usize,
    /// The allowance.
    pub limit: usize,
}

impl std::fmt::Display for RecoveryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "replacing the failed examples needs {} bytes, and the recovery allowance has {} of its {} bytes left",
            self.needed,
            self.limit.saturating_sub(self.held),
            self.limit
        )
    }
}

impl std::error::Error for RecoveryError {}

impl Recovery {
    /// An allowance of `limit` bytes per step.
    pub fn new(limit: usize) -> Self {
        Recovery {
            limit,
            held: 0,
            peak: 0,
        }
    }

    /// Charge `bytes` for a buffer about to be allocated; fails, charging nothing, when the allowance cannot
    /// cover it.
    pub fn charge(&mut self, bytes: usize) -> Result<(), RecoveryError> {
        match self.held.checked_add(bytes) {
            Some(n) if n <= self.limit => {
                self.held = n;
                self.peak = self.peak.max(n);
                Ok(())
            }
            _ => Err(RecoveryError {
                needed: bytes,
                held: self.held,
                limit: self.limit,
            }),
        }
    }

    /// A new step: the last step's charges went out with its outputs.
    pub fn reset(&mut self) {
        self.held = 0;
    }

    /// The allowance, in bytes per step.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// The most any step charged.
    pub fn peak(&self) -> usize {
        self.peak
    }
}

/// One branch's batch of a joined step, its failures reported and not yet replaced (an engine makes one only when
/// it was started to report: its type differs from the engine's ordinary batch, so a batch whose failures were
/// already replaced cannot join).
pub trait JoinPart: Batch + Sized {
    type Delivered;
    type Error;

    fn key(&self) -> GroupKey;
    /// The batch's physical slots (real examples first, then padding).
    fn slots(&self) -> usize;
    /// Each slot's stream position: the example's identity, compared across the branches before anything
    /// resolves.
    fn positions(&self) -> &[u64];
    /// The slots whose example failed in this branch (padding included), each delivered zeroed until resolved.
    fn failed_slots(&self) -> &[usize];
    /// The part with `d` applied to every output and to the slots' identity. Its failures are the join's to
    /// count: the delivered value counts none.
    fn resolve(self, d: Decision<'_>, cx: &mut Recovery) -> Result<Self::Delivered, Self::Error>;
}

/// An engine started to report its failures to a join: it delivers [`JoinPart`]s.
pub trait Reports: Engine {
    type Part: JoinPart<Error = Self::Error>;

    /// The next step's part, in step order.
    fn next_part(&mut self) -> Result<Self::Part, Self::Error>;
}

/// A resolved part moves its outputs into the join's output `O`.
pub trait Export<O> {
    type Error;

    fn export(self, out: &mut O) -> Result<(), Self::Error>;
}

/// What a branch reports of its staged part: borrowed until the branch is staged again.
#[derive(Debug, Clone, Copy)]
pub struct Staged<'a> {
    pub key: GroupKey,
    pub valid: usize,
    pub slots: usize,
    pub positions: &'a [u64],
    pub failed: &'a [usize],
}

/// A joined engine behind one object-safe interface, so a coordinator drives a list of engines of different types
/// chosen at run time: per step, `stage` then `resolve_into`.
pub trait Branch<O> {
    type Error;

    /// Take the next part from the engine and hold it; report its key, valid prefix, identity and failures.
    fn stage(&mut self) -> Result<Staged<'_>, Self::Error>;
    /// Resolve the held part with `d` and export it into `out`.
    fn resolve_into(
        &mut self,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut O,
    ) -> Result<(), Self::Error>;
    /// Drop the held part unresolved (its buffers go back to the engine): a sibling failed.
    fn retire(&mut self);
    fn stop_handle(&self) -> Stop;
    /// [`Engine::finish`].
    fn finish(&mut self) -> Result<(), Self::Error>;
}

/// An engine that reports as a [`Branch`]: holds the staged part between `stage` and `resolve_into`.
pub struct BranchOf<'a, E: Reports> {
    engine: &'a mut E,
    staged: Option<E::Part>,
}

impl<'a, E: Reports> BranchOf<'a, E> {
    pub fn new(engine: &'a mut E) -> Self {
        BranchOf {
            engine,
            staged: None,
        }
    }
}

impl<E, O> Branch<O> for BranchOf<'_, E>
where
    E: Reports,
    <E::Part as JoinPart>::Delivered: Export<O, Error = E::Error>,
{
    type Error = E::Error;

    fn stage(&mut self) -> Result<Staged<'_>, E::Error> {
        let p = self.staged.insert(self.engine.next_part()?);
        Ok(Staged {
            key: p.key(),
            valid: p.valid(),
            slots: p.slots(),
            positions: p.positions(),
            failed: p.failed_slots(),
        })
    }

    fn resolve_into(
        &mut self,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut O,
    ) -> Result<(), E::Error> {
        // (the coordinator stages every branch before it resolves any)
        let p = self
            .staged
            .take()
            .expect("a branch resolves the part it staged");
        p.resolve(d, cx)?.export(out)
    }

    fn retire(&mut self) {
        self.staged = None;
    }

    fn stop_handle(&self) -> Stop {
        self.engine.stop_handle()
    }

    fn finish(&mut self) -> Result<(), E::Error> {
        self.staged = None;
        self.engine.finish()
    }
}

/// The state [`fanout`]'s taps share.
struct FanInner<F: Feed> {
    feed: F,
    /// Groups from step index `base` on, taken by some branch and not yet by all.
    queue: VecDeque<Arc<Group<F::Selection>>>,
    base: u64,
    /// Each tap's next index (None: the tap is gone).
    next: Vec<Option<u64>>,
    /// The feed's error at index `.0`, for every tap that reaches it.
    failed: Option<(u64, String)>,
}

/// One branch's view of a [`fanout`].
pub struct Tap<F: Feed> {
    inner: Arc<Mutex<FanInner<F>>>,
    me: usize,
    generation: u64,
}

/// A shared feed's error, as each branch that reaches it receives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedError(pub String);

impl std::fmt::Display for FeedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FeedError {}

/// `branches` taps over `feed`'s groups, all in a new run (a fresh [`Feed::generation`]): the groups shared by
/// several engines: each group is computed once, when the first branch takes it, and
/// handed to every branch as the same [`Arc`]; it is dropped once every live branch has taken it. Taking never
/// waits (a branch ahead of the others computes the next group itself), so the taps are [`ReadyFeed`]s when the
/// feed is. How far one branch runs ahead is bounded by its own lookahead: the joined step needs every branch.
/// Trace spans: `feed.tap.wait` (a branch waiting for the shared feed's lock) and `feed.tap.plan` (the branch that
/// takes a group first computing it, under the lock).
pub fn fanout<F>(feed: F, branches: usize) -> Vec<Tap<F>>
where
    F: Feed<Handle = Group<<F as Feed>::Selection>>,
    F::Error: std::fmt::Display,
{
    static GENERATION: AtomicU64 = AtomicU64::new(1);
    let generation = GENERATION.fetch_add(1, Ordering::Relaxed);
    let inner = Arc::new(Mutex::new(FanInner {
        feed,
        queue: VecDeque::new(),
        base: 0,
        next: vec![Some(0); branches],
        failed: None,
    }));
    (0..branches)
        .map(|me| Tap {
            inner: inner.clone(),
            me,
            generation,
        })
        .collect()
}

impl<F: Feed> FanInner<F> {
    /// Drop the groups every live tap has taken.
    fn trim(&mut self) {
        let low = self.next.iter().flatten().min().copied();
        let low = low.unwrap_or(self.base + self.queue.len() as u64);
        while self.base < low && self.queue.pop_front().is_some() {
            self.base += 1;
        }
    }
}

impl<F> Feed for Tap<F>
where
    F: Feed<Handle = Group<<F as Feed>::Selection>>,
    F::Error: std::fmt::Display,
{
    type Selection = F::Selection;
    type Handle = Arc<Group<F::Selection>>;
    type Error = FeedError;

    fn take_group(&mut self) -> Result<Arc<Group<F::Selection>>, FeedError> {
        let mut g = {
            // (another branch may hold the lock while it plans the next group)
            let _wait = forebay_core::trace::span(c"feed.tap.wait");
            self.inner.lock().unwrap()
        };
        let i = g.next[self.me].ok_or_else(|| FeedError("a closed tap".into()))?;
        if let Some((at, e)) = &g.failed
            && i >= *at
        {
            return Err(FeedError(e.clone()));
        }
        let k = (i - g.base) as usize;
        let h = match g.queue.get(k) {
            Some(h) => h.clone(),
            None => {
                let taken = {
                    let _plan = forebay_core::trace::span(c"feed.tap.plan");
                    g.feed.take_group()
                };
                match taken {
                    Ok(grp) => {
                        let h = Arc::new(grp);
                        g.queue.push_back(h.clone());
                        h
                    }
                    Err(e) => {
                        let e = e.to_string();
                        g.failed = Some((i, e.clone()));
                        return Err(FeedError(e));
                    }
                }
            }
        };
        g.next[self.me] = Some(i + 1);
        g.trim();
        Ok(h)
    }

    fn generation(&self) -> u64 {
        self.generation
    }
}

impl<F> ReadyFeed for Tap<F>
where
    F: ReadyFeed<Handle = Group<<F as Feed>::Selection>>,
    F::Error: std::fmt::Display,
{
}

impl<F: Feed> Drop for Tap<F> {
    fn drop(&mut self) {
        // (an engine that plans its own reads drops its tap: the others' groups no longer wait for it)
        if let Ok(mut g) = self.inner.lock() {
            g.next[self.me] = None;
            g.trim();
        }
    }
}

type Waker = Box<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct StopInner {
    stopped: AtomicBool,
    wakers: Mutex<Vec<Waker>>,
}

/// An engine's stop signal: set once, by anyone holding a clone, without the engine's lock.
#[derive(Clone, Default)]
pub struct Stop(Arc<StopInner>);

impl Stop {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the signal and run every registered waker once (the first call only).
    pub fn stop(&self) {
        if self.0.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        let wakers = std::mem::take(&mut *self.0.wakers.lock().unwrap());
        for w in &wakers {
            w();
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.0.stopped.load(Ordering::SeqCst)
    }

    /// Run `wake` when the signal is set (at once when it already is). A waker must not block: it closes a pool,
    /// a free list or a channel, or aborts a task.
    pub fn on_stop(&self, wake: impl Fn() + Send + Sync + 'static) {
        let mut ws = self.0.wakers.lock().unwrap();
        if self.is_stopped() {
            drop(ws);
            wake();
            return;
        }
        ws.push(Box::new(wake));
    }
}

impl std::fmt::Debug for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stop")
            .field("stopped", &self.is_stopped())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a_stop_runs_each_waker_once_and_late_wakers_at_once() {
        let s = Stop::new();
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = n.clone();
        s.on_stop(move || {
            n2.fetch_add(1, Ordering::SeqCst);
        });
        assert!(!s.is_stopped());
        let other = s.clone();
        other.stop();
        other.stop();
        assert!(s.is_stopped());
        assert_eq!(n.load(Ordering::SeqCst), 1);
        let n3 = n.clone();
        s.on_stop(move || {
            n3.fetch_add(10, Ordering::SeqCst);
        });
        assert_eq!(n.load(Ordering::SeqCst), 11);
    }
}
