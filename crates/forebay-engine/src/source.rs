//! The neutral interface between a pipeline and the sources it reads: groups, batches, engines, feeds and the
//! stop handle. Nothing here names a format, a device or a planner, so a format can implement it without depending
//! on the others.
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
//! Previews (`item_at`, `batch_at`, plan views) read a planner's groups by step, never through a feed: a feed
//! advances, a preview does not. A feed walks its planner sequentially. An engine with readers that take strided
//! steps needs an indexed provider instead; a sequential cursor (a budget planner's) must never replay earlier
//! groups to simulate random access.

use std::borrow::Borrow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
}

/// A feed whose `take_group` returns without waiting for anything outside the call (it computes the group).
pub trait ReadyFeed: Feed {}

/// A prepared source: consumed by `start` with the feed of its groups.
pub trait Start<F> {
    type Running: Engine;

    fn start(self, feed: F) -> Result<Self::Running, <Self::Running as Engine>::Error>;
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
