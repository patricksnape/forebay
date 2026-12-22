//! Finished batches made ahead of the loop. One thread takes each batch from the engines (or their join), runs the
//! pipeline's stages on it in order, and keeps up to `depth` finished ones; the consumer only takes them.
//!
//! - Batches arrive in the order the engines gave them. An error, of the engines or of a stage, arrives after the
//!   batches before it and ends the delivery.
//! - A panic in the thread is an error like any other.
//! - Dropping the delivery stops the engines through their [`Stop`], and returns once the thread has ended: nothing
//!   of the pipeline runs after it.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use forebay_source::Stop;

/// One step of the work on a batch between the engines and the loop.
pub trait Stage<B, E>: Send {
    /// Its name in traces and reports.
    fn name(&self) -> &str;

    /// Do the stage's work on the batch of the next step.
    fn run(&mut self, batch: &mut B) -> Result<(), E>;
}

/// The host time one stage has taken so far.
#[derive(Debug, Default)]
struct Spent {
    ns: AtomicU64,
    batches: AtomicU64,
}

/// A stage's name, its host time in ns, and the batches it ran on.
pub type StageTime = (String, u64, u64);

/// The consumer's end of a delivery thread.
pub struct Delivery<B, E> {
    /// None once dropped: the thread's `send` then fails, so it ends.
    ready: Option<Receiver<Result<B, E>>>,
    /// Set by the error or the end that this delivery has given out.
    ended: bool,
    stop: Stop,
    thread: Option<std::thread::JoinHandle<()>>,
    spent: Arc<Vec<(String, Spent)>>,
}

impl<B: Send + 'static, E: From<String> + Send + 'static> Delivery<B, E> {
    /// Deliver what `next` gives (`None`: no more batches) after `stages`, with at most `depth` finished batches
    /// waiting. `stop` ends a wait inside `next`.
    pub fn start(
        depth: usize,
        next: impl FnMut() -> Result<Option<B>, E> + Send + 'static,
        stages: Vec<Box<dyn Stage<B, E>>>,
        stop: Stop,
    ) -> std::io::Result<Self> {
        let (tx, rx) = sync_channel(depth.max(1));
        let spent: Arc<Vec<_>> = Arc::new(
            stages
                .iter()
                .map(|s| (s.name().to_string(), Spent::default()))
                .collect(),
        );
        let (times, stopped) = (spent.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("forebay-deliver".into())
            .spawn(move || {
                // (the engines and the stages end with this closure, on this thread)
                let work = Mutex::new((next, stages));
                let made = forebay_core::caught(|| {
                    let mut work = work.lock().unwrap();
                    let (next, stages) = &mut *work;
                    deliver(next, stages, &times, &tx, &stopped);
                });
                if let Err(panic) = made {
                    let _ = tx.send(Err(E::from(panic.to_string())));
                }
            })?;
        Ok(Delivery {
            ready: Some(rx),
            ended: false,
            stop,
            thread: Some(thread),
            spent,
        })
    }

    /// The next finished batch; `None` after the last, or after an error.
    pub fn next_batch(&mut self) -> Option<Result<B, E>> {
        if self.ended {
            return None;
        }
        let ready = self.ready.as_ref()?;
        let got = loop {
            match ready.recv_timeout(Duration::from_millis(20)) {
                Ok(b) => break Some(b),
                // (stopped from elsewhere: the thread may still be inside a stage)
                Err(RecvTimeoutError::Timeout) if self.stop.is_stopped() => break None,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break None,
            }
        };
        self.ended = !matches!(got, Some(Ok(_)));
        got
    }

    /// Each stage's time so far, in the order they run.
    pub fn stage_times(&self) -> Vec<StageTime> {
        self.spent
            .iter()
            .map(|(n, s)| (n.clone(), s.ns.load(Relaxed), s.batches.load(Relaxed)))
            .collect()
    }
}

fn deliver<B, E>(
    next: &mut impl FnMut() -> Result<Option<B>, E>,
    stages: &mut [Box<dyn Stage<B, E>>],
    spent: &[(String, Spent)],
    tx: &SyncSender<Result<B, E>>,
    stop: &Stop,
) {
    while !stop.is_stopped() {
        let made = next().and_then(|b| {
            let Some(mut b) = b else { return Ok(None) };
            for (stage, (_, s)) in stages.iter_mut().zip(spent) {
                let t = Instant::now();
                stage.run(&mut b)?;
                s.ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                s.batches.fetch_add(1, Relaxed);
            }
            Ok(Some(b))
        });
        let last = !matches!(made, Ok(Some(_)));
        let Some(made) = made.transpose() else { return };
        // (a failed send: the consumer is gone)
        if tx.send(made).is_err() || last {
            return;
        }
    }
}

impl<B, E> Drop for Delivery<B, E> {
    fn drop(&mut self) {
        self.stop.stop();
        // (the finished batches go first: a thread that waits for room, or for a buffer they hold, goes on)
        self.ready = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Add(u64);

    impl Stage<u64, String> for Add {
        fn name(&self) -> &str {
            "add"
        }
        fn run(&mut self, b: &mut u64) -> Result<(), String> {
            match *b {
                7 => Err("seven".into()),
                9 => panic!("nine"),
                _ => {
                    *b += self.0;
                    Ok(())
                }
            }
        }
    }

    fn upto(from: u64, end: u64) -> impl FnMut() -> Result<Option<u64>, String> + Send {
        let mut i = from;
        move || {
            i += 1;
            Ok((i <= end).then_some(i - 1))
        }
    }

    fn all(mut d: Delivery<u64, String>) -> Vec<Result<u64, String>> {
        std::iter::from_fn(|| d.next_batch()).collect()
    }

    fn start(from: u64, end: u64) -> Delivery<u64, String> {
        let stages: Vec<Box<dyn Stage<_, _>>> = vec![Box::new(Add(100)), Box::new(Add(1000))];
        Delivery::start(2, upto(from, end), stages, Stop::new()).unwrap()
    }

    #[test]
    fn batches_come_in_order_through_every_stage() {
        let want: Vec<Result<u64, String>> = (0..5).map(|i| Ok(i + 1100)).collect();
        assert_eq!(all(start(0, 5)), want);
    }

    #[test]
    fn an_error_comes_after_the_batches_before_it_and_ends_the_delivery() {
        let got = all(start(5, 20));
        assert_eq!(got, [Ok(1105), Ok(1106), Err("seven".into())]);
    }

    #[test]
    fn a_panic_is_an_error() {
        let got = all(start(8, 20));
        assert_eq!((got.len(), &got[0]), (2, &Ok(1108)));
        assert!(got[1].as_ref().unwrap_err().contains("nine"));
    }

    #[test]
    fn it_works_ahead_by_its_depth_and_no_more() {
        let made = Arc::new(AtomicU64::new(0));
        let count = made.clone();
        let next = move || Ok(Some(count.fetch_add(1, Relaxed)));
        let mut d: Delivery<u64, String> = Delivery::start(3, next, vec![], Stop::new()).unwrap();
        assert_eq!(d.next_batch(), Some(Ok(0)));
        std::thread::sleep(Duration::from_millis(100));
        // (one taken, three waiting, one made and waiting for room)
        assert_eq!(made.load(Relaxed), 5);
        assert!(d.stage_times().is_empty());
    }

    #[test]
    fn dropping_it_ends_a_wait_inside_the_engines() {
        let stop = Stop::new();
        let (engine, ended) = (stop.clone(), Arc::new(AtomicU64::new(0)));
        let seen = ended.clone();
        let next = move || {
            while !engine.is_stopped() {
                std::thread::sleep(Duration::from_millis(1));
            }
            seen.fetch_add(1, Relaxed);
            Err("stopped".to_string())
        };
        let d: Delivery<u64, String> = Delivery::start(1, next, vec![], stop).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        drop(d);
        assert_eq!(ended.load(Relaxed), 1);
    }

    #[test]
    fn stage_times_count_the_batches() {
        let mut d = start(0, 5);
        while d.next_batch().is_some() {}
        let times = d.stage_times();
        assert_eq!(times.len(), 2);
        assert!(
            times
                .iter()
                .all(|(n, _, batches)| n == "add" && *batches == 5)
        );
    }
}
