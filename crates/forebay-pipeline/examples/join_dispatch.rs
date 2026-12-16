//! The join coordinator's cost per step with two branches whose engines cost nothing: driven as a runtime list of
//! `Branch` objects (two virtual calls per branch per step) and as a statically typed pair.
//!
//! `cargo run --release -p forebay-pipeline --example join_dispatch`
use std::hint::black_box;
use std::time::Instant;

use forebay_pipeline::join::{Branches, Join};
use forebay_source::example::FailedStep;
use forebay_source::{
    Batch, Branch, BranchOf, Decision, Engine, Error, Export, GroupKey, JoinPart, Recovery,
    Reports, Staged, Stop,
};

type Result<T> = std::result::Result<T, Error>;

const SLOTS: usize = 128;

/// A part of `SLOTS` slots; every `fail_every`-th step fails slot 5.
struct Part {
    step: u64,
    positions: Vec<u64>,
    failed: Vec<usize>,
}

impl Batch for Part {
    fn step(&self) -> u64 {
        self.step
    }
    fn valid(&self) -> usize {
        SLOTS
    }
}

impl JoinPart for Part {
    type Delivered = u64;
    type Error = Error;
    fn key(&self) -> GroupKey {
        GroupKey {
            generation: 1,
            rank: 0,
            step: self.step,
            attempt: 0,
        }
    }
    fn slots(&self) -> usize {
        SLOTS
    }
    fn positions(&self) -> &[u64] {
        &self.positions
    }
    fn failed_slots(&self) -> &[usize] {
        &self.failed
    }
    fn resolve(self, d: Decision<'_>, _cx: &mut Recovery) -> Result<u64> {
        Ok(match d {
            Decision::Gather(src) => src.iter().sum::<usize>() as u64,
            _ => self.step,
        })
    }
}

struct Sink(u64);

impl Export<Sink> for u64 {
    type Error = Error;
    fn export(self, out: &mut Sink) -> Result<()> {
        out.0 = out.0.wrapping_add(self);
        Ok(())
    }
}

struct Free {
    step: u64,
    fail_every: u64,
    positions: Vec<u64>,
    stop: Stop,
}

impl Engine for Free {
    type Batch = Part;
    type Error = Error;
    fn next_batch(&mut self) -> Result<Part> {
        self.next_part()
    }
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

impl Reports for Free {
    type Part = Part;
    fn next_part(&mut self) -> Result<Part> {
        let s = self.step;
        self.step += 1;
        let base = s * SLOTS as u64;
        // (the positions vector is reused: refilled in place, as an engine's metadata is written per step)
        self.positions
            .iter_mut()
            .enumerate()
            .for_each(|(i, p)| *p = base + i as u64);
        Ok(Part {
            step: s,
            positions: self.positions.clone(),
            failed: if s.is_multiple_of(self.fail_every) {
                vec![5]
            } else {
                vec![]
            },
        })
    }
}

struct Pair<'a>(BranchOf<'a, Free>, BranchOf<'a, Free>);

impl Branches<Sink> for Pair<'_> {
    type Error = Error;
    fn count(&self) -> usize {
        2
    }
    fn stage(&mut self, i: usize) -> Result<Staged<'_>> {
        if i == 0 {
            Branch::<Sink>::stage(&mut self.0)
        } else {
            Branch::<Sink>::stage(&mut self.1)
        }
    }
    fn resolve_into(
        &mut self,
        i: usize,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut Sink,
    ) -> Result<()> {
        if i == 0 {
            self.0.resolve_into(d, cx, out)
        } else {
            self.1.resolve_into(d, cx, out)
        }
    }
    fn retire(&mut self, i: usize) {
        if i == 0 {
            Branch::<Sink>::retire(&mut self.0)
        } else {
            Branch::<Sink>::retire(&mut self.1)
        }
    }
}

fn engines(fail_every: u64) -> (Free, Free) {
    let e = || Free {
        step: 0,
        fail_every,
        positions: vec![0; SLOTS],
        stop: Stop::new(),
    };
    (e(), e())
}

fn join() -> Join {
    Join::new(
        vec!["image".into(), "tensor".into()],
        FailedStep::Raise,
        Recovery::new(1 << 20),
    )
}

/// ns per step, the best of `reps` runs of `steps` steps.
fn time(typed: bool, fail_every: u64, steps: u64, reps: usize) -> f64 {
    (0..reps)
        .map(|_| {
            let (mut a, mut b) = engines(fail_every);
            let mut j = join();
            let mut out = Sink(0);
            let t = Instant::now();
            for _ in 0..steps {
                let (mut ba, mut bb) = (BranchOf::new(&mut a), BranchOf::new(&mut b));
                if typed {
                    j.step(&mut Pair(ba, bb), &mut out).unwrap();
                } else {
                    let list: &mut [&mut dyn Branch<Sink, Error = Error>] = &mut [&mut ba, &mut bb];
                    j.step(list, &mut out).unwrap();
                }
            }
            black_box(out.0);
            t.elapsed().as_nanos() as f64 / steps as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let (steps, reps) = (200_000, 7);
    println!("two branches of {SLOTS} slots, ns per joined step (best of {reps} x {steps} steps)");
    for (label, fail_every) in [("no failures", u64::MAX), ("a failure every 10th step", 10)] {
        let pair = time(true, fail_every, steps, reps);
        let list = time(false, fail_every, steps, reps);
        println!(
            "{label:28} typed pair {pair:7.1}   Branch list {list:7.1}   difference {:+.1}",
            list - pair
        );
    }
}
