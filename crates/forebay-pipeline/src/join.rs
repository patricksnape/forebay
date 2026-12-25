//! The join of several engines over one plan: one step of every engine becomes one delivered step.
//!
//! Every branch takes the same groups (a [`forebay_source::fanout`]) and reports its failed slots without replacing
//! them ([`forebay_source::Reports`]). Per step the coordinator:
//!
//! 1. stages one part from every branch and checks that their keys, valid prefixes, slot counts and slot
//!    positions agree (a misaligned step is never delivered);
//! 2. folds each branch's failures into one union before anything is replaced: padding is ignored, and an example
//!    that failed in several branches counts once;
//! 3. settles the union once ([`forebay_source::example::resolve`]): no real failure keeps the parts, a failed example
//!    takes another example of the step in every branch ([`Decision::Gather`]) or is zeroed in every branch
//!    ([`Decision::Zero`]), and a step whose every example failed raises or is zeroed, as [`OnFailure`] says;
//! 4. resolves every part with that one decision and exports it.
//!
//! An error at any point retires every staged part (their buffers go back to their engines), nothing is delivered,
//! and the join refuses further steps: a caller's checkpoint still names the step.
//!
//! The coordinator drives any [`Branches`]: a runtime list of [`Branch`] objects (two virtual calls per branch per
//! step), or a caller's own statically typed list.
//!
//! Trace spans (`forebay_core::trace`): `join.wait` (staging one branch's part, argument `branch`), `join.settle` and
//! `join.resolve` (resolving and exporting one branch's part, argument `branch`).

use forebay_core::trace;
use forebay_source::example::{OnFailure, Resolution, lost, resolve_sets};
use forebay_source::{Branch, Decision, GroupKey, Recovery, Staged};

/// The recovery allowance of a join: what a step's replacements may allocate beside the engines' own buffers.
pub const RECOVERY_BYTES: usize = 64 << 20;

/// A joined step that was not delivered. `E` is the branches' own error type.
#[derive(Debug)]
pub enum Error<E> {
    /// An error of the branches' type: one a branch returned, or a step whose every example failed under
    /// [`OnFailure::Replace`] ([`forebay_source::Error::Lost`], converted as the branches convert it).
    Branch(E),
    /// The join refuses steps after an earlier error.
    Stopped,
    /// The join was given `given` branches, not the `expected` it was opened with.
    Count { expected: usize, given: usize },
    /// A branch's part has a position count unlike its slot count, or more real examples than slots.
    Malformed {
        branch: String,
        positions: usize,
        slots: usize,
        valid: usize,
        step: u64,
    },
    /// A branch reported a failed slot beyond its part's slots.
    FailedSlot {
        branch: String,
        slot: usize,
        slots: usize,
        step: u64,
    },
    /// Branch `branch` staged other examples than the first branch, `first`, at step `step`. (`why` is boxed: it
    /// holds two keys, and a step's result stays small.)
    Disagree {
        step: u64,
        first: String,
        branch: String,
        why: Box<Disagreement>,
    },
}

/// How a branch's part differs from the first branch's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disagreement {
    Key {
        key: GroupKey,
        first: GroupKey,
    },
    Slots {
        slots: usize,
        valid: usize,
        first_slots: usize,
        first_valid: usize,
    },
    Position {
        slot: usize,
        position: u64,
        first: u64,
    },
}

impl<E> From<E> for Error<E> {
    fn from(e: E) -> Self {
        Error::Branch(e)
    }
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Branch(e) => e.fmt(f),
            Error::Stopped => {
                f.write_str("join: stopped after an earlier error (open the pipeline again)")
            }
            Error::Count { expected, given } => {
                write!(f, "join of {expected} branches given {given}")
            }
            Error::Malformed {
                branch,
                positions,
                slots,
                valid,
                step,
            } => write!(
                f,
                "join: the {branch} branch reported {positions} positions for {slots} slots ({valid} real) at step \
                 {step}"
            ),
            Error::FailedSlot {
                branch,
                slot,
                slots,
                step,
            } => write!(
                f,
                "join: the {branch} branch reported failed slot {slot} of {slots} at step {step}"
            ),
            Error::Disagree {
                step,
                first,
                branch,
                why,
            } => write!(
                f,
                "forebay: the joined sources disagree at step {step} ({first} and {branch}): {why}; a misaligned step \
                 is never delivered"
            ),
        }
    }
}

impl std::fmt::Display for Disagreement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Disagreement::Key { key, first } => {
                write!(f, "its key is {key:?}, the first branch's {first:?}")
            }
            Disagreement::Slots {
                slots,
                valid,
                first_slots,
                first_valid,
            } => write!(
                f,
                "it holds {slots} slots ({valid} real), the first branch {first_slots} ({first_valid} real)"
            ),
            Disagreement::Position {
                slot,
                position,
                first,
            } => write!(
                f,
                "its slot {slot} holds position {position}, the first branch's position {first}"
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Branch(e) => e.source(),
            _ => None,
        }
    }
}

/// The branches of a join, by index: what the coordinator calls per step.
pub trait Branches<O> {
    /// The branches' own error type.
    type Error;
    fn count(&self) -> usize;
    fn stage(&mut self, i: usize) -> Result<Staged<'_>, Self::Error>;
    fn resolve_into(
        &mut self,
        i: usize,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut O,
    ) -> Result<(), Self::Error>;
    fn retire(&mut self, i: usize);
}

impl<O, E> Branches<O> for [&mut dyn Branch<O, Error = E>] {
    type Error = E;

    fn count(&self) -> usize {
        self.len()
    }

    fn stage(&mut self, i: usize) -> Result<Staged<'_>, E> {
        self[i].stage()
    }

    fn resolve_into(
        &mut self,
        i: usize,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut O,
    ) -> Result<(), E> {
        self[i].resolve_into(d, cx, out)
    }

    fn retire(&mut self, i: usize) {
        self[i].retire();
    }
}

/// What a joined step delivered beside its parts' outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Joined {
    pub key: GroupKey,
    /// Real examples (a prefix of the slots).
    pub valid: usize,
    pub slots: usize,
    /// Real examples that failed in any branch, each counted once.
    pub failures: usize,
    /// Failed examples replaced, as (slot, source slot) pairs.
    pub replaced: Vec<(usize, usize)>,
    /// Failed examples delivered zeroed with their planned identity.
    pub zeroed: Vec<usize>,
}

/// The decision of one step, before it borrows the donor list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Keep,
    Gather,
    Zero,
}

/// The coordinator of one joined run.
pub struct Join {
    names: Vec<String>,
    on_failure: OnFailure,
    recovery: Recovery,
    /// This step: the first branch's key, valid prefix and slots, its positions, the union of real failures and
    /// the donors (reused from step to step).
    first: Option<(GroupKey, usize, usize)>,
    positions: Vec<u64>,
    failed: Vec<bool>,
    src: Vec<usize>,
    /// This step's slots delivered zeroed.
    zero: Vec<usize>,
    /// A step's rows per set, for a plan of sets of rows (None: every slot is an example of its own).
    set: Option<SetRows>,
    broken: bool,
}

/// The rows per set of a step.
pub type SetRows = Box<dyn Fn(u64) -> usize + Send>;

impl Join {
    /// A join of the branches `names` (for errors), in their order.
    pub fn new(names: Vec<String>, on_failure: OnFailure, recovery: Recovery) -> Self {
        Join {
            names,
            on_failure,
            recovery,
            first: None,
            positions: Vec::new(),
            failed: Vec::new(),
            src: Vec::new(),
            zero: Vec::new(),
            set: None,
            broken: false,
        }
    }

    /// Replace failed examples within their set ([`forebay_source::example::resolve_sets`]).
    pub fn with_sets(mut self, set: Option<SetRows>) -> Self {
        self.set = set;
        self
    }

    /// The recovery allowance and the most a step drew from it.
    pub fn recovery(&self) -> &Recovery {
        &self.recovery
    }

    /// The next joined step: one part of every branch, resolved with one decision and exported into `out` in
    /// branch order. On an error `out` may hold the exports of the branches before the failing one: drop it.
    pub fn step<O, B>(&mut self, branches: &mut B, out: &mut O) -> Result<Joined, Error<B::Error>>
    where
        B: Branches<O> + ?Sized,
        B::Error: From<forebay_source::Error>,
    {
        if self.broken {
            return Err(Error::Stopped);
        }
        let n = branches.count();
        if n != self.names.len() {
            return Err(Error::Count {
                expected: self.names.len(),
                given: n,
            });
        }
        self.recovery.reset();
        self.first = None;
        for i in 0..n {
            let r = {
                // (the wait for branch i's part: the oldest branch holds the step)
                let _wait = trace::span(c"join.wait").arg("branch", i as u64);
                match branches.stage(i) {
                    Ok(s) => self.fold(i, s),
                    Err(e) => Err(Error::Branch(e)),
                }
            };
            if let Err(e) = r {
                (0..=i).for_each(|j| branches.retire(j));
                self.broken = true;
                return Err(e);
            }
        }
        let (key, valid, slots) = self.first.expect("a join has branches");
        let settled = {
            let _settle = trace::span(c"join.settle");
            self.decide(key.step, valid)
        };
        let kind = match settled {
            Ok(k) => k,
            Err(e) => {
                (0..n).for_each(|j| branches.retire(j));
                self.broken = true;
                return Err(e);
            }
        };
        let src = std::mem::take(&mut self.src);
        let mut zero = std::mem::take(&mut self.zero);
        zero.clear();
        if kind == Kind::Zero {
            zero.extend((0..valid).filter(|&i| self.failed[i]));
        }
        let d = match kind {
            Kind::Keep => Decision::Keep,
            Kind::Gather => Decision::Gather(&src),
            Kind::Zero => Decision::Zero(&zero),
        };
        for i in 0..n {
            let resolved = {
                let _resolve = trace::span(c"join.resolve").arg("branch", i as u64);
                branches.resolve_into(i, d, &mut self.recovery, out)
            };
            if let Err(e) = resolved {
                (i + 1..n).for_each(|j| branches.retire(j));
                (self.src, self.zero) = (src, zero);
                self.broken = true;
                return Err(Error::Branch(e));
            }
        }
        let real = &self.failed[..valid];
        let joined = Joined {
            key,
            valid,
            slots,
            failures: real.iter().filter(|&&f| f).count(),
            replaced: match kind {
                Kind::Gather => (0..valid)
                    .filter(|&i| src[i] != i)
                    .map(|i| (i, src[i]))
                    .collect(),
                _ => Vec::new(),
            },
            zeroed: zero.clone(),
        };
        (self.src, self.zero) = (src, zero);
        Ok(joined)
    }

    /// Check branch `i`'s staged part against the first branch's and add its real failures to the union.
    fn fold<E>(&mut self, i: usize, s: Staged<'_>) -> Result<(), Error<E>> {
        if s.positions.len() != s.slots || s.valid > s.slots {
            return Err(Error::Malformed {
                branch: self.names[i].clone(),
                positions: s.positions.len(),
                slots: s.slots,
                valid: s.valid,
                step: s.key.step,
            });
        }
        match self.first {
            None => {
                self.first = Some((s.key, s.valid, s.slots));
                self.positions.clear();
                self.positions.extend_from_slice(s.positions);
                self.failed.clear();
                self.failed.resize(s.slots, false);
            }
            Some((key, valid, slots)) => {
                let bad = if s.key != key {
                    Some(Disagreement::Key {
                        key: s.key,
                        first: key,
                    })
                } else if s.slots != slots || s.valid != valid {
                    Some(Disagreement::Slots {
                        slots: s.slots,
                        valid: s.valid,
                        first_slots: slots,
                        first_valid: valid,
                    })
                } else if s.positions != self.positions.as_slice() {
                    let at = (0..slots)
                        .find(|&k| s.positions[k] != self.positions[k])
                        .unwrap_or(0);
                    Some(Disagreement::Position {
                        slot: at,
                        position: s.positions[at],
                        first: self.positions[at],
                    })
                } else {
                    None
                };
                if let Some(why) = bad {
                    return Err(Error::Disagree {
                        step: key.step,
                        first: self.names[0].clone(),
                        branch: self.names[i].clone(),
                        why: Box::new(why),
                    });
                }
            }
        }
        for &f in s.failed {
            if f >= s.slots {
                return Err(Error::FailedSlot {
                    branch: self.names[i].clone(),
                    slot: f,
                    slots: s.slots,
                    step: s.key.step,
                });
            }
            // (a padding slot's failure is ignored: the consumer trims padding, and its branch zeroed it)
            if f < s.valid {
                self.failed[f] = true;
            }
        }
        Ok(())
    }

    /// Settle the union once.
    fn decide<E: From<forebay_source::Error>>(
        &mut self,
        step: u64,
        valid: usize,
    ) -> Result<Kind, Error<E>> {
        if !self.failed.iter().any(|&f| f) {
            return Ok(Kind::Keep);
        }
        if self.on_failure == OnFailure::Zero {
            return Ok(Kind::Zero);
        }
        let set = self.set.as_ref().map_or(1, |f| f(step));
        match resolve_sets(&self.failed, valid, set) {
            Resolution::Intact => Ok(Kind::Keep),
            Resolution::Substituted(src) => {
                self.src = src;
                Ok(Kind::Gather)
            }
            Resolution::Lost | Resolution::Zeroed => match self.on_failure {
                OnFailure::Replace => Err(Error::Branch(lost("join", step).into())),
                OnFailure::ReplaceOrZero | OnFailure::Zero => Ok(Kind::Zero),
            },
        }
    }
}

/// Signal every branch to stop, then finish each (siblings are signalled before any is joined); the first error.
pub fn finish_all<O, E>(branches: &mut [&mut dyn Branch<O, Error = E>]) -> Result<(), E> {
    for b in branches.iter() {
        b.stop_handle().stop();
    }
    let mut first = None;
    for b in branches.iter_mut() {
        if let Err(e) = b.finish() {
            first.get_or_insert(e);
        }
    }
    first.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::{Batch, BranchOf, Engine, Export, JoinPart, Reports, Stop};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// The test branches' error: a message (the source interface's errors as theirs).
    #[derive(Debug)]
    struct Msg(String);

    impl std::fmt::Display for Msg {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl From<forebay_source::Error> for Msg {
        fn from(e: forebay_source::Error) -> Self {
            Msg(e.to_string())
        }
    }

    type Result<T> = std::result::Result<T, Msg>;

    /// A CPU branch: each slot's payload is a ragged list of bytes, its row the position.
    struct Part {
        key: GroupKey,
        valid: usize,
        positions: Vec<u64>,
        failed: Vec<usize>,
        payload: Vec<Vec<u8>>,
        name: &'static str,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Out {
        name: &'static str,
        positions: Vec<u64>,
        payload: Vec<Vec<u8>>,
    }

    impl Batch for Part {
        fn step(&self) -> u64 {
            self.key.step
        }
        fn valid(&self) -> usize {
            self.valid
        }
    }

    impl JoinPart for Part {
        type Delivered = Out;
        type Error = Msg;
        fn key(&self) -> GroupKey {
            self.key
        }
        fn slots(&self) -> usize {
            self.positions.len()
        }
        fn positions(&self) -> &[u64] {
            &self.positions
        }
        fn failed_slots(&self) -> &[usize] {
            &self.failed
        }
        fn resolve(mut self, d: Decision<'_>, cx: &mut Recovery) -> Result<Out> {
            match d {
                Decision::Keep => {}
                Decision::Gather(src) => {
                    // (a ragged output: the new buffer is charged before it exists)
                    let need = src
                        .iter()
                        .try_fold(0usize, |a, &j| a.checked_add(self.payload[j].len()));
                    cx.charge(need.ok_or_else(|| Msg("overflow".into()))?)
                        .map_err(|e| Msg(e.to_string()))?;
                    self.payload = src.iter().map(|&j| self.payload[j].clone()).collect();
                    self.positions = src.iter().map(|&j| self.positions[j]).collect();
                }
                Decision::Zero(slots) => {
                    for &s in slots {
                        self.payload[s].clear();
                    }
                }
            }
            Ok(Out {
                name: self.name,
                positions: self.positions,
                payload: self.payload,
            })
        }
    }

    impl Export<Vec<Out>> for Out {
        type Error = Msg;
        fn export(self, out: &mut Vec<Out>) -> Result<()> {
            out.push(self);
            Ok(())
        }
    }

    /// A branch's steps: (valid, failed slots, payload lengths) per step, from a channel so a test can stall it.
    struct Fake {
        name: &'static str,
        rx: Receiver<(usize, Vec<usize>, Vec<usize>)>,
        step: u64,
        stop: Stop,
        shift: bool,
    }

    impl Engine for Fake {
        type Batch = Part;
        type Error = Msg;
        fn next_batch(&mut self) -> Result<Part> {
            self.next_part()
        }
        fn finish(&mut self) -> Result<()> {
            self.stop.stop();
            Ok(())
        }
        fn stop_handle(&self) -> Stop {
            self.stop.clone()
        }
    }

    impl Reports for Fake {
        type Part = Part;
        fn next_part(&mut self) -> Result<Part> {
            let (valid, failed, lens) = loop {
                if self.stop.is_stopped() {
                    return Err(Msg(format!("{} stopped", self.name)));
                }
                match self.rx.recv_timeout(Duration::from_millis(5)) {
                    Ok(v) => break v,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(_) => return Err(Msg("no more steps".into())),
                }
            };
            let n = lens.len() as u64;
            let s = self.step;
            self.step += 1;
            let shift = u64::from(self.shift && s == 1);
            Ok(Part {
                key: GroupKey {
                    generation: 7,
                    rank: 0,
                    step: s,
                    attempt: 0,
                },
                valid,
                positions: (0..n).map(|i| s * n + i + shift).collect(),
                payload: lens
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| {
                        if failed.contains(&i) {
                            vec![]
                        } else {
                            vec![i as u8; l]
                        }
                    })
                    .collect(),
                failed,
                name: self.name,
            })
        }
    }

    /// A fake branch's step: (valid, failed slots, payload lengths).
    type FakeStep = (usize, Vec<usize>, Vec<usize>);

    fn fake(name: &'static str) -> (Fake, Sender<FakeStep>) {
        let (tx, rx) = channel();
        let f = Fake {
            name,
            rx,
            step: 0,
            stop: Stop::new(),
            shift: false,
        };
        (f, tx)
    }

    fn join(names: &[&str], on_failure: OnFailure, limit: usize) -> Join {
        Join::new(
            names.iter().map(|s| s.to_string()).collect(),
            on_failure,
            Recovery::new(limit),
        )
    }

    fn step3(
        j: &mut Join,
        a: &mut Fake,
        b: &mut Fake,
        c: &mut Fake,
    ) -> std::result::Result<(Joined, Vec<Out>), Error<Msg>> {
        let (mut a, mut b, mut c) = (BranchOf::new(a), BranchOf::new(b), BranchOf::new(c));
        let mut out = Vec::new();
        let list: &mut [&mut dyn Branch<Vec<Out>, Error = Msg>] = &mut [&mut a, &mut b, &mut c];
        let got = j.step(list, &mut out)?;
        Ok((got, out))
    }

    #[test]
    fn failures_of_every_branch_settle_once_and_a_ragged_output_grows_within_the_allowance() {
        // The probe's first step: each branch fails one slot; only slot 3 has a whole example. The ragged
        // branch's lengths [1, 2, 0, 4] (7 values) become [4, 4, 4, 4] (16); the other two branches' outputs
        // charge 4 each.
        for (limit, fits) in [(24, true), (23, false)] {
            let ((mut a, ta), (mut b, tb), (mut c, tc)) =
                (fake("image"), fake("tensor"), fake("npy"));
            ta.send((4, vec![0], vec![1; 4])).unwrap();
            tb.send((4, vec![1], vec![1; 4])).unwrap();
            tc.send((4, vec![2], vec![1, 2, 0, 4])).unwrap();
            let mut j = join(&["image", "tensor", "npy"], OnFailure::Replace, limit);
            let got = step3(&mut j, &mut a, &mut b, &mut c);
            if !fits {
                let e = got.err().unwrap().to_string();
                assert!(
                    e.contains("needs 16 bytes") && e.contains("15 of its 23 bytes"),
                    "{e}"
                );
                // (the join stops: the step is never delivered)
                assert!(step3(&mut j, &mut a, &mut b, &mut c).is_err());
                continue;
            }
            let (joined, out) = got.unwrap();
            assert_eq!(joined.failures, 3);
            assert_eq!(joined.replaced, vec![(0, 3), (1, 3), (2, 3)]);
            for o in &out {
                assert_eq!(o.positions, vec![3, 3, 3, 3], "{}", o.name);
            }
            assert_eq!(out[2].payload.iter().map(Vec::len).sum::<usize>(), 16);
            assert_eq!(j.recovery().peak(), 24);
        }
    }

    #[test]
    fn padding_failures_and_an_empty_rank_keep_their_step() {
        let ((mut a, ta), (mut b, tb), (mut c, tc)) = (fake("a"), fake("b"), fake("c"));
        // Step 0: one real example of four, padding slots 1 and 2 failed. Step 1: no real example.
        for (valid, fa, fb) in [(1, vec![1], vec![2]), (0, vec![0, 3], vec![])] {
            ta.send((valid, fa, vec![1; 4])).unwrap();
            tb.send((valid, fb, vec![1; 4])).unwrap();
            tc.send((valid, vec![], vec![1; 4])).unwrap();
        }
        let mut j = join(&["a", "b", "c"], OnFailure::Replace, 0);
        for s in 0..2 {
            let (joined, out) = step3(&mut j, &mut a, &mut b, &mut c).unwrap();
            assert_eq!((joined.key.step, joined.failures), (s, 0));
            assert!(joined.replaced.is_empty() && joined.zeroed.is_empty());
            assert_eq!(out[0].positions, (4 * s..4 * s + 4).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_step_whose_every_example_failed_raises_or_is_delivered_zeroed() {
        for policy in [
            OnFailure::Replace,
            OnFailure::ReplaceOrZero,
            OnFailure::Zero,
        ] {
            let ((mut a, ta), (mut b, tb), (mut c, tc)) = (fake("a"), fake("b"), fake("c"));
            ta.send((2, vec![0], vec![3; 2])).unwrap();
            tb.send((2, vec![1], vec![3; 2])).unwrap();
            tc.send((2, vec![], vec![3; 2])).unwrap();
            let mut j = join(&["a", "b", "c"], policy, 0);
            let got = step3(&mut j, &mut a, &mut b, &mut c);
            match policy {
                OnFailure::Replace => {
                    let e = got.err().unwrap().to_string();
                    assert!(e.contains("every sample of step 0 failed"), "{e}");
                }
                OnFailure::ReplaceOrZero | OnFailure::Zero => {
                    let (joined, out) = got.unwrap();
                    assert_eq!((joined.failures, joined.zeroed.clone()), (2, vec![0, 1]));
                    for o in &out {
                        assert_eq!(o.positions, vec![0, 1]);
                        assert!(o.payload.iter().all(Vec::is_empty), "{}", o.name);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_clears_a_failed_slot_in_every_branch_and_keeps_the_others() {
        let ((mut a, ta), (mut b, tb), (mut c, tc)) = (fake("a"), fake("b"), fake("c"));
        for (tx, failed) in [(ta, vec![1]), (tb, vec![]), (tc, vec![])] {
            tx.send((3, failed.clone(), vec![3; 4])).unwrap();
            tx.send((3, vec![], vec![3; 4])).unwrap();
        }
        let mut j = join(&["a", "b", "c"], OnFailure::Zero, 0);
        let (joined, out) = step3(&mut j, &mut a, &mut b, &mut c).unwrap();
        assert_eq!((joined.failures, joined.zeroed), (1, vec![1]));
        assert!(joined.replaced.is_empty());
        for o in &out {
            assert_eq!(o.positions, vec![0, 1, 2, 3]);
            let empty: Vec<bool> = o.payload.iter().map(Vec::is_empty).collect();
            assert_eq!(empty, vec![false, true, false, false], "{}", o.name);
        }
        let (joined, _) = step3(&mut j, &mut a, &mut b, &mut c).unwrap();
        assert!(joined.zeroed.is_empty());
    }

    #[test]
    fn a_branch_that_shifted_its_slots_is_never_delivered() {
        let ((mut a, ta), (mut b, tb), (mut c, tc)) = (fake("image"), fake("tensor"), fake("c"));
        b.shift = true;
        for _ in 0..2 {
            ta.send((4, vec![], vec![1; 4])).unwrap();
            tb.send((4, vec![], vec![1; 4])).unwrap();
            tc.send((4, vec![], vec![1; 4])).unwrap();
        }
        let mut j = join(&["image", "tensor", "c"], OnFailure::Replace, 0);
        step3(&mut j, &mut a, &mut b, &mut c).unwrap();
        let e = step3(&mut j, &mut a, &mut b, &mut c)
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("disagree at step 1 (image and tensor)") && e.contains("position 5"),
            "{e}"
        );
    }

    #[test]
    fn a_stalled_oldest_branch_delays_the_step_and_a_stop_ends_the_wait() {
        let ((mut a, ta), (mut b, tb), (mut c, tc)) = (fake("a"), fake("b"), fake("c"));
        let mut j = join(&["a", "b", "c"], OnFailure::Replace, 0);
        // b and c are a step ahead; a's step 0 arrives late.
        for t in [&tb, &tc] {
            t.send((2, vec![], vec![1; 2])).unwrap();
            t.send((2, vec![], vec![1; 2])).unwrap();
        }
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            ta.send((2, vec![], vec![1; 2])).unwrap();
            ta
        });
        let (joined, _) = step3(&mut j, &mut a, &mut b, &mut c).unwrap();
        assert_eq!(joined.key.step, 0);
        let _ta = late.join().unwrap();
        // Step 1: a never delivers; a stop from another thread ends the wait.
        let stop = a.stop_handle();
        let closer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            stop.stop();
        });
        let e = step3(&mut j, &mut a, &mut b, &mut c)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("a stopped"), "{e}");
        closer.join().unwrap();
        let (mut ba, mut bb, mut bc) = (
            BranchOf::new(&mut a),
            BranchOf::new(&mut b),
            BranchOf::new(&mut c),
        );
        let list: &mut [&mut dyn Branch<Vec<Out>, Error = Msg>] = &mut [&mut ba, &mut bb, &mut bc];
        finish_all(list).unwrap();
        assert!(b.stop_handle().is_stopped() && c.stop_handle().is_stopped());
        let _ = (tb, tc);
    }

    #[test]
    fn the_join_errors_read_as_their_messages() {
        let key = |step| GroupKey {
            generation: 7,
            rank: 0,
            step,
            attempt: 0,
        };
        let disagree = |why| Error::<Msg>::Disagree {
            step: 1,
            first: "image".into(),
            branch: "tensor".into(),
            why: Box::new(why),
        };
        for (e, want) in [
            (
                Error::Stopped,
                "join: stopped after an earlier error (open the pipeline again)".to_string(),
            ),
            (
                Error::Count {
                    expected: 3,
                    given: 2,
                },
                "join of 3 branches given 2".into(),
            ),
            (
                Error::Malformed {
                    branch: "image".into(),
                    positions: 3,
                    slots: 4,
                    valid: 2,
                    step: 5,
                },
                "join: the image branch reported 3 positions for 4 slots (2 real) at step 5".into(),
            ),
            (
                Error::FailedSlot {
                    branch: "image".into(),
                    slot: 4,
                    slots: 4,
                    step: 5,
                },
                "join: the image branch reported failed slot 4 of 4 at step 5".into(),
            ),
            (
                disagree(Disagreement::Key {
                    key: key(2),
                    first: key(1),
                }),
                format!(
                    "forebay: the joined sources disagree at step 1 (image and tensor): its key is {:?}, the first \
                     branch's {:?}; a misaligned step is never delivered",
                    key(2),
                    key(1)
                ),
            ),
            (
                disagree(Disagreement::Slots {
                    slots: 4,
                    valid: 3,
                    first_slots: 4,
                    first_valid: 4,
                }),
                "forebay: the joined sources disagree at step 1 (image and tensor): it holds 4 slots (3 real), the \
                 first branch 4 (4 real); a misaligned step is never delivered"
                    .into(),
            ),
            (
                Error::Branch(Msg("a stopped".into())),
                "a stopped".into(),
            ),
        ] {
            assert_eq!(e.to_string(), want);
        }
    }

    /// A statically typed list: the coordinator's other dispatch.
    struct Pair<'a, A: Reports, B: Reports>(BranchOf<'a, A>, BranchOf<'a, B>);

    impl<A, B> Branches<Vec<Out>> for Pair<'_, A, B>
    where
        A: Reports<Error = Msg>,
        B: Reports<Error = Msg>,
        <A::Part as JoinPart>::Delivered: Export<Vec<Out>, Error = Msg>,
        <B::Part as JoinPart>::Delivered: Export<Vec<Out>, Error = Msg>,
    {
        type Error = Msg;
        fn count(&self) -> usize {
            2
        }
        fn stage(&mut self, i: usize) -> Result<Staged<'_>> {
            if i == 0 {
                self.0.stage()
            } else {
                self.1.stage()
            }
        }
        fn resolve_into(
            &mut self,
            i: usize,
            d: Decision<'_>,
            cx: &mut Recovery,
            out: &mut Vec<Out>,
        ) -> Result<()> {
            if i == 0 {
                Branch::resolve_into(&mut self.0, d, cx, out)
            } else {
                Branch::resolve_into(&mut self.1, d, cx, out)
            }
        }
        fn retire(&mut self, i: usize) {
            if i == 0 {
                Branch::<Vec<Out>>::retire(&mut self.0)
            } else {
                Branch::<Vec<Out>>::retire(&mut self.1)
            }
        }
    }

    #[test]
    fn a_typed_pair_and_a_branch_list_deliver_the_same_steps() {
        let run = |typed: bool| {
            let ((mut a, ta), (mut b, tb)) = (fake("a"), fake("b"));
            for s in 0..4usize {
                ta.send((4, if s == 1 { vec![2] } else { vec![] }, vec![2; 4]))
                    .unwrap();
                tb.send((4, if s == 2 { vec![0, 3] } else { vec![] }, vec![2; 4]))
                    .unwrap();
            }
            let mut j = join(&["a", "b"], OnFailure::Replace, 1 << 10);
            let mut got = Vec::new();
            for _ in 0..4 {
                let mut out = Vec::new();
                let (mut ba, mut bb) = (BranchOf::new(&mut a), BranchOf::new(&mut b));
                let joined = if typed {
                    j.step(&mut Pair(ba, bb), &mut out).unwrap()
                } else {
                    let list: &mut [&mut dyn Branch<Vec<Out>, Error = Msg>] =
                        &mut [&mut ba, &mut bb];
                    j.step(list, &mut out).unwrap()
                };
                got.push((joined, out));
            }
            got
        };
        let (typed, list) = (run(true), run(false));
        assert_eq!(typed, list);
        assert_eq!(list[1].0.replaced, vec![(2, 3)]);
        assert_eq!(list[2].0.replaced, vec![(0, 1), (3, 1)]);
        assert_eq!(list[2].1[0].positions, vec![9, 9, 10, 9]);
    }

    #[test]
    fn a_shared_feed_computes_each_group_once_and_frees_it_when_every_branch_took_it() {
        use forebay_source::{Feed, Group, fanout};
        struct Count(Arc<Mutex<u64>>);
        impl Feed for Count {
            type Selection = u64;
            type Handle = Group<u64>;
            type Error = String;
            fn take_group(&mut self) -> std::result::Result<Group<u64>, String> {
                let mut n = self.0.lock().unwrap();
                *n += 1;
                if *n > 5 {
                    return Err("planner failed at 5".into());
                }
                Ok(Group {
                    step: *n - 1,
                    rank: 0,
                    slots: 1,
                    valid_prefix: 1,
                    selection: *n - 1,
                })
            }
        }
        let calls = Arc::new(Mutex::new(0));
        let mut taps = fanout(Count(calls.clone()), 3);
        let g = taps[0].generation();
        assert!(g > 0 && taps.iter().all(|t| t.generation() == g));
        let mut c = taps.pop().unwrap();
        let (a0, b0) = (taps[0].take_group().unwrap(), taps[1].take_group().unwrap());
        assert!(Arc::ptr_eq(&a0, &b0));
        // (a branch that dropped its tap holds nothing back)
        assert_eq!(c.take_group().unwrap().step, 0);
        drop(c);
        for s in 1..5 {
            assert_eq!(taps[0].take_group().unwrap().step, s);
        }
        for s in 1..5 {
            assert_eq!(taps[1].take_group().unwrap().step, s);
        }
        assert_eq!(*calls.lock().unwrap(), 5);
        for t in &mut taps {
            assert_eq!(t.take_group().unwrap_err().0, "planner failed at 5");
        }
    }
}
