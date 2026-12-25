//! A complete training example is the unit of failure.
//!
//! When a required component of an example fails (an image that does not decode, a tensor that is corrupt or too
//! large for its column), the whole example is replaced by another example of the same group: every output of the
//! failed slot (pixels, tensors, fields, label, row, position, epoch and draw key) comes from the substitute, so slot
//! `i` of every output is one example. The policy is a pure function of the group's validated outcomes, shared by
//! every lane that substitutes, so they resolve the same failures the same way:
//!
//! - a failed slot takes the next slot of the valid prefix, in planned slot order and wrapping around, whose example
//!   succeeded; a substitute keeps its own draw key, so its augmentation is the one it drew;
//! - a padding slot (past the valid prefix) that failed takes the first successful example; the consumer trims
//!   padding, so this only keeps its bytes defined;
//! - a group whose valid prefix holds failures and no successful example cannot substitute: [`OnFailure`] says
//!   whether the group fails (the default) or is delivered with its failed examples zeroed.
//!
//! [`OnFailure::Zero`] substitutes nothing: every failed example is delivered zeroed, as an evaluation wants, which
//! would count a substitute twice.
//!
//! The group keeps its step, so the global step count is the same on every rank, and each failed example counts
//! once however many of its components failed.
//!
//! A zeroed slot keeps the identity of its planned example (row, position, epoch, draw key, label and fields) and
//! carries no payload: every fixed-shape output of the slot is zeros and every ragged one is empty. Beside other
//! lanes, each lane reports its failures this way ([`Policy::Report`]) and the join resolves them across lanes.

use crate::Error;

/// What a failed example's slot delivers (`to_torch(on_failure=)`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OnFailure {
    /// Another example of its group; a group with none to copy fails: the lane returns an error.
    #[default]
    Replace,
    /// Another example of its group; a group with none to copy is delivered zeroed ([`Resolution::Zeroed`]).
    ReplaceOrZero,
    /// Its planned identity and a zeroed payload ([`Resolution::Zeroed`]).
    Zero,
}

impl OnFailure {
    /// `"replace"`, `"replace_or_zero"` or `"zero"` (the values of `forebay.OnFailure`).
    pub fn parse(s: &str) -> Result<Self, Error> {
        match s {
            "replace" => Ok(OnFailure::Replace),
            "replace_or_zero" => Ok(OnFailure::ReplaceOrZero),
            "zero" => Ok(OnFailure::Zero),
            _ => Err(Error::OnFailure(s.to_string())),
        }
    }
}

/// How a lane treats its failed examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Settle them itself, as the [`OnFailure`] says.
    Settle(OnFailure),
    /// Zero every failed example and report it: the lane runs beside others, and their join settles the slots
    /// that failed in any lane with this module's policy.
    Report,
}

impl Default for Policy {
    fn default() -> Self {
        Policy::Settle(OnFailure::Replace)
    }
}

impl Policy {
    /// The policy of a lane opened with `on_failure` ([`OnFailure::parse`]), reporting its failures to a join when
    /// `report`.
    pub fn parse(on_failure: &str, report: bool) -> Result<Self, Error> {
        let f = OnFailure::parse(on_failure)?;
        Ok(if report {
            Policy::Report
        } else {
            Policy::Settle(f)
        })
    }
}

/// How a group's failures resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// No slot failed (or only padding slots, with no successful example to copy): deliver as planned.
    Intact,
    /// `src[i]` is the slot whose example slot `i` delivers (`i` itself unless slot `i` failed).
    Substituted(Vec<usize>),
    /// Every example of the valid prefix failed: no slot can substitute.
    Lost,
    /// Deliver as planned, the failed slots zeroed: every slot keeps its planned identity, and a failed slot's
    /// payload is zeros (ragged outputs: empty).
    Zeroed,
}

/// Resolve `failed` (one flag per slot) for a group whose first `valid` slots are real examples.
pub fn resolve(failed: &[bool], valid: usize) -> Resolution {
    let n = failed.len();
    let valid = valid.min(n);
    if !failed.iter().any(|&f| f) {
        return Resolution::Intact;
    }
    let Some(first_good) = (0..valid).find(|&i| !failed[i]) else {
        return if failed[..valid].iter().any(|&f| f) {
            Resolution::Lost
        } else {
            Resolution::Intact
        };
    };
    let src = (0..n)
        .map(|s| match (failed[s], s < valid) {
            (false, _) => s,
            (true, true) => (1..valid)
                .map(|d| (s + d) % valid)
                .find(|&j| !failed[j])
                .unwrap_or(first_good),
            (true, false) => first_good,
        })
        .collect();
    Resolution::Substituted(src)
}

/// [`resolve`] for a group of sets of `set` consecutive slots (the frames of one scene): a failed slot takes the next
/// successful slot of its own set, and a set without one takes a whole set, slot by slot, as [`resolve`] would choose
/// it. With `set` 1 it is [`resolve`].
pub fn resolve_sets(failed: &[bool], valid: usize, set: usize) -> Resolution {
    if set <= 1 || !failed.len().is_multiple_of(set) {
        return resolve(failed, valid);
    }
    if !failed.iter().any(|&f| f) {
        return Resolution::Intact;
    }
    let mut src: Vec<usize> = (0..failed.len()).collect();
    let mut gone = Vec::with_capacity(failed.len() / set);
    for (k, own) in failed.chunks(set).enumerate() {
        gone.push(own.iter().all(|&f| f));
        for i in (0..set).filter(|&i| own[i]) {
            if let Some(j) = (1..set).map(|d| (i + d) % set).find(|&j| !own[j]) {
                src[k * set + i] = k * set + j;
            }
        }
    }
    match resolve(&gone, valid.div_ceil(set)) {
        Resolution::Substituted(of) => {
            let own = src.clone();
            for (k, &j) in of.iter().enumerate().filter(|&(k, &j)| k != j) {
                src[k * set..(k + 1) * set].copy_from_slice(&own[j * set..(j + 1) * set]);
            }
            Resolution::Substituted(src)
        }
        Resolution::Intact => Resolution::Substituted(src),
        r => r,
    }
}

/// Resolve `failed` under `policy`: [`resolve`], then a lost group fails (`OnFailure::Replace`, the error of
/// [`lost`] for lane `what`) or is zeroed (`OnFailure::ReplaceOrZero`); `OnFailure::Zero` and [`Policy::Report`]
/// zero any failure.
/// Never returns [`Resolution::Lost`].
pub fn settle(
    failed: &[bool],
    valid: usize,
    policy: Policy,
    what: &'static str,
    step: u64,
) -> Result<Resolution, Error> {
    settle_sets(failed, valid, 1, policy, what, step)
}

/// [`settle`] for a group of sets of `set` slots ([`resolve_sets`]).
pub fn settle_sets(
    failed: &[bool],
    valid: usize,
    set: usize,
    policy: Policy,
    what: &'static str,
    step: u64,
) -> Result<Resolution, Error> {
    match (policy, resolve_sets(failed, valid, set)) {
        (_, Resolution::Intact) => Ok(Resolution::Intact),
        (Policy::Report | Policy::Settle(OnFailure::Zero), _) => Ok(Resolution::Zeroed),
        (Policy::Settle(OnFailure::Replace), Resolution::Lost) => Err(lost(what, step)),
        (Policy::Settle(OnFailure::ReplaceOrZero), Resolution::Lost) => Ok(Resolution::Zeroed),
        (Policy::Settle(_), r) => Ok(r),
    }
}

/// The failed examples of the valid prefix (what a group's `failures` counts).
pub fn failed_examples(failed: &[bool], valid: usize) -> usize {
    failed[..valid.min(failed.len())]
        .iter()
        .filter(|&&f| f)
        .count()
}

/// `v` with each slot's value taken from its substitute (`v` as is when `src` is `None` or `v` is not per slot).
pub fn gather<T: Clone>(v: &[T], src: Option<&[usize]>) -> Vec<T> {
    match src {
        Some(src) if v.len() == src.len() => src.iter().map(|&j| v[j].clone()).collect(),
        _ => v.to_vec(),
    }
}

/// The error of a group that lost every example.
pub fn lost(what: &'static str, step: u64) -> Error {
    Error::Lost { what, step }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_slot_takes_the_next_successful_example_wrapping_around() {
        let f = [false, true, true, false, true];
        assert_eq!(resolve(&f, 5), Resolution::Substituted(vec![0, 3, 3, 3, 0]));
        assert_eq!(failed_examples(&f, 5), 3);
    }

    #[test]
    fn padding_takes_the_first_success_and_does_not_count() {
        // Valid prefix of 3; slot 4 is padding.
        let f = [true, false, false, false, true];
        assert_eq!(resolve(&f, 3), Resolution::Substituted(vec![1, 1, 2, 3, 1]));
        assert_eq!(failed_examples(&f, 3), 1);
        // A substitute never comes from padding.
        let f = [false, true, true, false];
        assert_eq!(resolve(&f, 3), Resolution::Substituted(vec![0, 0, 0, 3]));
    }

    #[test]
    fn no_failure_is_intact_and_no_survivor_is_lost() {
        assert_eq!(resolve(&[false; 4], 4), Resolution::Intact);
        assert_eq!(resolve(&[true, true], 2), Resolution::Lost);
        // Only padding failed and nothing real to copy: nothing to do.
        assert_eq!(resolve(&[true, true], 0), Resolution::Intact);
    }

    #[test]
    fn a_failed_row_of_a_set_takes_another_of_its_set() {
        let f = |bad: &[usize]| (0..9).map(|i| bad.contains(&i)).collect::<Vec<_>>();
        let sub = |v: [usize; 9]| Resolution::Substituted(v.to_vec());
        assert_eq!(resolve_sets(&f(&[]), 9, 3), Resolution::Intact);
        assert_eq!(
            resolve_sets(&f(&[2, 4]), 9, 3),
            sub([0, 1, 0, 3, 5, 5, 6, 7, 8])
        );
        // (a set without a row left takes the next whole set, that set's own substitutes included)
        assert_eq!(
            resolve_sets(&f(&[3, 4, 5, 7]), 9, 3),
            sub([0, 1, 2, 6, 8, 8, 6, 8, 8])
        );
        // (never a padding set: the last here)
        assert_eq!(
            resolve_sets(&f(&[3, 4, 5]), 6, 3),
            sub([0, 1, 2, 0, 1, 2, 6, 7, 8])
        );
        assert_eq!(resolve_sets(&[true; 6], 6, 3), Resolution::Lost);
        assert_eq!(
            resolve_sets(&[true, false], 2, 1),
            resolve(&[true, false], 2)
        );
    }

    #[test]
    fn settle_follows_the_policy() {
        let deliver = Policy::Settle(OnFailure::ReplaceOrZero);
        assert!(settle(&[true, true], 2, Policy::default(), "engine", 3).is_err());
        let e = settle(&[true, true], 2, Policy::default(), "engine", 3)
            .unwrap_err()
            .to_string();
        assert_eq!(
            e,
            "engine: every sample of step 3 failed, so none can replace them; \
             to_torch(on_failure=forebay.OnFailure.REPLACE_OR_ZERO) delivers such a step with its samples zeroed \
             and batch['valid'] False"
        );
        assert_eq!(
            settle(&[true, true], 2, deliver, "engine", 3).unwrap(),
            Resolution::Zeroed
        );
        // A group that can substitute does, whatever the failed-step setting.
        let f = [true, false];
        assert_eq!(
            settle(&f, 2, deliver, "engine", 3).unwrap(),
            Resolution::Substituted(vec![1, 1])
        );
        let zero = Policy::Settle(OnFailure::Zero);
        assert_eq!(
            settle(&f, 2, zero, "engine", 3).unwrap(),
            Resolution::Zeroed
        );
        assert_eq!(
            settle(&[false; 2], 2, zero, "engine", 3).unwrap(),
            Resolution::Intact
        );
        // Reported failures are zeroed, never substituted; no failure is intact.
        assert_eq!(
            settle(&f, 2, Policy::Report, "engine", 3).unwrap(),
            Resolution::Zeroed
        );
        assert_eq!(
            settle(&[false; 2], 2, Policy::Report, "engine", 3).unwrap(),
            Resolution::Intact
        );
        assert_eq!(Policy::parse("replace_or_zero", false).unwrap(), deliver);
        assert_eq!(Policy::parse("replace", true).unwrap(), Policy::Report);
        assert_eq!(
            Policy::parse("skip", false).unwrap_err().to_string(),
            "on_failure=\"skip\": expected \"replace\", \"replace_or_zero\" or \"zero\""
        );
    }

    #[test]
    fn gather_follows_the_substitutes() {
        let src = [0, 3, 3, 3];
        assert_eq!(gather(&[10, 11, 12, 13], Some(&src)), vec![10, 13, 13, 13]);
        assert_eq!(gather(&[10, 11], Some(&src)), vec![10, 11]);
        assert_eq!(gather(&[1, 2], None), vec![1, 2]);
    }
}
