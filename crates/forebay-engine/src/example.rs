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
//! - a group whose valid prefix holds failures and no successful example cannot substitute: the group fails.
//!
//! The group keeps its step, so the global step count is the same on every rank, and each failed example counts
//! once however many of its components failed.

/// How a group's failures resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// No slot failed (or only padding slots, with no successful example to copy): deliver as planned.
    Intact,
    /// `src[i]` is the slot whose example slot `i` delivers (`i` itself unless slot `i` failed).
    Substituted(Vec<usize>),
    /// Every example of the valid prefix failed: the group fails.
    Lost,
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
pub fn lost(what: &str, step: u64) -> crate::Error {
    crate::Error::Read(format!(
        "{what}: every example of step {step} failed, so none can replace them (a failed example is replaced, \
         whole, by another example of its batch); check the dataset's items for this step with pipe.batch_at({step})"
    ))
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
    fn gather_follows_the_substitutes() {
        let src = [0, 3, 3, 3];
        assert_eq!(gather(&[10, 11, 12, 13], Some(&src)), vec![10, 13, 13, 13]);
        assert_eq!(gather(&[10, 11], Some(&src)), vec![10, 11]);
        assert_eq!(gather(&[1, 2], None), vec![1, 2]);
    }
}
