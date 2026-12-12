//! Budget batching: variable-size batches by a cost budget (Lhotse DynamicBucketingSampler
//! max_duration / quadratic_duration, NeMo bucketing, Open-Sora per-bucket batch sizes) on top of
//! bucketed batching ([`crate::bucket`]).
//!
//! Every bucket is a first-in-first-out queue over the position stream, as with fixed-size buckets;
//! a batch is emitted when the next item of a bucket would take its queue over the budget
//! (`max_cost`, the sum of the items' costs) or the queue holds `max_items`. With `flush_epochs`,
//! the queues left at an epoch's end are emitted as partial batches (kohya sd-scripts emits each
//! bucket's last partial batch), oldest first, before the next epoch's first item; without it they
//! wait for their bucket to fill, as fixed-size buckets do.
//!
//! Data parallel: a step is `dp` consecutive emitted batches; rank r trains on the r-th (each rank
//! its own batch size, as Lhotse gives each rank its own batches). With `flush_epochs` a step never
//! spans two epochs: when an epoch's batches run out partway through a step, the ranks left get a
//! filler batch (another rank's items again, marked [`BudgetBatch::filler`]: no real items), so
//! every rank runs every step and each epoch's items are delivered exactly once. The scan is
//! deterministic, so a [`crate::BucketCursor`] (saved with the checkpoint, or replayed) resumes it
//! exactly under the layout it was made with. The batches depend on `dp` and `max_items` (a
//! rank's capacity), so step `s` under one layout is not step `s` under another.
use crate::bucket::BucketCursor;
use crate::items::Units;
use crate::plan::{Item, Plan};
use std::sync::Arc;

/// The budget of one batch.
#[derive(Debug, Clone)]
pub struct BatchBudget {
    /// Most total cost per batch (seconds of audio, tokens, pixels, or 1 per item with a per-bucket
    /// budget: Open-Sora's batch size per bucket).
    pub max_cost: f64,
    /// Per-bucket budget instead of `max_cost` (indexed by bucket); empty: `max_cost` everywhere.
    pub bucket_max_cost: Arc<Vec<f64>>,
    /// Most items per batch (the lanes' staging capacity).
    pub max_items: usize,
    /// Cost of each unit (a unit costing more than the budget is a batch of its own).
    pub cost: Arc<Vec<f64>>,
    /// Emit the queues left at each epoch's end as partial batches.
    pub flush_epochs: bool,
    /// The budget bounds the padded batch: items x the largest cost (Lhotse TimeConstraint:
    /// num_cuts x longest_seen <= max_duration; batches are padded to their longest). Otherwise the
    /// sum of the costs (packing without padding).
    pub padded: bool,
}

impl BatchBudget {
    fn limit(&self, bucket: u32) -> f64 {
        self.bucket_max_cost
            .get(bucket as usize)
            .copied()
            .unwrap_or(self.max_cost)
    }
}

/// One budgeted batch: `positions` of one bucket, ascending; `partial` if flushed at an epoch's end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetBatch {
    /// Index of the emitted batch (a step's ranks take dp consecutive ones).
    pub index: u64,
    pub bucket: u32,
    pub positions: Vec<u64>,
    pub partial: bool,
    /// No real items: a rank's share of an epoch's last step when the epoch's batches ran out (its
    /// `positions` repeat the step's previous batch, for the lanes to decode and the caller to cut).
    pub filler: bool,
}

impl<U: Units> Plan<U> {
    /// The next budgeted batch, advancing `cur` (`cur.step` counts emitted batches).
    pub fn next_budget_batch(&self, cur: &mut BucketCursor, budget: &BatchBudget) -> BudgetBatch {
        let mut cache = None;
        loop {
            let p = cur.next;
            if budget.flush_epochs && p > 0 && self.locate_stream(p).1 == 0 {
                // The epoch ended: its leftovers first, oldest first.
                if let Some(b) = cur.oldest_pending() {
                    let positions = cur.take_pending(b);
                    return self.emit(cur, b, positions, true);
                }
            }
            let (_, unit, _) = self.unit_at(p, &mut cache);
            let b = self.units().bucket(unit);
            let c = budget.cost.get(unit as usize).copied().unwrap_or(1.0);
            let limit = budget.limit(b);
            let (have, longest, n) = cur.pending_cost(b, |q| {
                let (_, u, _) = self.unit_at(q, &mut None);
                budget.cost.get(u as usize).copied().unwrap_or(1.0)
            });
            let with_p = if budget.padded {
                (n + 1) as f64 * longest.max(c)
            } else {
                have + c
            };
            if n > 0 && (with_p > limit || n >= budget.max_items) {
                // p starts this bucket's next queue; the full one goes out.
                let positions = cur.take_pending(b);
                cur.push_pending(b, p);
                cur.next += 1;
                return self.emit(cur, b, positions, false);
            }
            cur.push_pending(b, p);
            cur.next += 1;
            if n + 1 >= budget.max_items || (n == 0 && c >= limit) {
                let positions = cur.take_pending(b);
                return self.emit(cur, b, positions, false);
            }
        }
    }

    fn emit(
        &self,
        cur: &mut BucketCursor,
        bucket: u32,
        positions: Vec<u64>,
        partial: bool,
    ) -> BudgetBatch {
        let index = cur.step;
        cur.step += 1;
        BudgetBatch {
            index,
            bucket,
            positions,
            partial,
            filler: false,
        }
    }

    /// Step `step`'s batch for rank `dp_rank` of `dp_size`, advancing `cur` past the step (which must
    /// be at the step's first batch: `cur.step == step * dp_size`).
    pub fn rank_budget_batch(
        &self,
        cur: &mut BucketCursor,
        budget: &BatchBudget,
        dp_size: u64,
        dp_rank: u64,
    ) -> (BudgetBatch, Vec<Item>) {
        let mut mine = None;
        let mut last: Option<BudgetBatch> = None;
        for r in 0..dp_size {
            let b = match &last {
                Some(prev) if budget.flush_epochs && self.epoch_done(cur) => {
                    // (the epoch's batches ran out partway through the step)
                    let index = cur.step;
                    cur.step += 1;
                    BudgetBatch {
                        index,
                        filler: true,
                        partial: true,
                        ..prev.clone()
                    }
                }
                _ => self.next_budget_batch(cur, budget),
            };
            if r == dp_rank {
                mine = Some(b.clone());
            }
            last = Some(b);
        }
        let b = mine.expect("dp_rank < dp_size");
        let items = b.positions.iter().map(|&p| self.item(p)).collect();
        (b, items)
    }

    /// Whether the scan is at an epoch's start with nothing of the epoch before it left (with
    /// `flush_epochs`: the next batch would be the next epoch's).
    fn epoch_done(&self, cur: &BucketCursor) -> bool {
        cur.next > 0 && self.locate_stream(cur.next).1 == 0 && cur.oldest_pending().is_none()
    }

    /// The cursor at step `step` (dp_size batches per step), by replaying the scan.
    pub fn budget_cursor_at(&self, step: u64, budget: &BatchBudget, dp_size: u64) -> BucketCursor {
        let mut cur = self.bucket_cursor();
        while cur.step < step * dp_size {
            self.rank_budget_batch(&mut cur, budget, dp_size, 0);
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::{BySample, PerSample, Repeats};
    use crate::plan::Config;
    use crate::sampler::Sampler;
    use crate::shuffle::Shuffle;

    fn plan(n: u64, nb: u32) -> Plan<BySample<PerSample>> {
        let buckets: Vec<u32> = (0..n).map(|i| (i * 7 % nb as u64) as u32).collect();
        Plan::new(
            BySample::new(PerSample(n), buckets),
            Repeats::once(n),
            Config {
                seed: 5,
                global_batch: 1,
                shuffle: Shuffle {
                    block: 4,
                    window: 8,
                },
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
                draws: Default::default(),
            },
        )
    }

    fn budget(n: u64, flush: bool) -> BatchBudget {
        BatchBudget {
            max_cost: 30.0,
            bucket_max_cost: Arc::new(vec![]),
            max_items: 16,
            cost: Arc::new((0..n).map(|i| 1.0 + (i % 9) as f64).collect()),
            flush_epochs: flush,
            padded: flush, // (both rules exercised)
        }
    }

    #[test]
    fn batches_respect_the_budget_and_cover_each_epoch_once() {
        let n = 997;
        let p = plan(n, 5);
        for flush in [false, true] {
            let bg = budget(n, flush);
            let mut cur = p.bucket_cursor();
            let mut seen = vec![0u32; n as usize];
            let mut last_epoch_items = 0usize;
            loop {
                let b = p.next_budget_batch(&mut cur, &bg);
                let cost: f64 = b
                    .positions
                    .iter()
                    .map(|&q| bg.cost[p.item(q).unit as usize])
                    .sum();
                assert!(
                    cost <= bg.max_cost || b.positions.len() == 1,
                    "over budget: {cost}"
                );
                assert!(b.positions.len() <= bg.max_items);
                assert!(
                    b.positions
                        .iter()
                        .all(|&q| p.units().bucket(p.item(q).unit) == b.bucket)
                );
                let e0 = b.positions.iter().filter(|&&q| p.locate(q).0 == 0).count();
                for &q in &b.positions {
                    if p.locate(q).0 == 0 {
                        seen[p.item(q).unit as usize] += 1;
                    }
                }
                last_epoch_items += e0;
                if flush {
                    // A flushed batch never mixes epochs.
                    let es: std::collections::BTreeSet<u32> =
                        b.positions.iter().map(|&q| p.locate(q).0).collect();
                    assert!(es.len() == 1 || !b.partial);
                }
                if cur.next > 2 * n {
                    break;
                }
            }
            assert_eq!(last_epoch_items as u64, n);
            assert!(seen.iter().all(|&c| c == 1));
        }
    }

    #[test]
    fn flush_emits_epoch_leftovers_as_partial_batches() {
        let n = 401;
        let p = plan(n, 7);
        let bg = budget(n, true);
        let mut cur = p.bucket_cursor();
        let mut partial = 0;
        while cur.next <= n + 1 {
            let b = p.next_budget_batch(&mut cur, &bg);
            if b.partial {
                partial += 1;
                assert!(b.positions.iter().all(|&q| p.locate(q).0 == 0));
            }
        }
        assert!((1..=7).contains(&partial));
    }

    #[test]
    fn resume_replays_exactly_and_ranks_split_steps() {
        let n = 600;
        let p = plan(n, 4);
        let bg = budget(n, true);
        let mut cur = p.bucket_cursor();
        let all: Vec<BudgetBatch> = (0..60)
            .map(|_| p.next_budget_batch(&mut cur, &bg))
            .collect();
        for step in [0u64, 7, 13] {
            let mut c = p.budget_cursor_at(step, &bg, 2);
            for r in 0..2u64 {
                let mut c2 = c.clone();
                let (b, _) = p.rank_budget_batch(&mut c2, &bg, 2, r);
                assert_eq!(b, all[(step * 2 + r) as usize]);
            }
            let bytes = c.to_bytes();
            let mut back = p.resume_cursor(&bytes).unwrap();
            assert_eq!(
                p.next_budget_batch(&mut back, &bg),
                p.next_budget_batch(&mut c, &bg)
            );
        }
    }

    #[test]
    fn flushed_steps_stay_in_their_epoch_and_cover_it_once_across_ranks() {
        for (n, dp) in [(97u64, 2u64), (60, 3), (31, 2)] {
            let p = plan(n, 3);
            let bg = budget(n, true);
            let mut cur = p.bucket_cursor();
            let mut seen: std::collections::BTreeMap<u32, Vec<u64>> = Default::default();
            let mut fillers = 0;
            for step in 0..150u64 {
                assert_eq!(cur.step, step * dp, "a step is dp batches");
                let at = p.budget_cursor_at(step, &bg, dp);
                assert_eq!(at.step, cur.step, "the replayed cursor agrees");
                let mut epochs = std::collections::BTreeSet::new();
                for r in 0..dp {
                    let mut c = cur.clone();
                    let (b, _) = p.rank_budget_batch(&mut c, &bg, dp, r);
                    if b.filler {
                        fillers += 1;
                        continue;
                    }
                    let e = p.locate_stream(b.positions[0]).0;
                    assert!(b.positions.iter().all(|&q| p.locate_stream(q).0 == e));
                    epochs.insert(e);
                    seen.entry(e).or_default().extend(&b.positions);
                }
                assert!(epochs.len() <= 1, "step {step} spans epochs {epochs:?}");
                p.rank_budget_batch(&mut cur, &bg, dp, 0);
            }
            // Every whole epoch's items exactly once (the last one seen may be cut short).
            let last = *seen.keys().last().unwrap();
            for (e, mut ps) in seen.into_iter().filter(|(e, _)| *e < last) {
                ps.sort();
                let (a, b) = (e as u64 * n, (e as u64 + 1) * n);
                assert_eq!(ps, (a..b).collect::<Vec<_>>(), "epoch {e}, n {n}, dp {dp}");
            }
            assert!(
                fillers > 0,
                "n {n} dp {dp}: some epoch ends partway through a step"
            );
        }
    }
}
