//! One typed selection per rank and step: what a step's batch holds, decided once, by one planner.
//!
//! A [`GroupPlan`] walks a private cursor and yields each step's [`Group`]: the rank's slots, how many of them are
//! real examples (a prefix), and a selection whose type belongs to the plan (rows with their positions and draws,
//! token windows or packed bins). The workers that plan a step ahead take its group, and the previews
//! (`item_at`, `batch_at`, plan views) walk the same plan, so what a preview shows is what the workers deliver.
//!
//! The interface is internal: lanes call their plan's concrete type, and nothing outside the engine implements it.

use std::sync::Arc;

use forebay_plan::{PerSample, Plan, WindowBatch, WindowPlan};

use crate::rows::RowUse;
use crate::{Rank, Result};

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

/// A planner of groups: the rank layout, the data and the plan are fixed when it is built, and `next_group`
/// returns the group at `cursor` and advances it.
pub trait GroupPlan {
    type Cursor;
    type Selection;

    fn next_group(&self, cursor: &mut Self::Cursor) -> Result<Group<Self::Selection>>;
}

/// The rows a fixed-row step selects: each use's row, stream position, epoch, repeat and draw key. A window plan
/// keeps its batch too, for the window reader that makes its window resident.
#[derive(Debug, Clone)]
pub struct RowSelection {
    pub uses: Vec<RowUse>,
    pub window: Option<WindowBatch>,
}

impl RowSelection {
    pub fn rows(&self) -> Vec<u64> {
        self.uses.iter().map(|u| u.row).collect()
    }

    pub fn positions(&self) -> Vec<u64> {
        self.uses.iter().map(|u| u.position).collect()
    }

    pub fn epochs(&self) -> Vec<u32> {
        self.uses.iter().map(|u| u.epoch).collect()
    }
}

/// Fixed rows: a plan's items per step (the classic plan, or a window plan's batches), one rank's slice.
#[derive(Clone)]
pub struct RowGroups {
    plan: Arc<Plan<PerSample>>,
    window: Option<Arc<WindowPlan>>,
    /// This rank's slots per step.
    local: u64,
    rank: Rank,
    /// The plan's seed and draws: a window plan's uses take their draw keys from them.
    seed: u64,
    draws: forebay_plan::Draws,
}

impl RowGroups {
    pub fn new(
        plan: Arc<Plan<PerSample>>,
        window: Option<Arc<WindowPlan>>,
        local: u64,
        rank: Rank,
        seed: u64,
        draws: forebay_plan::Draws,
    ) -> Self {
        RowGroups {
            plan,
            window,
            local,
            rank,
            seed,
            draws,
        }
    }

    /// The rank's slots per step.
    pub fn local(&self) -> u64 {
        self.local
    }

    /// The group of step `s` (the cursor's group, without advancing a cursor).
    pub fn group(&self, s: u64) -> Group<RowSelection> {
        let (local, rank) = (self.local, self.rank);
        let (uses, window, valid) = match &self.window {
            Some(wp) => {
                let bt = wp.rank_batch(s, rank.size, rank.rank);
                let pos0 = s * local * rank.size + rank.rank * local;
                let uses = bt
                    .uses
                    .iter()
                    .enumerate()
                    .map(|(i, u)| RowUse {
                        row: u.unit,
                        position: pos0 + i as u64,
                        epoch: bt.epoch,
                        copy: u.copy,
                        draw: forebay_plan::draw_key(
                            self.draws,
                            self.seed,
                            u.unit,
                            bt.epoch,
                            pos0 + i as u64,
                        ),
                    })
                    .collect();
                // (the batch's real uses: what `wp.valid` reports, without planning the batch again)
                let valid = bt.real as u64;
                (uses, Some(bt), valid)
            }
            None => {
                let uses = (0..local)
                    .map(|i| {
                        let it = self.plan.item(rank.position(local, s * local + i));
                        RowUse {
                            row: it.unit,
                            position: it.position,
                            epoch: it.epoch,
                            copy: it.copy,
                            draw: it.draw,
                        }
                    })
                    .collect();
                (uses, None, self.plan.valid(s, rank.size, rank.rank))
            }
        };
        Group {
            step: s,
            rank: rank.rank,
            slots: local as usize,
            valid_prefix: valid as usize,
            selection: RowSelection { uses, window },
        }
    }
}

impl GroupPlan for RowGroups {
    type Cursor = u64;
    type Selection = RowSelection;

    fn next_group(&self, cursor: &mut u64) -> Result<Group<RowSelection>> {
        let g = self.group(*cursor);
        *cursor += 1;
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_plan::{Config, Draws, Last, Repeats, Sampler, Shuffle};

    fn plan(n: u64, global: u64, last: Last, shuffle: Shuffle) -> Arc<Plan<PerSample>> {
        Arc::new(
            Plan::new(
                PerSample(n),
                Repeats::once(n),
                Config {
                    seed: 3,
                    global_batch: global,
                    shuffle,
                    sampler: Sampler::Whole,
                    aug_epoch_offset: 0,
                    draws: Draws::PerUse,
                },
            )
            .with_last(last),
        )
    }

    #[test]
    fn row_groups_are_the_plans_items_with_a_valid_prefix() {
        // Five rows, a global batch of four on two ranks: the second step has one real item, on rank 0.
        for rank in 0..2 {
            let p = plan(5, 4, Last::Partial, Shuffle::GLOBAL);
            let r = Rank { size: 2, rank };
            let g = RowGroups::new(p.clone(), None, 2, r, 3, Draws::PerUse);
            let mut cursor = 0;
            for s in 0..4 {
                let grp = g.next_group(&mut cursor).unwrap();
                assert_eq!((grp.step, grp.rank, grp.slots), (s, rank, 2));
                assert_eq!(grp.valid_prefix as u64, p.valid(s, 2, rank));
                for (i, u) in grp.selection.uses.iter().enumerate() {
                    let it = p.item(r.position(2, s * 2 + i as u64));
                    assert_eq!(
                        (u.row, u.position, u.epoch, u.draw),
                        (it.unit, it.position, it.epoch, it.draw)
                    );
                }
            }
            assert_eq!(cursor, 4);
            assert_eq!(g.group(1).valid_prefix, if rank == 0 { 1 } else { 0 });
        }
    }
}
