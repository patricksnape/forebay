//! One typed selection per rank and step: what a step's batch holds, decided once, by one planner.
//!
//! A [`GroupPlan`] walks a private cursor and yields each step's [`Group`]: the rank's slots, how many of them are
//! real examples (a prefix), and a selection whose type belongs to the plan (rows with their positions and draws,
//! token windows or packed bins). A started engine takes its groups from a [`PlanFeed`] (the plan and its
//! cursor), and the previews (`item_at`, `batch_at`, plan views) read the same plan by step, so what a preview
//! shows is what the engine delivers.

use std::sync::Arc;

use forebay_plan::sets::SetPlan;
use forebay_plan::{PerSample, Plan, WindowBatch, WindowPlan};

use crate::rows::RowUse;
use crate::{Error, Rank, Result};
use forebay_source::{Feed, Group, ReadyFeed};

/// A planner of groups: the rank layout, the data and the plan are fixed when it is built, and `next_group`
/// returns the group at `cursor` and advances it.
pub trait GroupPlan {
    type Cursor;
    type Selection;

    fn next_group(&self, cursor: &mut Self::Cursor) -> Result<Group<Self::Selection>>;
}

/// A planner and its cursor as a feed: each `take_group` is the planner's next group, computed in the call (trace span
/// `plan.group`).
pub struct PlanFeed<P: GroupPlan> {
    plan: P,
    cursor: P::Cursor,
}

impl<P: GroupPlan> PlanFeed<P> {
    /// The groups of `plan` from `cursor`.
    pub fn new(plan: P, cursor: P::Cursor) -> Self {
        PlanFeed { plan, cursor }
    }

    /// The planner the groups come from.
    pub fn plan(&self) -> &P {
        &self.plan
    }
}

impl<P: GroupPlan> Feed for PlanFeed<P> {
    type Selection = P::Selection;
    type Handle = Group<P::Selection>;
    type Error = Error;

    fn take_group(&mut self) -> Result<Group<P::Selection>> {
        let _span = forebay_core::trace::span(c"plan.group");
        self.plan.next_group(&mut self.cursor)
    }
}

impl<P: GroupPlan> ReadyFeed for PlanFeed<P> {}

/// The rows a fixed-row step selects: each use's row, stream position, epoch, repeat and draw key. A window plan
/// keeps its batch too, for the window reader that makes its window resident.
#[derive(Debug, Clone)]
pub struct RowSelection {
    pub uses: Vec<RowUse>,
    pub window: Option<WindowBatch>,
    /// Which of the plan's output sizes the step has, for a plan that draws one per step ([`SetPlan`]).
    pub size: Option<u32>,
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
    /// Steps of sets of rows, each step its own number of slots (then `plan` and `local` do not apply).
    sets: Option<Arc<SetPlan>>,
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
            sets: None,
            local,
            rank,
            seed,
            draws,
        }
    }

    /// The groups of `sets` in place of the plan's; `None` leaves them.
    pub fn with_sets(mut self, sets: Option<Arc<SetPlan>>) -> Self {
        self.sets = sets;
        self
    }

    /// The sets the groups are made of.
    pub fn sets(&self) -> Option<&Arc<SetPlan>> {
        self.sets.as_ref()
    }

    /// The rank's slots per step.
    pub fn local(&self) -> u64 {
        self.local
    }

    /// The window plan the groups are a window plan's batches of.
    pub fn window(&self) -> Option<&Arc<WindowPlan>> {
        self.window.as_ref()
    }

    /// The group of step `s` (the cursor's group, without advancing a cursor).
    pub fn group(&self, s: u64) -> Group<RowSelection> {
        let (local, rank) = (self.local, self.rank);
        if let Some(sets) = &self.sets {
            let st = sets.step(s);
            let uses: Vec<RowUse> = sets
                .rows(&st, rank.rank)
                .into_iter()
                .map(|r| RowUse {
                    row: r.row,
                    position: r.position,
                    epoch: r.epoch,
                    copy: 0,
                    draw: r.draw,
                })
                .collect();
            return Group {
                step: s,
                rank: rank.rank,
                slots: uses.len(),
                valid_prefix: (st.valid(rank.rank) * st.count as u64) as usize,
                selection: RowSelection {
                    uses,
                    window: None,
                    size: Some(st.size),
                },
            };
        }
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
            selection: RowSelection {
                uses,
                window,
                size: None,
            },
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
