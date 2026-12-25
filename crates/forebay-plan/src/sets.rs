//! Sets of rows: a sample is a random set of the rows of one group (the frames of a scene), and every step has one
//! number of rows per sample and one output size, drawn per step.
//!
//! The groups are the units of a [`Plan`], so weights, shuffles and epochs count samples. A step's count and size are
//! functions of the seed and the step alone, the same on every rank. A rank's step holds `local` samples, or as many as
//! `max_rows` rows allow: the steps' stream positions are then a running sum, which a [`SetPlan`] keeps every
//! [`MARK`] steps, so any step is found without a cursor.
//!
//! A sample's rows are the first `count` of a random permutation of its group's rows: they are distinct, and repeat
//! only in a group of fewer rows than the count. With replacement, each is a draw of its own from the whole group.
use std::sync::{Arc, Mutex};

use crate::feistel::Feistel;
use crate::items::PerSample;
use crate::keys::draw_key;
use crate::philox::{key, philox4x32_10};
use crate::plan::{Last, Plan};

/// Steps between two kept stream positions.
const MARK: u64 = 256;

/// The rows of every group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Groups {
    /// The rows, group after group.
    pub rows: Vec<u64>,
    /// Group `g`'s rows are `rows[starts[g]..starts[g + 1]]`.
    pub starts: Vec<u64>,
}

impl Groups {
    pub fn len(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn of(&self, g: u64) -> &[u64] {
        let g = g as usize;
        &self.rows[self.starts[g] as usize..self.starts[g + 1] as usize]
    }
}

#[derive(Debug, Clone)]
pub struct SetConfig {
    pub groups: Arc<Groups>,
    /// The fewest and the most rows of a sample; each step draws one count between them.
    pub count: (u32, u32),
    /// Draw each row of a sample from its whole group, so that rows can repeat.
    pub replacement: bool,
    /// The most rows of a rank's step.
    pub max_rows: Option<u64>,
    /// The most samples of a rank's step.
    pub local: u64,
    pub world: u64,
    /// The output sizes each step draws one of (0 or 1: nothing to draw).
    pub sizes: u32,
    pub last: Last,
}

/// What a step holds, on every rank alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetStep {
    pub step: u64,
    /// The stream position of its first sample.
    pub first: u64,
    /// Rows per sample.
    pub count: u32,
    /// Which of the output sizes.
    pub size: u32,
    /// Samples per rank.
    pub samples: u64,
    /// Real samples over every rank; the rest are an epoch's padding ([`Last::Partial`]).
    pub real: u64,
    pub epoch: u32,
    /// The stream position of the next step's first sample.
    next: u64,
}

impl SetStep {
    /// Rank `rank`'s real samples: a prefix of its samples.
    pub fn valid(&self, rank: u64) -> u64 {
        self.real
            .saturating_sub(rank * self.samples)
            .min(self.samples)
    }
}

/// One row of a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetRow {
    pub row: u64,
    /// The sample's stream position times the largest count, plus the row's place in the sample: no two rows of a run
    /// share one.
    pub position: u64,
    pub epoch: u32,
    pub draw: u64,
}

pub struct SetPlan {
    plan: Plan<PerSample>,
    cfg: SetConfig,
    /// The stream position where step `k * MARK` starts.
    marks: Mutex<Vec<u64>>,
}

impl std::fmt::Debug for SetPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = &self.cfg;
        f.debug_struct("SetPlan")
            .field("groups", &c.groups.len())
            .field("count", &c.count)
            .field("max_rows", &c.max_rows)
            .field("local", &c.local)
            .finish_non_exhaustive()
    }
}

impl SetPlan {
    /// `plan`: the samples' stream, whose units are the groups (it wraps; `cfg.last` says how the steps end an epoch).
    pub fn new(plan: Plan<PerSample>, cfg: SetConfig) -> Result<Self, String> {
        let (lo, hi) = cfg.count;
        if lo < 1 || hi < lo {
            return Err(format!("sets of {lo} to {hi} rows"));
        }
        if plan.last() != Last::Wrap || plan.units().0 != cfg.groups.len() as u64 {
            return Err("sets: a wrapping plan of one unit per group".into());
        }
        if (0..cfg.groups.len() as u64).any(|g| cfg.groups.of(g).is_empty()) {
            return Err("sets: a group without rows".into());
        }
        if cfg.max_rows.is_some_and(|m| m < hi as u64) {
            return Err(format!(
                "at most {} rows per step cannot hold a sample of {hi}",
                cfg.max_rows.unwrap_or(0)
            ));
        }
        let most = Self::samples(&cfg, lo) * cfg.world;
        if cfg.last == Last::Drop && plan.epoch_len(0) < most {
            return Err(format!(
                "an epoch of {} samples does not fill a step of {most} (Last::Drop)",
                plan.epoch_len(0)
            ));
        }
        Ok(SetPlan {
            plan,
            cfg,
            marks: Mutex::new(vec![0]),
        })
    }

    pub fn config(&self) -> &SetConfig {
        &self.cfg
    }

    /// The samples' stream.
    pub fn plan(&self) -> &Plan<PerSample> {
        &self.plan
    }

    fn samples(cfg: &SetConfig, count: u32) -> u64 {
        cfg.max_rows
            .map_or(cfg.local, |m| (m / count as u64).min(cfg.local))
    }

    /// The rows of a rank's step, for each count a step can draw.
    pub fn slot_counts(&self) -> Vec<usize> {
        let (lo, hi) = self.cfg.count;
        (lo..=hi)
            .map(|n| (Self::samples(&self.cfg, n) * n as u64) as usize)
            .collect()
    }

    /// The most rows of a rank's step.
    pub fn most_rows(&self) -> u64 {
        let (lo, hi) = self.cfg.count;
        (lo..=hi)
            .map(|n| Self::samples(&self.cfg, n) * n as u64)
            .max()
            .unwrap_or(0)
    }

    /// Step `s`'s rows per sample and output size.
    fn drawn(&self, s: u64) -> (u32, u32) {
        let seed = self.plan.config().seed ^ 0x7365_7473_5f73_7465;
        let b = philox4x32_10([s as u32, (s >> 32) as u32, 0, 0], key(seed));
        let below = |x: u32, n: u32| ((x as u64 * n as u64) >> 32) as u32;
        let (lo, hi) = self.cfg.count;
        (
            lo + below(b[0], hi - lo + 1),
            below(b[1], self.cfg.sizes.max(1)),
        )
    }

    /// Step `s`, whose first sample is at `first` unless the epoch ends there.
    fn step_from(&self, s: u64, first: u64) -> SetStep {
        let (count, size) = self.drawn(s);
        let samples = Self::samples(&self.cfg, count);
        let all = samples * self.cfg.world;
        let mut first = first;
        loop {
            let (epoch, at) = self.plan.locate(first);
            let left = self.plan.epoch_len(epoch) - at;
            let (real, next) = match self.cfg.last {
                Last::Wrap => (all, first + all),
                Last::Partial => (all.min(left), first + all.min(left)),
                Last::Drop if left < all => {
                    first += left;
                    continue;
                }
                Last::Drop => (all, first + all),
            };
            return SetStep {
                step: s,
                first,
                count,
                size,
                samples,
                real,
                epoch,
                next,
            };
        }
    }

    pub fn step(&self, s: u64) -> SetStep {
        let mut marks = self.marks.lock().unwrap();
        let k = (s / MARK) as usize;
        while marks.len() <= k {
            let from = (marks.len() as u64 - 1) * MARK;
            let mut first = marks[marks.len() - 1];
            for t in from..from + MARK {
                first = self.step_from(t, first).next;
            }
            marks.push(first);
        }
        let mut first = marks[k];
        drop(marks);
        for t in k as u64 * MARK..s {
            first = self.step_from(t, first).next;
        }
        self.step_from(s, first)
    }

    /// The first step whose first sample is in epoch `e`.
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        let start = self.plan.epoch_start(e);
        // (every step takes at least one sample, so step `start` is at or past it)
        let (mut lo, mut hi) = (0, 1);
        while self.step(hi).first < start {
            (lo, hi) = (hi, hi * 2);
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.step(mid).first < start {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The samples epoch `e` delivers over every rank.
    pub fn epoch_samples(&self, e: u32) -> u64 {
        if self.cfg.last != Last::Drop {
            return self.plan.epoch_len(e);
        }
        let last = self.epoch_first_step(e + 1);
        if last == 0 {
            return 0;
        }
        let st = self.step(last - 1);
        if st.epoch != e {
            return 0;
        }
        st.next - self.plan.epoch_start(e)
    }

    /// The epoch of a row's position ([`SetRow::position`]).
    pub fn epoch_of(&self, position: u64) -> u32 {
        self.plan.locate(position / self.cfg.count.1 as u64).0
    }

    /// Rank `rank`'s rows of `st`, sample after sample.
    pub fn rows(&self, st: &SetStep, rank: u64) -> Vec<SetRow> {
        let cfg = self.plan.config();
        let most = self.cfg.count.1 as u64;
        let mut out = Vec::with_capacity((st.samples * st.count as u64) as usize);
        for i in 0..st.samples {
            let p = st.first + rank * st.samples + i;
            let it = self.plan.item(p);
            let rows = self.cfg.groups.of(it.unit);
            let n = rows.len() as u64;
            // (the permutation is keyed as the sample's other draws are, so `Draws` holds for its rows too)
            let mut order = None;
            let bits = |k: u64, what: u32| {
                philox4x32_10(
                    [it.draw as u32, (it.draw >> 32) as u32, k as u32, what],
                    key(cfg.seed ^ 0x7365_7473_5f72_6f77),
                )
            };
            for j in 0..st.count as u64 {
                let at = if self.cfg.replacement {
                    let b = bits(j, 1);
                    let u = (b[0] as u64) << 32 | b[1] as u64;
                    ((u as u128 * n as u128) >> 64) as u64
                } else {
                    if j % n == 0 {
                        let b = bits(j / n, 0);
                        order = Some(Feistel::new(n, [b[0], b[1]]));
                    }
                    order.as_ref().expect("a first pass").apply(j % n)
                };
                let row = rows[at as usize];
                let position = p * most + j;
                out.push(SetRow {
                    row,
                    position,
                    epoch: it.epoch,
                    draw: draw_key(cfg.draws, cfg.seed, row, it.epoch, position),
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::Repeats;
    use crate::keys::Draws;
    use crate::plan::Config;
    use crate::sampler::Sampler;
    use crate::shuffle::Shuffle;
    use std::collections::{BTreeMap, BTreeSet};

    /// `lens[g]` rows in group g, numbered on from each other.
    fn groups(lens: &[u64]) -> Arc<Groups> {
        let mut starts = vec![0];
        for n in lens {
            starts.push(starts[starts.len() - 1] + n);
        }
        Arc::new(Groups {
            rows: (0..starts[lens.len()]).collect(),
            starts,
        })
    }

    fn sets(lens: &[u64], f: impl Fn(&mut SetConfig)) -> SetPlan {
        let n = lens.len() as u64;
        let mut cfg = SetConfig {
            groups: groups(lens),
            count: (2, 6),
            replacement: false,
            max_rows: Some(12),
            local: 6,
            world: 1,
            sizes: 3,
            last: Last::Wrap,
        };
        f(&mut cfg);
        let plan = Plan::new(
            PerSample(n),
            Repeats::once(n),
            Config {
                seed: 5,
                global_batch: 1,
                shuffle: Shuffle::GLOBAL,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
                draws: Draws::PerUse,
            },
        );
        SetPlan::new(plan, cfg).unwrap()
    }

    #[test]
    fn a_step_has_one_count_and_size_and_as_many_samples_as_the_rows_allow() {
        let p = sets(&[10; 50], |_| {});
        let (mut counts, mut sizes) = (BTreeSet::new(), BTreeSet::new());
        for s in 0..400 {
            let st = p.step(s);
            assert_eq!(st.samples, (12 / st.count as u64).min(6));
            assert_eq!(p.step(s + 1).first, st.first + st.samples);
            counts.insert(st.count);
            sizes.insert(st.size);
            let rows = p.rows(&st, 0);
            assert_eq!(rows.len() as u64, st.samples * st.count as u64);
            assert!(rows.len() as u64 <= p.most_rows());
            for set in rows.chunks(st.count as usize) {
                // (one group's rows, all different)
                assert_eq!(
                    set.iter()
                        .map(|r| r.row / 10)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    1
                );
                let own: BTreeSet<_> = set.iter().map(|r| r.row).collect();
                assert_eq!(own.len(), set.len());
            }
        }
        assert_eq!(counts, (2..=6).collect());
        assert_eq!(sizes, (0..3).collect());
        assert_eq!(p.most_rows(), 12);
    }

    #[test]
    fn every_epoch_takes_each_group_once_and_draws_other_rows() {
        let p = sets(&[7; 40], |_| {});
        let mut seen: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        let mut firsts: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        let mut positions = BTreeSet::new();
        for s in 0..p.epoch_first_step(5) + 5 {
            let st = p.step(s);
            let rows = p.rows(&st, 0);
            assert!(rows.iter().all(|r| positions.insert(r.position)));
            assert!(rows.iter().all(|r| p.epoch_of(r.position) == r.epoch));
            for set in rows.chunks(st.count as usize) {
                seen.entry(set[0].epoch).or_default().push(set[0].row / 7);
                firsts.entry(set[0].row / 7).or_default().insert(set[0].row);
            }
        }
        for e in 0..5 {
            let mut g = seen[&e].clone();
            g.sort_unstable();
            assert_eq!(g, (0..40).collect::<Vec<_>>());
            assert_eq!(p.epoch_samples(e), 40);
            let s = p.epoch_first_step(e);
            assert!(p.step(s).epoch == e && (s == 0 || p.step(s - 1).epoch < e));
        }
        assert!(firsts.values().filter(|f| f.len() > 1).count() > 35);
    }

    #[test]
    fn ranks_take_slices_of_the_same_step() {
        let one = sets(&[9; 30], |c| {
            (c.local, c.max_rows, c.count) = (4, None, (3, 3));
        });
        let two = |r| {
            let p = sets(&[9; 30], |c| {
                (c.local, c.world, c.max_rows, c.count) = (2, 2, None, (3, 3));
            });
            (0..40).map(|s| p.rows(&p.step(s), r)).collect::<Vec<_>>()
        };
        let (a, b) = (two(0), two(1));
        for s in 0..40 {
            let joined = [a[s].clone(), b[s].clone()].concat();
            assert_eq!(one.rows(&one.step(s as u64), 0), joined);
        }
    }

    #[test]
    fn a_partial_epoch_pads_its_last_step_and_a_dropped_one_starts_the_next() {
        let fixed = |last| {
            move |c: &mut SetConfig| {
                (c.local, c.world, c.max_rows, c.count, c.last) = (2, 2, None, (3, 3), last)
            }
        };
        // Ten groups in steps of four.
        let p = sets(&[5; 10], fixed(Last::Partial));
        let real: Vec<_> = (0..4).map(|s| p.step(s).real).collect();
        assert_eq!(real, [4, 4, 2, 4]);
        let third = p.step(2);
        assert_eq!((third.valid(0), third.valid(1)), (2, 0));
        assert_eq!((p.epoch_first_step(1), p.epoch_samples(0)), (3, 10));
        let d = sets(&[5; 10], fixed(Last::Drop));
        let firsts: Vec<_> = (0..4).map(|s| (d.step(s).first, d.step(s).epoch)).collect();
        assert_eq!(firsts, [(0, 0), (4, 0), (10, 1), (14, 1)]);
        assert_eq!((d.epoch_first_step(1), d.epoch_samples(0)), (2, 8));
    }

    #[test]
    fn a_small_group_repeats_its_rows_and_a_far_step_is_found_directly() {
        let p = sets(&[2; 8], |c| (c.count, c.max_rows) = ((5, 5), None));
        for set in p.rows(&p.step(0), 0).chunks(5) {
            let n = |r| set.iter().filter(|x| x.row == r).count();
            let g = set[0].row / 2 * 2;
            assert_eq!(n(g) + n(g + 1), 5);
            assert!(n(g).abs_diff(n(g + 1)) == 1);
        }
        let (a, b) = (sets(&[3; 20], |_| {}), sets(&[3; 20], |_| {}));
        let far = a.step(1000);
        for s in 0..1000 {
            b.step(s);
        }
        assert_eq!(
            (far, a.rows(&far, 0)),
            (b.step(1000), b.rows(&b.step(1000), 0))
        );
    }

    #[test]
    fn with_replacement_rows_repeat_as_often_as_chance_has_it() {
        let p = sets(&[10; 50], |c| {
            (c.count, c.max_rows, c.replacement) = ((4, 4), None, true)
        });
        let (mut pairs, mut same, mut uses) = (0.0, 0.0, [0u32; 10]);
        for s in 0..2000 {
            for set in p.rows(&p.step(s), 0).chunks(4) {
                assert!(set.iter().all(|r| r.row / 10 == set[0].row / 10));
                for (i, a) in set.iter().enumerate() {
                    uses[(a.row % 10) as usize] += 1;
                    pairs += i as f64;
                    same += set[..i].iter().filter(|b| b.row == a.row).count() as f64;
                }
            }
        }
        // (two draws from ten rows are the same row one time in ten)
        assert!((same / pairs - 0.1).abs() < 0.005, "{}", same / pairs);
        let mean = uses.iter().sum::<u32>() as f64 / 10.0;
        assert!(uses.iter().all(|&u| (u as f64 / mean - 1.0).abs() < 0.05));
    }

    #[test]
    fn settings_no_step_can_meet_are_refused() {
        let base = sets(&[4; 4], |_| {});
        let of = |f: &dyn Fn(&mut SetConfig)| {
            let mut c = base.config().clone();
            f(&mut c);
            let plan = Plan::new(PerSample(4), Repeats::once(4), base.plan().config().clone());
            SetPlan::new(plan, c).err()
        };
        assert!(of(&|c| c.count = (0, 3)).is_some());
        assert!(of(&|c| c.count = (4, 3)).is_some());
        assert!(of(&|c| c.max_rows = Some(5)).is_some());
        assert!(of(&|c| c.last = Last::Drop).is_some());
        assert!(of(&|_| {}).is_none());
    }
}
