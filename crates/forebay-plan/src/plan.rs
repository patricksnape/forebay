//! The plan: a pure function from (config, step, dp rank) to the items of that rank's batch.
//!
//! Items form one continuous stream across epochs: position P belongs to epoch e where
//! start(e) <= P < start(e + 1), and within the epoch maps through the epoch order to a slot, then to
//! a (unit, copy). Step s covers the global positions [sG, (s + 1)G) for global batch G; data-parallel
//! rank r of `dp` takes the contiguous slice [sG + r·G/dp, sG + (r + 1)·G/dp). The contents of a global
//! step therefore do not depend on the world size, and ranks that share a dp rank (tensor/context/
//! pipeline peers) get the same items. Nothing is dropped at epoch ends: a batch may straddle two
//! epochs. Resume = ask for the next step; there is no iterator state to restore.
use crate::items::{Repeats, Unit, Units};
use crate::keys::ItemKeys;
use crate::sampler::{Sampler, Selection};
use crate::shuffle::{EpochOrder, Shuffle};
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct Config {
    pub seed: u64,
    /// Items per global step (all data-parallel ranks together).
    pub global_batch: u64,
    pub shuffle: Shuffle,
    pub sampler: Sampler,
    /// Augmentation epoch = order epoch + this (0: replay is bit-exact; a new offset gives fresh
    /// augmentations in the same order).
    pub aug_epoch_offset: u32,
}

/// One planned item.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// Position in the global stream.
    pub position: u64,
    pub epoch: u32,
    pub unit: u64,
    /// Which repeat of the unit within the epoch (0 unless weighted > 1).
    pub copy: u32,
    pub span: Unit,
    pub keys: ItemKeys,
    pub selection: Selection,
}

pub struct Plan<U: Units> {
    units: U,
    repeats: Repeats,
    cfg: Config,
    /// starts[e] = first global position of epoch e (grown on demand).
    starts: Mutex<Vec<u64>>,
    /// The most recently used epoch order (consecutive items almost always share it).
    order: Mutex<Option<(u32, EpochOrder)>>,
}

impl<U: Units> Plan<U> {
    pub fn new(units: U, repeats: Repeats, cfg: Config) -> Self {
        assert_eq!(
            repeats.units(),
            units.len(),
            "repeats must cover every unit"
        );
        assert!(!units.is_empty(), "no units");
        assert!(cfg.global_batch > 0, "global batch must be > 0");
        Plan {
            units,
            repeats,
            cfg,
            starts: Mutex::new(vec![0]),
            order: Mutex::new(None),
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn units(&self) -> &U {
        &self.units
    }

    /// Items in epoch `e`.
    pub fn epoch_len(&self, e: u32) -> u64 {
        self.repeats.epoch_len(self.cfg.seed, e)
    }

    /// First global position of epoch `e`.
    pub fn epoch_start(&self, e: u32) -> u64 {
        let mut s = self.starts.lock().unwrap();
        while s.len() <= e as usize {
            let k = (s.len() - 1) as u32;
            let next = s[k as usize] + self.epoch_len(k);
            s.push(next);
        }
        s[e as usize]
    }

    /// (epoch, position within the epoch) of global position `p`.
    pub fn locate(&self, p: u64) -> (u32, u64) {
        let mut s = self.starts.lock().unwrap();
        while *s.last().unwrap() <= p {
            let k = (s.len() - 1) as u32;
            let next = s[k as usize] + self.epoch_len(k);
            s.push(next);
        }
        let e = s.partition_point(|&x| x <= p) - 1;
        (e as u32, p - s[e])
    }

    fn slot(&self, epoch: u32, q: u64) -> u64 {
        let mut o = self.order.lock().unwrap();
        match &mut *o {
            Some((e, ord)) if *e == epoch => ord.slot(q),
            _ => {
                let mut ord = EpochOrder::new(
                    self.epoch_len(epoch),
                    self.cfg.shuffle,
                    self.cfg.seed,
                    epoch,
                );
                let x = ord.slot(q);
                *o = Some((epoch, ord));
                x
            }
        }
    }

    /// (epoch, unit, copy) at global position `p`, through a caller-owned epoch-order cache (for
    /// scanning many positions on several threads without sharing the plan's cache).
    pub(crate) fn unit_at(&self, p: u64, cache: &mut Option<(u32, EpochOrder)>) -> (u32, u64, u32) {
        let (epoch, q) = self.locate(p);
        let slot = match cache {
            Some((e, ord)) if *e == epoch => ord.slot(q),
            _ => {
                let mut ord = EpochOrder::new(
                    self.epoch_len(epoch),
                    self.cfg.shuffle,
                    self.cfg.seed,
                    epoch,
                );
                let x = ord.slot(q);
                *cache = Some((epoch, ord));
                x
            }
        };
        let (unit, copy) = self.repeats.locate(self.cfg.seed, epoch, slot);
        (epoch, unit, copy)
    }

    /// The item at global position `p`.
    pub fn item(&self, p: u64) -> Item {
        let (epoch, q) = self.locate(p);
        let slot = self.slot(epoch, q);
        let (unit, copy) = self.repeats.locate(self.cfg.seed, epoch, slot);
        let span = self.units.unit(unit);
        let keys = ItemKeys {
            seed: self.cfg.seed,
            unit,
            copy,
            epoch,
            aug_epoch: epoch + self.cfg.aug_epoch_offset,
        };
        let selection = self.cfg.sampler.select(&span, &keys);
        Item {
            position: p,
            epoch,
            unit,
            copy,
            span,
            keys,
            selection,
        }
    }

    /// The item for a given (unit, copy) of `epoch` at stream `position`: the same keys and
    /// selection (e.g. clip draw) the plan gives that use, for planners that choose units
    /// themselves (window plans).
    pub fn item_of(&self, unit: u64, copy: u32, epoch: u32, position: u64) -> Item {
        let span = self.units.unit(unit);
        let keys = ItemKeys {
            seed: self.cfg.seed,
            unit,
            copy,
            epoch,
            aug_epoch: epoch + self.cfg.aug_epoch_offset,
        };
        let selection = self.cfg.sampler.select(&span, &keys);
        Item {
            position,
            epoch,
            unit,
            copy,
            span,
            keys,
            selection,
        }
    }

    /// Every item of global step `step`.
    pub fn global_batch(&self, step: u64) -> Vec<Item> {
        let g = self.cfg.global_batch;
        (step * g..(step + 1) * g).map(|p| self.item(p)).collect()
    }

    /// Data-parallel rank `dp_rank` of `dp_size`'s items for `step`. `dp_size` must divide the
    /// global batch.
    pub fn rank_batch(&self, step: u64, dp_size: u64, dp_rank: u64) -> Vec<Item> {
        let g = self.cfg.global_batch;
        assert!(
            dp_size > 0 && g.is_multiple_of(dp_size) && dp_rank < dp_size,
            "dp size {dp_size} must divide the global batch {g} (rank {dp_rank})"
        );
        let b = g / dp_size;
        let first = step * g + dp_rank * b;
        (first..first + b).map(|p| self.item(p)).collect()
    }

    /// Steps from `from` for one rank, endless (the engine takes as many as its lookahead needs).
    pub fn steps(
        &self,
        from: u64,
        dp_size: u64,
        dp_rank: u64,
    ) -> impl Iterator<Item = (u64, Vec<Item>)> + '_ {
        (from..).map(move |s| (s, self.rank_batch(s, dp_size, dp_rank)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::{PerSample, Segments};
    use crate::sampler::Align;
    use std::collections::HashMap;

    fn cfg(g: u64, shuffle: Shuffle) -> Config {
        Config {
            seed: 11,
            global_batch: g,
            shuffle,
            sampler: Sampler::Clip {
                len: 2.0,
                align: Align::Random,
            },
            aug_epoch_offset: 0,
        }
    }

    fn shapes() -> Vec<Shuffle> {
        vec![
            Shuffle::GLOBAL,
            Shuffle {
                block: 4,
                window: 3,
            },
            Shuffle {
                block: 16,
                window: 1,
            },
            Shuffle {
                block: 7,
                window: u64::MAX,
            },
        ]
    }

    /// Every (unit, copy) of an epoch exactly once, copies as the repeats say.
    fn check_coverage<U: Units>(p: &Plan<U>, epochs: u32) {
        for e in 0..epochs {
            let (a, n) = (p.epoch_start(e), p.epoch_len(e));
            let mut seen: HashMap<(u64, u32), u32> = HashMap::new();
            for pos in a..a + n {
                let it = p.item(pos);
                assert_eq!(it.epoch, e);
                *seen.entry((it.unit, it.copy)).or_default() += 1;
            }
            assert!(
                seen.values().all(|&c| c == 1),
                "epoch {e}: an item repeated"
            );
            assert_eq!(seen.len() as u64, n);
            for u in 0..p.units.len() {
                let want = p.repeats.copies(p.cfg.seed, e, u);
                let got = seen.keys().filter(|(x, _)| *x == u).count() as u64;
                assert_eq!(got, want, "epoch {e} unit {u}");
            }
        }
    }

    #[test]
    fn each_epoch_covers_every_unit_once() {
        for s in shapes() {
            check_coverage(&Plan::new(PerSample(103), Repeats::once(103), cfg(8, s)), 3);
        }
    }

    #[test]
    fn fractional_repeats_cover_their_copies() {
        let w: Vec<f64> = (0..50).map(|i| [0.0, 0.3, 1.0, 1.5, 2.7][i % 5]).collect();
        for s in shapes() {
            check_coverage(
                &Plan::new(PerSample(50), Repeats::weighted(&w), cfg(8, s)),
                5,
            );
        }
    }

    #[test]
    fn length_weighted_segments() {
        let d: Vec<f64> = (0..40).map(|i| 1.0 + (i * 7 % 60) as f64).collect();
        let seg = Segments::new(d.clone(), 10.0, 10.0, 2.0);
        let n = seg.len();
        let p = Plan::new(seg, Repeats::once(n), cfg(16, Shuffle::GLOBAL));
        check_coverage(&p, 2);
        // Units per sample grow with duration.
        let mut per = vec![0u32; d.len()];
        for pos in 0..p.epoch_len(0) {
            per[p.item(pos).span.sample as usize] += 1;
        }
        for (s, &c) in per.iter().enumerate() {
            let want = Segments::new(vec![d[s]], 10.0, 10.0, 2.0).len() as u32;
            assert_eq!(c, want, "sample {s} ({} s)", d[s]);
        }
    }

    #[test]
    fn global_steps_are_world_size_invariant() {
        let w: Vec<f64> = (0..97).map(|i| 0.5 + (i % 3) as f64 * 0.75).collect();
        let p = Plan::new(
            PerSample(97),
            Repeats::weighted(&w),
            cfg(
                24,
                Shuffle {
                    block: 5,
                    window: 4,
                },
            ),
        );
        for step in [0u64, 3, 7, 11, 40] {
            let global = p.global_batch(step);
            for dp in [1u64, 2, 3, 4, 6, 8, 12, 24] {
                let joined: Vec<Item> = (0..dp).flat_map(|r| p.rank_batch(step, dp, r)).collect();
                assert_eq!(joined, global, "step {step} dp {dp}");
            }
        }
    }

    #[test]
    fn resume_equals_uninterrupted() {
        let make = || {
            Plan::new(
                PerSample(61),
                Repeats::once(61),
                cfg(
                    8,
                    Shuffle {
                        block: 3,
                        window: 2,
                    },
                ),
            )
        };
        let a = make();
        let run: Vec<_> = a.steps(0, 4, 1).take(40).collect();
        for k in [1usize, 7, 8, 23, 39] {
            // A fresh plan (as after a restart) asked for step k onwards.
            let b = make();
            let resumed: Vec<_> = b.steps(k as u64, 4, 1).take(40 - k).collect();
            assert_eq!(resumed, run[k..], "resume at {k}");
        }
    }

    #[test]
    fn batches_straddle_epochs_without_dropping() {
        // 61 items per epoch, batches of 8: epoch ends mid-batch.
        let p = Plan::new(PerSample(61), Repeats::once(61), cfg(8, Shuffle::GLOBAL));
        let b = p.global_batch(7); // positions 56..64
        let epochs: Vec<u32> = b.iter().map(|i| i.epoch).collect();
        assert_eq!(epochs, [0, 0, 0, 0, 0, 1, 1, 1]);
    }

    #[test]
    fn deterministic_and_seed_dependent() {
        let a = Plan::new(PerSample(50), Repeats::once(50), cfg(10, Shuffle::GLOBAL));
        let b = Plan::new(PerSample(50), Repeats::once(50), cfg(10, Shuffle::GLOBAL));
        let c = Plan::new(
            PerSample(50),
            Repeats::once(50),
            Config {
                seed: 12,
                ..cfg(10, Shuffle::GLOBAL)
            },
        );
        assert_eq!(a.global_batch(2), b.global_batch(2));
        assert_ne!(a.global_batch(2), c.global_batch(2));
        // Epochs reshuffle.
        let e0: Vec<u64> = (0..50).map(|p| a.item(p).unit).collect();
        let e1: Vec<u64> = (50..100).map(|p| a.item(p).unit).collect();
        assert_ne!(e0, e1);
    }

    #[test]
    fn keys_depend_on_the_item_not_the_rank() {
        let p = Plan::new(PerSample(64), Repeats::once(64), cfg(16, Shuffle::GLOBAL));
        // The same (unit, epoch) has the same keys and draws however it is reached.
        let one = p.rank_batch(1, 1, 0);
        let split: Vec<Item> = (0..4).flat_map(|r| p.rank_batch(1, 4, r)).collect();
        for (a, b) in one.iter().zip(&split) {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.selection, b.selection);
        }
        // Fresh augmentations: same order and clips, different augmentation keys.
        let q = Plan::new(
            PerSample(64),
            Repeats::once(64),
            Config {
                aug_epoch_offset: 1,
                ..cfg(16, Shuffle::GLOBAL)
            },
        );
        let (a, b) = (p.item(5), q.item(5));
        assert_eq!((a.unit, &a.selection), (b.unit, &b.selection));
        assert_ne!(
            a.keys.uniform(crate::keys::Op::Aug(0), 0),
            b.keys.uniform(crate::keys::Op::Aug(0), 0)
        );
    }
}
