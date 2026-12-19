//! The plan: a pure function from (config, step, dp rank) to the items of that rank's batch.
//!
//! Items form one continuous stream across epochs: position P belongs to epoch e where
//! start(e) <= P < start(e + 1), and within the epoch maps through the epoch order to a slot, then to
//! a (unit, copy). Step s covers the global positions [sG, (s + 1)G) for global batch G; data-parallel
//! rank r of `dp` takes the contiguous slice [sG + r·G/dp, sG + (r + 1)·G/dp). The contents of a global
//! step therefore do not depend on the world size, and ranks that share a dp rank (tensor/context/
//! pipeline peers) get the same items. By default ([`Last::Wrap`]) nothing is dropped at epoch ends:
//! a batch may straddle two epochs. With [`Last::Drop`] / [`Last::Partial`] every epoch owns whole
//! steps instead: stream position P of step s = P / G maps to the epoch holding that step, and an
//! epoch's last step either is not planned (Drop) or ends with padding slots (Partial: the epoch's
//! first items again, which consumers trim; see [`Plan::valid`]). Resume = ask for the next step;
//! there is no iterator state to restore.
use crate::items::{Repeats, Unit, Units};
use crate::keys::{Draws, ItemKeys};
use crate::order::{EpochSeq, Order};
use crate::sampler::{Sampler, Selection};
use crate::shuffle::{EpochOrder, Shuffle};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;

/// What an epoch's last step holds when the epoch is not a multiple of the global batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Last {
    /// The step carries on into the next epoch's first items (one continuous stream).
    #[default]
    Wrap,
    /// The epoch's last partial step is not planned (its items are skipped this epoch).
    Drop,
    /// The epoch's last step holds its remaining items, then padding slots (the epoch's first items
    /// again) that consumers trim: [`Plan::valid`] counts the real ones.
    Partial,
}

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
    /// What items' random draws are keyed on (which uses of a row look the same).
    pub draws: Draws,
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
    /// The key of its position-keyed draws (see [`Draws::keys`]): the position, per use.
    pub draw: u64,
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
    last: Last,
    /// step_starts[e] = first global step of epoch e (Drop / Partial; grown on demand).
    step_starts: Mutex<Vec<u64>>,
    /// An explicit order replaces the shuffle and the repeats.
    explicit: Option<Order>,
    /// The most recently used epochs' sequences (with an order).
    seqs: Mutex<Vec<(u32, Arc<EpochSeq>)>>,
    /// Digest of every unit's bucket (computed on first use by the cursor fingerprint).
    pub(crate) bucket_digest: OnceLock<u64>,
}

/// Consecutive empty epochs (fractional weights) after which a step is deemed never planned.
const MAX_EMPTY_EPOCHS: u32 = 100_000;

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
            last: Last::Wrap,
            step_starts: Mutex::new(vec![0]),
            explicit: None,
            seqs: Mutex::new(Vec::new()),
            bucket_digest: OnceLock::new(),
        }
    }

    /// The same plan with each epoch's units given by `order` (the shuffle and repeats no longer
    /// apply). `None` leaves the plan as it is.
    pub fn with_order(mut self, order: Option<Order>) -> Self {
        self.explicit = order;
        self
    }

    pub fn has_order(&self) -> bool {
        self.explicit.is_some()
    }

    /// Epoch `e`'s sequence (with an order), from a small cache of recent epochs.
    fn seq(&self, e: u32) -> Arc<EpochSeq> {
        let order = self.explicit.as_ref().expect("plan has an order");
        if let Some((_, s)) = self.seqs.lock().unwrap().iter().find(|(k, _)| *k == e) {
            return s.clone();
        }
        let s = Arc::new(EpochSeq::new(order.epoch(e), self.units.len(), e));
        let mut c = self.seqs.lock().unwrap();
        if c.len() >= 3 {
            c.remove(0);
        }
        c.push((e, s.clone()));
        s
    }

    /// The same plan with epoch ends handled by `last`.
    pub fn with_last(mut self, last: Last) -> Self {
        self.last = last;
        self
    }

    pub fn last(&self) -> Last {
        self.last
    }

    /// Steps of epoch `e` under Drop / Partial.
    fn epoch_steps_owned(&self, e: u32) -> u64 {
        let (n, g) = (self.epoch_len(e), self.cfg.global_batch);
        match self.last {
            Last::Drop => n / g,
            _ => n.div_ceil(g),
        }
    }

    /// First global step of epoch `e`: under Wrap the first step whose first item is in epoch `e`
    /// (ceil(first position / G)); under Drop / Partial the epoch's own first step.
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        if self.last == Last::Wrap {
            return self.epoch_start(e).div_ceil(self.cfg.global_batch);
        }
        let mut s = self.step_starts.lock().unwrap();
        while s.len() <= e as usize {
            let k = (s.len() - 1) as u32;
            let next = s[k as usize] + self.epoch_steps_owned(k);
            s.push(next);
        }
        s[e as usize]
    }

    /// (epoch, step within the epoch) of global step `step` under Drop / Partial.
    fn locate_step(&self, step: u64) -> (u32, u64) {
        let mut s = self.step_starts.lock().unwrap();
        let mut empty = 0u32;
        while *s.last().unwrap() <= step {
            let k = (s.len() - 1) as u32;
            let n = self.epoch_steps_owned(k);
            empty = if n == 0 { empty + 1 } else { 0 };
            assert!(
                empty < MAX_EMPTY_EPOCHS,
                "no epoch holds a whole batch of {} items (Last::Drop)",
                self.cfg.global_batch
            );
            let next = s[k as usize] + n;
            s.push(next);
        }
        let e = s.partition_point(|&x| x <= step) - 1;
        (e as u32, step - s[e])
    }

    /// (epoch, position within the epoch) of stream position `p`, with Drop / Partial's step
    /// layout (padding slots wrap to the epoch's first items).
    pub(crate) fn locate_stream(&self, p: u64) -> (u32, u64) {
        if self.last == Last::Wrap {
            return self.locate(p);
        }
        let g = self.cfg.global_batch;
        let (e, k) = self.locate_step(p / g);
        let q = k * g + p % g;
        let n = self.epoch_len(e);
        (e, if q < n { q } else { q % n })
    }

    /// Real (not padding) items of data-parallel rank `dp_rank` of `dp_size` in step `step`: the
    /// local batch except in a Partial epoch's last step (padding is a suffix of the global step,
    /// so each rank's real items are a prefix of its slice, possibly empty).
    pub fn valid(&self, step: u64, dp_size: u64, dp_rank: u64) -> u64 {
        let g = self.cfg.global_batch;
        let b = g / dp_size;
        if self.last != Last::Partial {
            return b;
        }
        let (e, k) = self.locate_step(step);
        let real = self.epoch_len(e).saturating_sub(k * g).min(g);
        real.saturating_sub(dp_rank * b).min(b)
    }

    /// Epoch of each stream position `p` (Drop / Partial: the epoch of its step).
    pub fn epoch_of(&self, p: u64) -> u32 {
        self.locate_stream(p).0
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn units(&self) -> &U {
        &self.units
    }

    /// Items in epoch `e`.
    pub fn epoch_len(&self, e: u32) -> u64 {
        match &self.explicit {
            Some(_) => self.seq(e).units.len() as u64,
            None => self.repeats.epoch_len(self.cfg.seed, e),
        }
    }

    /// (unit, copy) at position `q` of epoch `epoch` with an order.
    fn ordered(&self, epoch: u32, q: u64) -> (u64, u32) {
        let s = self.seq(epoch);
        (s.units[q as usize], s.copies[q as usize])
    }

    /// The samples epoch `e` delivers over every rank: its items, less those `Last::Drop` leaves out of a whole
    /// last batch.
    pub fn epoch_samples(&self, e: u32) -> u64 {
        let n = self.epoch_len(e);
        match self.last {
            Last::Drop => n / self.cfg.global_batch.max(1) * self.cfg.global_batch,
            _ => n,
        }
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
        let (epoch, q) = self.locate_stream(p);
        if self.explicit.is_some() {
            let (unit, copy) = self.ordered(epoch, q);
            return (epoch, unit, copy);
        }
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
        let (epoch, q) = self.locate_stream(p);
        let (unit, copy) = if self.explicit.is_some() {
            self.ordered(epoch, q)
        } else {
            let slot = self.slot(epoch, q);
            self.repeats.locate(self.cfg.seed, epoch, slot)
        };
        self.item_of(unit, copy, epoch, p)
    }

    /// The stream positions of `unit`'s uses in epoch `e`, in order: the inverse of [`Plan::item`], O(1) per use.
    /// None with an explicit order (its sequences are not a function of the position).
    pub fn positions_of(&self, unit: u64, e: u32) -> Option<Vec<u64>> {
        if self.explicit.is_some() {
            return None;
        }
        let n = self.epoch_len(e);
        let slots = self.repeats.slots(self.cfg.seed, e, unit);
        if n == 0 || slots.is_empty() {
            return Some(Vec::new());
        }
        let mut order = EpochOrder::new(n, self.cfg.shuffle, self.cfg.seed, e);
        let g = self.cfg.global_batch;
        let first = match self.last {
            Last::Wrap => self.epoch_start(e),
            _ => self.epoch_first_step(e) * g,
        };
        let mut out: Vec<u64> = slots
            .map(|s| order.position(s))
            // (Drop: a position past the epoch's whole steps is not delivered)
            .filter_map(|q| {
                let p = first + q;
                (self.locate_stream(p) == (e, q)).then_some(p)
            })
            .collect();
        out.sort_unstable();
        Some(out)
    }

    /// The item for a given (unit, copy) of `epoch` at stream `position`: the same keys and
    /// selection (e.g. clip draw) the plan gives that use, for planners that choose units
    /// themselves (window plans).
    pub fn item_of(&self, unit: u64, copy: u32, epoch: u32, position: u64) -> Item {
        let span = self.units.unit(unit);
        let (keys, draw) = self.cfg.draws.keys(
            self.cfg.seed,
            unit,
            copy,
            epoch,
            self.cfg.aug_epoch_offset,
            position,
        );
        let selection = self.cfg.sampler.select(&span, &keys);
        Item {
            position,
            epoch,
            unit,
            copy,
            span,
            draw,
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
            draws: Default::default(),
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
    fn positions_of_inverts_item() {
        let w: Vec<f64> = (0..50).map(|i| [0.0, 0.3, 1.0, 1.5, 2.7][i % 5]).collect();
        for last in [Last::Wrap, Last::Drop, Last::Partial] {
            for s in shapes() {
                for repeats in [Repeats::once(50), Repeats::weighted(&w)] {
                    let p = Plan::new(PerSample(50), repeats, cfg(8, s)).with_last(last);
                    // Every real use (not a Partial epoch's padding) of epochs 0..3, by (unit, epoch).
                    let end = p.epoch_first_step(3) * 8;
                    let mut seen: HashMap<(u64, u32), Vec<u64>> = HashMap::new();
                    for q in 0..end {
                        let (e, off) = p.locate_stream(q);
                        let first = match last {
                            Last::Wrap => p.epoch_start(e),
                            _ => p.epoch_first_step(e) * 8,
                        };
                        if q == first + off {
                            seen.entry((p.item(q).unit, e)).or_default().push(q);
                        }
                    }
                    for e in 0..3 {
                        for u in 0..50 {
                            let want = seen.remove(&(u, e)).unwrap_or_default();
                            assert_eq!(
                                p.positions_of(u, e).unwrap(),
                                want,
                                "{last:?} {s:?} unit {u} epoch {e}"
                            );
                        }
                    }
                }
            }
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
                draws: Default::default(),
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

    #[test]
    fn drop_and_partial_give_each_epoch_whole_steps() {
        // 61 items per epoch, batches of 8: 7 whole steps + 5 left over.
        let mk = |last| {
            Plan::new(PerSample(61), Repeats::once(61), cfg(8, Shuffle::GLOBAL)).with_last(last)
        };
        let wrap = mk(Last::Wrap);
        let drop = mk(Last::Drop);
        let part = mk(Last::Partial);
        assert_eq!(
            (drop.epoch_first_step(1), drop.epoch_first_step(3)),
            (7, 21)
        );
        assert_eq!(
            (part.epoch_first_step(1), part.epoch_first_step(3)),
            (8, 24)
        );
        assert_eq!(wrap.epoch_first_step(1), 8); // ceil(61 / 8)
        for e in 0..3u32 {
            // Drop: the epoch's first 56 items in order, each step one epoch.
            let a = drop.epoch_first_step(e);
            let got: Vec<u64> = (a..a + 7)
                .flat_map(|s| drop.global_batch(s))
                .map(|i| i.unit)
                .collect();
            let want: Vec<u64> = (0..56)
                .map(|q| wrap.item(wrap.epoch_start(e) + q).unit)
                .collect();
            assert_eq!(got, want, "drop epoch {e}");
            assert!(
                (a..a + 7)
                    .flat_map(|s| drop.global_batch(s))
                    .all(|i| i.epoch == e)
            );
            // Partial: every item of the epoch once, then 3 padding slots (the epoch's first items).
            let a = part.epoch_first_step(e);
            let items: Vec<Item> = (a..a + 8).flat_map(|s| part.global_batch(s)).collect();
            assert!(items.iter().all(|i| i.epoch == e));
            let mut units: Vec<u64> = items[..61].iter().map(|i| i.unit).collect();
            units.sort();
            assert_eq!(units, (0..61).collect::<Vec<_>>());
            assert_eq!(
                items[61..].iter().map(|i| i.unit).collect::<Vec<_>>(),
                items[..3].iter().map(|i| i.unit).collect::<Vec<_>>()
            );
            assert_eq!(part.valid(a + 7, 1, 0), 5);
            assert_eq!(part.valid(a + 6, 1, 0), 8);
            // Ranks: the real items are a prefix of the step; rank slices of 2.
            let v: Vec<u64> = (0..4).map(|r| part.valid(a + 7, 4, r)).collect();
            assert_eq!(v, [2, 2, 1, 0]);
            assert_eq!(drop.valid(a, 4, 3), 2);
        }
        assert_eq!(drop.epoch_of(7 * 8), 1);
        assert_eq!(part.epoch_of(7 * 8 + 7), 0);
    }

    #[test]
    fn partial_and_drop_are_world_size_invariant_and_resumable() {
        let w: Vec<f64> = (0..97).map(|i| 0.5 + (i % 3) as f64 * 0.75).collect();
        for last in [Last::Drop, Last::Partial] {
            let mk = || {
                Plan::new(
                    PerSample(97),
                    Repeats::weighted(&w),
                    cfg(24, Shuffle::GLOBAL),
                )
                .with_last(last)
            };
            let p = mk();
            for step in [0u64, 3, 7, 11, 40] {
                let global = p.global_batch(step);
                for dp in [1u64, 2, 3, 4, 6, 8, 12, 24] {
                    let joined: Vec<Item> =
                        (0..dp).flat_map(|r| p.rank_batch(step, dp, r)).collect();
                    assert_eq!(joined, global, "{last:?} step {step} dp {dp}");
                }
            }
            let run: Vec<_> = p.steps(0, 4, 1).take(30).collect();
            let q = mk();
            assert_eq!(q.steps(17, 4, 1).take(13).collect::<Vec<_>>(), run[17..]);
        }
    }

    #[test]
    fn explicit_order_is_followed_with_copies() {
        // Epoch e: units (e, e + 1, ..., ) then unit 0 twice; 10 units, lengths vary by epoch.
        let order = Order::new(|e| {
            let mut v: Vec<u64> = (e as u64 % 3..10).collect();
            v.extend([0, 0]);
            Arc::new(v)
        });
        for last in [Last::Wrap, Last::Drop, Last::Partial] {
            let p = Plan::new(PerSample(10), Repeats::once(10), cfg(4, Shuffle::GLOBAL))
                .with_last(last)
                .with_order(Some(order.clone()));
            assert_eq!(p.epoch_len(0), 12);
            assert_eq!(p.epoch_len(1), 11);
            let a = p.epoch_first_step(1);
            let steps = p.epoch_first_step(2) - a;
            let items: Vec<Item> = (a..a + steps).flat_map(|s| p.global_batch(s)).collect();
            let real: Vec<&Item> = match last {
                Last::Partial => {
                    let n: u64 = (a..a + steps).map(|s| p.valid(s, 1, 0)).sum();
                    items[..n as usize].iter().collect()
                }
                _ => items.iter().filter(|i| i.epoch == 1).collect(),
            };
            let want: Vec<u64> = (1..10).chain([0, 0]).collect();
            let units: Vec<u64> = real.iter().map(|i| i.unit).collect();
            match last {
                Last::Drop => assert_eq!(units, want[..8]),
                _ => assert_eq!(units, want, "{last:?}"),
            }
            let zeros: Vec<u32> = real
                .iter()
                .filter(|i| i.unit == 0)
                .map(|i| i.copy)
                .collect();
            if last != Last::Drop {
                assert_eq!(zeros, [0, 1]);
            }
            // World-size invariant.
            for dp in [1u64, 2, 4] {
                let joined: Vec<Item> = (0..dp).flat_map(|r| p.rank_batch(a + 1, dp, r)).collect();
                assert_eq!(joined, p.global_batch(a + 1));
            }
        }
    }
}
