//! Joint image and clip batches (Wan-style training on images and videos): rows of a dataset are either images or
//! videos. A video row is one clip of the longest frame-count tier its frames allow (rows shorter than every tier
//! are never used); an image row is a one-frame clip. Each sample falls into the spatial bucket nearest its aspect
//! ratio, so its bucket key is (frames, bucket), and a rank's batch holds samples of one key, as many as the key's
//! batch size in the per-key table.
//!
//! A step is single-medium across ranks: every rank's batch of a step is images, or every one is clips (ranks may
//! hold different keys of that medium). Batches are emitted per key as their queue over the stream fills, and every
//! `world` consecutive batches of one medium make a step, in the order the steps fill.
//!
//! An epoch's end follows [`Last`]:
//! - `Wrap`: each key's queue, and a medium's batches still short of a step, carry into the next epoch, whose
//!   samples join them. Every sample is delivered once and no slot is a filler.
//! - `Partial`: each key's queue is emitted as a partial batch, oldest first, and a medium's last step is completed
//!   with filler batches (another rank's samples again, every slot a filler). A partial batch's empty slots repeat
//!   its own samples as fillers.
//! - `Drop`: the queues and the batches short of a step are dropped.
//!
//! Fillers weigh nothing; each real sample of a step weighs one over the step's real samples, so the ranks' weighted
//! losses sum to the step's mean.
//!
//! An epoch is planned whole when first reached (its batches depend on every sample before them, and under `Wrap` on
//! what the epoch before carried); the most recent are kept. A sample's draws stay keyed on the plan's seed and its
//! use (its stream position), never on its rank or step.
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::items::{PerSample, Repeats};
use crate::plan::{Config, Item, Last, Plan};

/// What a sample is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Medium {
    /// An image row: a one-frame clip.
    Image = 0,
    /// A clip of a video row.
    Clip = 1,
}

/// A batch's key: the frames of its samples (1: images) and their spatial bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub frames: u32,
    pub bucket: u32,
}

impl Key {
    pub fn medium(self) -> Medium {
        if self.frames <= 1 {
            Medium::Image
        } else {
            Medium::Clip
        }
    }
}

/// A media plan's settings.
#[derive(Debug, Clone)]
pub struct MediaConfig {
    /// Per row: its stored height and width.
    pub sizes: Vec<(u32, u32)>,
    /// Per row: the frames a clip of it can hold at the unit's spacing (an image row: at most one).
    pub frames: Vec<u32>,
    /// Per row: its expected uses per epoch (a mixture's weights); a video shorter than every tier is never used.
    pub weights: Vec<f64>,
    /// The clips' frame-count tiers: a video row's clip has the longest that fits.
    pub tiers: Vec<u32>,
    /// The buckets' spatial sizes, (height, width).
    pub buckets: Vec<(u32, u32)>,
    /// Per row: its bucket, when given (`Buckets(of=)`, or a metric other than the nearest log aspect ratio);
    /// `None`: the nearest by log aspect ratio ([`nearest_bucket`]).
    pub assigned: Option<Vec<u32>>,
    /// Each key's batch size per rank (images: frames 1). Every key a used row falls in needs one.
    pub batch: Vec<(Key, u32)>,
    /// The epoch's end.
    pub last: Last,
    pub world: u64,
    pub seed: u64,
    pub shuffle: crate::Shuffle,
    pub draws: crate::Draws,
    /// The stream's global batch (the shuffle's blocks); it does not size the media batches.
    pub global_batch: u64,
}

/// One slot of a rank's batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// The stream position of its sample (its use).
    pub position: u64,
    /// Not a filler.
    pub real: bool,
}

/// One rank's batch of a step: one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankBatch {
    pub key: Key,
    /// As many slots as the key's batch size: the real samples first, then fillers.
    pub slots: Vec<Slot>,
}

/// One step: every rank's batch, all of one medium.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaStep {
    pub medium: Medium,
    pub ranks: Vec<RankBatch>,
}

impl MediaStep {
    /// The step's real samples over every rank.
    pub fn real(&self) -> u64 {
        self.ranks
            .iter()
            .map(|b| b.slots.iter().filter(|s| s.real).count() as u64)
            .sum()
    }
}

/// Epochs kept planned.
const KEEP: usize = 3;

/// Batches of one medium on their way to a step: each one's key and stream positions.
type Batches = Vec<(Key, Vec<u64>)>;

/// What an epoch's end leaves for the next epoch (`Last::Wrap`): each key's queue and each medium's batches short
/// of a step.
#[derive(Debug, Clone, Default)]
struct Carry {
    queues: BTreeMap<Key, Vec<u64>>,
    pending: [Batches; 2],
}

pub struct MediaPlan {
    cfg: MediaConfig,
    plan: Plan<PerSample>,
    /// Per row: its key (`None`: never used).
    keys: Vec<Option<Key>>,
    /// Each key's batch size per rank.
    caps: HashMap<Key, usize>,
    /// Each epoch's first global step, as far as planned.
    starts: Mutex<Vec<u64>>,
    /// What each epoch starts from (`carries[e]`), as far as planned.
    carries: Mutex<Vec<Arc<Carry>>>,
    cache: Mutex<HashMap<u32, Arc<Vec<MediaStep>>>>,
}

impl MediaPlan {
    /// The plan of `cfg`.
    ///
    /// # Errors
    /// No bucket or tier, rows and weights of different lengths, a tier of fewer than two frames, a batch size of
    /// 0, or a used key without a batch size.
    pub fn new(cfg: MediaConfig) -> Result<Self, String> {
        let n = cfg.sizes.len();
        if cfg.buckets.is_empty() || cfg.buckets.iter().any(|&(h, w)| h == 0 || w == 0) {
            return Err("media plan: buckets of positive height and width".into());
        }
        if cfg.frames.len() != n || cfg.weights.len() != n {
            return Err(format!(
                "media plan: {n} rows, {} frame counts, {} weights",
                cfg.frames.len(),
                cfg.weights.len()
            ));
        }
        if cfg.tiers.is_empty() || cfg.tiers.iter().any(|&t| t < 2) {
            return Err(
                "media plan: clip tiers of at least two frames each (an image is one)".into(),
            );
        }
        if cfg.world == 0 || cfg.global_batch == 0 {
            return Err("media plan: at least one rank and a global batch".into());
        }
        let mut tiers = cfg.tiers.clone();
        tiers.sort_unstable_by(|a, b| b.cmp(a));
        tiers.dedup();
        let table: HashMap<Key, usize> = cfg.batch.iter().map(|&(k, b)| (k, b as usize)).collect();
        if table.values().any(|&b| b == 0) {
            return Err("media plan: batch sizes of at least 1".into());
        }
        let mut weights = cfg.weights.clone();
        if let Some(a) = &cfg.assigned
            && (a.len() != cfg.sizes.len() || a.iter().any(|&b| b as usize >= cfg.buckets.len()))
        {
            return Err("media plan: one bucket per row, each one of the buckets".into());
        }
        let keys: Vec<Option<Key>> = weights
            .iter_mut()
            .zip(cfg.frames.iter().zip(&cfg.sizes))
            .enumerate()
            .map(|(row, (w, (&frames, &size)))| {
                let frames = if frames <= 1 {
                    1
                } else {
                    match tiers.iter().find(|&&t| t <= frames) {
                        Some(&t) => t,
                        None => {
                            // (a video shorter than every tier has no sample)
                            *w = 0.0;
                            return None;
                        }
                    }
                };
                (*w > 0.0).then(|| Key {
                    frames,
                    bucket: match &cfg.assigned {
                        Some(a) => a[row],
                        None => nearest_bucket(size, &cfg.buckets),
                    },
                })
            })
            .collect();
        let mut caps = HashMap::new();
        let mut missing = std::collections::BTreeSet::new();
        for k in keys.iter().flatten() {
            match table.get(k) {
                Some(&b) => {
                    caps.insert(*k, b);
                }
                None => {
                    missing.insert(*k);
                }
            }
        }
        if !missing.is_empty() {
            let named: Vec<String> = missing
                .iter()
                .map(|k| {
                    let (h, w) = cfg.buckets[k.bucket as usize];
                    format!("({}, {h}, {w})", k.frames)
                })
                .collect();
            return Err(format!(
                "media plan: no batch size for the keys (frames, height, width) {}",
                named.join(", ")
            ));
        }
        if caps.is_empty() {
            return Err(
                "media plan: no row is used (every weight 0, or every video shorter than every tier)"
                    .into(),
            );
        }
        let plan = Plan::new(
            PerSample(n as u64),
            Repeats::weighted(&weights),
            Config {
                seed: cfg.seed,
                global_batch: cfg.global_batch,
                shuffle: cfg.shuffle,
                sampler: crate::Sampler::Whole,
                aug_epoch_offset: 0,
                draws: cfg.draws,
            },
        );
        Ok(MediaPlan {
            cfg,
            plan,
            keys,
            caps,
            starts: Mutex::new(vec![0]),
            carries: Mutex::new(vec![Arc::new(Carry::default())]),
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn config(&self) -> &MediaConfig {
        &self.cfg
    }

    /// Row `r`'s key (`None`: never used).
    pub fn key(&self, r: u64) -> Option<Key> {
        self.keys[r as usize]
    }

    /// A key's batch size per rank (`None`: no row has it).
    pub fn capacity(&self, key: Key) -> Option<usize> {
        self.caps.get(&key).copied()
    }

    /// Every key a used row has, with its batch size, in key order.
    pub fn used_keys(&self) -> Vec<(Key, usize)> {
        let mut v: Vec<(Key, usize)> = self.caps.iter().map(|(k, b)| (*k, *b)).collect();
        v.sort_unstable();
        v
    }

    /// The sample at stream position `p`: its row, use, epoch and draw keys.
    pub fn item(&self, p: u64) -> Item {
        self.plan.item(p)
    }

    /// The row and draw key of the sample at stream position `p`.
    pub fn sample(&self, p: u64) -> (u64, u64) {
        let it = self.plan.item(p);
        (it.unit, it.draw)
    }

    /// The first stream position of epoch `e`.
    pub fn epoch_first_position(&self, e: u32) -> u64 {
        self.plan.epoch_start(e)
    }

    /// The epoch of stream position `p`.
    pub fn epoch_of(&self, p: u64) -> u32 {
        self.plan.locate(p).0
    }

    /// Epoch `e`'s samples: its own stream (`Wrap`: each delivered once, in its steps or, carried, in the next
    /// epoch's; `Partial`: each in its steps), or under `Drop` the ones its steps deliver.
    pub fn epoch_samples(&self, e: u32) -> u64 {
        match self.cfg.last {
            Last::Drop => self.epoch(e).iter().map(MediaStep::real).sum(),
            _ => self.plan.epoch_len(e),
        }
    }

    /// Epoch `e`'s steps.
    pub fn epoch_steps(&self, e: u32) -> u64 {
        self.epoch(e).len() as u64
    }

    /// The first global step of epoch `e`.
    pub fn epoch_first_step(&self, e: u32) -> u64 {
        loop {
            {
                let s = self.starts.lock().unwrap();
                if let Some(&x) = s.get(e as usize) {
                    return x;
                }
            }
            let k = self.starts.lock().unwrap().len() as u32 - 1;
            let n = self.epoch_steps(k);
            let mut s = self.starts.lock().unwrap();
            if s.len() as u32 == k + 1 {
                let next = s[k as usize] + n;
                s.push(next);
            }
        }
    }

    /// The epoch of global step `s`.
    pub fn epoch_of_step(&self, s: u64) -> u32 {
        let mut e = 0;
        while self.epoch_first_step(e + 1) <= s {
            e += 1;
        }
        e
    }

    /// Global step `s`: its epoch and the step.
    pub fn step(&self, s: u64) -> (u32, MediaStep) {
        let _span = forebay_core::trace::span(c"plan.media.step");
        let e = self.epoch_of_step(s);
        let k = s - self.epoch_first_step(e);
        (e, self.epoch(e)[k as usize].clone())
    }

    /// The medium of global step `s`.
    pub fn medium(&self, s: u64) -> Medium {
        let e = self.epoch_of_step(s);
        self.epoch(e)[(s - self.epoch_first_step(e)) as usize].medium
    }

    /// Epoch `e`'s steps, planned (cached).
    fn epoch(&self, e: u32) -> Arc<Vec<MediaStep>> {
        if let Some(x) = self.cache.lock().unwrap().get(&e) {
            return x.clone();
        }
        let _span = forebay_core::trace::span(c"plan.media.epoch");
        let carry = self.carry(e);
        let (steps, out) = self.plan_epoch(e, &carry);
        let steps = Arc::new(steps);
        {
            let mut cs = self.carries.lock().unwrap();
            if cs.len() == e as usize + 1 {
                cs.push(Arc::new(out));
            }
        }
        let mut c = self.cache.lock().unwrap();
        c.insert(e, steps.clone());
        if c.len() > KEEP {
            let mut ks: Vec<u32> = c.keys().copied().collect();
            ks.sort_unstable();
            for old in &ks[..ks.len() - KEEP] {
                c.remove(old);
            }
        }
        steps
    }

    /// What epoch `e` starts from: what the epochs before it left (empty unless `Last::Wrap`).
    fn carry(&self, e: u32) -> Arc<Carry> {
        loop {
            let (k, have) = {
                let cs = self.carries.lock().unwrap();
                if let Some(c) = cs.get(e as usize) {
                    return c.clone();
                }
                (cs.len() as u32 - 1, cs.last().unwrap().clone())
            };
            let (steps, out) = self.plan_epoch(k, &have);
            let mut cs = self.carries.lock().unwrap();
            if cs.len() as u32 == k + 1 {
                cs.push(Arc::new(out));
            }
            drop(cs);
            self.cache
                .lock()
                .unwrap()
                .entry(k)
                .or_insert(Arc::new(steps));
        }
    }

    /// Plan epoch `e` from what the epoch before left: its batches in stream order, grouped into single-medium
    /// steps, and what it leaves for the next.
    fn plan_epoch(&self, e: u32, carry: &Carry) -> (Vec<MediaStep>, Carry) {
        let world = self.cfg.world as usize;
        let first = self.plan.epoch_start(e);
        let len = self.plan.epoch_len(e);
        let Carry {
            mut queues,
            mut pending,
        } = carry.clone();
        let mut steps = Vec::new();
        let close = |medium: Medium, batches: Batches, steps: &mut Vec<MediaStep>| {
            steps.push(self.make_step(medium, batches));
        };
        for p in first..first + len {
            let (unit, _) = self.sample(p);
            let key = self.keys[unit as usize].expect("a used row has a key");
            let q = queues.entry(key).or_default();
            q.push(p);
            if q.len() == self.caps[&key] {
                let batch = std::mem::take(q);
                let pend = &mut pending[key.medium() as usize];
                pend.push((key, batch));
                if pend.len() == world {
                    close(key.medium(), std::mem::take(pend), &mut steps);
                }
            }
        }
        match self.cfg.last {
            Last::Wrap => {
                queues.retain(|_, q| !q.is_empty());
                return (steps, Carry { queues, pending });
            }
            Last::Drop => return (steps, Carry::default()),
            Last::Partial => {}
        }
        // The epoch's end: each key's queue as a partial batch, oldest first.
        let mut left: Vec<(Key, Vec<u64>)> =
            queues.into_iter().filter(|(_, q)| !q.is_empty()).collect();
        left.sort_by_key(|(_, q)| q[0]);
        for (key, q) in left {
            let pend = &mut pending[key.medium() as usize];
            pend.push((key, q));
            if pend.len() == world {
                close(key.medium(), std::mem::take(pend), &mut steps);
            }
        }
        // Each medium's last step, completed with fillers, the older first.
        let mut last: Vec<(Medium, Batches)> = [Medium::Image, Medium::Clip]
            .into_iter()
            .zip(pending)
            .filter(|(_, p)| !p.is_empty())
            .collect();
        last.sort_by_key(|(_, p)| p[0].1[0]);
        for (medium, batches) in last {
            close(medium, batches, &mut steps);
        }
        (steps, Carry::default())
    }

    /// A step of `medium` from its batches (fewer than `world`: the rest are filler batches, repeating the last).
    fn make_step(&self, medium: Medium, batches: Batches) -> MediaStep {
        let world = self.cfg.world as usize;
        let mut ranks: Vec<RankBatch> = batches
            .into_iter()
            .map(|(key, ps)| {
                let cap = self.caps[&key];
                let n = ps.len();
                let slots = (0..cap)
                    .map(|i| Slot {
                        position: ps[i % n],
                        real: i < n,
                    })
                    .collect();
                RankBatch { key, slots }
            })
            .collect();
        while ranks.len() < world {
            let mut filler = ranks.last().expect("a step holds a batch").clone();
            for s in &mut filler.slots {
                s.real = false;
            }
            ranks.push(filler);
        }
        MediaStep { medium, ranks }
    }
}

/// The bucket whose aspect ratio is nearest a (height, width) size's, in log scale (the first of equals).
pub fn nearest_bucket(size: (u32, u32), buckets: &[(u32, u32)]) -> u32 {
    let ratio = |(h, w): (u32, u32)| (h.max(1) as f64 / w.max(1) as f64).ln();
    let r = ratio(size);
    let mut best = (f64::INFINITY, 0u32);
    for (i, &b) in buckets.iter().enumerate() {
        let d = (ratio(b) - r).abs();
        if d < best.0 {
            best = (d, i as u32);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIERS: [u32; 3] = [81, 49, 17];

    fn cfg(n: usize, world: u64, last: Last) -> MediaConfig {
        let mut batch = Vec::new();
        for b in 0..2 {
            batch.push((
                Key {
                    frames: 1,
                    bucket: b,
                },
                9,
            ));
            for (t, s) in TIERS.iter().zip([2, 3, 5]) {
                batch.push((
                    Key {
                        frames: *t,
                        bucket: b,
                    },
                    s,
                ));
            }
        }
        MediaConfig {
            sizes: (0..n)
                .map(|r| if r % 3 == 0 { (480, 832) } else { (832, 480) })
                .collect(),
            frames: (0..n)
                .map(|r| match r % 4 {
                    0 => 120,
                    1 if r % 7 == 0 => 10,
                    1 => 30 + (r % 40) as u32,
                    _ => 1,
                })
                .collect(),
            weights: vec![1.0; n],
            tiers: TIERS.to_vec(),
            buckets: vec![(480, 832), (832, 480)],
            assigned: None,
            batch,
            last,
            world,
            seed: 3,
            shuffle: crate::Shuffle::GLOBAL,
            draws: Default::default(),
            global_batch: 8,
        }
    }

    /// Every real slot of steps [a, b), and that each step is single-medium with batches of their key's size.
    fn delivered(p: &MediaPlan, a: u64, b: u64) -> Vec<u64> {
        let mut seen = Vec::new();
        for s in a..b {
            let (_, st) = p.step(s);
            assert_eq!(st.ranks.len(), p.config().world as usize);
            for rb in &st.ranks {
                assert_eq!(rb.key.medium(), st.medium);
                assert_eq!(Some(rb.slots.len()), p.capacity(rb.key));
                for sl in rb.slots.iter().filter(|s| s.real) {
                    let (row, _) = p.sample(sl.position);
                    assert_eq!(p.key(row), Some(rb.key));
                    seen.push(sl.position);
                }
            }
        }
        seen.sort_unstable();
        seen
    }

    #[test]
    fn partial_delivers_every_sample_of_its_epoch_once() {
        for world in [1u64, 2, 3] {
            let p = MediaPlan::new(cfg(301, world, Last::Partial)).unwrap();
            for e in 0..2 {
                let seen = delivered(&p, p.epoch_first_step(e), p.epoch_first_step(e + 1));
                let first = p.plan.epoch_start(e);
                assert_eq!(
                    seen,
                    (first..first + p.epoch_samples(e)).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn wrap_carries_leftovers_and_has_no_fillers() {
        for world in [1u64, 2, 3] {
            let p = MediaPlan::new(cfg(301, world, Last::Wrap)).unwrap();
            let end = p.epoch_first_step(3);
            let seen = delivered(&p, 0, end);
            // (no filler anywhere, and every position delivered once, in order of the stream up to the carry)
            let total: u64 = (0..end)
                .map(|s| {
                    let st = p.step(s).1;
                    assert!(st.ranks.iter().all(|r| r.slots.iter().all(|x| x.real)));
                    st.real()
                })
                .sum();
            assert_eq!(total as usize, seen.len());
            let mut d = seen.clone();
            d.dedup();
            assert_eq!(d.len(), seen.len());
            // Epoch 1's steps hold some of epoch 0's samples: its carry.
            let (a, b) = (p.epoch_first_step(1), p.epoch_first_step(2));
            let e1 = delivered(&p, a, b);
            assert!(e1.iter().any(|&q| p.epoch_of(q) == 0));
            assert_eq!(p.epoch_samples(0), p.plan.epoch_len(0));
        }
    }

    #[test]
    fn drop_delivers_only_whole_steps_of_its_epoch() {
        let p = MediaPlan::new(cfg(301, 2, Last::Drop)).unwrap();
        for e in 0..2 {
            let seen = delivered(&p, p.epoch_first_step(e), p.epoch_first_step(e + 1));
            assert!(seen.iter().all(|&q| p.epoch_of(q) == e));
            assert_eq!(seen.len() as u64, p.epoch_samples(e));
            assert!(seen.len() as u64 <= p.plan.epoch_len(e));
        }
    }

    #[test]
    fn a_video_takes_its_longest_tier_and_shorter_ones_are_dropped() {
        let p = MediaPlan::new(cfg(64, 1, Last::Wrap)).unwrap();
        for r in 0..64u64 {
            let f = p.config().frames[r as usize];
            let want = if f <= 1 {
                Some(1)
            } else {
                TIERS.iter().copied().find(|&t| t <= f)
            };
            assert_eq!(p.key(r).map(|k| k.frames), want, "row {r} of {f} frames");
        }
    }

    #[test]
    fn a_key_without_a_batch_size_raises() {
        let mut c = cfg(64, 1, Last::Wrap);
        c.batch.retain(|(k, _)| k.frames != 49);
        let e = MediaPlan::new(c).err().unwrap();
        assert!(e.contains("no batch size") && e.contains("(49, "), "{e}");
    }

    #[test]
    fn a_fresh_plan_agrees_at_any_step() {
        for last in [Last::Wrap, Last::Partial, Last::Drop] {
            let p = MediaPlan::new(cfg(200, 2, last)).unwrap();
            let q = MediaPlan::new(cfg(200, 2, last)).unwrap();
            let s = p.epoch_first_step(2) - 1;
            assert_eq!(q.step(s), p.step(s));
            assert_eq!(q.step(3), p.step(3));
        }
    }
}
