//! Joint image and clip batches (Wan-style training on images and videos): rows of a dataset are either images or
//! videos; a video row is one clip of a fixed number of frames (the unit's), an image row a one-frame clip. Each
//! sample falls into the spatial bucket nearest its aspect ratio, and a rank's batch holds samples of one medium and
//! one bucket, as many as its pixel budget allows (frames x height x width each), at most its share of the global
//! batch.
//!
//! A step is single-medium across ranks: every rank's batch of a step is images, or every one is clips. Batches are
//! emitted per (medium, bucket) as their queue over the epoch's stream fills, and every `world` consecutive batches
//! of one medium make a step, in the order the steps fill. At an epoch's end each bucket's queue is emitted as a
//! partial batch, oldest first, and a medium's last step is completed with filler batches (another rank's samples
//! again, every slot a filler): every rank runs every step, and each of the epoch's samples is delivered exactly
//! once. A partial batch's empty slots repeat its own samples as fillers. Fillers weigh nothing; each real sample of
//! a step weighs one over the step's real samples, so the ranks' weighted losses sum to the step's mean.
//!
//! An epoch is planned whole when first reached (the batches depend on every sample before them) and the most recent
//! are kept. A sample's draws stay keyed on the plan's seed and its use (its stream position), never on its rank or
//! step. Internal: planned and previewed; no engine reads it yet.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::items::{PerSample, Repeats};
use crate::plan::{Config, Plan};

/// What a sample is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Medium {
    /// An image row: a one-frame clip.
    Image = 0,
    /// A clip of a video row.
    Clip = 1,
}

/// A media plan's settings.
#[derive(Debug, Clone)]
pub struct MediaConfig {
    /// Per row: its stored height and width.
    pub sizes: Vec<(u32, u32)>,
    /// Per row: its frames (an image row has at most one).
    pub frames: Vec<u32>,
    /// Per row: its expected uses per epoch (a mixture's weights); a video shorter than a clip is never used.
    pub weights: Vec<f64>,
    /// The frames of a clip.
    pub clip_frames: u32,
    /// The buckets' spatial sizes, (height, width).
    pub buckets: Vec<(u32, u32)>,
    /// Each rank's pixel budget per step: frames x height x width summed over its batch.
    pub pixels: u64,
    /// Samples per step over every rank: no step holds more.
    pub global_batch: u64,
    pub world: u64,
    pub seed: u64,
    pub shuffle: crate::Shuffle,
}

/// One slot of a rank's batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// The stream position of its sample (its use).
    pub position: u64,
    /// Not a filler.
    pub real: bool,
}

/// One rank's batch of a step: one medium and one bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankBatch {
    pub medium: Medium,
    pub bucket: u32,
    /// As many slots as the bucket's capacity: the real samples first, then fillers.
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

/// Batches of one medium on their way to a step: each one's bucket and stream positions.
type Batches = Vec<(u32, Vec<u64>)>;

pub struct MediaPlan {
    cfg: MediaConfig,
    plan: Plan<PerSample>,
    /// Per row: its medium and bucket (`None`: never used).
    keys: Vec<Option<(Medium, u32)>>,
    /// Each (medium, bucket)'s capacity per rank.
    caps: HashMap<(Medium, u32), usize>,
    /// Each epoch's first global step, as far as planned.
    starts: Mutex<Vec<u64>>,
    cache: Mutex<HashMap<u32, Arc<Vec<MediaStep>>>>,
}

impl MediaPlan {
    /// The plan of `cfg`.
    ///
    /// # Errors
    /// No bucket, rows and weights of different lengths, a global batch that the ranks do not divide, or a used
    /// sample whose frames x height x width (its bucket's) exceed a rank's pixel budget.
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
        if cfg.clip_frames < 2 {
            return Err("media plan: a clip of at least two frames (an image is one)".into());
        }
        if cfg.world == 0 || cfg.global_batch == 0 || !cfg.global_batch.is_multiple_of(cfg.world) {
            return Err(format!(
                "media plan: a global batch of {} over {} ranks",
                cfg.global_batch, cfg.world
            ));
        }
        let local = cfg.global_batch / cfg.world;
        let mut weights = cfg.weights.clone();
        let keys: Vec<Option<(Medium, u32)>> = weights
            .iter_mut()
            .zip(cfg.frames.iter().zip(&cfg.sizes))
            .map(|(w, (&frames, &size))| {
                let medium = match frames {
                    0 | 1 => Medium::Image,
                    f if f >= cfg.clip_frames => Medium::Clip,
                    _ => {
                        // (a video shorter than the clip has no sample)
                        *w = 0.0;
                        return None;
                    }
                };
                (*w > 0.0).then(|| (medium, nearest_bucket(size, &cfg.buckets)))
            })
            .collect();
        let mut caps = HashMap::new();
        for k in keys.iter().flatten() {
            if caps.contains_key(k) {
                continue;
            }
            let (medium, b) = *k;
            let cost = cost(medium, cfg.buckets[b as usize], cfg.clip_frames);
            let fit = cfg.pixels / cost;
            if fit == 0 {
                let (h, w) = cfg.buckets[b as usize];
                return Err(format!(
                    "media plan: one {} in bucket {h}x{w} costs {cost} pixels ({} x {h} x {w}), over the pixel \
                     budget of {} per rank",
                    if medium == Medium::Image {
                        "image"
                    } else {
                        "clip"
                    },
                    if medium == Medium::Image {
                        1
                    } else {
                        cfg.clip_frames
                    },
                    cfg.pixels
                ));
            }
            caps.insert(*k, fit.min(local) as usize);
        }
        if caps.is_empty() {
            return Err(
                "media plan: no row is used (every weight 0, or every video shorter than a clip)"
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
                draws: Default::default(),
            },
        );
        Ok(MediaPlan {
            cfg,
            plan,
            keys,
            caps,
            starts: Mutex::new(vec![0]),
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn config(&self) -> &MediaConfig {
        &self.cfg
    }

    /// Row `r`'s medium and bucket (`None`: never used).
    pub fn key(&self, r: u64) -> Option<(Medium, u32)> {
        self.keys[r as usize]
    }

    /// A rank's capacity for a (medium, bucket).
    pub fn capacity(&self, medium: Medium, bucket: u32) -> Option<usize> {
        self.caps.get(&(medium, bucket)).copied()
    }

    /// The planned cost of one sample: frames x height x width of its bucket.
    pub fn cost(&self, medium: Medium, bucket: u32) -> u64 {
        cost(
            medium,
            self.cfg.buckets[bucket as usize],
            self.cfg.clip_frames,
        )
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

    /// Epoch `e`'s samples: every one is delivered once, in its steps.
    pub fn epoch_samples(&self, e: u32) -> u64 {
        self.plan.epoch_len(e)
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

    /// Global step `s`: its epoch and the step.
    pub fn step(&self, s: u64) -> (u32, MediaStep) {
        let mut e = 0;
        while self.epoch_first_step(e + 1) <= s {
            e += 1;
        }
        let k = s - self.epoch_first_step(e);
        (e, self.epoch(e)[k as usize].clone())
    }

    /// Epoch `e`'s steps, planned (cached).
    fn epoch(&self, e: u32) -> Arc<Vec<MediaStep>> {
        if let Some(x) = self.cache.lock().unwrap().get(&e) {
            return x.clone();
        }
        let steps = Arc::new(self.plan_epoch(e));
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

    /// Plan epoch `e`: its batches in stream order, grouped into single-medium steps.
    fn plan_epoch(&self, e: u32) -> Vec<MediaStep> {
        let world = self.cfg.world as usize;
        let first = self.plan.epoch_start(e);
        let len = self.plan.epoch_len(e);
        let mut queues: HashMap<(Medium, u32), Vec<u64>> = HashMap::new();
        let mut pending: [Batches; 2] = Default::default();
        let mut steps = Vec::new();
        let close = |medium: Medium, batches: Batches, steps: &mut Vec<MediaStep>| {
            steps.push(self.make_step(medium, batches));
        };
        for p in first..first + len {
            let (unit, _) = self.sample(p);
            let key = self.keys[unit as usize].expect("a used row has a medium");
            let q = queues.entry(key).or_default();
            q.push(p);
            if q.len() == self.caps[&key] {
                let batch = std::mem::take(q);
                let pend = &mut pending[key.0 as usize];
                pend.push((key.1, batch));
                if pend.len() == world {
                    close(key.0, std::mem::take(pend), &mut steps);
                }
            }
        }
        // The epoch's end: each bucket's queue as a partial batch, oldest first.
        let mut left: Vec<((Medium, u32), Vec<u64>)> =
            queues.into_iter().filter(|(_, q)| !q.is_empty()).collect();
        left.sort_by_key(|(_, q)| q[0]);
        for ((medium, bucket), q) in left {
            let pend = &mut pending[medium as usize];
            pend.push((bucket, q));
            if pend.len() == world {
                close(medium, std::mem::take(pend), &mut steps);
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
        steps
    }

    /// A step of `medium` from its batches (fewer than `world`: the rest are filler batches, repeating the last).
    fn make_step(&self, medium: Medium, batches: Batches) -> MediaStep {
        let world = self.cfg.world as usize;
        let mut ranks: Vec<RankBatch> = batches
            .into_iter()
            .map(|(bucket, ps)| {
                let cap = self.caps[&(medium, bucket)];
                let n = ps.len();
                let slots = (0..cap)
                    .map(|i| Slot {
                        position: ps[i % n],
                        real: i < n,
                    })
                    .collect();
                RankBatch {
                    medium,
                    bucket,
                    slots,
                }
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

/// The planned cost of one sample of `medium` in a bucket: frames x height x width.
fn cost(medium: Medium, (h, w): (u32, u32), clip_frames: u32) -> u64 {
    let t = if medium == Medium::Image {
        1
    } else {
        clip_frames as u64
    };
    t * h as u64 * w as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(n: usize, world: u64) -> MediaConfig {
        MediaConfig {
            sizes: (0..n)
                .map(|r| if r % 3 == 0 { (480, 832) } else { (832, 480) })
                .collect(),
            frames: (0..n)
                .map(|r| {
                    if r % 4 == 0 {
                        120
                    } else if r % 7 == 0 {
                        40
                    } else {
                        1
                    }
                })
                .collect(),
            weights: vec![1.0; n],
            clip_frames: 81,
            buckets: vec![(480, 832), (832, 480)],
            pixels: 81 * 480 * 832 * 2,
            global_batch: 64 * world,
            world,
            seed: 3,
            shuffle: crate::Shuffle::GLOBAL,
        }
    }

    #[test]
    fn steps_are_single_medium_and_every_sample_once() {
        for world in [1u64, 2, 3] {
            let p = MediaPlan::new(cfg(301, world)).unwrap();
            for e in 0..2 {
                let a = p.epoch_first_step(e);
                let b = p.epoch_first_step(e + 1);
                let mut seen = Vec::new();
                for s in a..b {
                    let (se, st) = p.step(s);
                    assert_eq!(se, e);
                    assert_eq!(st.ranks.len(), world as usize);
                    for rb in &st.ranks {
                        assert_eq!(rb.medium, st.medium);
                        let cost: u64 = rb.slots.len() as u64 * p.cost(rb.medium, rb.bucket);
                        assert!(cost <= p.config().pixels);
                        for sl in rb.slots.iter().filter(|s| s.real) {
                            let (row, _) = p.sample(sl.position);
                            assert_eq!(p.key(row), Some((rb.medium, rb.bucket)));
                            seen.push(sl.position);
                        }
                    }
                }
                seen.sort_unstable();
                let first = p.plan.epoch_start(e);
                assert_eq!(
                    seen,
                    (first..first + p.epoch_samples(e)).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn a_sample_over_the_budget_raises() {
        let mut c = cfg(20, 1);
        c.pixels = 81 * 480 * 832 - 1;
        let e = MediaPlan::new(c).err().unwrap();
        assert!(e.contains("over the pixel budget"), "{e}");
    }

    #[test]
    fn a_fresh_plan_agrees_at_any_step() {
        let p = MediaPlan::new(cfg(200, 2)).unwrap();
        let q = MediaPlan::new(cfg(200, 2)).unwrap();
        let s = p.epoch_first_step(2) - 1;
        assert_eq!(q.step(s), p.step(s));
        assert_eq!(q.step(3), p.step(3));
    }
}
