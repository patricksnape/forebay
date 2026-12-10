//! What one epoch is made of. A *unit* is a sample (manifest row) plus a time span; the planner
//! shuffles units, each repeated `weight` times per epoch (fractional weights allowed), and a sampler
//! then picks frames inside the unit's span. Built-in unit tables: one per sample, fixed segments
//! (length-weighted epochs), and explicit tables (events, scenes, anything a user builds).
use crate::keys::{MAX_COPY, MAX_UNIT, order_bits};

/// A sample and the span of it this unit covers (seconds; `end` may be `f64::INFINITY` = to the end).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unit {
    pub sample: u64,
    pub start: f64,
    pub end: f64,
}

/// The units of an epoch, in storage order (consecutive units are cheap to read together).
pub trait Units: Send + Sync {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn unit(&self, u: u64) -> Unit;
    /// Batching bucket (e.g. resolution class); 0 when not bucketing.
    fn bucket(&self, _u: u64) -> u32 {
        0
    }
}

/// Boxed unit tables (a lane picks its unit table at run time).
impl Units for Box<dyn Units> {
    fn len(&self) -> u64 {
        (**self).len()
    }
    fn unit(&self, u: u64) -> Unit {
        (**self).unit(u)
    }
    fn bucket(&self, u: u64) -> u32 {
        (**self).bucket(u)
    }
}

/// One unit per sample, covering all of it.
#[derive(Debug, Clone, Copy)]
pub struct PerSample(pub u64);

impl Units for PerSample {
    fn len(&self) -> u64 {
        self.0
    }
    fn unit(&self, u: u64) -> Unit {
        Unit {
            sample: u,
            start: 0.0,
            end: f64::INFINITY,
        }
    }
}

/// Fixed-length segments of every sample: `len` seconds starting every `stride` seconds, so long
/// samples contribute more units (length-weighted epochs). A sample shorter than `len` is one unit.
/// A trailing remainder of at least `min_tail` seconds gets a final segment ending at the end.
#[derive(Debug, Clone)]
pub struct Segments {
    /// First unit of each sample, plus the total at the end.
    first: Vec<u64>,
    durations: Vec<f64>,
    len: f64,
    stride: f64,
}

impl Segments {
    pub fn new(durations: Vec<f64>, len: f64, stride: f64, min_tail: f64) -> Self {
        assert!(
            len > 0.0 && stride > 0.0,
            "segment len and stride must be > 0"
        );
        let mut first = Vec::with_capacity(durations.len() + 1);
        let mut total = 0u64;
        for &d in &durations {
            first.push(total);
            total += Self::count(d, len, stride, min_tail);
        }
        first.push(total);
        Segments {
            first,
            durations,
            len,
            stride,
        }
    }

    fn count(d: f64, len: f64, stride: f64, min_tail: f64) -> u64 {
        if d.is_nan() || d <= len {
            return 1;
        }
        let full = ((d - len) / stride).floor() as u64 + 1;
        let covered = (full - 1) as f64 * stride + len;
        full + u64::from(d - covered >= min_tail && d > covered)
    }
}

impl Units for Segments {
    fn len(&self) -> u64 {
        *self.first.last().unwrap()
    }
    fn unit(&self, u: u64) -> Unit {
        let s = self.first.partition_point(|&f| f <= u) - 1;
        let j = u - self.first[s];
        let d = self.durations[s];
        let full = if d > self.len {
            ((d - self.len) / self.stride).floor() as u64 + 1
        } else {
            1
        };
        let (start, end) = if d <= self.len {
            (0.0, d)
        } else if j < full {
            let a = j as f64 * self.stride;
            (a, a + self.len)
        } else {
            // The tail segment: the last `len` seconds.
            ((d - self.len).max(0.0), d)
        };
        Unit {
            sample: s as u64,
            start,
            end,
        }
    }
}

/// An explicit unit table (events, scenes, chapters, or anything built outside, e.g. in Python).
#[derive(Debug, Clone, Default)]
pub struct Table {
    pub sample: Vec<u64>,
    pub start: Vec<f64>,
    pub end: Vec<f64>,
    /// Optional per-unit bucket.
    pub bucket: Vec<u32>,
}

impl Units for Table {
    fn len(&self) -> u64 {
        self.sample.len() as u64
    }
    fn unit(&self, u: u64) -> Unit {
        let i = u as usize;
        Unit {
            sample: self.sample[i],
            start: self.start[i],
            end: self.end[i],
        }
    }
    fn bucket(&self, u: u64) -> u32 {
        self.bucket.get(u as usize).copied().unwrap_or(0)
    }
}

/// Any unit table with a bucket per *sample* (e.g. resolution class from the manifest): a unit's
/// bucket is its sample's.
#[derive(Debug, Clone)]
pub struct BySample<U> {
    pub units: U,
    pub buckets: Vec<u32>,
}

impl<U: Units> BySample<U> {
    pub fn new(units: U, buckets: Vec<u32>) -> Self {
        BySample { units, buckets }
    }
}

impl<U: Units> Units for BySample<U> {
    fn len(&self) -> u64 {
        self.units.len()
    }
    fn unit(&self, u: u64) -> Unit {
        self.units.unit(u)
    }
    fn bucket(&self, u: u64) -> u32 {
        self.buckets[self.units.unit(u).sample as usize]
    }
}

/// Bucket of each value given ascending `edges`: bucket i holds values in [edges[i-1], edges[i]).
pub fn buckets_by_edges(values: &[f64], edges: &[f64]) -> Vec<u32> {
    debug_assert!(edges.windows(2).all(|w| w[0] <= w[1]));
    values
        .iter()
        .map(|&v| edges.partition_point(|&e| e <= v) as u32)
        .collect()
}

/// Fixed-point scale of repeat weights (2^-20 resolution).
const SCALE_BITS: u32 = 20;
const SCALE: u64 = 1 << SCALE_BITS;

/// How many times each unit appears per epoch. Fractional weights use systematic stochastic rounding
/// over the cumulative fixed-point weights with a per-epoch random offset phi: unit u gets
/// floor((C_u + phi) / S) - floor((C_{u-1} + phi) / S) copies — floor or ceil of its weight, with
/// expectation exactly its weight — so the epoch length is floor((C_total + phi) / S) in closed form and
/// a slot maps to its unit by binary search over C, the same table for every epoch.
#[derive(Debug, Clone)]
pub struct Repeats {
    units: u64,
    /// Cumulative fixed-point weights, C_0..C_{U-1}; `None` = every unit exactly once.
    cum: Option<Vec<u64>>,
}

impl Repeats {
    /// Every unit once per epoch.
    pub fn once(units: u64) -> Self {
        assert!(units <= MAX_UNIT + 1, "too many units");
        Repeats { units, cum: None }
    }

    /// Per-unit weights (finite, >= 0, at most 2^24 - 1); the total must be >= 1.
    pub fn weighted(weights: &[f64]) -> Self {
        assert!(weights.len() as u64 <= MAX_UNIT + 1, "too many units");
        let mut cum = Vec::with_capacity(weights.len());
        let mut c = 0u64;
        for (u, &w) in weights.iter().enumerate() {
            assert!(
                w.is_finite() && (0.0..=MAX_COPY as f64).contains(&w),
                "weight of unit {u} must be finite, >= 0 and <= {MAX_COPY}: {w}"
            );
            c = c
                .checked_add((w * SCALE as f64).round() as u64)
                .expect("total weight overflows");
            cum.push(c);
        }
        assert!(
            c >= SCALE,
            "total weight must be >= 1 (got {})",
            c as f64 / SCALE as f64
        );
        Repeats {
            units: weights.len() as u64,
            cum: Some(cum),
        }
    }

    pub fn units(&self) -> u64 {
        self.units
    }

    /// Unit `u` has weight 0 (never used, e.g. filtered out by `where`).
    pub fn excluded(&self, u: u64) -> bool {
        match &self.cum {
            None => false,
            Some(c) => {
                let i = u as usize;
                c[i] == if i == 0 { 0 } else { c[i - 1] }
            }
        }
    }

    fn phi(seed: u64, epoch: u32) -> u64 {
        order_bits(seed, [epoch, 0, 0], 0x7265_7074)[0] as u64 & (SCALE - 1)
    }

    /// Slots in epoch `epoch` (>= 1).
    pub fn epoch_len(&self, seed: u64, epoch: u32) -> u64 {
        match &self.cum {
            None => self.units,
            Some(c) => (c.last().unwrap() + Self::phi(seed, epoch)) >> SCALE_BITS,
        }
    }

    /// The (unit, copy) at `slot` of epoch `epoch`. Slots are in storage order: all copies of unit 0,
    /// then unit 1, ...
    pub fn locate(&self, seed: u64, epoch: u32, slot: u64) -> (u64, u32) {
        let Some(c) = &self.cum else {
            debug_assert!(slot < self.units);
            return (slot, 0);
        };
        let phi = Self::phi(seed, epoch);
        let end = |u: usize| (c[u] + phi) >> SCALE_BITS;
        // First unit whose slot range ends after `slot`.
        let u = c.partition_point(|&cu| (cu + phi) >> SCALE_BITS <= slot);
        debug_assert!(u < c.len(), "slot {slot} past the epoch");
        let start = if u == 0 {
            phi >> SCALE_BITS
        } else {
            end(u - 1)
        };
        (u as u64, (slot - start) as u32)
    }

    /// The slots of `unit`'s copies in epoch `epoch` (empty: none this epoch).
    pub fn slots(&self, seed: u64, epoch: u32, unit: u64) -> std::ops::Range<u64> {
        let Some(c) = &self.cum else {
            return if unit < self.units {
                unit..unit + 1
            } else {
                0..0
            };
        };
        let u = unit as usize;
        if u >= c.len() {
            return 0..0;
        }
        let phi = Self::phi(seed, epoch);
        let start = if u == 0 {
            phi >> SCALE_BITS
        } else {
            (c[u - 1] + phi) >> SCALE_BITS
        };
        start..(c[u] + phi) >> SCALE_BITS
    }

    /// Copies of `unit` in `epoch` (for tests and reports).
    pub fn copies(&self, seed: u64, epoch: u32, unit: u64) -> u64 {
        let Some(c) = &self.cum else { return 1 };
        let phi = Self::phi(seed, epoch);
        let u = unit as usize;
        let prev = if u == 0 {
            phi >> SCALE_BITS
        } else {
            (c[u - 1] + phi) >> SCALE_BITS
        };
        ((c[u] + phi) >> SCALE_BITS) - prev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_bucket_values() {
        assert_eq!(
            buckets_by_edges(&[0.5, 1.0, 4.9, 5.0, 99.0], &[1.0, 5.0]),
            [0, 1, 1, 2, 2]
        );
    }

    #[test]
    fn segments_cover_each_sample() {
        let s = Segments::new(vec![3.0, 10.0, 25.5, 0.5], 10.0, 10.0, 2.0);
        // 3 -> 1 (whole); 10 -> 1; 25.5 -> 2 full + tail (5.5 >= 2); 0.5 -> 1.
        assert_eq!(s.len(), 6);
        let us: Vec<Unit> = (0..6).map(|u| s.unit(u)).collect();
        assert_eq!((us[0].sample, us[0].start, us[0].end), (0, 0.0, 3.0));
        assert_eq!((us[1].sample, us[1].end), (1, 10.0));
        assert_eq!((us[2].sample, us[2].start, us[2].end), (2, 0.0, 10.0));
        assert_eq!((us[3].start, us[3].end), (10.0, 20.0));
        assert_eq!((us[4].sample, us[4].start, us[4].end), (2, 15.5, 25.5));
        assert_eq!((us[5].sample, us[5].end), (3, 0.5));
        // Short tail below min_tail: no extra unit.
        assert_eq!(Segments::new(vec![21.0], 10.0, 10.0, 2.0).len(), 2);
    }

    #[test]
    fn fractional_repeats_round_to_floor_or_ceil_with_exact_mean() {
        let w: Vec<f64> = (0..200).map(|i| (i % 7) as f64 * 0.37).collect();
        let r = Repeats::weighted(&w);
        let epochs = 4000u32;
        let mut sum = vec![0u64; w.len()];
        for e in 0..epochs {
            let n = r.epoch_len(1, e);
            let mut total = 0;
            for (u, s) in sum.iter_mut().enumerate() {
                let c = r.copies(1, e, u as u64);
                assert!(
                    c == w[u].floor() as u64 || c == w[u].ceil() as u64,
                    "unit {u}: {c}"
                );
                *s += c;
                total += c;
            }
            assert_eq!(total, n);
            // Every slot maps to the unit owning it, copies numbered 0..copies.
            let mut next = vec![0u32; w.len()];
            for slot in 0..n {
                let (u, k) = r.locate(1, e, slot);
                assert_eq!(k, next[u as usize]);
                next[u as usize] += 1;
            }
        }
        for (u, s) in sum.iter().enumerate() {
            let mean = *s as f64 / epochs as f64;
            assert!(
                (mean - w[u]).abs() < 0.03,
                "unit {u}: mean {mean} vs {}",
                w[u]
            );
        }
    }

    #[test]
    fn integer_weights_are_exact() {
        let r = Repeats::weighted(&[2.0, 0.0, 1.0, 3.0]);
        for e in 0..20 {
            assert_eq!(r.epoch_len(5, e), 6);
            assert_eq!(
                (0..4).map(|u| r.copies(5, e, u)).collect::<Vec<_>>(),
                [2, 0, 1, 3]
            );
        }
    }
}
