//! What to take from a unit: a contiguous clip, frames spread over the span, random frames, or the
//! whole span. The planner draws (pure, keyed); [`Selection::resolve`] turns the draws into times once
//! the sample's duration and — for keyframe alignment — its keyframes are known (manifest columns, or
//! the index blob the engine fetches ahead of the media). Same draws + same index = same times
//! everywhere, so tests, primes and traces reproduce execution exactly.
use crate::items::Unit;
use crate::keys::{ItemKeys, Op};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// Any start time (decode starts at the preceding keyframe: over-read and over-decode).
    Random,
    /// Start on a keyframe, chosen uniformly among keyframes that leave room for the clip (not biased
    /// by GOP length). No over-read; start times are quantised to the GOP grid.
    Keyframe,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampler {
    /// The unit's whole span.
    Whole,
    /// `len` seconds, starting as `align` says.
    Clip { len: f64, align: Align },
    /// `n` frames, one per equal part of the span (TSN-style); at a random point of each part with
    /// `jitter`, else at its centre.
    Spread { n: u32, jitter: bool },
    /// `n` frame times uniform over the span (sorted).
    RandomFrames { n: u32 },
}

/// A sampler's draws for one item, not yet tied to times.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// The unit's span (`hi` may be infinite: up to the sample's duration).
    pub lo: f64,
    pub hi: f64,
    pub pick: Pick,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pick {
    Whole,
    Clip {
        len: f64,
        align: Align,
        u: f64,
    },
    /// Frame positions as fractions of the span, ascending.
    Frames(Vec<f64>),
}

/// Times for one item.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolved {
    /// [start, end) seconds. `short`: the span had less than the requested length. `aligned`: starts
    /// on a keyframe (keyframe alignment found no keyframe leaving room for the clip when false).
    Span {
        start: f64,
        end: f64,
        short: bool,
        aligned: bool,
    },
    /// Frame times, ascending.
    Frames(Vec<f64>),
}

/// Keyframe alignment needs the sample's keyframe times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeedKeyframes;

impl Sampler {
    /// Draw this sampler's choices for `unit`.
    pub fn select(&self, unit: &Unit, keys: &ItemKeys) -> Selection {
        let pick = match *self {
            Sampler::Whole => Pick::Whole,
            Sampler::Clip { len, align } => Pick::Clip {
                len,
                align,
                u: keys.uniform(Op::Clip, 0),
            },
            Sampler::Spread { n, jitter } => Pick::Frames(
                (0..n)
                    .map(|i| {
                        let r = if jitter {
                            keys.uniform(Op::Frames, i)
                        } else {
                            0.5
                        };
                        (i as f64 + r) / n as f64
                    })
                    .collect(),
            ),
            Sampler::RandomFrames { n } => {
                let mut v: Vec<f64> = (0..n).map(|i| keys.uniform(Op::Frames, i)).collect();
                v.sort_by(f64::total_cmp);
                Pick::Frames(v)
            }
        };
        Selection {
            lo: unit.start,
            hi: unit.end,
            pick,
        }
    }
}

impl Selection {
    /// Whether [`Selection::resolve`] needs keyframe times.
    pub fn needs_keyframes(&self) -> bool {
        matches!(
            self.pick,
            Pick::Clip {
                align: Align::Keyframe,
                ..
            }
        )
    }

    /// Times for a sample of `duration` seconds with `keyframes` (ascending presentation times).
    pub fn resolve(
        &self,
        duration: f64,
        keyframes: Option<&[f64]>,
    ) -> Result<Resolved, NeedKeyframes> {
        let hi = self.hi.min(duration).max(0.0);
        let lo = self.lo.clamp(0.0, hi);
        // `short` is decided by the logic below, not re-derived from float times.
        let span = |start: f64, end: f64, short: bool, aligned: bool| Resolved::Span {
            start,
            end,
            short,
            aligned,
        };
        Ok(match &self.pick {
            Pick::Whole => span(lo, hi, false, false),
            Pick::Frames(us) => Resolved::Frames(us.iter().map(|u| lo + u * (hi - lo)).collect()),
            Pick::Clip { len, align, u } => match align {
                Align::Random => {
                    if hi - lo <= *len {
                        span(lo, hi, hi - lo < *len, false)
                    } else {
                        let t0 = lo + u * (hi - lo - len);
                        span(t0, t0 + len, false, false)
                    }
                }
                Align::Keyframe => {
                    let kf = keyframes.ok_or(NeedKeyframes)?;
                    // Keyframes that start a full clip inside the span; else any keyframe in it.
                    let first = kf.partition_point(|&k| k < lo);
                    let full = first..kf.partition_point(|&k| k <= hi - len).max(first);
                    let any = first..kf.partition_point(|&k| k < hi).max(first);
                    if !full.is_empty() {
                        let i = full.start + ((u * full.len() as f64) as usize).min(full.len() - 1);
                        span(kf[i], kf[i] + len, false, true)
                    } else if !any.is_empty() {
                        let t0 = kf[any.start];
                        span(t0, (t0 + len).min(hi), t0 + len > hi, true)
                    } else {
                        span(lo, (lo + len).min(hi), lo + len > hi, false)
                    }
                }
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(unit: u64) -> ItemKeys {
        ItemKeys {
            seed: 1,
            unit,
            copy: 0,
            epoch: 0,
            aug_epoch: 0,
        }
    }

    fn whole() -> Unit {
        Unit {
            sample: 0,
            start: 0.0,
            end: f64::INFINITY,
        }
    }

    #[test]
    fn random_clips_stay_inside_and_cover_the_span() {
        let s = Sampler::Clip {
            len: 2.0,
            align: Align::Random,
        };
        let (mut min, mut max) = (f64::MAX, 0.0f64);
        for u in 0..2000 {
            match s.select(&whole(), &keys(u)).resolve(10.0, None).unwrap() {
                Resolved::Span {
                    start, end, short, ..
                } => {
                    assert!(
                        start >= 0.0 && end <= 10.0 && (end - start - 2.0).abs() < 1e-9 && !short
                    );
                    min = min.min(start);
                    max = max.max(start);
                }
                r => panic!("{r:?}"),
            }
        }
        assert!(min < 0.05 && max > 7.95, "{min} {max}");
        // Shorter than the clip: the whole span, flagged.
        let r = s.select(&whole(), &keys(0)).resolve(1.5, None).unwrap();
        assert_eq!(
            r,
            Resolved::Span {
                start: 0.0,
                end: 1.5,
                short: true,
                aligned: false
            }
        );
    }

    #[test]
    fn keyframe_clips_are_uniform_over_valid_keyframes() {
        let s = Sampler::Clip {
            len: 2.0,
            align: Align::Keyframe,
        };
        // Irregular GOPs: a long GOP must not attract more starts than a short one.
        let kf = [0.0, 0.5, 4.0, 4.5, 9.0, 9.5];
        assert_eq!(
            s.select(&whole(), &keys(0)).resolve(10.0, None),
            Err(NeedKeyframes)
        );
        let mut hits = std::collections::HashMap::new();
        for u in 0..6000 {
            match s
                .select(&whole(), &keys(u))
                .resolve(10.0, Some(&kf))
                .unwrap()
            {
                Resolved::Span {
                    start,
                    aligned,
                    short,
                    ..
                } => {
                    assert!(aligned && !short);
                    *hits.entry((start * 10.0) as i64).or_insert(0) += 1;
                }
                r => panic!("{r:?}"),
            }
        }
        // Valid starts: 0, 0.5, 4, 4.5 (9 and 9.5 leave < 2 s).
        assert_eq!(hits.len(), 4, "{hits:?}");
        for (&k, &c) in &hits {
            assert!((1350..1650).contains(&c), "start {k}: {c}");
        }
    }

    #[test]
    fn spread_frames_one_per_part() {
        let s = Sampler::Spread { n: 4, jitter: true };
        let span = Unit {
            sample: 0,
            start: 2.0,
            end: 10.0,
        };
        for u in 0..200 {
            let Resolved::Frames(t) = s.select(&span, &keys(u)).resolve(30.0, None).unwrap() else {
                panic!()
            };
            assert_eq!(t.len(), 4);
            for (i, &x) in t.iter().enumerate() {
                let a = 2.0 + 2.0 * i as f64;
                assert!(x >= a && x < a + 2.0, "frame {i} at {x}");
            }
        }
        let centred = Sampler::Spread {
            n: 2,
            jitter: false,
        };
        assert_eq!(
            centred.select(&span, &keys(0)).resolve(30.0, None).unwrap(),
            Resolved::Frames(vec![4.0, 8.0])
        );
    }
}
