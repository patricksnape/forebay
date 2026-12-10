//! M4 done criteria as properties over random configurations: deterministic, full coverage per
//! epoch, world-size-invariant items and keys, resume == uninterrupted run.
use forebay_plan::{
    Align, BySample, Config, Item, PerSample, Plan, Repeats, Sampler, Shuffle, Units,
};
use proptest::prelude::*;
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Case {
    n: u64,
    weights: Option<Vec<f64>>,
    shuffle: Shuffle,
    per_rank: u64,
    dps: Vec<u64>,
    seed: u64,
}

fn case() -> impl Strategy<Value = Case> {
    (
        1u64..120,
        any::<bool>(),
        1u64..10,
        prop_oneof![Just(u64::MAX), 1u64..6],
        1u64..5,
        any::<u64>(),
    )
        .prop_flat_map(|(n, weighted, block, window, per_rank, seed)| {
            let w = if weighted {
                prop::collection::vec(prop_oneof![Just(0.0), 0.0f64..3.0], n as usize)
                    .prop_map(Some)
                    .boxed()
            } else {
                Just(None).boxed()
            };
            (
                Just(n),
                w,
                Just(Shuffle { block, window }),
                Just(per_rank),
                Just(seed),
            )
        })
        .prop_filter("total weight >= 1", |(_, w, ..)| {
            w.as_ref().is_none_or(|w| w.iter().sum::<f64>() >= 1.0)
        })
        .prop_map(|(n, weights, shuffle, per_rank, seed)| Case {
            n,
            weights,
            shuffle,
            per_rank,
            dps: vec![1, 2, 3, 4, 8],
            seed,
        })
}

fn plan(c: &Case, dp_max: u64) -> Plan<PerSample> {
    let repeats = match &c.weights {
        Some(w) => Repeats::weighted(w),
        None => Repeats::once(c.n),
    };
    Plan::new(
        PerSample(c.n),
        repeats,
        Config {
            seed: c.seed,
            global_batch: c.per_rank * dp_max,
            shuffle: c.shuffle,
            sampler: Sampler::Clip {
                len: 1.0,
                align: Align::Random,
            },
            aug_epoch_offset: 0,
            draws: Default::default(),
        },
    )
}

/// Global batch = per_rank x lcm of the tested dp sizes, so every dp size divides it.
const LCM: u64 = 24;

proptest! {
    // 64 cases by default (CI); PROPTEST_CASES=... for deeper runs.
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        ..ProptestConfig::default()
    })]

    #[test]
    fn coverage_per_epoch(c in case()) {
        let p = plan(&c, LCM);
        for e in 0..3 {
            let (a, n) = (p.epoch_start(e), p.epoch_len(e));
            let mut seen: HashMap<(u64, u32), u32> = HashMap::new();
            for pos in a..a + n {
                let it = p.item(pos);
                prop_assert_eq!(it.epoch, e);
                *seen.entry((it.unit, it.copy)).or_default() += 1;
            }
            prop_assert!(seen.values().all(|&k| k == 1));
            let mut per_unit = vec![0u64; c.n as usize];
            for (u, _) in seen.keys() {
                per_unit[*u as usize] += 1;
            }
            if let Some(w) = &c.weights {
                for (u, &k) in per_unit.iter().enumerate() {
                    prop_assert!(k == w[u].floor() as u64 || k == w[u].ceil() as u64,
                        "unit {} weight {} got {}", u, w[u], k);
                }
            } else {
                prop_assert!(per_unit.iter().all(|&k| k == 1));
            }
        }
    }

    #[test]
    fn world_size_invariant(c in case(), step in 0u64..30) {
        let p = plan(&c, LCM);
        let global = p.global_batch(step);
        for &dp in &c.dps {
            let joined: Vec<Item> = (0..dp).flat_map(|r| p.rank_batch(step, dp, r)).collect();
            prop_assert_eq!(&joined, &global, "dp {}", dp);
        }
    }

    #[test]
    fn resume_equals_uninterrupted(c in case(), k in 0u64..25, dp_i in 0usize..5, rank_seed in any::<u64>()) {
        let dp = c.dps[dp_i];
        let rank = rank_seed % dp;
        let run: Vec<_> = plan(&c, LCM).steps(0, dp, rank).take(30).collect();
        let resumed: Vec<_> = plan(&c, LCM).steps(k, dp, rank).take(30 - k as usize).collect();
        prop_assert_eq!(&resumed[..], &run[k as usize..]);
    }

    #[test]
    fn deterministic(c in case(), pos in 0u64..500) {
        prop_assert_eq!(plan(&c, LCM).item(pos), plan(&c, LCM).item(pos));
    }

    #[test]
    fn bucketed_batches_cover_and_resume(c in case(), nb in 1u32..6, k in 1u64..20, threads in 1usize..4) {
        let g = c.per_rank * 4;
        let buckets: Vec<u32> = (0..c.n).map(|i| ((i * 2654435761) % nb as u64) as u32).collect();
        let repeats = match &c.weights {
            Some(w) => Repeats::weighted(w),
            None => Repeats::once(c.n),
        };
        let p = Plan::new(
            BySample::new(PerSample(c.n), buckets),
            repeats,
            Config {
                seed: c.seed,
                global_batch: g,
                shuffle: c.shuffle,
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
                draws: Default::default(),
            },
        );
        let mut cur = p.bucket_cursor();
        let run: Vec<_> = (0..25).map(|_| p.next_bucket_batch(&mut cur)).collect();
        // Single bucket per batch, no position twice, nothing scanned is lost.
        let mut seen = std::collections::HashSet::new();
        for b in &run {
            prop_assert_eq!(b.positions.len() as u64, g);
            for &pos in &b.positions {
                prop_assert_eq!(p.units().bucket(p.item(pos).unit), b.bucket);
                prop_assert!(seen.insert(pos));
            }
        }
        for (_, w) in cur.pending() {
            for &pos in w {
                prop_assert!(seen.insert(pos));
            }
        }
        prop_assert_eq!(seen.len() as u64, cur.next);
        // Resume by replay and by saved cursor.
        let mut r = p.bucket_cursor_at(k, threads);
        let rest: Vec<_> = (k..25).map(|_| p.next_bucket_batch(&mut r)).collect();
        prop_assert_eq!(&rest[..], &run[k as usize..]);
        let mut mid = p.bucket_cursor();
        for _ in 0..k {
            p.next_bucket_batch(&mut mid);
        }
        let mut back = p.resume_cursor(&mid.to_bytes()).unwrap();
        let rest2: Vec<_> = (k..25).map(|_| p.next_bucket_batch(&mut back)).collect();
        prop_assert_eq!(&rest2[..], &run[k as usize..]);
    }
}
