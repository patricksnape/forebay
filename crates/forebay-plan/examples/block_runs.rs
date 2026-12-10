//! How many contiguous runs a block-shuffled batch touches (read coalescing check).
use forebay_plan::{Config, PerSample, Plan, Repeats, Sampler, Shuffle};

fn main() {
    let n = 9469u64;
    for (block, window) in [
        (20u64, 13u64),
        (16, 16),
        (32, 8),
        (64, 4),
        (20, 64),
        (1, u64::MAX),
    ] {
        let cfg = Config {
            seed: 0,
            global_batch: 256,
            shuffle: Shuffle { block, window },
            sampler: Sampler::Whole,
            aug_epoch_offset: 0,
            draws: Default::default(),
        };
        let plan = Plan::new(PerSample(n), Repeats::once(n), cfg);
        let mut tot = 0;
        for s in 0..10 {
            let mut u: Vec<u64> = plan.global_batch(s).iter().map(|i| i.unit).collect();
            u.sort();
            tot += 1 + u.windows(2).filter(|w| w[1] != w[0] + 1).count();
        }
        println!(
            "block {block} window {window}: {:.1} runs per batch of 256",
            tot as f64 / 10.0
        );
    }
}
