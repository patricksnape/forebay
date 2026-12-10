//! Planner cost per item: plan_bench [--items 1000000]
use forebay_plan::{
    Align, BySample, Config, PerSample, Plan, Repeats, Sampler, Segments, Shuffle, Units,
};
use std::time::Instant;

fn run<U: Units>(name: &str, p: &Plan<U>, items: u64) {
    let t = Instant::now();
    let mut acc = 0u64;
    let start = p.epoch_start(3);
    for pos in start..start + items {
        acc ^= p.item(pos).unit;
    }
    let ns = t.elapsed().as_nanos() as f64 / items as f64;
    println!(
        "{name:<48} {ns:>7.0} ns/item  ({:.2} M items/s/core) [{acc}]",
        1e3 / ns
    );
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let items: u64 = a
        .iter()
        .position(|x| x == "--items")
        .map_or(1_000_000, |i| a[i + 1].parse().unwrap());
    let cfg = |shuffle| Config {
        seed: 1,
        global_batch: 256,
        shuffle,
        sampler: Sampler::Clip {
            len: 2.0,
            align: Align::Keyframe,
        },
        aug_epoch_offset: 0,
        draws: Default::default(),
    };
    let n = 100_000_000;
    run(
        "100M samples, global shuffle",
        &Plan::new(PerSample(n), Repeats::once(n), cfg(Shuffle::GLOBAL)),
        items,
    );
    run(
        "100M samples, block 64 x window 16",
        &Plan::new(
            PerSample(n),
            Repeats::once(n),
            cfg(Shuffle {
                block: 64,
                window: 16,
            }),
        ),
        items,
    );
    let w: Vec<f64> = (0..10_000_000u64)
        .map(|i| 0.25 + (i % 11) as f64 * 0.3)
        .collect();
    run(
        "10M units, fractional weights, global",
        &Plan::new(
            PerSample(10_000_000),
            Repeats::weighted(&w),
            cfg(Shuffle::GLOBAL),
        ),
        items,
    );
    let d: Vec<f64> = (0..10_000_000u64).map(|i| 5.0 + (i % 97) as f64).collect();
    let seg = Segments::new(d, 10.0, 10.0, 2.0);
    let k = seg.len();
    run(
        &format!("10M videos -> {:.0}M 10 s segments, global", k as f64 / 1e6),
        &Plan::new(seg, Repeats::once(k), cfg(Shuffle::GLOBAL)),
        items,
    );
    // Bucketed: next batch cost, and resume by replay (no saved cursor).
    let buckets: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
    let p = Plan::new(
        BySample::new(PerSample(n), buckets),
        Repeats::once(n),
        cfg(Shuffle::GLOBAL),
    );
    let mut cur = p.bucket_cursor();
    let t = Instant::now();
    for _ in 0..2000 {
        p.next_bucket_batch(&mut cur);
    }
    let per = t.elapsed().as_secs_f64() / 2000.0;
    println!(
        "bucketed (5 buckets, G 256): next batch {:.0} us ({:.0} ns/item)",
        per * 1e6,
        per * 1e9 / 256.0
    );
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let step = 40_000u64; // ~10M positions
    let t = Instant::now();
    let c = p.bucket_cursor_at(step, threads);
    let dt = t.elapsed().as_secs_f64();
    println!(
        "resume by replay to step {step} ({:.1}M positions) on {threads} threads: {dt:.2} s ({:.0} ns/position)",
        c.next as f64 / 1e6,
        dt * 1e9 / c.next as f64
    );
}
