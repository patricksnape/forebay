//! Shows how fractional weights turn into copies per epoch (used for the API tutorial).
use forebay_plan::{Config, PerSample, Plan, Repeats, Sampler, Shuffle};

fn main() {
    let weights = [1.0, 2.5, 0.3, 0.0];
    let cfg = Config {
        seed: 0,
        global_batch: 1,
        shuffle: Shuffle::GLOBAL,
        sampler: Sampler::Whole,
        aug_epoch_offset: 0,
        draws: Default::default(),
    };
    let plan = Plan::new(PerSample(4), Repeats::weighted(&weights), cfg);
    println!("weights {weights:?}");
    let mut tot = [0u32; 4];
    let ne: u32 = std::env::args().nth(1).map_or(10, |a| a.parse().unwrap());
    for e in 0..ne {
        let (s, n) = (plan.epoch_start(e), plan.epoch_len(e));
        let mut c = [0u32; 4];
        let mut order = vec![];
        for p in s..s + n {
            let it = plan.item(p);
            c[it.unit as usize] += 1;
            order.push(["A", "B", "C", "D"][it.unit as usize]);
        }
        for i in 0..4 {
            tot[i] += c[i];
        }
        if ne <= 10 {
            println!(
                "epoch {e}: len {n}  copies A={} B={} C={} D={}  order {}",
                c[0],
                c[1],
                c[2],
                c[3],
                order.join(" ")
            );
        }
    }
    println!(
        "{ne} epochs total: A={} B={} C={} D={}",
        tot[0], tot[1], tot[2], tot[3]
    );
}
