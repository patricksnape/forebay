//! What window plans achieve on synthetic layouts: well-formed batches, extra (filled) uses, reads
//! saved by reuse. `cargo run -p forebay-plan --example window_stats`
use forebay_plan::{Layout, Policy, Repeats, Rule, WindowConfig, WindowPlan};
use std::sync::Arc;

fn report(name: &str, p: &WindowPlan) {
    let s = p.epoch_stats(0);
    println!(
        "{name:52} steps {:5}  well-formed {:5.1}%  uses {:6}  filled {:4.1}%  dropped {:4}  reads {:5} ({:.2} uses/read)  windows {}",
        s.steps,
        100.0 * s.well_formed as f64 / s.steps as f64,
        s.uses,
        100.0 * s.filled as f64 / s.uses as f64,
        s.dropped,
        s.reads,
        s.uses as f64 / s.reads as f64,
        s.windows
    );
}

fn main() {
    let n = 20_000u64;
    let unit = vec![256u64 << 10; n as usize]; // 256 KiB units, 64-unit (16 MiB) blocks
    let layout = Layout::runs(n, 64, &unit);
    let cfg = |rule: Rule, reuse: u32| WindowConfig {
        seed: 1,
        global_batch: 64,
        reuse,
        pool_bytes: 2 << 30,
        carry_windows: 1,
        rule,
    };
    // Groups: 500 subjects with Zipf-like sizes, stored in random order (unit u -> subject).
    let groups: Arc<Vec<u32>> = Arc::new(
        (0..n)
            .map(|u| {
                let x = (u.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / (1u64 << 53) as f64;
                ((x * x) * 500.0) as u32
            })
            .collect(),
    );
    let once = || Repeats::once(n);
    report(
        "global, no rule",
        &WindowPlan::new(cfg(Rule::None, 1), layout.clone(), once()),
    );
    for (name, rule) in [
        (
            "Homogeneous(subject), carry",
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Carry,
            },
        ),
        (
            "Homogeneous(subject), relax",
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Relax,
            },
        ),
        (
            "Homogeneous(subject), strict",
            Rule::Homogeneous {
                groups: groups.clone(),
                policy: Policy::Strict,
            },
        ),
        (
            "Distinct(subject), carry",
            Rule::Distinct {
                groups: groups.clone(),
                policy: Policy::Carry,
            },
        ),
        (
            "PerBatch(subject, k=4), carry",
            Rule::PerBatch {
                groups: groups.clone(),
                k: 4,
                policy: Policy::Carry,
            },
        ),
        (
            "PerBatch(subject, k=4), strict",
            Rule::PerBatch {
                groups: groups.clone(),
                k: 4,
                policy: Policy::Strict,
            },
        ),
    ] {
        report(name, &WindowPlan::new(cfg(rule, 1), layout.clone(), once()));
    }
    // 1% of units oversampled 10x: reads with and without reuse.
    let w: Vec<f64> = (0..n)
        .map(|u| if u % 100 == 0 { 10.0 } else { 1.0 })
        .collect();
    for reuse in [1u32, 2, 5, 10] {
        report(
            &format!("1% of units x10, reuse {reuse}"),
            &WindowPlan::new(
                cfg(Rule::None, reuse),
                layout.clone(),
                Repeats::weighted(&w),
            ),
        );
    }
}
