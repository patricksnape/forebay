//! The tensor lane alone (no Python): items/s for fixed-size tensors on the CPU, to see the lane's own cost per item.
//!
//!     cargo run --release -p forebay-engine --example tensor_lane -- DATASET [COLUMN=tokens] [ITEMS=2049] [BATCH=64] [SECONDS=10] [IN_FLIGHT=0] [inline]
//!
//! The tensor is `ITEMS` int32 values per row. `--attachable` (last) lets any process attach a debugger (stack sampling
//! with `gdb -p`, where ptrace is limited to descendants).
use std::time::{Duration, Instant};

use forebay_engine::device::{DType, Device};
use forebay_engine::source::{Engine, Start};
use forebay_engine::tensor::{PreparedTensor, TensorConfig, TensorSpec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    if a.last().is_some_and(|x| x == "--attachable") {
        a.pop();
        // SAFETY: prctl with integer arguments; it changes only who may ptrace this process.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0);
        }
    }
    let col = a.get(1).cloned().unwrap_or_else(|| "tokens".into());
    let items: i64 = a.get(2).map_or(2049, |v| v.parse().unwrap());
    let batch: usize = a.get(3).map_or(64, |v| v.parse().unwrap());
    let secs: u64 = a.get(4).map_or(10, |v| v.parse().unwrap());
    let in_flight: usize = a.get(5).map_or(0, |v| v.parse().unwrap()); // (0: the lane's default)
    let spec = TensorSpec {
        name: col,
        dtype: DType::I32,
        codec: Default::default(),
        gpu_decompress: false,
        shape: vec![items],
        ragged: false,
    };
    let mut cfg = TensorConfig::new(a[0].clone(), batch, vec![spec]);
    cfg.device = Device::Cpu;
    cfg.items_in_flight = in_flight;
    cfg.tuning.inline_first = a.get(6).map(|v| v == "inline");
    let prepared = PreparedTensor::new(cfg)?;
    let feed = prepared.feed();
    let mut lane = prepared.start(feed)?;
    for _ in 0..20 {
        lane.next_batch()?;
    }
    let (t, mut k) = (Instant::now(), 0usize);
    while t.elapsed() < Duration::from_secs(secs) {
        let b = lane.next_batch()?;
        k += b.rows.len();
    }
    let s = t.elapsed().as_secs_f64();
    lane.finish()?;
    println!(
        "tensor lane: {:.0} items/s, {:.2} us/item",
        k as f64 / s,
        s * 1e6 / k as f64
    );
    Ok(())
}
