//! A decode thread's wait for its own GPU work.

use std::time::{Duration, Instant};

use cudarc::driver::{CudaEvent, DriverError};

/// Poll this long before sleeping: the work of a GPU that only decodes is done by then.
const POLL: Duration = Duration::from_micros(100);
/// Then look again this often.
const NAP: Duration = Duration::from_micros(100);

/// Wait for `event`, polling briefly and then sleeping between looks.
///
/// `CudaEvent::synchronize` keeps a core busy for the whole wait, which is most of a training step when the GPU also
/// trains. An event with `CU_EVENT_BLOCKING_SYNC` sleeps, but interrupts the host on every completion, which costs a
/// decoder that records one per image about 8% of its throughput.
pub fn wait(event: &CudaEvent) -> Result<(), DriverError> {
    let start = Instant::now();
    while !event.try_is_complete()? {
        if start.elapsed() < POLL {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(NAP);
        }
    }
    Ok(())
}
