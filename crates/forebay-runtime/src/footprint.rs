//! What a lane holds while it runs, computed from its configuration and the manifest before it
//! starts: the lanes size their allocations with the same functions, so the estimate is what they
//! take (`Pipeline.resources()` in Python).

/// Where an allocation lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Pageable host memory.
    Host,
    /// Pinned (page-locked) host memory: never swapped, and counted in full by a cgroup.
    Pinned,
    /// GPU memory.
    Gpu,
    /// Local disk.
    Disk,
}

impl Place {
    pub fn name(self) -> &'static str {
        match self {
            Place::Host => "host",
            Place::Pinned => "pinned",
            Place::Gpu => "gpu",
            Place::Disk => "disk",
        }
    }
}

/// One allocation of a lane.
#[derive(Debug, Clone, PartialEq)]
pub struct Use {
    /// What it holds.
    pub what: &'static str,
    pub place: Place,
    pub bytes: u64,
    /// Taken when the lane starts (else it grows on demand up to `bytes`).
    pub up_front: bool,
    /// The knob that sizes it (a `forebay.Tuning` field, a lane argument, or the window).
    pub knob: &'static str,
}

impl Use {
    pub fn new(
        what: &'static str,
        place: Place,
        bytes: u64,
        up_front: bool,
        knob: &'static str,
    ) -> Self {
        Use {
            what,
            place,
            bytes,
            up_front,
            knob,
        }
    }
}

/// The pinned (GPU) or pageable (CPU) host memory of a lane's staging regions.
pub fn staging_place(gpu: bool) -> Place {
    if gpu { Place::Pinned } else { Place::Host }
}
