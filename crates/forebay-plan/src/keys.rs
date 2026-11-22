//! Random draws keyed by what they are for, never by where they run: (seed, unit, copy, epoch, op).
//! Nothing depends on the rank, the world size or the step, so augmentations are identical whatever
//! the mesh, and any draw can be recomputed after a resume.
use crate::philox::{key, philox4x32_10, unit_f64};

/// Largest unit id (counter layout: 40 bits of unit, 24 bits of copy).
pub const MAX_UNIT: u64 = (1 << 40) - 1;
/// Largest copy index of one unit within an epoch.
pub const MAX_COPY: u32 = (1 << 24) - 1;

/// What a draw is used for. Built-in codes; users take [`Op::User`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Where a clip or frame set starts within its span.
    Clip,
    /// Jitter of spread frames.
    Frames,
    /// Augmentations (`n` distinguishes independent augmentation streams).
    Aug(u8),
    /// Free for user samplers / stages.
    User(u8),
}

/// Draws per (item, op): the draw index has 20 bits of the counter.
pub const MAX_DRAW: u32 = (1 << 20) - 1;

impl Op {
    fn code(self) -> u32 {
        match self {
            Op::Clip => 1,
            Op::Frames => 2,
            Op::Aug(n) => 0x100 | n as u32,
            Op::User(n) => 0x200 | n as u32,
        }
    }
}

/// The draws of one planned item. `aug_epoch` is separate from the order `epoch`: replaying a plan
/// with the same aug_epoch is bit-exact, with a new one it gets fresh augmentations in the same order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ItemKeys {
    pub seed: u64,
    pub unit: u64,
    pub copy: u32,
    pub epoch: u32,
    pub aug_epoch: u32,
}

impl ItemKeys {
    /// 128 random bits for draw `i` of `op`.
    pub fn bits(&self, op: Op, i: u32) -> [u32; 4] {
        debug_assert!(self.unit <= MAX_UNIT && self.copy <= MAX_COPY && i <= MAX_DRAW);
        let epoch = match op {
            Op::Aug(_) => self.aug_epoch,
            _ => self.epoch,
        };
        let ctr = [
            self.unit as u32,
            ((self.unit >> 32) as u32 & 0xFF) | (self.copy << 8),
            epoch,
            op.code() << 20 | (i & MAX_DRAW),
        ];
        // Domain-separate item draws from the planner's own (order) draws.
        philox4x32_10(ctr, key(self.seed ^ 0x6974_656d_5f6b_6579))
    }

    /// A uniform double in [0, 1) for draw `i` of `op`.
    pub fn uniform(&self, op: Op, i: u32) -> f64 {
        let b = self.bits(op, i);
        unit_f64(b[0], b[1])
    }

    /// A 64-bit seed for draw `i` of `op` (e.g. to key a GPU kernel's own Philox stream).
    pub fn seed64(&self, op: Op, i: u32) -> u64 {
        let b = self.bits(op, i);
        (b[2] as u64) << 32 | b[3] as u64
    }
}

/// Keys for the planner's own decisions (order, rounding), separate from item draws.
pub(crate) fn order_bits(seed: u64, words: [u32; 3], what: u32) -> [u32; 4] {
    philox4x32_10(
        [words[0], words[1], words[2], what],
        key(seed ^ 0x6f72_6465_725f_6b65),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k() -> ItemKeys {
        ItemKeys {
            seed: 7,
            unit: 123_456_789_012,
            copy: 3,
            epoch: 2,
            aug_epoch: 2,
        }
    }

    #[test]
    fn draws_differ_by_every_field() {
        let base = k().bits(Op::Clip, 0);
        let mut variants = vec![
            ItemKeys { seed: 8, ..k() },
            ItemKeys {
                unit: 123_456_789_013,
                ..k()
            },
            ItemKeys { copy: 4, ..k() },
            ItemKeys { epoch: 3, ..k() },
        ];
        for v in variants.drain(..) {
            assert_ne!(v.bits(Op::Clip, 0), base, "{v:?}");
        }
        assert_ne!(k().bits(Op::Clip, 1), base);
        assert_ne!(k().bits(Op::Frames, 0), base);
        assert_ne!(k().bits(Op::Aug(0), 0), k().bits(Op::Aug(1), 0));
        assert_ne!(k().bits(Op::User(0), 0), k().bits(Op::Aug(0), 0));
    }

    #[test]
    fn aug_epoch_only_moves_augmentations() {
        let fresh = ItemKeys {
            aug_epoch: 9,
            ..k()
        };
        assert_eq!(fresh.bits(Op::Clip, 0), k().bits(Op::Clip, 0));
        assert_ne!(fresh.bits(Op::Aug(0), 0), k().bits(Op::Aug(0), 0));
    }
}
