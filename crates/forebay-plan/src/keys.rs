//! Random draws keyed by what they are for, never by where they run: (seed, unit, copy, epoch, op).
//! Nothing depends on the rank, the world size or the step, so augmentations are identical whatever
//! the mesh, and any draw can be recomputed after a resume.
use crate::augment::mix;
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
/// What a sample's random draws (crop, flip, augmentation parameters, clip start) are keyed on,
/// and so which uses of a row look the same.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Draws {
    /// Every use draws afresh: a repeat within an epoch, and every epoch, is augmented anew.
    #[default]
    PerUse,
    /// A row's uses within an epoch draw the same (its repeats are exact); each epoch draws anew.
    PerEpoch,
    /// A row's uses draw the same in every epoch: a fixed augmentation per row.
    PerRow,
}

impl Draws {
    /// The item keys and the draw key of a use: `copy` of `unit` in `epoch`, at stream `position`.
    /// The draw key is what the stage draws (augmentations, mixup, mosaic, text, user stages) take: a
    /// mix of the seed and the position per use, otherwise of the unit (and the augmentation epoch)
    /// shared by its uses.
    pub fn keys(
        self,
        seed: u64,
        unit: u64,
        copy: u32,
        epoch: u32,
        aug_epoch_offset: u32,
        position: u64,
    ) -> (ItemKeys, u64) {
        let aug_epoch = epoch + aug_epoch_offset;
        let keys = match self {
            Draws::PerUse => ItemKeys {
                seed,
                unit,
                copy,
                epoch,
                aug_epoch,
            },
            Draws::PerEpoch => ItemKeys {
                seed,
                unit,
                copy: 0,
                epoch,
                aug_epoch,
            },
            Draws::PerRow => ItemKeys {
                seed,
                unit,
                copy: 0,
                epoch: 0,
                aug_epoch: aug_epoch_offset,
            },
        };
        (keys, draw_key(self, seed, unit, aug_epoch, position))
    }
}

/// The draw key of a use of `unit` in augmentation epoch `aug_epoch` at stream `position` (see
/// [`Draws::keys`]): `mix(seed ^ mix(base))`, where `base` is the position per use and otherwise a
/// finalised key of the unit (and the epoch). Under one seed, distinct units (and epochs, per epoch)
/// never share a key.
pub fn draw_key(draws: Draws, seed: u64, unit: u64, aug_epoch: u32, position: u64) -> u64 {
    let base = match draws {
        Draws::PerUse => position,
        Draws::PerEpoch => finalise(unit | (aug_epoch as u64 & 0x3F_FFFF) << 40 | 1 << 62),
        Draws::PerRow => finalise(unit | 2 << 62),
    };
    mix(seed ^ mix(base))
}

/// The SplitMix64 finaliser: a bijection, so distinct inputs stay distinct.
fn finalise(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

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

    #[test]
    fn draw_key_is_the_folded_mix() {
        assert_eq!(draw_key(Draws::PerUse, 5, 11, 0, 42), mix(5 ^ mix(42)));
        assert_eq!(draw_key(Draws::PerUse, 0, 11, 0, 0), mix(mix(0)));
        let base = finalise(11 | 2 << 62);
        assert_eq!(draw_key(Draws::PerRow, 5, 11, 3, 42), mix(5 ^ mix(base)));
    }

    #[test]
    fn draw_keys_differ_by_seed_and_position() {
        for draws in [Draws::PerUse, Draws::PerEpoch, Draws::PerRow] {
            let a = draw_key(draws, 1, 10, 0, 100);
            assert_ne!(a, draw_key(draws, 2, 10, 0, 100), "{draws:?} seed");
            if draws != Draws::PerUse {
                assert_ne!(a, draw_key(draws, 1, 11, 0, 100), "{draws:?} unit");
            }
        }
        let keys: std::collections::HashSet<u64> = (0..1000)
            .map(|p| draw_key(Draws::PerUse, 1, 10, 0, p))
            .collect();
        assert_eq!(keys.len(), 1000);
        assert_ne!(
            draw_key(Draws::PerUse, 1, 10, 0, 100),
            draw_key(Draws::PerUse, 1, 10, 0, 101)
        );
    }

    #[test]
    fn draw_keys_are_shared_where_the_mode_says() {
        // PerEpoch: shared across positions and copies within an epoch, fresh in the next.
        let e = |ep, pos| draw_key(Draws::PerEpoch, 1, 10, ep, pos);
        assert_eq!(e(0, 5), e(0, 900));
        assert_ne!(e(0, 5), e(1, 5));
        // PerRow: shared across positions and epochs.
        let r = |ep, pos| draw_key(Draws::PerRow, 1, 10, ep, pos);
        assert_eq!(r(0, 5), r(7, 900));
        // PerUse: the position decides.
        let u = |ep, pos| draw_key(Draws::PerUse, 1, 10, ep, pos);
        assert_eq!(u(0, 5), u(3, 5));
        assert_ne!(u(0, 5), u(0, 6));
    }

    #[test]
    fn keys_return_the_folded_draw_key() {
        for draws in [Draws::PerUse, Draws::PerEpoch, Draws::PerRow] {
            let (_, d) = draws.keys(9, 10, 1, 4, 2, 77);
            assert_eq!(d, draw_key(draws, 9, 10, 6, 77));
        }
    }
}
