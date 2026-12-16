//! The kernels' keyed per-pixel randomness (forebay.kernels.augment's `_h32`, `_normal`, the
//! uniform noise), bit for bit: integer hashing of (key, element index); the float steps in the
//! kernels' operation order. The per-sample draws are forebay_plan::augment's.

/// lowbias32 on a uint32 value held in a u64 (the kernels' `_h32`). Only the first shift sees bits
/// above 32 (an index past 2^32); the rest is uint32 arithmetic.
#[inline(always)]
pub fn h32(x: u64) -> u32 {
    let mut x = (x ^ (x >> 16)) as u32;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// The hash's top 24 bits as U[0, 1) in float32 (exact).
#[inline(always)]
fn unit24(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// N(0, 1) of element `idx` under `key` (`_normal`: Box-Muller of two hashed uniforms).
#[inline(always)]
pub fn normal(key: u64, idx: u64) -> f32 {
    let i = idx.wrapping_mul(2);
    let a = h32(key ^ h32(i) as u64);
    let b = h32(key ^ h32(i.wrapping_add(1)) as u64);
    let u1 = ((a >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
    let u2 = unit24(b);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU as f32 * u2).cos()
}

/// Uniform noise of 256 levels in [0, 1] of element `idx` under `key` (RandomNoise's UNIFORM).
#[inline(always)]
pub fn level(key: u64, idx: u64) -> f32 {
    (unit24(h32(key ^ h32(idx) as u64)) * 256.0).floor() * (1.0 / 255.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels' `_h32` on uint64 (masking after each multiply).
    fn h32_u64(mut x: u64) -> u64 {
        const M: u64 = 0xFFFF_FFFF;
        x ^= x >> 16;
        x = x.wrapping_mul(0x7FEB_352D) & M;
        x ^= x >> 15;
        x = x.wrapping_mul(0x846C_A68B) & M;
        x ^ (x >> 16)
    }

    #[test]
    fn h32_is_the_kernels_uint64_hash() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..100_000 {
            s = forebay_plan::augment::mix(s);
            for x in [s, s & 0xFFFF_FFFF, s >> 20, s & 0x3F_FFFF_FFFF] {
                assert_eq!(h32(x) as u64, h32_u64(x), "{x:#x}");
            }
        }
    }

    #[test]
    fn levels_and_normals_are_in_range() {
        let mut lo = 0usize;
        for i in 0..100_000u64 {
            let v = level(0xDEAD_BEEF, i);
            assert!((0.0..=1.0).contains(&v));
            lo += (v == 0.0) as usize;
            assert!(normal(7, i).is_finite());
        }
        assert!(lo > 100 && lo < 900, "{lo}");
    }
}
