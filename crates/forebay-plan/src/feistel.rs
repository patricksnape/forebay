//! Pseudorandom permutation of [0, n) in O(1) memory: a balanced Feistel network on the smallest
//! even-bit domain >= n, with cycle-walking to stay inside [0, n). A bijection by construction (every
//! Feistel round is invertible), with an exact inverse. The domain is < 4n, so the expected number of
//! walks per call is < 4 (about 1-2 for most n).
use crate::philox::philox4x32_10;

const ROUNDS: usize = 6;

#[derive(Debug, Clone)]
pub struct Feistel {
    n: u64,
    half: u32,
    mask: u64,
    keys: [[u32; 2]; ROUNDS],
}

impl Feistel {
    /// The permutation of [0, n) selected by `key`.
    pub fn new(n: u64, key: [u32; 2]) -> Self {
        let bits = if n <= 1 {
            2
        } else {
            let b = 64 - (n - 1).leading_zeros();
            (b + 1) & !1
        }
        .max(2);
        let half = bits / 2;
        let mut keys = [[0u32; 2]; ROUNDS];
        for (r, k) in keys.iter_mut().enumerate() {
            let b = philox4x32_10([r as u32, 0x6665_6973, 0, 0], key);
            *k = [b[0], b[1]];
        }
        Feistel {
            n,
            half,
            mask: (1u64 << half) - 1,
            keys,
        }
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    fn f(&self, r: usize, x: u64) -> u64 {
        let b = philox4x32_10([x as u32, (x >> 32) as u32, r as u32, 0], self.keys[r]);
        ((b[1] as u64) << 32 | b[0] as u64) & self.mask
    }

    #[inline]
    fn enc(&self, x: u64) -> u64 {
        let (mut l, mut r) = (x >> self.half, x & self.mask);
        for i in 0..ROUNDS {
            (l, r) = (r, l ^ self.f(i, r));
        }
        l << self.half | r
    }

    #[inline]
    fn dec(&self, y: u64) -> u64 {
        let (mut l, mut r) = (y >> self.half, y & self.mask);
        for i in (0..ROUNDS).rev() {
            (l, r) = (r ^ self.f(i, l), l);
        }
        l << self.half | r
    }

    /// The image of `i` (< n).
    pub fn apply(&self, i: u64) -> u64 {
        assert!(i < self.n, "index {i} outside [0, {})", self.n);
        let mut x = self.enc(i);
        while x >= self.n {
            x = self.enc(x);
        }
        x
    }

    /// The preimage of `j` (< n): `invert(apply(i)) == i`.
    pub fn invert(&self, j: u64) -> u64 {
        assert!(j < self.n, "index {j} outside [0, {})", self.n);
        let mut x = self.dec(j);
        while x >= self.n {
            x = self.dec(x);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bijection_and_inverse_exhaustive() {
        for n in (1..300).chain([1000, 1023, 1024, 1025, 4097]) {
            for seed in 0..3u32 {
                let p = Feistel::new(n, [seed, n as u32]);
                let mut seen = vec![false; n as usize];
                for i in 0..n {
                    let j = p.apply(i);
                    assert!(!seen[j as usize], "n={n}: {j} hit twice");
                    seen[j as usize] = true;
                    assert_eq!(p.invert(j), i);
                }
            }
        }
    }

    #[test]
    fn keys_give_different_orders() {
        let a: Vec<u64> = (0..64).map(|i| Feistel::new(64, [1, 0]).apply(i)).collect();
        let b: Vec<u64> = (0..64).map(|i| Feistel::new(64, [2, 0]).apply(i)).collect();
        assert_ne!(a, b);
        // Not the identity, and not a shift: a decent fraction of fixed points would be suspicious.
        let fixed = a
            .iter()
            .enumerate()
            .filter(|(i, j)| *i as u64 == **j)
            .count();
        assert!(fixed < 8, "{fixed} fixed points");
    }

    #[test]
    fn large_n() {
        let n = (1u64 << 37) + 12_345;
        let p = Feistel::new(n, [9, 9]);
        for i in [0, 1, n / 2, n - 1] {
            let j = p.apply(i);
            assert!(j < n);
            assert_eq!(p.invert(j), i);
        }
    }
}
