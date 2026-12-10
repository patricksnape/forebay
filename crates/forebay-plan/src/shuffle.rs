//! Epoch order over the slots [0, n) of one epoch: block + buffer shuffle.
//!
//! Slots are grouped into blocks of `block` consecutive slots (storage-contiguous: cheap to read
//! together); blocks are permuted globally; every `window` consecutive permuted blocks form a window
//! whose slots are permuted among themselves. `block = 1, window = all` is a plain global shuffle;
//! larger blocks trade mixing for read size (the min-read-size knob). Position -> slot is O(1): only
//! the last block can be short, and its permuted position comes from the inverse block permutation.
use crate::feistel::Feistel;
use crate::keys::order_bits;

/// Block + buffer shuffle shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shuffle {
    /// Consecutive slots per block (>= 1).
    pub block: u64,
    /// Blocks per mixing window (>= 1; `u64::MAX` = one window over the whole epoch).
    pub window: u64,
}

impl Shuffle {
    /// No shuffle: every epoch in storage order (evaluation, inference, offline passes).
    pub const NONE: Shuffle = Shuffle {
        block: 0,
        window: 0,
    };

    /// Plain global shuffle.
    pub const GLOBAL: Shuffle = Shuffle {
        block: 1,
        window: u64::MAX,
    };

    /// Blocks sized for `min_read_bytes` reads of samples averaging `mean_sample_bytes`, mixed over
    /// windows of `window_blocks` blocks.
    pub fn for_reads(min_read_bytes: u64, mean_sample_bytes: u64, window_blocks: u64) -> Self {
        Shuffle {
            block: min_read_bytes.div_ceil(mean_sample_bytes.max(1)).max(1),
            window: window_blocks.max(1),
        }
    }
}

/// The order of one epoch.
#[derive(Debug, Clone)]
pub struct EpochOrder {
    n: u64,
    b: u64,
    w: u64,
    nb: u64,
    tail_len: u64,
    tail_pos: u64,
    blocks: Feistel,
    seed: u64,
    epoch: u32,
    /// The last window's permutation (consecutive positions share a window).
    window_perm: Option<(u64, Feistel)>,
    /// Shuffle::NONE: position q is slot q.
    identity: bool,
}

impl EpochOrder {
    pub fn new(n: u64, s: Shuffle, seed: u64, epoch: u32) -> Self {
        assert!(n > 0, "empty epoch");
        let b = s.block.clamp(1, n);
        let nb = n.div_ceil(b);
        let w = s.window.clamp(1, nb);
        let k = order_bits(seed, [epoch, 0, 0], 0x626c_6b73);
        let tail_len = n - (nb - 1) * b;
        // A short last block stays last: placed anywhere else it shifts every later window off the
        // batch boundaries (runs:K batches then straddle two windows: ImageNet val, runs:64, 60
        // GETs per batch instead of 8 from there to the epoch's end). Only full blocks permute.
        let short = tail_len < b;
        let blocks = Feistel::new(if short { nb - 1 } else { nb }, [k[0], k[1]]);
        let tail_pos = if short { nb - 1 } else { blocks.invert(nb - 1) };
        EpochOrder {
            n,
            b,
            w,
            nb,
            tail_len,
            tail_pos,
            blocks,
            seed,
            epoch,
            window_perm: None,
            identity: s == Shuffle::NONE,
        }
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Blocks in window `k`.
    fn blocks_in(&self, k: u64) -> u64 {
        (self.nb - k * self.w).min(self.w)
    }

    fn window_len(&self, k: u64) -> u64 {
        let short = if k == self.tail_pos / self.w {
            self.b - self.tail_len
        } else {
            0
        };
        self.blocks_in(k) * self.b - short
    }

    /// The slot at position `q` (< n) of this epoch's order.
    pub fn slot(&mut self, q: u64) -> u64 {
        assert!(q < self.n, "position {q} outside the epoch ({})", self.n);
        if self.identity {
            return q;
        }
        let (b, w) = (self.b, self.w);
        if b == 1 && w == self.nb {
            // Plain global shuffle: the block permutation is the whole order.
            return self.blocks.apply(q);
        }
        let full = w * b; // samples in a window without the short block
        let tail_win = self.tail_pos / w;
        let tail_start = tail_win * full;
        let (k, off) = if q < tail_start {
            (q / full, q % full)
        } else {
            let tl = self.window_len(tail_win);
            if q < tail_start + tl {
                (tail_win, q - tail_start)
            } else {
                let q2 = q - tail_start - tl;
                (tail_win + 1 + q2 / full, q2 % full)
            }
        };
        // Mix within the window.
        let len = self.window_len(k);
        let o = if len > 1 {
            self.window_perm(k, len).apply(off)
        } else {
            off
        };
        // Window offset -> (block position in window, offset in block), the short block taken into
        // account.
        let first = k * w;
        let (j, r) = if k == tail_win {
            let jt = self.tail_pos - first;
            let before = jt * b;
            if o < before {
                (o / b, o % b)
            } else if o < before + self.tail_len {
                (jt, o - before)
            } else {
                let o2 = o - before - self.tail_len;
                (jt + 1 + o2 / b, o2 % b)
            }
        } else {
            (o / b, o % b)
        };
        self.block(first + j) * b + r
    }

    /// Window `k`'s permutation of its `len` slots (cached: consecutive positions share a window).
    fn window_perm(&mut self, k: u64, len: u64) -> &Feistel {
        if self.window_perm.as_ref().is_none_or(|(kk, _)| *kk != k) {
            let key = order_bits(
                self.seed,
                [self.epoch, k as u32, (k >> 32) as u32],
                0x7769_6e64,
            );
            self.window_perm = Some((k, Feistel::new(len, [key[0], key[1]])));
        }
        &self.window_perm.as_ref().expect("set above").1
    }

    /// The position of slot `s` (< n) in this epoch's order: the inverse of [`EpochOrder::slot`].
    pub fn position(&mut self, s: u64) -> u64 {
        assert!(s < self.n, "slot {s} outside the epoch ({})", self.n);
        if self.identity {
            return s;
        }
        let (b, w) = (self.b, self.w);
        if b == 1 && w == self.nb {
            return self.blocks.invert(s);
        }
        // The block's position (a short last block is never permuted), its window and place in it.
        let (blk, r) = (s / b, s % b);
        let p = if self.tail_len < b && blk == self.nb - 1 {
            blk
        } else {
            self.blocks.invert(blk)
        };
        let (k, tail_win) = (p / w, self.tail_pos / w);
        let j = p - k * w;
        let o = if k == tail_win {
            let jt = self.tail_pos - k * w;
            match j.cmp(&jt) {
                std::cmp::Ordering::Less | std::cmp::Ordering::Equal => j * b + r,
                std::cmp::Ordering::Greater => jt * b + self.tail_len + (j - jt - 1) * b + r,
            }
        } else {
            j * b + r
        };
        // Unmix within the window, then the window's first position.
        let len = self.window_len(k);
        let off = if len > 1 {
            self.window_perm(k, len).invert(o)
        } else {
            o
        };
        let full = w * b;
        let tail_start = tail_win * full;
        let start = match k.cmp(&tail_win) {
            std::cmp::Ordering::Less => k * full,
            std::cmp::Ordering::Equal => tail_start,
            std::cmp::Ordering::Greater => {
                tail_start + self.window_len(tail_win) + (k - tail_win - 1) * full
            }
        };
        start + off
    }

    /// The block at block position `p` (a short last block is never permuted).
    fn block(&self, p: u64) -> u64 {
        if self.tail_len < self.b && p == self.nb - 1 {
            p
        } else {
            self.blocks.apply(p)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_inverts_slot() {
        let shapes = [
            Shuffle::NONE,
            Shuffle::GLOBAL,
            Shuffle {
                block: 4,
                window: 3,
            },
            Shuffle {
                block: 7,
                window: 1,
            },
            Shuffle {
                block: 3,
                window: u64::MAX,
            },
            Shuffle {
                block: 1,
                window: 5,
            },
        ];
        for n in [1u64, 2, 9, 64, 1001] {
            for s in shapes {
                for e in 0..3 {
                    let mut o = EpochOrder::new(n, s, 11, e);
                    let slots: Vec<u64> = (0..n).map(|q| o.slot(q)).collect();
                    let mut inv = EpochOrder::new(n, s, 11, e);
                    for (q, &sl) in slots.iter().enumerate() {
                        assert_eq!(
                            inv.position(sl),
                            q as u64,
                            "n {n} {s:?} epoch {e} slot {sl}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn none_is_storage_order() {
        for n in [1u64, 7, 1000] {
            for e in 0..3 {
                let mut o = EpochOrder::new(n, Shuffle::NONE, 5, e);
                assert!((0..n).all(|q| o.slot(q) == q));
            }
        }
    }

    /// runs:K (block K, window batch / K): every batch but the epoch's last is batch / K runs of K
    /// adjacent slots, also when K does not divide n (the short block must not shift the windows).
    #[test]
    fn runs_batches_stay_whole_runs() {
        for (n, batch, k) in [
            (50_000u64, 256u64, 64u64),
            (150_137, 256, 16),
            (1_000, 32, 8),
            (999, 64, 64),
        ] {
            let mut o = EpochOrder::new(
                n,
                Shuffle {
                    block: k,
                    window: batch / k,
                },
                7,
                1,
            );
            for step in 0..n / batch - 1 {
                let mut slots: Vec<u64> = (step * batch..(step + 1) * batch)
                    .map(|q| o.slot(q))
                    .collect();
                slots.sort();
                let runs = 1 + slots.windows(2).filter(|w| w[1] != w[0] + 1).count() as u64;
                assert!(runs <= batch / k, "n {n} runs:{k} step {step}: {runs} runs");
            }
        }
    }

    fn check_bijection(n: u64, s: Shuffle) {
        let mut o = EpochOrder::new(n, s, 42, 3);
        let mut seen = vec![false; n as usize];
        for q in 0..n {
            let x = o.slot(q);
            assert!(x < n, "n={n} {s:?}: slot {x}");
            assert!(!seen[x as usize], "n={n} {s:?}: slot {x} twice");
            seen[x as usize] = true;
        }
    }

    #[test]
    fn every_shape_is_a_permutation() {
        for n in [1u64, 2, 3, 7, 64, 65, 100, 257, 1000] {
            for block in [1u64, 2, 3, 8, 64, 1000] {
                for window in [1u64, 2, 5, 16, u64::MAX] {
                    check_bijection(n, Shuffle { block, window });
                }
            }
        }
    }

    #[test]
    fn blocks_stay_together_within_a_window() {
        // block 8, window 1: each window is one block, so positions 8k..8k+8 come from one block.
        let mut o = EpochOrder::new(
            80,
            Shuffle {
                block: 8,
                window: 1,
            },
            1,
            0,
        );
        for k in 0..10 {
            let blocks: std::collections::HashSet<u64> =
                (8 * k..8 * k + 8).map(|q| o.slot(q) / 8).collect();
            assert_eq!(blocks.len(), 1, "window {k}");
        }
    }

    #[test]
    fn epochs_differ() {
        let a: Vec<u64> = (0..100)
            .map(|q| EpochOrder::new(100, Shuffle::GLOBAL, 1, 0).slot(q))
            .collect();
        let b: Vec<u64> = (0..100)
            .map(|q| EpochOrder::new(100, Shuffle::GLOBAL, 1, 1).slot(q))
            .collect();
        assert_ne!(a, b);
    }
}
