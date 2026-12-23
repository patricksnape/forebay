//! Groups blended by share over one stream of positions: which group each position draws from, and its index in
//! that group's own stream.
//!
//! Each block of `block` positions holds each group's share exactly (the shares rounded by largest remainder, each
//! group at least one position). [`Spread::Even`] spreads each group over the block by smooth weighted round
//! robin, so any run of positions holds each group's share to within a position or two; [`Spread::Random`]
//! shuffles each block's positions with a permutation of its own.
//!
//! A blend has phases: from its start position on, a phase blends by its own shares, and each group's stream goes on
//! from where the phases before left it. Everything is a pure function of the position, in O(1) per position (a
//! shuffled block's table is built once and kept while positions stay in it).
use crate::feistel::Feistel;
use std::sync::{Arc, Mutex};

/// How a blend places each group's share within a block of positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Spread {
    /// As evenly as the share allows.
    #[default]
    Even,
    /// At random positions of the block.
    Random,
}

/// One block's positions: their groups, each position's rank among its group's, and each group's positions.
#[derive(Debug)]
struct Table {
    order: Vec<u32>,
    rank: Vec<u32>,
    at: Vec<Vec<u32>>,
}

impl Table {
    fn new(order: Vec<u32>, groups: usize) -> Self {
        let mut at = vec![Vec::new(); groups];
        let rank = order
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                at[g as usize].push(i as u32);
                at[g as usize].len() as u32 - 1
            })
            .collect();
        Table { order, rank, at }
    }

    /// Group `g`'s positions among the block's first `r`.
    fn count(&self, g: u32, r: u64) -> u64 {
        self.at[g as usize].partition_point(|&i| u64::from(i) < r) as u64
    }
}

#[derive(Debug)]
struct Phase {
    /// The stream position the phase starts at.
    start: u64,
    /// Each group's positions per block.
    per_block: Vec<u64>,
    /// The even block (and, shuffled, each random block's groups).
    even: Arc<Table>,
    /// Each group's stream index at the phase's start.
    before: Vec<u64>,
}

/// Groups blended by share over a stream of positions (see the module).
#[derive(Debug)]
pub struct Blend {
    block: u64,
    spread: Spread,
    seed: u64,
    phases: Vec<Phase>,
    /// The shuffled block last used.
    shuffled: Mutex<Option<Shuffled>>,
}

/// A shuffled block, by (phase, block index).
type Shuffled = ((usize, u64), Arc<Table>);

impl Clone for Blend {
    fn clone(&self) -> Self {
        Blend {
            block: self.block,
            spread: self.spread,
            seed: self.seed,
            phases: self
                .phases
                .iter()
                .map(|p| Phase {
                    start: p.start,
                    per_block: p.per_block.clone(),
                    even: p.even.clone(),
                    before: p.before.clone(),
                })
                .collect(),
            shuffled: Mutex::new(None),
        }
    }
}

impl Blend {
    /// Groups blended by `weights` (one phase), placed evenly.
    ///
    /// # Panics
    /// A weight that is not positive, or more groups than `block` positions.
    pub fn new(weights: &[f64], block: u64) -> Self {
        Self::phased(&[(0, weights.to_vec())], block, Spread::Even, 0)
    }

    /// Groups blended by phases of `(start position, weights)`, the first starting at 0, with `spread` (`seed`
    /// keys the random blocks).
    ///
    /// # Panics
    /// No phase, a first phase that does not start at 0, starts that do not increase, phases of different numbers
    /// of groups, a weight that is not positive, or more groups than `block` positions.
    pub fn phased(phases: &[(u64, Vec<f64>)], block: u64, spread: Spread, seed: u64) -> Self {
        assert!(
            !phases.is_empty() && phases[0].0 == 0,
            "a blend's first phase starts at 0"
        );
        assert!(
            phases.windows(2).all(|w| w[0].0 < w[1].0),
            "a blend's phases start in increasing order"
        );
        let groups = phases[0].1.len();
        assert!(
            phases.iter().all(|(_, w)| w.len() == groups),
            "every phase blends the same groups"
        );
        let mut b = Blend {
            block,
            spread,
            seed,
            phases: Vec::with_capacity(phases.len()),
            shuffled: Mutex::new(None),
        };
        for (start, weights) in phases {
            let per_block = block_shares(weights, block);
            let even = Arc::new(Table::new(interleave(&per_block), groups));
            let before = match b.phases.last() {
                None => vec![0; groups],
                Some(_) => (0..groups as u32)
                    .map(|g| b.count_before(g, *start))
                    .collect(),
            };
            b.phases.push(Phase {
                start: *start,
                per_block,
                even,
                before,
            });
        }
        b
    }

    /// Each group's positions per block, in the first phase.
    pub fn shares(&self) -> &[u64] {
        &self.phases[0].per_block
    }

    pub fn spread(&self) -> Spread {
        self.spread
    }

    /// The phase that position `p` is in.
    fn phase_at(&self, p: u64) -> usize {
        self.phases.partition_point(|ph| ph.start <= p) - 1
    }

    /// Block `k` of phase `i`: the even block, or a shuffle of it.
    fn table(&self, i: usize, k: u64) -> Arc<Table> {
        let ph = &self.phases[i];
        if self.spread == Spread::Even {
            return ph.even.clone();
        }
        let mut c = self.shuffled.lock().unwrap();
        if let Some(((j, l), t)) = &*c
            && (*j, *l) == (i, k)
        {
            return t.clone();
        }
        let key = [
            (self.seed ^ (self.seed >> 32)) as u32 ^ (i as u32).rotate_left(16),
            (k as u32) ^ ((k >> 32) as u32).rotate_left(8) ^ 0x626c_6e64,
        ];
        let f = Feistel::new(self.block, key);
        let order = (0..self.block)
            .map(|r| ph.even.order[f.apply(r) as usize])
            .collect();
        let t = Arc::new(Table::new(order, ph.per_block.len()));
        *c = Some(((i, k), t.clone()));
        t
    }

    /// How many of the positions `[0, p)` group `g` takes.
    pub fn count_before(&self, g: u32, p: u64) -> u64 {
        let i = self.phase_at(p);
        let ph = &self.phases[i];
        let q = p - ph.start;
        let (k, r) = (q / self.block, q % self.block);
        let within = if r == 0 {
            0
        } else {
            self.table(i, k).count(g, r)
        };
        ph.before[g as usize] + k * ph.per_block[g as usize] + within
    }

    /// The group of position `p`, and its index in that group's stream (how many earlier positions the group took).
    pub fn source_of(&self, p: u64) -> (u32, u64) {
        let i = self.phase_at(p);
        let ph = &self.phases[i];
        let q = p - ph.start;
        let (k, r) = (q / self.block, (q % self.block) as usize);
        let t = self.table(i, k);
        let g = t.order[r];
        let at = ph.before[g as usize] + k * ph.per_block[g as usize] + u64::from(t.rank[r]);
        (g, at)
    }

    /// The position at which group `g` takes index `n` of its stream: the inverse of [`Blend::source_of`].
    pub fn position_of(&self, g: u32, n: u64) -> u64 {
        // (the last phase whose start finds the group at or before index n)
        let i = self.phases.partition_point(|ph| ph.before[g as usize] <= n) - 1;
        let ph = &self.phases[i];
        let m = n - ph.before[g as usize];
        let per = ph.per_block[g as usize];
        let (k, j) = (m / per, m % per);
        let r = self.table(i, k).at[g as usize][j as usize];
        ph.start + k * self.block + u64::from(r)
    }
}

/// Each group's positions per block of `block`: the weights' shares, rounded by largest remainder (each group with a
/// positive weight gets at least one).
fn block_shares(weights: &[f64], block: u64) -> Vec<u64> {
    assert!(
        weights.iter().all(|w| w.is_finite() && *w > 0.0),
        "weights must be positive: {weights:?}"
    );
    assert!(
        weights.len() as u64 <= block,
        "a block of {block} holds fewer positions than {} groups",
        weights.len()
    );
    let total: f64 = weights.iter().sum();
    let exact: Vec<f64> = weights.iter().map(|w| w / total * block as f64).collect();
    let mut n: Vec<u64> = exact.iter().map(|x| (x.floor() as u64).max(1)).collect();
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| {
        (exact[b] - exact[b].floor())
            .total_cmp(&(exact[a] - exact[a].floor()))
            .then(a.cmp(&b))
    });
    let mut have: u64 = n.iter().sum();
    let mut i = 0;
    while have < block {
        n[order[i % order.len()]] += 1;
        have += 1;
        i += 1;
    }
    while have > block {
        // (more than the block from the at-least-one floors: take from the largest)
        let j = (0..n.len()).max_by_key(|&j| n[j]).unwrap();
        n[j] -= 1;
        have -= 1;
    }
    n
}

/// A block's positions, interleaved by smooth weighted round robin: each group as evenly spread as its share allows.
fn interleave(shares: &[u64]) -> Vec<u32> {
    let total: i64 = shares.iter().sum::<u64>() as i64;
    let mut current = vec![0i64; shares.len()];
    (0..total)
        .map(|_| {
            for (c, &w) in current.iter_mut().zip(shares) {
                *c += w as i64;
            }
            let s = (0..shares.len())
                .max_by(|&a, &b| current[a].cmp(&current[b]).then(b.cmp(&a)))
                .unwrap();
            current[s] -= total;
            s as u32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every position's (group, index) by stepping through the stream: the reference the closed forms must match.
    fn walk(b: &Blend, n: u64, groups: usize) -> Vec<(u32, u64)> {
        let mut seen = vec![0u64; groups];
        (0..n)
            .map(|p| {
                let g = b.source_of(p).0;
                seen[g as usize] += 1;
                (g, seen[g as usize] - 1)
            })
            .collect()
    }

    #[test]
    fn source_count_and_position_agree_with_a_walk_through_phases() {
        for spread in [Spread::Even, Spread::Random] {
            let b = Blend::phased(
                &[
                    (0, vec![0.7, 0.2, 0.1]),
                    (250, vec![0.2, 0.5, 0.3]),
                    (777, vec![0.5, 0.25, 0.25]),
                ],
                64,
                spread,
                9,
            );
            let want = walk(&b, 2000, 3);
            for (p, &(g, n)) in want.iter().enumerate() {
                let p = p as u64;
                assert_eq!(b.source_of(p), (g, n), "{spread:?} at {p}");
                assert_eq!(b.position_of(g, n), p, "{spread:?} inverse at {p}");
                for h in 0..3 {
                    let before = want[..p as usize].iter().filter(|x| x.0 == h).count() as u64;
                    assert_eq!(b.count_before(h, p), before);
                }
            }
        }
    }

    #[test]
    fn even_blocks_hold_each_share_in_every_window_and_random_ones_per_block() {
        let even = Blend::phased(&[(0, vec![0.25, 0.75])], 4096, Spread::Even, 0);
        let random = Blend::phased(&[(0, vec![0.25, 0.75])], 4096, Spread::Random, 3);
        let in_batches = |b: &Blend| -> Vec<u64> {
            (0..64)
                .map(|s| {
                    (s * 64..(s + 1) * 64)
                        .filter(|&p| b.source_of(p).0 == 0)
                        .count() as u64
                })
                .collect()
        };
        assert!(in_batches(&even).iter().all(|&n| n == 16));
        let r = in_batches(&random);
        assert!(r.iter().any(|&n| n != 16) && r.iter().sum::<u64>() == 1024);
        // (each block holds the share exactly, whatever the spread)
        assert_eq!(random.count_before(0, 4096), 1024);
        assert_eq!(random.count_before(0, 8192), 2048);
    }

    #[test]
    fn a_later_phase_carries_each_stream_on() {
        let b = Blend::phased(
            &[(0, vec![1.0, 1.0]), (100, vec![1.0, 3.0])],
            8,
            Spread::Even,
            0,
        );
        assert_eq!(b.count_before(0, 100), 50);
        // From position 100 group 0 takes a quarter, going on from index 50.
        assert_eq!(b.count_before(0, 180) - b.count_before(0, 100), 20);
        let firsts: Vec<u64> = (100..140)
            .filter_map(|p| {
                let (g, n) = b.source_of(p);
                (g == 0).then_some(n)
            })
            .collect();
        assert_eq!(firsts, (50..60).collect::<Vec<_>>());
    }
}
