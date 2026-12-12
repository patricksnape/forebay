//! Bucketed batching: every global batch holds items of one bucket (resolution class, duration
//! range, ...), so batches can be stacked without padding.
//!
//! Each bucket is a first-in-first-out queue over the position stream; a global batch is emitted when
//! a bucket's queue reaches the global batch size G. So bucket b's j-th batch is exactly its items
//! number jG..(j + 1)G in stream order, and steps are batch completions in stream order. Nothing is
//! dropped (items wait for their bucket to fill, across epoch boundaries), global batches do not depend
//! on the world size, and ranks take contiguous slices as in the unbucketed plan.
//!
//! Step -> batch is no longer O(1): a [`BucketCursor`] carries the scan state (next position and each
//! bucket's < G waiting items). Save it with the training checkpoint ([`BucketCursor::to_bytes`]) to
//! resume in O(1); without it, [`Plan::bucket_cursor_at`] replays the scan (in parallel, computing only
//! each position's bucket).
use crate::items::Units;
use crate::keys::order_bits;
use crate::plan::{Item, Plan};
use std::collections::BTreeMap;

/// One bucketed global batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketBatch {
    pub step: u64,
    pub bucket: u32,
    /// Global stream positions of its items, ascending.
    pub positions: Vec<u64>,
}

/// Scan state of a bucketed plan: where the next batch starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketCursor {
    /// Next step to emit.
    pub step: u64,
    /// Next stream position to scan.
    pub next: u64,
    /// Items waiting for their bucket to fill (< G per bucket), ascending positions.
    pending: BTreeMap<u32, Vec<u64>>,
    /// Identifies the plan the cursor belongs to (resume refuses another plan's cursor).
    fingerprint: u64,
}

const MAGIC: &[u8; 8] = b"FBBCUR01";

impl BucketCursor {
    /// The bucket whose waiting queue started earliest in the stream.
    pub(crate) fn oldest_pending(&self) -> Option<u32> {
        self.pending
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .min_by_key(|(_, v)| v[0])
            .map(|(b, _)| *b)
    }

    pub(crate) fn take_pending(&mut self, bucket: u32) -> Vec<u64> {
        self.pending.remove(&bucket).unwrap_or_default()
    }

    pub(crate) fn push_pending(&mut self, bucket: u32, p: u64) {
        self.pending.entry(bucket).or_default().push(p);
    }

    /// (summed cost, largest cost, items) of a bucket's waiting queue.
    pub(crate) fn pending_cost(&self, bucket: u32, cost: impl Fn(u64) -> f64) -> (f64, f64, usize) {
        self.pending.get(&bucket).map_or((0.0, 0.0, 0), |v| {
            let c: Vec<f64> = v.iter().map(|&q| cost(q)).collect();
            (
                c.iter().sum(),
                c.iter().copied().fold(0.0, f64::max),
                v.len(),
            )
        })
    }

    /// Items scanned but not yet in an emitted batch.
    pub fn pending(&self) -> impl Iterator<Item = (u32, &[u64])> {
        self.pending.iter().map(|(b, v)| (*b, v.as_slice()))
    }

    /// Compact encoding for checkpoints.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(
            32 + self
                .pending
                .values()
                .map(|p| 8 + 8 * p.len())
                .sum::<usize>(),
        );
        v.extend_from_slice(MAGIC);
        for x in [
            self.fingerprint,
            self.step,
            self.next,
            self.pending.len() as u64,
        ] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for (b, p) in &self.pending {
            v.extend_from_slice(&b.to_le_bytes());
            v.extend_from_slice(&(p.len() as u32).to_le_bytes());
            for x in p {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        v
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(at..at + n).ok_or("truncated cursor")?;
            at += n;
            Ok(s)
        };
        if take(8)? != MAGIC {
            return Err("not a bucket cursor".into());
        }
        let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let fingerprint = u64_(take(8)?);
        let step = u64_(take(8)?);
        let next = u64_(take(8)?);
        let nb = u64_(take(8)?);
        let mut pending = BTreeMap::new();
        for _ in 0..nb {
            let bucket = u32_(take(4)?);
            let len = u32_(take(4)?) as usize;
            let mut p = Vec::with_capacity(len);
            for _ in 0..len {
                p.push(u64_(take(8)?));
            }
            pending.insert(bucket, p);
        }
        if at != b.len() {
            return Err("trailing bytes after cursor".into());
        }
        Ok(BucketCursor {
            step,
            next,
            pending,
            fingerprint,
        })
    }
}

impl<U: Units> Plan<U> {
    /// FNV-1a over every unit's bucket: a cursor's pending queues are keyed by bucket, so another
    /// bucket assignment makes a saved cursor's queues and future batches meaningless.
    fn bucket_digest(&self) -> u64 {
        *self.bucket_digest.get_or_init(|| {
            (0..self.units().len()).fold(0xcbf2_9ce4_8422_2325u64, |h, u| {
                (h ^ self.units().bucket(u) as u64).wrapping_mul(0x0000_0100_0000_01b3)
            })
        })
    }

    /// Identifies this plan's stream (seed, sizes, shuffle, repeats, bucket mapping) for cursor
    /// checks.
    fn fingerprint(&self) -> u64 {
        let c = self.config();
        let s = c.shuffle;
        [
            self.units().len(),
            c.global_batch,
            s.block,
            s.window,
            self.epoch_len(0),
            self.epoch_len(1),
            self.bucket_digest(),
        ]
        .iter()
        .fold(0u64, |h, &x| {
            let b = order_bits(
                c.seed,
                [x as u32, (x >> 32) as u32, h as u32],
                (h >> 32) as u32,
            );
            (b[0] as u64) << 32 | b[1] as u64
        })
    }

    /// A cursor at step 0.
    pub fn bucket_cursor(&self) -> BucketCursor {
        BucketCursor {
            step: 0,
            next: 0,
            pending: BTreeMap::new(),
            fingerprint: self.fingerprint(),
        }
    }

    /// Check a saved cursor belongs to this plan.
    pub fn resume_cursor(&self, bytes: &[u8]) -> Result<BucketCursor, String> {
        let c = BucketCursor::from_bytes(bytes)?;
        if c.fingerprint != self.fingerprint() {
            return Err(
                "cursor belongs to a different plan (seed, sizes, shuffle, weights or buckets)"
                    .into(),
            );
        }
        Ok(c)
    }

    /// The next bucketed global batch, advancing `cur`.
    pub fn next_bucket_batch(&self, cur: &mut BucketCursor) -> BucketBatch {
        let g = self.config().global_batch as usize;
        let mut cache = None;
        loop {
            let p = cur.next;
            cur.next += 1;
            let (_, unit, _) = self.unit_at(p, &mut cache);
            let b = self.units().bucket(unit);
            let q = cur.pending.entry(b).or_default();
            q.push(p);
            if q.len() == g {
                let positions = cur.pending.remove(&b).unwrap();
                let step = cur.step;
                cur.step += 1;
                return BucketBatch {
                    step,
                    bucket: b,
                    positions,
                };
            }
        }
    }

    /// The cursor positioned at `step`, by replaying the scan from the start. Buckets of the scanned
    /// positions are computed on `threads` threads; the queue bookkeeping is sequential.
    pub fn bucket_cursor_at(&self, step: u64, threads: usize) -> BucketCursor {
        let g = self.config().global_batch as usize;
        let mut cur = self.bucket_cursor();
        if step == 0 {
            return cur;
        }
        let threads = threads.max(1) as u64;
        loop {
            let base = cur.next;
            // At least the remaining steps' worth of positions, at most 64 Ki per thread per round.
            let need = (step - cur.step).saturating_mul(g as u64);
            let span = need.clamp(1024, threads << 16);
            let chunk = span.div_ceil(threads);
            let span = chunk * threads;
            let mut buckets = vec![0u32; span as usize];
            std::thread::scope(|s| {
                for (t, out) in buckets.chunks_mut(chunk as usize).enumerate() {
                    s.spawn(move || {
                        let mut cache = None;
                        let first = base + t as u64 * chunk;
                        for (i, o) in out.iter_mut().enumerate() {
                            let (_, unit, _) = self.unit_at(first + i as u64, &mut cache);
                            *o = self.units().bucket(unit);
                        }
                    });
                }
            });
            for (i, &b) in buckets.iter().enumerate() {
                let p = base + i as u64;
                let q = cur.pending.entry(b).or_default();
                q.push(p);
                if q.len() == g {
                    cur.pending.remove(&b);
                    cur.step += 1;
                    if cur.step == step {
                        cur.next = p + 1;
                        return cur;
                    }
                }
            }
            cur.next = base + span;
        }
    }

    /// The items of `batch` for data-parallel rank `dp_rank` of `dp_size`.
    pub fn rank_items(&self, batch: &BucketBatch, dp_size: u64, dp_rank: u64) -> Vec<Item> {
        let g = batch.positions.len() as u64;
        assert!(
            dp_size > 0 && g.is_multiple_of(dp_size) && dp_rank < dp_size,
            "dp size {dp_size} must divide the global batch {g} (rank {dp_rank})"
        );
        let b = (g / dp_size) as usize;
        let r = dp_rank as usize;
        batch.positions[r * b..(r + 1) * b]
            .iter()
            .map(|&p| self.item(p))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::items::{BySample, PerSample, Repeats, Units};
    use crate::plan::{Config, Plan};
    use crate::sampler::Sampler;
    use crate::shuffle::Shuffle;

    fn plan(n: u64, nb: u32, g: u64) -> Plan<BySample<PerSample>> {
        // Uneven bucket sizes, including a rare one.
        let buckets: Vec<u32> = (0..n)
            .map(|i| {
                if i % 17 == 0 {
                    nb - 1
                } else {
                    (i % (nb as u64 - 1).max(1)) as u32
                }
            })
            .collect();
        Plan::new(
            BySample::new(PerSample(n), buckets),
            Repeats::once(n),
            Config {
                seed: 3,
                global_batch: g,
                shuffle: Shuffle {
                    block: 4,
                    window: 8,
                },
                sampler: Sampler::Whole,
                aug_epoch_offset: 0,
                draws: Default::default(),
            },
        )
    }

    #[test]
    fn batches_are_single_bucket_and_cover_the_stream_once() {
        let p = plan(301, 4, 8);
        let mut cur = p.bucket_cursor();
        let mut seen = vec![false; 0];
        for k in 0..200u64 {
            let b = p.next_bucket_batch(&mut cur);
            assert_eq!(b.step, k);
            assert_eq!(b.positions.len(), 8);
            assert!(b.positions.windows(2).all(|w| w[0] < w[1]));
            for &pos in &b.positions {
                assert_eq!(p.units().bucket(p.item(pos).unit), b.bucket);
                if seen.len() <= pos as usize {
                    seen.resize(pos as usize + 1, false);
                }
                assert!(!seen[pos as usize], "position {pos} twice");
                seen[pos as usize] = true;
            }
        }
        // Every scanned position is in exactly one emitted batch or still waiting.
        for (_, w) in cur.pending() {
            for &pos in w {
                assert!(!seen.get(pos as usize).copied().unwrap_or(false));
                if seen.len() <= pos as usize {
                    seen.resize(pos as usize + 1, false);
                }
                seen[pos as usize] = true;
            }
        }
        assert_eq!(seen.len() as u64, cur.next);
        assert!(seen.iter().all(|&x| x), "a scanned position was lost");
        // Waiting items: fewer than a batch per bucket.
        assert!(cur.pending().all(|(_, w)| w.len() < 8));
    }

    #[test]
    fn replay_and_saved_cursor_resume_exactly() {
        let p = plan(301, 4, 8);
        let mut cur = p.bucket_cursor();
        let run: Vec<_> = (0..120).map(|_| p.next_bucket_batch(&mut cur)).collect();
        for k in [1u64, 5, 37, 119] {
            for threads in [1usize, 3] {
                let mut c = p.bucket_cursor_at(k, threads);
                assert_eq!(c.step, k);
                let rest: Vec<_> = (k..120).map(|_| p.next_bucket_batch(&mut c)).collect();
                assert_eq!(
                    rest,
                    run[k as usize..],
                    "replay to {k} on {threads} threads"
                );
            }
        }
        // Save mid-run, restore into a fresh plan, continue.
        let mut c = p.bucket_cursor();
        for _ in 0..50 {
            p.next_bucket_batch(&mut c);
        }
        let bytes = c.to_bytes();
        let fresh = plan(301, 4, 8);
        let mut r = fresh.resume_cursor(&bytes).unwrap();
        assert_eq!(r, c);
        let rest: Vec<_> = (50..120).map(|_| fresh.next_bucket_batch(&mut r)).collect();
        assert_eq!(rest, run[50..]);
        // Another plan's cursor is refused; garbage too.
        assert!(plan(302, 4, 8).resume_cursor(&bytes).is_err());
        assert!(fresh.resume_cursor(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn a_cursor_is_refused_under_another_bucket_mapping() {
        let p = plan(301, 4, 8);
        let mut c = p.bucket_cursor();
        for _ in 0..30 {
            p.next_bucket_batch(&mut c);
        }
        let bytes = c.to_bytes();
        // The same sizes, seed and shuffle, two units' buckets swapped.
        let mut buckets: Vec<u32> = (0..301).map(|u| p.units().bucket(u)).collect();
        let other = (1..301).find(|&u| buckets[u] != buckets[0]).unwrap();
        buckets.swap(0, other);
        let swapped = Plan::new(
            BySample::new(PerSample(301), buckets),
            Repeats::once(301),
            p.config().clone(),
        );
        let err = swapped.resume_cursor(&bytes).unwrap_err();
        assert!(err.contains("buckets"), "{err}");
        assert!(plan(301, 4, 8).resume_cursor(&bytes).is_ok());
    }

    #[test]
    fn ranks_slice_the_global_batch() {
        let p = plan(200, 3, 12);
        let mut cur = p.bucket_cursor();
        for _ in 0..20 {
            let b = p.next_bucket_batch(&mut cur);
            let all: Vec<_> = b.positions.iter().map(|&x| p.item(x)).collect();
            for dp in [1u64, 2, 3, 4, 6, 12] {
                let joined: Vec<_> = (0..dp).flat_map(|r| p.rank_items(&b, dp, r)).collect();
                assert_eq!(joined, all, "dp {dp}");
            }
        }
    }
}
