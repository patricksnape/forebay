//! Row source for per-sample user code (Pipeline.python): the planner's rows per step (classic or
//! window plans, weights, rules, ranks, resume) and the rows' blob bytes, read with forebay's IO
//! (coalesced ranged reads; a window plan's step reads come from its resident window). Decoding and
//! transforms are the caller's (Python threads); every use carries its draw key.
use std::path::PathBuf;
use std::sync::Arc;

use forebay_core::Buf;
use forebay_core::arena::Arena;
use forebay_io::{Config as IoConfig, Read, Scheduler};
use forebay_plan::{Config as PlanConfig, PerSample, Plan, Repeats, Sampler, Shuffle, WindowPlan};

use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct RowConfig {
    /// What items' random draws are keyed on (forebay_plan::Draws): which uses of a row look the same.
    pub draws: forebay_plan::Draws,
    /// Dataset with a forebay manifest (local, s3://).
    pub uri: String,
    pub manifest: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub region: String,
    /// Blob columns read for each row.
    pub columns: Vec<String>,
    /// Whether the rows' blobs are read. False: the plan alone (`Pipeline.fields` alone), with no read arena,
    /// window reads or disk cache; a window plan still sizes its windows by `columns`' bytes.
    pub read_blobs: bool,
    pub batch: usize,
    pub seed: u64,
    pub rank: crate::Rank,
    pub shuffle: Shuffle,
    pub weights: Option<Vec<f64>>,
    /// The mixture's groups blended by share, placing the weights' uses ([`forebay_plan::GroupSpec`]).
    pub mixture: Option<forebay_plan::GroupSpec>,
    /// An epoch's last step when the epoch is not a multiple of the global batch.
    pub last: forebay_plan::Last,
    /// Each epoch's units, explicitly (replaces the shuffle and the weights).
    pub order: Option<forebay_plan::Order>,
    pub plan_window: Option<crate::window_io::WindowSpec>,
    pub io_limit: usize,
    /// Heap bytes for reads in flight.
    pub arena_bytes: usize,
    /// Runtime IO knobs (machine-dependent; see crate::tuning).
    pub tuning: crate::Tuning,
}

impl RowConfig {
    pub fn new(uri: impl Into<String>, batch: usize, columns: Vec<String>) -> Self {
        RowConfig {
            draws: Default::default(),
            uri: uri.into(),
            manifest: None,
            endpoint: None,
            region: "us-east-1".into(),
            columns,
            read_blobs: true,
            batch,
            seed: 0,
            rank: crate::Rank::default(),
            shuffle: Shuffle::GLOBAL,
            weights: None,
            mixture: None,
            last: forebay_plan::Last::Wrap,
            order: None,
            plan_window: None,
            io_limit: 32,
            arena_bytes: 512 << 20,
            tuning: Default::default(),
        }
    }
}

/// One use of a row in a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowUse {
    pub row: u64,
    pub position: u64,
    pub epoch: u32,
    pub copy: u32,
    /// The use's draw key (forebay_plan::draw_key): what a batch carries as `draw` for it, the same
    /// for any thread count, rank layout or resume.
    pub draw: u64,
}

/// (object, offset, len) per column, per row.
/// Rows sampled to estimate whole-dataset statistics (mean item size, label runs) without a pass over every row:
/// 64 evenly spaced runs of 1,024 consecutive rows, or every row when there are fewer than 65,536. Runs, not single
/// rows spread over the dataset, so the sample touches a few pages of the memory-mapped manifest, not nearly all.
pub fn sample_rows(n: u64) -> impl Iterator<Item = u64> {
    const RUNS: u64 = 64;
    const RUN: u64 = 1024;
    let (runs, stride, run) = if n <= RUNS * RUN {
        (1, n, n)
    } else {
        (RUNS, n / RUNS, RUN)
    };
    (0..runs).flat_map(move |i| i * stride..(i * stride + run).min(n))
}

/// Open the manifest in `dir` for a lane: the index parts of the rows it samples at open ([`sample_rows`]) are
/// loaded in parallel, and a remote manifest fetches its other parts in the background
/// ([`forebay_manifest::Manifest::prefetch_rest`]), so the first steps rarely wait for a part.
pub fn open_manifest(dir: &std::path::Path) -> Result<forebay_manifest::Manifest> {
    let m = forebay_manifest::Manifest::open(dir).map_err(|e| match e {
        // (its message names the directory and what to do)
        forebay_manifest::ManifestError::Missing(_) => Error::Other(e.to_string()),
        e => Error::Other(format!("manifest {}: {e}", dir.display())),
    })?;
    m.prefetch(sample_rows(m.len()))
        .map_err(|e| Error::Other(format!("manifest {}: {e}", dir.display())))?;
    m.prefetch_rest();
    Ok(m)
}

/// The objects and each row's locations of the blob columns `names` (the tensor and token lanes).
pub fn manifest_locs(
    dir: &std::path::Path,
    names: &[String],
    uri: &str,
) -> Result<(Vec<Arc<str>>, Locs)> {
    let m = open_manifest(dir)?;
    let cols: Vec<usize> = names
        .iter()
        .map(|n| {
            m.blob(n)
                .ok_or_else(|| Error::Other(format!("manifest has no blob column `{n}`")))
        })
        .collect::<Result<_>>()?;
    let objects: Vec<Arc<str>> = m.objects_at(uri);
    Ok((objects, Locs::of(Arc::new(m), cols)))
}

/// Each row's locations of a lane's blob columns, `(object index, offset, length)` per column: read from the
/// manifest when a row is planned or read (its arrays are memory-mapped, shared by every process on the machine), or
/// held (tests).
pub enum Locs {
    #[allow(dead_code)] // (built by tests)
    Owned(Vec<Vec<(u32, u64, u32)>>),
    Manifest {
        m: Arc<forebay_manifest::Manifest>,
        cols: Vec<usize>,
    },
}

impl Locs {
    pub fn len(&self) -> usize {
        match self {
            Locs::Owned(v) => v.len(),
            Locs::Manifest { m, .. } => m.len() as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Row `r`'s locations, one per column, or `None` past the last row.
    pub fn get(&self, r: usize) -> Option<Vec<(u32, u64, u32)>> {
        match self {
            Locs::Owned(v) => v.get(r).cloned(),
            Locs::Manifest { m, cols } => (r < m.len() as usize).then(|| {
                cols.iter()
                    .map(|&c| m.location_index(r as u64, c))
                    .collect()
            }),
        }
    }

    /// Row `r`'s locations (`r` must be a row).
    pub fn row(&self, r: u64) -> Vec<(u32, u64, u32)> {
        self.get(r as usize)
            .unwrap_or_else(|| panic!("row {r} out of range"))
    }

    /// Row `r`'s location of its `k`-th column (`r` must be a row).
    pub fn at(&self, r: u64, k: usize) -> (u32, u64, u32) {
        match self {
            Locs::Owned(v) => v[r as usize][k],
            Locs::Manifest { m, cols } => m.location_index(r, cols[k]),
        }
    }

    /// The mean length of column `k`'s values, from a sample of rows ([`sample_rows`]).
    pub fn mean_len(&self, k: usize) -> f64 {
        let (sum, count) = sample_rows(self.len() as u64).fold((0u64, 0u64), |(s, c), r| {
            (s + self.at(r, k).2 as u64, c + 1)
        });
        sum as f64 / count.max(1) as f64
    }

    /// Locations of the manifest's blob columns `cols`, read per row.
    pub fn of(m: Arc<forebay_manifest::Manifest>, cols: Vec<usize>) -> Self {
        Locs::Manifest { m, cols }
    }
}

pub struct RowSource {
    cfg: RowConfig,
    rt: tokio::runtime::Runtime,
    sched: Scheduler,
    objects: Arc<Vec<Arc<str>>>,
    locs: Arc<Locs>,
    names: Vec<String>,
    plan: Arc<Plan<PerSample>>,
    /// A window plan, and its reads (none when the blobs are not read).
    window: Option<(Arc<WindowPlan>, Option<Arc<crate::window_io::RangeCache>>)>,
    disk: Option<crate::plan_cache::LaneCache>,
    /// Each step's uses (the plan, or the window plan's batches).
    groups: crate::group::RowGroups,
    /// The blob columns' kinds the manifest records.
    kinds: std::collections::BTreeMap<String, forebay_source::decoder::Kind>,
}

fn repeats_of(cfg: &RowConfig, n: u64) -> Result<Repeats> {
    match &cfg.weights {
        Some(w) if w.len() as u64 == n => Ok(Repeats::weighted(w)),
        Some(w) => Err(Error::Other(format!(
            "weights: {} values for {n} rows",
            w.len()
        ))),
        None => Ok(Repeats::once(n)),
    }
}

/// What a row source holds while it runs (see crate::footprint).
pub fn footprint(cfg: &RowConfig) -> Vec<crate::footprint::Use> {
    use crate::footprint::{Place, Use};
    if !cfg.read_blobs {
        return vec![];
    }
    let mut v = vec![Use::new(
        "read arena",
        Place::Host,
        cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes) as u64,
        true,
        "io.read_arena_mb",
    )];
    if let Some(w) = &cfg.plan_window {
        v.push(Use::new(
            "window arena",
            Place::Host,
            window_arena(w) as u64,
            true,
            "Window(pool_mb=, block_mb=)",
        ));
    }
    v
}

/// The window reader's arena.
fn window_arena(w: &crate::window_io::WindowSpec) -> usize {
    crate::window_io::arena_bytes(w, 256 << 20)
}

impl RowSource {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position) (see
    /// crate::row_positions). None: this lane makes its batches its own way (window plans).
    pub fn row_positions(&self, row: u64, epochs: &[u32]) -> Option<Vec<(u32, u64)>> {
        if self.window.is_some() {
            return None;
        }
        crate::row_positions(&self.plan, row, epochs)
    }

    /// What the source holds while it runs (see crate::footprint).
    pub fn footprint(&self) -> Vec<crate::footprint::Use> {
        footprint(&self.cfg)
    }

    pub fn new(cfg: RowConfig) -> Result<Self> {
        let rt = cfg.tuning.runtime(4)?;
        let ds = crate::dataset::Dataset::open(
            &cfg.uri,
            cfg.endpoint.as_deref(),
            &cfg.region,
            cfg.manifest.as_ref(),
            &rt,
        )?;
        let m = crate::rows::open_manifest(&ds.manifest)?;
        let names: Vec<String> = if cfg.columns.is_empty() {
            // Every blob column of the manifest.
            m.meta.blob_columns.clone()
        } else {
            cfg.columns.clone()
        };
        let cols: Vec<usize> = names
            .iter()
            .map(|c| {
                m.blob(c)
                    .ok_or_else(|| Error::Other(format!("manifest has no blob column `{c}`")))
            })
            .collect::<Result<_>>()?;
        let objects: Vec<Arc<str>> = m.objects_at(&cfg.uri);
        let kinds = m.meta.kinds.clone();
        let locs = Locs::of(Arc::new(m), cols);
        let n = locs.len() as u64;
        if n == 0 {
            return Err(Error::Other(format!("no rows in {}", cfg.uri)));
        }
        let io_cfg = cfg.tuning.io(IoConfig {
            hedge: None,
            initial_limit: cfg.io_limit,
            max_limit: 1024,
            ..Default::default()
        });
        // (a source that reads no blob holds the smallest arena)
        let arena = if cfg.read_blobs {
            cfg.tuning.read_arena.unwrap_or(cfg.arena_bytes)
        } else {
            0
        };
        let sched = Scheduler::new(ds.transport.clone(), Arena::heap(arena), io_cfg.clone());
        let plan = Arc::new(
            Plan::new(
                PerSample(n),
                repeats_of(&cfg, n)?,
                PlanConfig {
                    seed: cfg.seed,
                    global_batch: cfg.batch as u64 * cfg.rank.size,
                    shuffle: cfg.shuffle,
                    sampler: Sampler::Whole,
                    aug_epoch_offset: 0,
                    draws: cfg.draws,
                },
            )
            .with_last(cfg.last)
            .with_order(cfg.order.clone())
            .with_groups(cfg.mixture.clone()),
        );
        let (objects, locs) = (Arc::new(objects), Arc::new(locs));
        let window = match &cfg.plan_window {
            None => None,
            Some(spec) => {
                // (window plans size their windows by every row's bytes: one pass over the rows)
                let lens: Vec<u64> = (0..n)
                    .map(|r| locs.row(r).iter().map(|l| l.2 as u64).sum())
                    .collect();
                let wp = Arc::new(
                    crate::window_io::build_plan(
                        cfg.seed,
                        cfg.batch as u64 * cfg.rank.size,
                        spec,
                        &lens,
                        repeats_of(&cfg, n)?,
                        || Arc::new(vec![0; n as usize]),
                    )?
                    .with_last(cfg.last),
                );
                if !cfg.read_blobs {
                    Some((wp, None))
                } else {
                    let (l2, o2) = (locs.clone(), objects.clone());
                    let reads: crate::window_io::UnitReads = Arc::new(move |u| {
                        l2.row(u)
                            .iter()
                            .map(|&(o, off, len)| {
                                Read::new(o2[o as usize].clone(), off..off + len as u64)
                            })
                            .collect()
                    });
                    let wsched = Scheduler::new(
                        ds.transport.clone(),
                        Arena::heap(window_arena(spec)),
                        io_cfg,
                    );
                    let disk = crate::plan_cache::for_dataset(
                        &cfg.tuning,
                        &ds,
                        wsched.arena().clone(),
                        rt.handle(),
                    );
                    let rc = crate::window_io::RangeCache::new(wsched, wp.clone(), reads, disk);
                    sched.set_cache(rc.clone());
                    Some((wp, Some(rc)))
                }
            }
        };
        // A remote dataset's disk cache (not with window plans), evicted by this plan's next uses
        // (steps; `step` advances it).
        let disk = (window.is_none() && cfg.read_blobs)
            .then(|| {
                crate::plan_cache::for_dataset(&cfg.tuning, &ds, sched.arena().clone(), rt.handle())
            })
            .flatten();
        if let Some(dc) = &disk {
            let (p, lc, ob, rank, local) = (
                plan.clone(),
                locs.clone(),
                objects.clone(),
                cfg.rank,
                cfg.batch as u64,
            );
            let at: crate::plan_cache::ReadsAt = Arc::new(move |s| {
                (0..local)
                    .flat_map(|i| {
                        let row = p.item(rank.position(local, s * local + i)).unit;
                        lc.row(row)
                            .iter()
                            .map(|&(o, off, len)| {
                                Read::new(ob[o as usize].clone(), off..off + len as u64)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect()
            });
            let steps = plan.epoch_len(0) / (local * cfg.rank.size).max(1);
            // (fetched ahead from two steps past the one read)
            let plan = crate::plan_cache::PlanNextUse::new(at, steps);
            crate::plan_cache::attach(&sched, dc, plan, 2, steps);
        }
        let groups = crate::group::RowGroups::new(
            plan.clone(),
            window.as_ref().map(|(w, _)| w.clone()),
            cfg.batch as u64,
            cfg.rank,
            cfg.seed,
            cfg.draws,
        );
        Ok(RowSource {
            groups,
            cfg,
            rt,
            sched,
            objects,
            locs,
            names,
            plan,
            window,
            disk,
            kinds,
        })
    }

    /// The kind the manifest records for blob column `column` (with its `set_kinds` corrections), if any.
    pub fn kind(&self, column: &str) -> Option<&forebay_source::decoder::Kind> {
        self.kinds.get(column)
    }

    /// Rows in the dataset.
    pub fn len(&self) -> u64 {
        self.locs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.locs.is_empty()
    }

    /// The blob columns read, in order.
    pub fn columns(&self) -> &[String] {
        &self.names
    }

    pub fn epoch_first_step(&self, e: u32) -> u64 {
        crate::epoch_first_step(
            self.window.as_ref().map(|(w, _)| &**w),
            |e| self.plan.epoch_first_step(e),
            e,
        )
    }

    /// The samples epoch `e` delivers over every rank (see [`crate::epoch_samples`]).
    pub fn epoch_samples(&self, e: u32) -> u64 {
        crate::epoch_samples(
            self.window.as_ref().map(|(w, _)| &**w),
            |e| self.plan.epoch_samples(e),
            e,
        )
    }

    /// This rank's real items in step `s` (see crate::valid_items).
    pub fn valid(&self, s: u64) -> u64 {
        crate::valid_items(
            self.window.as_ref().map(|(w, _)| &**w),
            |s, d, r| self.plan.valid(s, d, r),
            self.cfg.rank,
            s,
        )
    }

    /// The epoch of each stream position (see crate::epochs_of).
    pub fn epochs_of(&self, positions: &[u64]) -> Vec<u32> {
        let plan = &self.plan;
        crate::epochs_of(
            self.window.as_ref().map(|(w, _)| &**w),
            |p| plan.epoch_of(p),
            self.cfg.batch as u64 * self.cfg.rank.size,
            positions,
        )
    }

    /// This rank's uses of step `s`.
    pub fn step(&self, s: u64) -> Vec<RowUse> {
        self.reading(s);
        self.groups.group(s).selection.uses
    }

    /// Step `s` is about to be read: a remote dataset's disk cache keeps what the plan uses after it.
    pub fn reading(&self, s: u64) {
        // (past the planned step: a read's next use is one after it)
        if let Some(dc) = &self.disk {
            dc.advance(s + 1);
        }
    }

    /// The plan's groups of this rank, by step: what a feed of this source walks
    /// ([`crate::group::PlanFeed`]).
    pub fn groups(&self) -> &crate::group::RowGroups {
        &self.groups
    }

    /// This rank's group of step `s`, for previews: unlike `step`, it leaves the disk cache as it is.
    pub fn group(&self, s: u64) -> forebay_source::Group<crate::group::RowSelection> {
        self.groups.group(s)
    }

    /// Bytes of `columns` (indices into columns(); None: all) of `rows` (blocking; one coalesced
    /// read_many). On a window plan, `window` = (epoch, window) is made resident first.
    /// Read byte ranges of objects of the dataset's store with the source's IO (coalesced, `io_limit` in flight), for
    /// a lane whose reads are not its rows' blobs (the chunks of a chunked array).
    pub fn read_ranges(&self, reqs: Vec<Read>) -> Vec<std::result::Result<Buf, forebay_io::Error>> {
        let sched = self.sched.clone();
        self.rt.block_on(async move { sched.read_many(reqs).await })
    }

    pub fn read(
        &self,
        rows: &[u64],
        columns: Option<&[usize]>,
        window: Option<(u32, u32)>,
    ) -> Result<Vec<Vec<std::result::Result<Buf, forebay_io::Error>>>> {
        let _span = forebay_core::trace::span(c"rows.read");
        if !self.cfg.read_blobs {
            return Err(Error::Other(
                "this row source reads no blob (read_blobs: false)".into(),
            ));
        }
        let all: Vec<usize> = (0..self.names.len()).collect();
        let cols = columns.unwrap_or(&all);
        let mut reqs = Vec::with_capacity(rows.len() * cols.len());
        for &r in rows {
            let l = self
                .locs
                .get(r as usize)
                .ok_or_else(|| Error::Other(format!("row {r} out of range")))?;
            for &c in cols {
                let (o, off, len) = *l
                    .get(c)
                    .ok_or_else(|| Error::Other(format!("column {c} out of range")))?;
                reqs.push(Read::new(
                    self.objects[o as usize].clone(),
                    off..off + len as u64,
                ));
            }
        }
        let (sched, rc) = (
            self.sched.clone(),
            self.window.as_ref().and_then(|w| w.1.clone()),
        );
        let got = self.rt.block_on(async move {
            if let (Some(rc), Some((e, w))) = (rc, window) {
                rc.wait(e, w).await;
            }
            sched.read_many(reqs).await
        });
        let mut it = got.into_iter();
        Ok(rows
            .iter()
            .map(|_| it.by_ref().take(cols.len()).collect::<Vec<_>>())
            .collect())
    }

    /// The step's window (window plans), for read().
    pub fn step_window(&self, s: u64) -> Option<(u32, u32)> {
        self.window.as_ref().map(|(wp, _)| {
            let b = wp.rank_batch(s, self.cfg.rank.size, self.cfg.rank.rank);
            (b.epoch, b.window)
        })
    }

    /// Bytes per row of the read columns (for plan views).
    pub fn row_bytes(&self, row: u64) -> u64 {
        self.locs.row(row).iter().map(|l| l.2 as u64).sum()
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    pub fn window_scheduler(&self) -> Option<&Scheduler> {
        self.window
            .as_ref()
            .and_then(|(_, rc)| rc.as_ref())
            .map(|rc| rc.scheduler())
    }
}

#[cfg(test)]
mod sample_tests {
    use super::sample_rows;

    #[test]
    fn samples_every_row_of_a_small_dataset_and_runs_of_a_large_one() {
        assert_eq!(
            sample_rows(10).collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
        assert_eq!(sample_rows(0).count(), 0);
        let big: Vec<u64> = sample_rows(100_000_000).collect();
        assert_eq!(big.len(), 64 * 1024);
        assert!(big.iter().all(|&r| r < 100_000_000));
        // (64 runs of consecutive rows, spread over the whole range)
        let starts: Vec<u64> = big.chunks(1024).map(|c| c[0]).collect();
        assert!(
            big.chunks(1024)
                .all(|c| c.windows(2).all(|w| w[1] == w[0] + 1))
        );
        assert_eq!(starts[0], 0);
        assert!(starts[63] > 98_000_000);
    }
}
