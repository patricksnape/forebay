//! Windows over a chunked array (a Zarr v3 store indexed by `forebay.index.zarr`): each sample is a window of fixed
//! size at an origin its dataset row gives, cut from the decoded chunks it overlaps.
//!
//! The row source ([`forebay_runtime::rows::RowSource`]) plans the steps, as for every rows-family lane. For each step the
//! lane's IO thread takes the step's windows, maps them to the chunks they overlap, and reads each chunk of the step
//! once however many of its windows overlap it (one ranged read per chunk, coalesced by the IO scheduler). A host
//! pool of decoded chunks ([`forebay_runtime::decoded_pool::HostPlacement`], next-use eviction over the plan's steps ahead)
//! keeps chunks for later steps: a chunk in the pool is neither read nor decoded again. Pool placement runs on the
//! IO thread in step order, so the pool's hits are a function of the plan and the pool's size; the windows never
//! depend on the pool. Decode threads decode the step's chunks (Zstandard or Blosc, then the byte order) and cut
//! each window from them. A window whose chunk cannot be read or decoded fails its example, which is replaced whole
//! ([`forebay_source::example`]). A chunk the store does not hold is the array's fill value.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use forebay_io::Read;

use crate::{Error, Result};
use forebay_runtime::decode::ValuePool;
use forebay_runtime::decoded_pool::{HostPlacement, HostUse, StepUses};
use forebay_runtime::rows::{RowConfig, RowSource, RowUse};
use forebay_source::decoder::{Buffers, DType, Values};

/// A bytes-to-bytes codec of the array, as written (decoding runs them in reverse).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Zstd,
    Blosc,
}

/// How chunk coordinates name a chunk's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEncoding {
    /// `c/0/1/2` (Zarr v3's default; `.` or `/` between coordinates).
    Default(char),
    /// `0.1.2` (the v2 encoding).
    V2(char),
}

/// A chunked array: its grid, element layout, codecs and where each chunk is.
#[derive(Debug, Clone)]
pub struct ArraySpec {
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    /// Bytes per element.
    pub item: usize,
    /// Elements stored big-endian (swapped to little-endian when decoded).
    pub big_endian: bool,
    pub codecs: Vec<Codec>,
    /// One element of the fill value, little-endian.
    pub fill: Vec<u8>,
    /// The array's directory in the store (an object name prefix: chunk keys follow it after a `/`).
    pub root: String,
    pub keys: KeyEncoding,
    /// Each chunk's stored bytes, in C order over the chunk grid (`None`: the store has no such chunk).
    pub lens: Vec<Option<u64>>,
}

impl ArraySpec {
    fn grid(&self) -> Vec<u64> {
        self.shape
            .iter()
            .zip(&self.chunks)
            .map(|(&s, &c)| s.div_ceil(c))
            .collect()
    }

    /// The decoded bytes of one chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunks.iter().product::<u64>() * self.item as u64
    }

    fn key(&self, coords: &[u64]) -> String {
        let join = |sep: char| {
            coords
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(&sep.to_string())
        };
        match self.keys {
            KeyEncoding::Default(_) if coords.is_empty() => format!("{}/c", self.root),
            KeyEncoding::Default(sep) => format!("{}/c{sep}{}", self.root, join(sep)),
            KeyEncoding::V2(_) if coords.is_empty() => format!("{}/0", self.root),
            KeyEncoding::V2(sep) => format!("{}/{}", self.root, join(sep)),
        }
    }

    /// A chunk's decoded elements (little-endian) from its stored bytes.
    pub fn decode(&self, stored: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let want = self.chunk_bytes() as usize;
        let mut b = stored.to_vec();
        for c in self.codecs.iter().rev() {
            b = match c {
                Codec::Zstd => {
                    zstd::bulk::decompress(&b, want).map_err(|e| format!("zstd: {e}"))?
                }
                Codec::Blosc => forebay_codec::blosc::decompress(&b)?,
            };
        }
        if b.len() != want {
            return Err(format!(
                "a chunk decodes to {} bytes, expected {want}",
                b.len()
            ));
        }
        if self.big_endian && self.item > 1 {
            for e in b.chunks_exact_mut(self.item) {
                e.reverse();
            }
        }
        Ok(b)
    }
}

/// The windows: each row's origin, from the row number (C order over the origins), and the window's size.
#[derive(Debug, Clone)]
pub struct WindowSpec {
    pub size: Vec<u64>,
    pub start: Vec<u64>,
    pub stride: Vec<u64>,
    /// Origins along each dimension.
    pub counts: Vec<u64>,
}

impl WindowSpec {
    pub fn origin(&self, row: u64) -> Vec<u64> {
        let mut r = row;
        let mut o = vec![0; self.counts.len()];
        for d in (0..self.counts.len()).rev() {
            o[d] = self.start[d] + (r % self.counts[d]) * self.stride[d];
            r /= self.counts[d];
        }
        o
    }

    pub fn len(&self) -> u64 {
        self.counts.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Elements per window.
    pub fn elements(&self) -> u64 {
        self.size.iter().product()
    }
}

/// The chunks (C-order indices) a window at `origin` overlaps.
fn chunks_of(a: &ArraySpec, w: &WindowSpec, origin: &[u64], out: &mut Vec<u64>) {
    let grid = a.grid();
    let lo: Vec<u64> = origin.iter().zip(&a.chunks).map(|(o, c)| o / c).collect();
    let hi: Vec<u64> = origin
        .iter()
        .zip(&w.size)
        .zip(&a.chunks)
        .map(|((o, s), c)| (o + s - 1) / c)
        .collect();
    let mut at = lo.clone();
    loop {
        out.push(at.iter().zip(&grid).fold(0, |i, (&c, &g)| i * g + c));
        let mut d = at.len();
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            if at[d] < hi[d] {
                at[d] += 1;
                break;
            }
            at[d] = lo[d];
        }
    }
}

/// Copy the part of chunk `idx` (decoded `data`, or the fill value when `None`) that the window at `origin`
/// overlaps into the window's buffer `out` (C order).
fn cut(
    a: &ArraySpec,
    w: &WindowSpec,
    origin: &[u64],
    idx: u64,
    data: Option<&[u8]>,
    out: &mut [u8],
) {
    let n = a.shape.len();
    let grid = a.grid();
    let mut coords = vec![0u64; n];
    let mut r = idx;
    for d in (0..n).rev() {
        coords[d] = r % grid[d];
        r /= grid[d];
    }
    let c0: Vec<u64> = coords.iter().zip(&a.chunks).map(|(c, s)| c * s).collect();
    let lo: Vec<u64> = (0..n).map(|d| origin[d].max(c0[d])).collect();
    let hi: Vec<u64> = (0..n)
        .map(|d| (origin[d] + w.size[d]).min(c0[d] + a.chunks[d]))
        .collect();
    let item = a.item;
    // (C-order element strides of the chunk and of the window)
    let mut cs = vec![1u64; n];
    let mut ws = vec![1u64; n];
    for d in (0..n.saturating_sub(1)).rev() {
        cs[d] = cs[d + 1] * a.chunks[d + 1];
        ws[d] = ws[d + 1] * w.size[d + 1];
    }
    if n == 0 {
        match data {
            Some(b) => out[..item].copy_from_slice(&b[..item]),
            None => out[..item].copy_from_slice(&a.fill),
        }
        return;
    }
    let run = (hi[n - 1] - lo[n - 1]) as usize * item;
    let mut at = lo.clone();
    loop {
        let src: u64 = (0..n).map(|d| (at[d] - c0[d]) * cs[d]).sum();
        let dst: u64 = (0..n).map(|d| (at[d] - origin[d]) * ws[d]).sum();
        let dst = &mut out[dst as usize * item..dst as usize * item + run];
        match data {
            Some(b) => dst.copy_from_slice(&b[src as usize * item..src as usize * item + run]),
            None => {
                for e in dst.chunks_exact_mut(item) {
                    e.copy_from_slice(&a.fill);
                }
            }
        }
        // (next run: odometer over every dimension but the last)
        let mut d = n - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            at[d] += 1;
            if at[d] < hi[d] {
                break;
            }
            at[d] = lo[d];
        }
    }
}

/// The lane's counters: what was read and decoded against what the windows needed.
#[derive(Debug, Default)]
pub struct Counters {
    /// Windows delivered (real examples) and their bytes.
    pub windows: AtomicU64,
    pub window_bytes: AtomicU64,
    /// Chunks the windows overlap, counted per window (what reading each window alone would read).
    pub window_chunks: AtomicU64,
    /// Distinct chunks per step, summed over steps (what reading each step's chunks once reads).
    pub step_chunks: AtomicU64,
    /// Chunks read from the store, and their stored bytes.
    pub chunk_reads: AtomicU64,
    pub read_bytes: AtomicU64,
    /// Chunks decoded.
    pub decoded: AtomicU64,
    /// Chunks taken from the decoded pool (no read, no decode).
    pub pool_hits: AtomicU64,
    /// Chunks the store does not hold (the fill value).
    pub missing: AtomicU64,
}

impl Counters {
    pub fn snapshot(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("windows", self.windows.load(Relaxed)),
            ("window_bytes", self.window_bytes.load(Relaxed)),
            ("window_chunks", self.window_chunks.load(Relaxed)),
            ("step_chunks", self.step_chunks.load(Relaxed)),
            ("chunk_reads", self.chunk_reads.load(Relaxed)),
            ("read_bytes", self.read_bytes.load(Relaxed)),
            ("chunks_decoded", self.decoded.load(Relaxed)),
            ("pool_hits", self.pool_hits.load(Relaxed)),
            ("chunks_missing", self.missing.load(Relaxed)),
        ]
    }
}

/// What a window lane runs.
pub struct ZarrConfig {
    /// The plan: rows are windows (no blob column is read).
    pub rows: RowConfig,
    pub array: ArraySpec,
    pub window: WindowSpec,
    pub start_step: u64,
    /// Decode threads.
    pub threads: usize,
    /// Steps delivered ahead of the consumer.
    pub lookahead: usize,
    /// Steps read ahead of decoding.
    pub steps_in_flight: usize,
    /// The decoded pool's bytes (0: off).
    pub pool_bytes: u64,
    pub failures: forebay_source::example::Policy,
    /// A lane on a GPU: the windows are cut into its pinned staging and uploaded by the cutting thread, ahead of the
    /// consumer ([`WindowStep::device`]); the staging is sized from the steps held when its cap is not given. None:
    /// host windows.
    pub gpu: Option<forebay_runtime::device::LaneGpu>,
}

/// One delivered step.
pub struct WindowStep {
    pub step: u64,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub epochs: Vec<u32>,
    pub draws: Vec<u64>,
    pub failures: usize,
    /// The windows, `(B, *size)` elements, little-endian bytes (empty once uploaded).
    pub data: Values,
    /// A GPU lane's windows: the bytes on its stream, ready with their event.
    pub device: Option<forebay_runtime::device::DeviceTensor>,
}

/// How a step gets one of its chunks.
enum Source {
    /// Read (if stored) and decode; `Some`: put the result in the pool.
    Load(Option<forebay_runtime::decoded_pool::Filler<Vec<u8>>>),
    /// From the pool (waits for its fill).
    Hit(Arc<forebay_runtime::decoded_pool::HostCell<Vec<u8>>>),
}

/// A chunk of a step: its index, how the step gets it, and its stored bytes when read.
type Placed = (
    u64,
    Source,
    Option<std::result::Result<forebay_core::Buf, String>>,
);

/// A step read: its uses, each use's chunks (indices into `chunks`), the chunks and their stored bytes.
struct ReadStep {
    step: u64,
    /// The step's IO, counted when it is delivered: window chunks, step chunks, chunk reads, read bytes, pool hits.
    tally: [u64; 5],
    uses: Vec<RowUse>,
    per_use: Vec<Vec<usize>>,
    chunks: Vec<Placed>,
}

struct Shared {
    src: RowSource,
    array: ArraySpec,
    window: WindowSpec,
    counters: Counters,
}

impl Shared {
    /// A step's real uses, and the chunks each overlaps.
    fn step_chunks(&self, s: u64) -> (Vec<RowUse>, Vec<Vec<u64>>) {
        let mut uses = self.src.step(s);
        uses.truncate(self.src.valid(s) as usize);
        let per = uses
            .iter()
            .map(|u| {
                let mut v = Vec::new();
                chunks_of(
                    &self.array,
                    &self.window,
                    &self.window.origin(u.row),
                    &mut v,
                );
                v
            })
            .collect();
        (uses, per)
    }

    /// A step's distinct chunks, in ascending order.
    fn distinct(per: &[Vec<u64>]) -> Vec<u64> {
        let mut all: Vec<u64> = per.iter().flatten().copied().collect();
        all.sort_unstable();
        all.dedup();
        all
    }
}

/// A lane of windows: steps planned, read and cut ahead on its own threads, delivered in order.
pub struct ZarrLane {
    shared: Arc<Shared>,
    rx: Mutex<Receiver<Result<WindowStep>>>,
}

impl ZarrLane {
    pub fn new(cfg: ZarrConfig) -> Result<Self> {
        let n = cfg.array.shape.len();
        if cfg.array.chunks.len() != n
            || [
                &cfg.window.size,
                &cfg.window.start,
                &cfg.window.stride,
                &cfg.window.counts,
            ]
            .iter()
            .any(|v| v.len() != n)
        {
            return Err(Error::Other(
                "zarr: the window and the array have different dimensions".into(),
            ));
        }
        if cfg.array.fill.len() != cfg.array.item {
            return Err(Error::Other(
                "zarr: the fill value is not one element".into(),
            ));
        }
        let grid: u64 = cfg.array.grid().iter().product();
        if cfg.array.lens.len() as u64 != grid {
            return Err(Error::Other(format!(
                "zarr: {} chunk sizes for a grid of {grid} chunks",
                cfg.array.lens.len()
            )));
        }
        for d in 0..n {
            let last = cfg.window.start[d]
                + cfg.window.counts[d].saturating_sub(1) * cfg.window.stride[d]
                + cfg.window.size[d];
            if cfg.window.size[d] == 0 || last > cfg.array.shape[d] {
                return Err(Error::Other(format!(
                    "zarr: windows along dimension {d} end at {last}, past the array's {}",
                    cfg.array.shape[d]
                )));
            }
        }
        let src = RowSource::new(cfg.rows)?;
        if src.len() != cfg.window.len() {
            return Err(Error::Other(format!(
                "zarr: the dataset has {} rows, the windows are {}",
                src.len(),
                cfg.window.len()
            )));
        }
        let shared = Arc::new(Shared {
            src,
            array: cfg.array,
            window: cfg.window,
            counters: Counters::default(),
        });
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads.max(1))
            .thread_name(|i| format!("forebay-zarr-{i}"))
            .build()
            .map_err(|e| Error::Other(format!("zarr threads: {e}")))?;
        let (rtx, rrx) = sync_channel::<Result<ReadStep>>(cfg.steps_in_flight.max(1));
        let (tx, rx) = sync_channel::<Result<WindowStep>>(cfg.lookahead.max(1));
        let io = shared.clone();
        let (start, pool_bytes) = (cfg.start_step, cfg.pool_bytes);
        std::thread::Builder::new()
            .name("forebay-zarr-io".into())
            .spawn(move || read_steps(&io, start, pool_bytes, &rtx))?;
        let dec = shared.clone();
        let policy = cfg.failures;
        // (on a GPU, host windows past the staging's cap come back once uploaded, for later steps)
        // (what a GPU lane's staging is sized to hold: the steps cut ahead, read and held)
        let held = cfg.lookahead.max(1) + cfg.steps_in_flight.max(1) + 2;
        let values = match &cfg.gpu {
            Some(g) => ValuePool::pinned(held, g.staging.clone()),
            None => ValuePool::new(0),
        };
        let gpu = cfg.gpu;
        std::thread::Builder::new()
            .name("forebay-zarr".into())
            .spawn(move || {
                // (dropped when the thread ends: the copies in flight finish first)
                let mut uploads = forebay_runtime::device::Uploads::default();
                for got in rrx {
                    let out = got.and_then(|r| {
                        let _span = forebay_runtime::trace::span(c"zarr.step");
                        let s = cut_step(&dec, &pool, &values, policy, r)?;
                        match &gpu {
                            Some(g) => upload_step(s, g, held, &mut uploads, &values),
                            None => Ok(s),
                        }
                    });
                    let stop = out.is_err();
                    if tx.send(out).is_err() || stop {
                        return;
                    }
                }
            })?;
        Ok(ZarrLane {
            shared,
            rx: Mutex::new(rx),
        })
    }

    pub fn next(&self) -> Result<WindowStep> {
        self.rx
            .lock()
            .unwrap()
            .recv()
            .map_err(|_| Error::Other("zarr lane stopped".into()))?
    }

    pub fn source(&self) -> &RowSource {
        &self.shared.src
    }

    pub fn counters(&self) -> Vec<(&'static str, u64)> {
        self.shared.counters.snapshot()
    }
}

/// Plan, place and read steps from `first` on, in order, until the receiver goes.
fn read_steps(sh: &Arc<Shared>, first: u64, pool_bytes: u64, tx: &SyncSender<Result<ReadStep>>) {
    let bytes = sh.array.chunk_bytes();
    // (the pool's view of the steps ahead: the same steps' distinct chunks, in the order they are placed)
    let ahead = sh.clone();
    let uses: forebay_runtime::decoded_pool::UseStream<u64> =
        Box::new((first..).map(move |s| -> StepUses<u64> {
            let (_, per) = ahead.step_chunks(s);
            Shared::distinct(&per)
                .into_iter()
                .map(|c| (c, bytes))
                .collect()
        }));
    let mut placement: HostPlacement<u64, Vec<u8>> = HostPlacement::new(pool_bytes, Some(uses));
    for s in first.. {
        let (uses, per) = sh.step_chunks(s);
        let chunks = Shared::distinct(&per);
        let mut tally = [
            per.iter().map(|v| v.len() as u64).sum(),
            chunks.len() as u64,
            0,
            0,
            0,
        ];
        let mut placed: Vec<Placed> = Vec::with_capacity(chunks.len());
        let mut reqs = Vec::new();
        let mut want = Vec::new();
        for &k in &chunks {
            if sh.array.lens[k as usize].is_none() {
                // (the fill value: nothing to read, decode or pool)
                placement.skip(&k);
                placed.push((k, Source::Load(None), None));
                continue;
            }
            let src = match placement.place(k, bytes) {
                HostUse::Hit(cell) => {
                    tally[4] += 1;
                    Source::Hit(cell)
                }
                HostUse::Fill(f) => Source::Load(Some(f)),
                HostUse::Miss => Source::Load(None),
            };
            if let (Source::Load(_), Some(len)) = (&src, sh.array.lens[k as usize]) {
                let coords = coords_of(&sh.array, k);
                let key = sh.array.key(&coords);
                reqs.push(Read::new(key.trim_start_matches('/').to_string(), 0..len));
                want.push(placed.len());
                tally[3] += len;
            }
            placed.push((k, src, None));
        }
        tally[2] = reqs.len() as u64;
        let got = if reqs.is_empty() {
            Vec::new()
        } else {
            let _span = forebay_runtime::trace::span(c"zarr.read");
            sh.src.read_ranges(reqs)
        };
        for (i, r) in want.into_iter().zip(got) {
            placed[i].2 = Some(r.map_err(|e| e.to_string()));
        }
        let index: std::collections::HashMap<u64, usize> =
            chunks.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let per_use = per
            .iter()
            .map(|v| v.iter().map(|k| index[k]).collect())
            .collect();
        let step = ReadStep {
            step: s,
            tally,
            uses,
            per_use,
            chunks: placed,
        };
        if tx.send(Ok(step)).is_err() {
            return;
        }
    }
}

fn coords_of(a: &ArraySpec, idx: u64) -> Vec<u64> {
    let grid = a.grid();
    let mut c = vec![0; grid.len()];
    let mut r = idx;
    for d in (0..grid.len()).rev() {
        c[d] = r % grid[d];
        r /= grid[d];
    }
    c
}

/// A chunk's value for the step's windows: decoded, the fill value (`Ok(None)`), or why it failed.
type Chunk = std::result::Result<Option<Arc<Vec<u8>>>, String>;

/// Decode a step's chunks, cut its windows and resolve its failures.
fn cut_step(
    sh: &Shared,
    pool: &rayon::ThreadPool,
    values: &ValuePool,
    policy: forebay_source::example::Policy,
    r: ReadStep,
) -> Result<WindowStep> {
    use rayon::prelude::*;
    let a = &sh.array;
    let c = &sh.counters;
    let ReadStep {
        step,
        tally,
        uses,
        per_use,
        chunks,
    } = r;
    let keys: Vec<u64> = chunks.iter().map(|ch| ch.0).collect();
    let (missing, decoded) = (AtomicU64::new(0), AtomicU64::new(0));
    // Decode what was read (and fill the pool), in parallel; then the pool's hits (filled by earlier steps).
    let loaded: Vec<Option<Chunk>> = pool
        .install(|| {
            chunks
                .into_par_iter()
                .map(|(k, src, read)| match src {
                    Source::Hit(cell) => (Some(cell), None),
                    Source::Load(fill) => {
                        let v: Chunk = match read {
                            None if a.lens[k as usize].is_none() => {
                                missing.fetch_add(1, Relaxed);
                                Ok(None)
                            }
                            None => Err("not read".into()),
                            Some(Err(e)) => Err(e),
                            Some(Ok(b)) => {
                                decoded.fetch_add(1, Relaxed);
                                a.decode(&b).map(|d| Some(Arc::new(d)))
                            }
                        };
                        if let (Some(f), Ok(Some(d))) = (fill, &v) {
                            f.put(d.clone());
                        }
                        (None, Some(v))
                    }
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .map(|(hit, v)| match hit {
            Some(cell) => Some(match cell.wait() {
                Some(d) => Ok(Some(d)),
                None => Err("its pooled decode failed".into()),
            }),
            None => v,
        })
        .collect();
    let wbytes = sh.window.elements() as usize * a.item;
    let n = uses.len();
    let mut values = values.zeros(DType::U8, n * wbytes);
    let data = values.as_mut::<u8>().expect("bytes");
    let failed: Vec<bool> = pool.install(|| {
        data.par_chunks_mut(wbytes.max(1))
            .zip(uses.par_iter().zip(per_use.par_iter()))
            .map(|(out, (u, ks))| {
                let origin = sh.window.origin(u.row);
                for &i in ks {
                    match loaded[i].as_ref().expect("every chunk is loaded") {
                        Ok(d) => cut(
                            a,
                            &sh.window,
                            &origin,
                            keys[i],
                            d.as_deref().map(|v| &v[..]),
                            out,
                        ),
                        Err(_) => return true,
                    }
                }
                false
            })
            .collect()
    });
    let failures = forebay_source::example::failed_examples(&failed, n);
    let mut uses = uses;
    match forebay_source::example::settle(&failed, n, policy, "zarr", step)? {
        forebay_source::example::Resolution::Intact | forebay_source::example::Resolution::Lost => {
        }
        forebay_source::example::Resolution::Zeroed => {
            for (i, f) in failed.iter().enumerate() {
                if *f {
                    data[i * wbytes..(i + 1) * wbytes].fill(0);
                }
            }
        }
        forebay_source::example::Resolution::Substituted(src) => {
            for (i, &j) in src.iter().enumerate() {
                if i != j {
                    data.copy_within(j * wbytes..(j + 1) * wbytes, i * wbytes);
                }
            }
            uses = forebay_source::example::gather(&uses, Some(&src));
        }
    }
    for (counter, v) in [
        (&c.window_chunks, tally[0]),
        (&c.step_chunks, tally[1]),
        (&c.chunk_reads, tally[2]),
        (&c.read_bytes, tally[3]),
        (&c.pool_hits, tally[4]),
        (&c.missing, missing.into_inner()),
        (&c.decoded, decoded.into_inner()),
    ] {
        counter.fetch_add(v, Relaxed);
    }
    c.windows.fetch_add(n as u64, Relaxed);
    c.window_bytes.fetch_add((n * wbytes) as u64, Relaxed);
    Ok(WindowStep {
        step,
        rows: uses.iter().map(|u| u.row).collect(),
        positions: uses.iter().map(|u| u.position).collect(),
        epochs: uses.iter().map(|u| u.epoch).collect(),
        draws: uses.iter().map(|u| u.draw).collect(),
        failures,
        data: values,
        device: None,
    })
}

/// Upload a step's windows to a GPU lane's stream, after sizing its staging (when the lane sizes it) to `held`
/// steps of this one's bytes; host windows past the staging's cap go back to `pool`.
fn upload_step(
    mut s: WindowStep,
    gpu: &forebay_runtime::device::LaneGpu,
    held: usize,
    up: &mut forebay_runtime::device::Uploads,
    pool: &ValuePool,
) -> Result<WindowStep> {
    use forebay_runtime::device::{DType as DeviceDType, DeviceTensor, region_bytes};
    let n = s.data.len();
    gpu.staging.hold(held.saturating_mul(region_bytes(n)));
    let cuda = forebay_runtime::Error::from;
    gpu.ctx.bind_to_thread().map_err(cuda)?;
    let data = std::mem::replace(&mut s.data, Values::U8(Vec::new()));
    let (buf, back) = up.values(&gpu.ctx, &gpu.stream, data)?;
    if let Some(v) = back {
        pool.give(v);
    }
    let ready = Arc::new(gpu.ctx.new_event(None).map_err(cuda)?);
    ready.record(&gpu.stream).map_err(cuda)?;
    s.device = Some(DeviceTensor::owned(
        gpu.ctx.clone(),
        buf,
        gpu.stream.clone(),
        vec![n as i64],
        None,
        DeviceDType::U8,
        ready,
    ));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2-D array of 6 x 5 int16 elements, chunks of 4 x 2, element (i, j) = 10 i + j; chunk (0, 2) missing.
    fn array() -> (ArraySpec, Vec<Option<Vec<u8>>>) {
        let a = ArraySpec {
            shape: vec![6, 5],
            chunks: vec![4, 2],
            item: 2,
            big_endian: false,
            codecs: vec![],
            fill: 7i16.to_le_bytes().to_vec(),
            root: "/x".into(),
            keys: KeyEncoding::Default('/'),
            lens: vec![Some(16); 6],
        };
        let mut chunks = Vec::new();
        for ci in 0..2u64 {
            for cj in 0..3u64 {
                let mut b = Vec::new();
                for i in 0..4 {
                    for j in 0..2 {
                        b.extend(((10 * (ci * 4 + i) + cj * 2 + j) as i16).to_le_bytes());
                    }
                }
                chunks.push(((ci, cj) != (0, 2)).then_some(b));
            }
        }
        (a, chunks)
    }

    #[test]
    fn a_window_is_cut_from_the_chunks_it_overlaps_and_missing_chunks_are_the_fill_value() {
        let (a, chunks) = array();
        let w = WindowSpec {
            size: vec![3, 3],
            start: vec![0, 0],
            stride: vec![1, 1],
            counts: vec![4, 3],
        };
        let origin = w.origin(8); // (row 8: origin (2, 2))
        assert_eq!(origin, vec![2, 2]);
        let mut ks = Vec::new();
        chunks_of(&a, &w, &origin, &mut ks);
        assert_eq!(ks, vec![1, 2, 4, 5]);
        let mut out = vec![0u8; 9 * 2];
        for &k in &ks {
            cut(&a, &w, &origin, k, chunks[k as usize].as_deref(), &mut out);
        }
        let got: Vec<i16> = out
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        // (column 4 of rows 2-3 lies in chunk (0, 2), missing: the fill value 7)
        assert_eq!(got, vec![22, 23, 7, 32, 33, 7, 42, 43, 44]);
        assert_eq!(a.key(&[1, 2]), "/x/c/1/2");
    }

    #[test]
    fn big_endian_chunks_are_swapped_and_sizes_checked() {
        let (mut a, _) = array();
        a.big_endian = true;
        let stored: Vec<u8> = (0..8i16).flat_map(|v| v.to_be_bytes()).collect();
        let d = a.decode(&stored).unwrap();
        assert_eq!(&d[..4], &[0, 0, 1, 0]);
        assert!(a.decode(&stored[..4]).is_err());
        a.codecs = vec![Codec::Zstd];
        let z = zstd::bulk::compress(&stored, 3).unwrap();
        assert_eq!(a.decode(&z).unwrap(), d);
    }
}
