//! The token lane and its planner (LLM pretraining windows).
use std::sync::Mutex;

use forebay_runtime::Rank;
use forebay_runtime::device::Device;
use forebay_source::{Engine, Start, Stop};
use forebay_tokens::tokens::{
    Item, PreparedTokens, TokenLane as Lane, TokenLaneConfig, TokenPlanner as Planner, TokenPlans,
};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};

use crate::delivery::Ahead;
use crate::engine::{
    LaneTensor, Unattached, Values, close_lane, closed, err, i64_buffer, open_lane, tuning_of,
};

/// A token plan computed once for a pipeline (its windows or packed bins, its steps): the planner that previews it
/// and the lanes that read it take this one plan (`plan=`), so a corpus is packed once.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct TokenPlan(std::sync::Arc<TokenPlans>);

#[pymethods]
impl TokenPlan {
    /// The source epochs packed so far: each once, while it is in use (0 without packing).
    #[getter]
    fn packs(&self) -> u64 {
        self.0.packs()
    }

    /// The source epochs packed again, after they left the kept ones (each source epoch's packing is kept while
    /// it is in use: 0 unless a preview reaches far from where the lane reads).
    #[getter]
    fn repacks(&self) -> u64 {
        self.0.repacks()
    }

    /// Whether `other` is this very plan (not an equal one).
    fn same(&self, other: PyRef<'_, TokenPlan>) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// FIM's Python form: (rate, spm_rate, prefix id, middle id, suffix id).
type Fim = (f64, f64, i32, i32, i32);

/// TokenLane's configuration from the Python arguments (also its planner's).
#[allow(clippy::too_many_arguments)]
fn token_cfg(
    uri: &str,
    batch: usize,
    seq: u64,
    sources: Vec<u32>,
    weights: Vec<f64>,
    token_bytes: usize,
    chunk: u64,
    pool: u64,
    block: u64,
    seed: u64,
    ordered: bool,
    start_step: u64,
    dp_size: u64,
    dp_rank: u64,
    device: Option<usize>,
    max_batches_out: usize,
    lookahead: usize,
    io_limit: usize,
    endpoint: Option<String>,
    region: &str,
    manifest: Option<String>,
    column: &str,
    tuning: Option<&Bound<'_, PyDict>>,
    docs: forebay_tokens::tokens::DocSpec,
    fim: Option<Fim>,
    loss_mask: bool,
    packing: Option<i32>,
    int64: bool,
    last: &str,
    shuffle_documents: bool,
    phases: Vec<(u64, Vec<f64>)>,
    spread: &str,
) -> PyResult<TokenLaneConfig> {
    let mut cfg = TokenLaneConfig::new(uri, batch, seq, sources);
    cfg.weights = weights;
    cfg.token_bytes = token_bytes;
    cfg.chunk = chunk;
    cfg.pool = pool;
    cfg.block = block;
    cfg.seed = seed;
    cfg.ordered = ordered;
    cfg.shuffle_documents = shuffle_documents;
    cfg.phases = phases;
    cfg.spread = crate::engine::parse_spread(spread)?;
    cfg.start_step = start_step;
    cfg.rank = Rank {
        size: dp_size,
        rank: dp_rank,
    };
    cfg.device = device.map_or(Device::Cpu, Device::Cuda);
    cfg.max_batches_out = max_batches_out;
    cfg.lookahead = lookahead;
    cfg.io_limit = io_limit;
    cfg.endpoint = endpoint;
    cfg.region = region.into();
    cfg.manifest = manifest.map(Into::into);
    cfg.column = column.into();
    cfg.tuning = tuning_of(tuning)?;
    cfg.docs = docs;
    cfg.loss_mask = loss_mask;
    cfg.packing = packing;
    cfg.int64 = int64;
    cfg.last = crate::engine::parse_last(last)?;
    cfg.fim = fim.map(
        |(rate, spm_rate, prefix, middle, suffix)| forebay_tokens::tokens::FimSpec {
            rate,
            spm_rate,
            prefix,
            middle,
            suffix,
        },
    );
    if cfg.seq == 0 || cfg.batch == 0 || cfg.pool == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "seq_len, batch and pool must be positive",
        ));
    }
    Ok(cfg)
}

/// (cu_seqlens, max_seqlen, segment_ids, position_ids, loss_mask, each sample's supervised targets as int64).
type Companions<'py> = (
    Option<LaneTensor>,
    i32,
    Option<LaneTensor>,
    Option<LaneTensor>,
    Option<LaneTensor>,
    Bound<'py, PyByteArray>,
);

/// (step, tokens [B, seq + 1], positions, sources, windows, epochs, rows, companions, failures, the slots delivered
/// zeroed): int64 buffers per sample.
type NextTokens<'py> = (
    u64,
    LaneTensor,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Companions<'py>,
    usize,
    Vec<usize>,
);

/// Token lane: windows of token shards as int64 (or int32) [B, seq + 1] batches.
#[pyclass(module = "forebay._forebay")]
pub struct TokenLane {
    /// The thread that uploads batches ahead (`deliver`), which ends before the lane.
    ahead: Unattached<Ahead<Lane>>,
    /// The started lane; `None` once closed (closing frees its arena and buffers at once, not when Python collects
    /// the lane object).
    lane: Unattached<std::sync::Arc<Mutex<Option<Lane>>>>,
    /// The lane's stop handle, outside its lock: `close` signals it before it waits for the lock.
    stop: Stop,
    /// The plan the lane reads.
    plans: std::sync::Arc<TokenPlans>,
}

#[pymethods]
impl TokenLane {
    /// The plan the lane reads: the pipeline's, when it was opened with `plan=`.
    #[getter]
    fn token_plan(&self) -> TokenPlan {
        TokenPlan(self.plans.clone())
    }

    #[new]
    #[pyo3(signature = (uri, batch, seq, sources, weights, token_bytes=4, chunk=0, pool=64, block=4096, seed=0, ordered=false,
        start_step=0, dp_size=1, dp_rank=0, device=Some(0), max_batches_out=3, lookahead=4, io_limit=32, endpoint=None,
        region="us-east-1", manifest=None, column="tokens", tuning=None, eos=None, cu_seqlens=false, segment_ids=false,
        position_ids=false, fim=None, loss_mask=false, packing=None, int64=true, last="wrap",
        shuffle_documents=false, phases=Vec::new(), spread="even", plan=None, on_failure="replace", failure_log=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        seq: u64,
        sources: Values<u32>,
        weights: Vec<f64>,
        token_bytes: usize,
        chunk: u64,
        pool: u64,
        block: u64,
        seed: u64,
        ordered: bool,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        device: Option<usize>,
        max_batches_out: usize,
        lookahead: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        column: &str,
        tuning: Option<Bound<'_, PyDict>>,
        eos: Option<i32>,
        cu_seqlens: bool,
        segment_ids: bool,
        position_ids: bool,
        fim: Option<Fim>,
        loss_mask: bool,
        packing: Option<i32>,
        int64: bool,
        last: &str,
        shuffle_documents: bool,
        phases: Vec<(u64, Vec<f64>)>,
        spread: &str,
        plan: Option<PyRef<'_, TokenPlan>>,
        on_failure: &str,
        failure_log: Option<PyRef<'_, crate::failures::FailureLog>>,
    ) -> PyResult<Self> {
        if device.is_some() {
            crate::cuda::require_driver()?;
        }
        let mut cfg = token_cfg(
            uri,
            batch,
            seq,
            sources.0,
            weights,
            token_bytes,
            chunk,
            pool,
            block,
            seed,
            ordered,
            start_step,
            dp_size,
            dp_rank,
            device,
            max_batches_out,
            lookahead,
            io_limit,
            endpoint,
            region,
            manifest,
            column,
            tuning.as_ref(),
            forebay_tokens::tokens::DocSpec {
                eos,
                cu_seqlens,
                segment_ids,
                position_ids,
            },
            fim,
            loss_mask,
            packing,
            int64,
            last,
            shuffle_documents,
            phases,
            spread,
        )?;
        cfg.failures = forebay_source::example::Policy::parse(on_failure, false).map_err(err)?;
        if let Some(l) = failure_log {
            cfg.failure_log = l.0.clone();
        }
        let shared = plan.map(|p| p.0.clone());
        let (lane, plans) = py
            .detach(|| {
                let prepared = PreparedTokens::new_with(cfg, shared)?;
                let plans = prepared.plans();
                let feed = prepared.feed();
                prepared.start(feed).map(|l| (l, plans))
            })
            .map_err(err)?;
        Ok(TokenLane {
            stop: lane.stop_handle(),
            ahead: Unattached::new(Ahead::default()),
            lane: Unattached::new(std::sync::Arc::new(Mutex::new(Some(lane)))),
            plans,
        })
    }

    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "token", |l| l.io_stats())
    }

    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextTokens<'py>> {
        let b = match self.ahead.next(py) {
            Some(b) => b.ok_or_else(|| closed("token"))?,
            None => open_lane(py, &self.lane, "token", |l| l.next_batch())?,
        }
        .map_err(crate::failures::engine_err)?;
        let buf = |v: &[u64]| i64_buffer(py, v.iter().map(|&x| x as i64));
        Ok((
            b.step,
            LaneTensor::from(b.tokens),
            buf(&b.positions),
            i64_buffer(py, b.sources.iter().map(|&x| x as i64)),
            buf(&b.windows),
            buf(&b.epochs),
            buf(&b.rows),
            (
                b.cu_seqlens.map(LaneTensor::from),
                b.max_seqlen,
                b.segment_ids.map(LaneTensor::from),
                b.position_ids.map(LaneTensor::from),
                b.loss_mask.map(LaneTensor::from),
                i64_buffer(py, b.supervised.iter().map(|&x| x as i64)),
            ),
            b.failures,
            b.zeroed,
        ))
    }

    /// Upload the batches on a thread of the lane's own, up to `depth` ahead of `next`. Call it once, before the
    /// first `next`.
    fn deliver(&self, depth: usize) -> PyResult<()> {
        let lane = std::sync::Arc::clone(&self.lane);
        self.ahead.start(lane, depth, self.stop.clone())
    }

    /// Signal the lane to stop, without waiting for it: a pending `next` returns with an error.
    fn stop(&self) {
        self.stop.stop();
    }

    /// Stop the lane, join its threads and free its memory; raise an error that arrived after the last batch.
    /// Signals the lane before it waits for the lock, so a pending `next` returns. A second call does nothing; any
    /// other method after it raises.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.stop();
        py.detach(|| self.ahead.close());
        close_lane(py, &self.lane)
    }

    /// (chunks, bytes) the lane holds after the step it last assembled.
    fn held(&self, py: Python<'_>) -> PyResult<(u64, u64)> {
        open_lane(py, &self.lane, "token", |l| l.held())
    }
}

/// What a token lane will deliver, without reading tokens or a GPU (same arguments as `TokenLane`).
#[pyclass(module = "forebay._forebay")]
pub struct TokenPlanner {
    planner: Planner,
    cfg: TokenLaneConfig,
}

#[pymethods]
impl TokenPlanner {
    #[new]
    #[pyo3(signature = (uri, batch, seq, sources, weights, token_bytes=4, chunk=0, pool=64, block=4096, seed=0, ordered=false,
        start_step=0, dp_size=1, dp_rank=0, device=None, max_batches_out=3, lookahead=4, io_limit=32, endpoint=None,
        region="us-east-1", manifest=None, column="tokens", tuning=None, eos=None, cu_seqlens=false, segment_ids=false,
        position_ids=false, fim=None, loss_mask=false, packing=None, int64=true, last="wrap",
        shuffle_documents=false, phases=Vec::new(), spread="even", plan=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        seq: u64,
        sources: Values<u32>,
        weights: Vec<f64>,
        token_bytes: usize,
        chunk: u64,
        pool: u64,
        block: u64,
        seed: u64,
        ordered: bool,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        device: Option<usize>,
        max_batches_out: usize,
        lookahead: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        column: &str,
        tuning: Option<Bound<'_, PyDict>>,
        eos: Option<i32>,
        cu_seqlens: bool,
        segment_ids: bool,
        position_ids: bool,
        fim: Option<Fim>,
        loss_mask: bool,
        packing: Option<i32>,
        int64: bool,
        last: &str,
        shuffle_documents: bool,
        phases: Vec<(u64, Vec<f64>)>,
        spread: &str,
        plan: Option<PyRef<'_, TokenPlan>>,
    ) -> PyResult<Self> {
        let cfg = token_cfg(
            uri,
            batch,
            seq,
            sources.0,
            weights,
            token_bytes,
            chunk,
            pool,
            block,
            seed,
            ordered,
            start_step,
            dp_size,
            dp_rank,
            device,
            max_batches_out,
            lookahead,
            io_limit,
            endpoint,
            region,
            manifest,
            column,
            tuning.as_ref(),
            forebay_tokens::tokens::DocSpec {
                eos,
                cu_seqlens,
                segment_ids,
                position_ids,
            },
            fim,
            loss_mask,
            packing,
            int64,
            last,
            shuffle_documents,
            phases,
            spread,
        )?;
        let shared = plan.map(|p| p.0.clone());
        let planner = py.detach(|| Planner::new_with(&cfg, shared)).map_err(err)?;
        Ok(TokenPlanner { planner, cfg })
    }

    /// The plan the planner previews: the one every planner and lane of the pipeline reads.
    #[getter]
    fn token_plan(&self) -> TokenPlan {
        TokenPlan(self.planner.opened.plans.clone())
    }

    /// Each sample of this rank's steps `[start, start + steps)` as the plan packs it: its step, slot, position,
    /// training epoch, source, source epoch, bin (its number in the source epoch) and whether it is real (not a
    /// `Last.PARTIAL` epoch end's padding), with its documents as values plus offsets (`documents`,
    /// `document_offsets`) and each document's tokens in its source's stream (`document_first`, `document_end`,
    /// the stored span, before a long document is cut to the sample).
    #[pyo3(signature = (steps, start=0))]
    fn bins<'py>(&self, py: Python<'py>, steps: u64, start: u64) -> PyResult<Bound<'py, PyDict>> {
        let pl = &self.planner;
        let o = &pl.opened;
        let Some(dp) = o.docs_plan.clone() else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "bins: the plan packs no documents",
            ));
        };
        let st = o.steps;
        let mut a: [Vec<u64>; 8] = Default::default();
        let (mut docs, mut offsets, mut first, mut end) =
            (Vec::new(), vec![0u64], Vec::new(), Vec::new());
        py.detach(|| {
            for t in start..start + steps {
                let g = pl.groups.group(t);
                let valid = g.valid_prefix;
                for (slot, (p, it)) in g.selection.into_iter().enumerate() {
                    let Item::Bin(b) = it else {
                        unreachable!("a packing plan's samples are bins")
                    };
                    for (c, v) in a.iter_mut().zip([
                        t,
                        slot as u64,
                        p,
                        st.epoch_of(p),
                        b.source as u64,
                        b.epoch,
                        b.bin,
                        (slot < valid) as u64,
                    ]) {
                        c.push(v);
                    }
                    for &d in &b.docs {
                        let (f, e) = dp.doc(b.source, d);
                        docs.push(d);
                        first.push(f);
                        end.push(e);
                    }
                    offsets.push(docs.len() as u64);
                }
            }
        });
        let out = PyDict::new(py);
        let [step, slot, position, epoch, source, source_epoch, bin, real] = a;
        out.set_item("step", step)?;
        out.set_item("slot", slot)?;
        out.set_item("position", position)?;
        out.set_item("epoch", epoch)?;
        out.set_item("source", source)?;
        out.set_item("source_epoch", source_epoch)?;
        out.set_item("bin", bin)?;
        out.set_item("real", real.into_iter().map(|x| x == 1).collect::<Vec<_>>())?;
        out.set_item("documents", docs)?;
        out.set_item("document_offsets", offsets)?;
        out.set_item("document_first", first)?;
        out.set_item("document_end", end)?;
        Ok(out)
    }

    /// (documents, cut, lost) of a packing plan: its documents, those longer than a sample (cut to it), and the
    /// cut ones that lose every supervised target to the cut (forebay_tokens::tokens::cuts; reads the document
    /// index and the cut documents' loss masks).
    fn cuts(&self, py: Python<'_>) -> PyResult<(u64, u64, u64)> {
        let c = py
            .detach(|| forebay_tokens::tokens::cuts(&self.cfg))
            .map_err(err)?;
        Ok((c.documents, c.cut, c.lost))
    }

    /// Per source: (targets, supervised targets) of one pass over it in the stored order
    /// (forebay_tokens::tokens::supervision; reads the loss masks, and the ids when windows mask after eos).
    fn supervision(&self, py: Python<'_>) -> PyResult<Vec<(u64, u64)>> {
        let v = py
            .detach(|| forebay_tokens::tokens::supervision(&self.cfg))
            .map_err(err)?;
        Ok(v.into_iter().map(|x| (x.targets, x.supervised)).collect())
    }

    /// Each source's samples in the plan's first `steps` global steps (all ranks; padding and dropped samples left
    /// out).
    fn source_samples(&self, steps: u64) -> Vec<u64> {
        self.planner.opened.source_samples(steps)
    }

    /// What the lane holds while it runs: its read arena, staging regions and output batches.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        crate::engine::footprint_dicts(py, forebay_tokens::tokens::footprint(&self.cfg))
    }

    /// The steps the lane reads ahead of the one it assembles.
    #[getter]
    fn lookahead(&self) -> usize {
        self.cfg.lookahead
    }

    /// Windows of one epoch: every source's windows once.
    #[getter]
    fn len(&self) -> u64 {
        self.planner.len()
    }

    fn epoch_first_step(&self, e: u64) -> u64 {
        self.planner.epoch_first_step(e)
    }

    /// The samples a training epoch delivers over every rank (every epoch's: fixed by the first pass).
    #[allow(unused_variables)]
    fn epoch_samples(&self, e: u64) -> u64 {
        self.planner.epoch_samples()
    }

    /// Real samples of step `step` on this rank: the local batch but in a `Last.PARTIAL` epoch's last step.
    fn valid(&self, step: u64) -> u64 {
        self.planner.valid(step)
    }

    /// The global epoch of each position (the epoch `epoch_first_step` counts).
    fn epochs_of(&self, positions: Vec<u64>) -> Vec<u64> {
        let s = self.planner.opened.steps;
        positions.into_iter().map(|p| s.epoch_of(p)).collect()
    }

    /// Each source's windows per epoch, and its positions per mixture block.
    fn sources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("windows", self.planner.opened.per_epoch())?;
        d.set_item("per_block", self.planner.opened.plan.shares().to_vec())?;
        Ok(d)
    }

    /// The windows at `positions`: a dict of per-sample lists (source, window: the index in the source's stream,
    /// epoch: the source's epoch, token: the first token in the source's stream, chunk, row).
    fn windows<'py>(&self, py: Python<'py>, positions: Vec<u64>) -> PyResult<Bound<'py, PyDict>> {
        let o = &self.planner.opened;
        let g = &self.planner.groups;
        let its: Vec<_> = py.detach(|| positions.iter().map(|&p| g.item(p)).collect());
        let places: Vec<(u64, u64)> = its.iter().map(|it| o.place(it)).collect();
        let d = PyDict::new(py);
        d.set_item(
            "source",
            its.iter().map(|it| it.source()).collect::<Vec<_>>(),
        )?;
        d.set_item("window", places.iter().map(|x| x.0).collect::<Vec<_>>())?;
        d.set_item("epoch", its.iter().map(|it| it.epoch()).collect::<Vec<_>>())?;
        d.set_item("token", places.iter().map(|x| x.1).collect::<Vec<_>>())?;
        d.set_item(
            "chunk",
            its.iter().map(|it| o.chunks(it)[0]).collect::<Vec<_>>(),
        )?;
        d.set_item(
            "row",
            its.iter()
                .zip(&places)
                .map(|(it, x)| o.row_of(it.source(), x.1))
                .collect::<Vec<_>>(),
        )?;
        Ok(d)
    }

    /// (samples, steps) of this rank's steps [start, start + steps) as dicts of column lists. samples: step, slot,
    /// position, epoch (global), source, window (its stream index), source_epoch, row, token, chunk, bytes (the
    /// window's). steps: step, samples, reads and gets (chunks first read for the step: one GET each), bytes and
    /// fetched (theirs).
    #[pyo3(signature = (steps, start=None, shuffle=None))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: Option<u64>,
        shuffle: Option<&str>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        if shuffle.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a token plan's tables are of its own shuffle",
            ));
        }
        let pl = &self.planner;
        let o = &pl.opened;
        let start = start.unwrap_or(0);
        let st = o.steps;
        let tb = pl.token_bytes;
        let window_bytes = (o.plan.config().seq + 1) * tb;
        let mut a: [Vec<u64>; 11] = Default::default();
        let mut b: [Vec<u64>; 6] = Default::default();
        let mut seen = std::collections::HashSet::new();
        py.detach(|| {
            for t in start..start + steps {
                let mut reads = 0u64;
                let mut bytes = 0u64;
                let g = pl.groups.group(t);
                let valid = g.valid_prefix;
                for (slot, (p, it)) in g.selection.into_iter().enumerate() {
                    let (s, e) = (it.source(), it.epoch());
                    let cs = o.chunks(&it);
                    for &c in &cs {
                        // (a Partial epoch's padding is not read)
                        if slot < valid && seen.insert((s, e, c)) {
                            let (lo, hi) = o.chunk_tokens(s, c);
                            reads += o.chunk_reads(s, e, c);
                            bytes += (hi - lo) * tb;
                        }
                    }
                    let (number, token) = o.place(&it);
                    for (c, v) in a.iter_mut().zip([
                        t,
                        slot as u64,
                        p,
                        st.epoch_of(p),
                        s as u64,
                        number,
                        e,
                        o.row_of(s, token),
                        token,
                        cs[0],
                        window_bytes,
                    ]) {
                        c.push(v);
                    }
                }
                for (c, v) in b
                    .iter_mut()
                    .zip([t, valid as u64, reads, bytes, reads, bytes])
                {
                    c.push(v);
                }
            }
        });
        let da = PyDict::new(py);
        for (k, v) in [
            "step",
            "slot",
            "position",
            "epoch",
            "source",
            "window",
            "source_epoch",
            "row",
            "token",
            "chunk",
            "bytes",
        ]
        .into_iter()
        .zip(a)
        {
            da.set_item(k, v)?;
        }
        let db = PyDict::new(py);
        for (k, v) in ["step", "samples", "reads", "bytes", "gets", "fetched"]
            .into_iter()
            .zip(b)
        {
            db.set_item(k, v)?;
        }
        Ok((da, db))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TokenLane>()?;
    m.add_class::<TokenPlanner>()?;
    m.add_class::<TokenPlan>()?;
    Ok(())
}
