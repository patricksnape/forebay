//! The engine of a decoder of one item at a time on the CPU ([`forebay_source::decoder::CpuDecoder`]):
//! [`ItemEngine<D>`].
//!
//! A [`PreparedItems<D>`] is a decoder of type `D` bound to its data: the row source (the plan's
//! [`crate::group::RowGroups`], so previews and plan views walk the same groups, and the reads). Started with a feed of
//! row groups ([`Start`]), it becomes an [`ItemEngine<D>`]: `steps_in_flight` reader threads each take every n-th
//! group from the feed and read its items (coalesced reads, a window plan's from its resident window). A decode
//! thread takes the reads back in step order, decodes each step on a pool of threads, resolves its failures
//! ([`forebay_source::example`]) and delivers the steps in order. It hands steps that take long to decode to
//! `steps_in_flight` helpers, which decode them side by side on the same pool. The steps are decoded `lookahead`
//! ahead of the consumer. A decoder sees one item at a time and writes into the item's slots of the batch's outputs
//! ([`forebay_source::decoder::decode_batch`]). `D` is a type parameter from the registration to the per-item calls,
//! so they are direct calls.
//!
//! For a lane that delivers to a GPU the outputs are decoded into pinned staging ([`ItemConfig::staging`]), and
//! [`upload_outputs`] copies each step's to the device straight from it.
//!
//! A build lists its decoders as [`Registered`] values (each a [`Registration<D>`]): the only dynamic call is the one
//! that opens and starts the engine, and one per step through [`ItemRunner`].
//!
//! The interface is unstable: decoders are listed by name in forebay's own build.
use forebay_core::logger::Wait;
use std::borrow::Borrow;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use forebay_source::decoder::{
    Buffers, CpuDecoder, DType, Decoded, Item, Lent, Output, Parallel, Registration, Shape, Span,
    Spec, Values,
};
use forebay_source::example::Policy;
use forebay_source::{
    Batch, Decision, Engine, Feed, FeedError, Group, GroupKey, JoinPart, ReadyFeed, Recovery,
    Reports, Start, Stop, Tap,
};

use crate::device::{DType as DeviceDType, DeviceTensor, LaneGpu, Staging, Uploads, region_bytes};
use crate::failures::{FailureLog, Why};
use crate::group::{PlanFeed, RowGroups, RowSelection};
use crate::rows::{RowConfig, RowSource, RowUse};
use crate::{Error, Result};

impl From<FeedError> for Error {
    fn from(e: FeedError) -> Self {
        Error::Other(e.0)
    }
}

/// A decoder of a build's list, whatever its type: its name, its description, and how to open it and start an
/// engine of it. Implemented by every [`Registration<D>`], so the engine each one starts is compiled for its `D`.
pub trait Registered: Sync {
    fn name(&self) -> &'static str;
    fn about(&self) -> &'static str;
    /// The outputs the decoder declares for `spec`.
    fn outputs(&self, spec: &Spec) -> Result<Vec<Output>>;
    /// An engine of the decoder opened for `spec`, started on its own plan's groups from `cfg.start_step`, or, in
    /// a join, on the join's shared groups (`join`).
    fn start(
        &self,
        spec: &Spec,
        cfg: ItemConfig,
        join: Option<&dyn Joining>,
    ) -> Result<Box<dyn ItemRunner>>;
}

/// A join's shared groups, as an engine of rows that takes part in it opens on them: the join's tap, given the
/// engine's own feed (`check`: its first group must be the join's) and the feed the join shares when this is its
/// first engine (`feed`).
pub trait Joining: Sync {
    fn tap(
        &self,
        check: PlanFeed<RowGroups>,
        feed: PlanFeed<RowGroups>,
    ) -> Result<Tap<PlanFeed<RowGroups>>>;
}

impl<D: CpuDecoder + 'static> Registered for Registration<D> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn about(&self) -> &'static str {
        self.about
    }

    fn outputs(&self, spec: &Spec) -> Result<Vec<Output>> {
        Ok(open(self, spec)?.outputs().to_vec())
    }

    fn start(
        &self,
        spec: &Spec,
        cfg: ItemConfig,
        join: Option<&dyn Joining>,
    ) -> Result<Box<dyn ItemRunner>> {
        // (the decoder opens once the dataset is: the spec takes the column's kind from its manifest)
        let prepared = PreparedItems::open(
            |src| {
                open(
                    self,
                    &spec.clone().with_kind(src.kind(&spec.column).cloned()),
                )
            },
            cfg,
        )?;
        Ok(match join {
            Some(j) => {
                let tap = j.tap(prepared.feed(), prepared.feed())?;
                Box::new(prepared.start(tap)?)
            }
            None => {
                let feed = prepared.feed();
                Box::new(prepared.start(feed)?)
            }
        })
    }
}

/// The registration named `name` in `registry`, or an error that lists the names there are.
pub fn find<'a>(registry: &[&'a dyn Registered], name: &str) -> Result<&'a dyn Registered> {
    registry
        .iter()
        .copied()
        .find(|r| r.name() == name)
        .ok_or_else(|| {
            let names: Vec<&str> = registry.iter().map(|r| r.name()).collect();
            Error::Other(format!(
                "no decoder named {name:?} in this build (decoders: {})",
                names.join(", ")
            ))
        })
}

/// Open `spec` with registration `r`: its decoder, or why the spec is wrong.
pub fn open<D: CpuDecoder>(r: &Registration<D>, spec: &Spec) -> Result<D> {
    let name = r.name;
    let dec = (r.open)(spec).map_err(|e| Error::Other(format!("decoder {name:?}: {e}")))?;
    let mut seen = std::collections::HashSet::new();
    for o in dec.outputs() {
        if !seen.insert(o.name.as_str()) {
            return Err(Error::Other(format!(
                "decoder {name:?}: two outputs named {:?}",
                o.name
            )));
        }
    }
    Ok(dec)
}

/// What an item engine runs.
pub struct ItemConfig {
    /// The plan and reads: `rows.columns` is the decoder's one column.
    pub rows: RowConfig,
    /// The first step delivered (the start of [`PreparedItems::feed`]).
    pub start_step: u64,
    /// Decode threads.
    pub threads: usize,
    /// Decoded steps held ahead of the consumer.
    pub lookahead: usize,
    /// Steps read at once, and steps decoded at once where one takes 2 ms or more.
    pub steps_in_flight: usize,
    /// What a failed example becomes (see [`forebay_source::example`]).
    pub failures: Policy,
    /// Where failed examples are recorded.
    pub failure_log: FailureLog,
    /// A lane on a GPU: its outputs are decoded into its pinned staging and uploaded by the decode thread, ahead of
    /// the consumer ([`DecodedStep::device`]); the staging is sized from the steps held when its cap is not given.
    /// None: host outputs.
    pub gpu: Option<LaneGpu>,
    /// The plan's spans (`Spans(seconds=)`): each item is told the span of its row it covers.
    pub spans: Option<Spans>,
}

/// The spans a plan cuts of its rows: `seconds` long, from a start each sample draws
/// ([`forebay_plan::augment::span_start`]), so every source of a sample covers the same span.
#[derive(Clone, Debug)]
pub struct Spans {
    pub seconds: f64,
    /// Each row's duration in seconds, as its manifest's `duration` column records it.
    pub durations: Arc<Vec<f64>>,
}

impl Spans {
    /// The span of `row` that the use with draw key `draw` covers.
    pub fn of(&self, row: u64, draw: u64) -> Span {
        let duration = self
            .durations
            .get(row as usize)
            .copied()
            .unwrap_or(f64::NAN);
        Span::new(
            forebay_plan::augment::span_start(draw, duration, self.seconds),
            self.seconds,
        )
    }
}

/// One delivered step: the slots' examples (after any replacement) and the decoded outputs.
pub struct DecodedStep {
    pub step: u64,
    /// The slots that hold real examples: a prefix of the slots (a step reported to a join keeps a `Last::Partial`
    /// epoch end's padding slots, zeroed, after them; otherwise every slot is real).
    pub valid: usize,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub epochs: Vec<u32>,
    pub draws: Vec<u64>,
    /// Examples that failed (replaced, or zeroed).
    pub failures: usize,
    /// Failed examples delivered zeroed, with their planned identity (slots; see [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
    /// The outputs on the host (empty once uploaded).
    pub decoded: Decoded,
    /// A GPU lane's outputs, uploaded on its stream (ready with their event); empty on the host.
    pub device: Vec<DeviceOutput>,
}

impl Batch for DecodedStep {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.valid
    }
}

/// One output of a step on a GPU ([`upload_outputs`]): its values, a ragged output's offsets and lengths, a nullable
/// output's null mask.
pub struct DeviceOutput {
    pub values: DeviceTensor,
    /// A ragged output's offsets (B + 1) and lengths (B), and its lengths on the host.
    pub ragged: Option<(DeviceTensor, DeviceTensor)>,
    pub rows: Vec<usize>,
    pub nulls: Option<DeviceTensor>,
}

/// The outputs of a step of `n` examples uploaded on `stream`, ready once an event recorded after the uploads
/// completes. Values decoded into pinned staging are copied from where they are; values past its cap are copied from
/// their pageable memory and given back to `pool` for later steps.
pub fn upload_outputs(
    decoded: Decoded,
    outputs: &[Output],
    n: usize,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    up: &mut Uploads,
    pool: &ValuePool,
) -> Result<Vec<DeviceOutput>> {
    let mut parts = Vec::with_capacity(outputs.len());
    for (o, c) in outputs.iter().zip(decoded.columns) {
        let dims = match &o.shape {
            Shape::Fixed(d) | Shape::Ragged(d) => d,
        };
        let lead = if o.is_ragged() {
            c.rows.iter().sum()
        } else {
            n
        };
        let shape: Vec<i64> = std::iter::once(lead as i64)
            .chain(dims.iter().map(|&d| d as i64))
            .collect();
        let ragged = o.is_ragged().then(|| (c.offsets(), c.rows.clone()));
        let (buf, back) = up.values(ctx, stream, c.values)?;
        if let Some(v) = back {
            pool.give(v);
        }
        let values = (buf, shape, o.dtype.into());
        let ragged = if let Some((offsets, rows)) = ragged {
            let lens: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
            Some((
                (
                    up.upload_i64(ctx, stream, &offsets)?,
                    vec![offsets.len() as i64],
                    DeviceDType::I64,
                ),
                (
                    up.upload_i64(ctx, stream, &lens)?,
                    vec![n as i64],
                    DeviceDType::I64,
                ),
            ))
        } else {
            None
        };
        let nulls = if o.nullable {
            let bytes: Vec<u8> = c.nulls.iter().map(|&b| b as u8).collect();
            Some((
                up.upload(ctx, stream, &bytes)?,
                vec![n as i64],
                DeviceDType::Bool,
            ))
        } else {
            None
        };
        parts.push((values, ragged, c.rows, nulls));
    }
    let ready = Arc::new(ctx.new_event(None)?);
    ready.record(stream)?;
    let tensor = |(buf, shape, dtype): (CudaSlice<u8>, Vec<i64>, DeviceDType)| {
        DeviceTensor::owned(
            ctx.clone(),
            buf,
            stream.clone(),
            shape,
            None,
            dtype,
            ready.clone(),
        )
    };
    Ok(parts
        .into_iter()
        .map(|(v, r, rows, m)| DeviceOutput {
            values: tensor(v),
            ragged: r.map(|(a, b)| (tensor(a), tensor(b))),
            rows,
            nulls: m.map(tensor),
        })
        .collect())
}

/// Upload a decoded step to a GPU lane's stream, after sizing its staging (when the lane sizes it) to `held` steps
/// of this one's bytes: its outputs move to [`DecodedStep::device`].
fn upload_step<D: CpuDecoder + ?Sized>(
    mut s: DecodedStep,
    dec: &D,
    gpu: &LaneGpu,
    held: usize,
    up: &mut Uploads,
    pool: &ValuePool,
) -> Result<DecodedStep> {
    let bytes: usize = s
        .decoded
        .columns
        .iter()
        .map(|c| region_bytes(c.values.as_bytes().len()))
        .sum();
    gpu.staging.hold(held.saturating_mul(bytes));
    gpu.ctx.bind_to_thread()?;
    let decoded = Decoded {
        columns: std::mem::take(&mut s.decoded.columns),
        failed: Vec::new(),
    };
    s.device = upload_outputs(
        decoded,
        dec.outputs(),
        s.rows.len(),
        &gpu.ctx,
        &gpu.stream,
        up,
        pool,
    )?;
    Ok(s)
}

/// A step's real uses and their bytes (None: unreadable).
struct ReadStep {
    step: u64,
    /// The real examples: a prefix of `uses` (the rest: padding slots kept for a join).
    valid: usize,
    uses: Vec<RowUse>,
    bufs: Vec<Option<forebay_core::Buf>>,
}

/// The decode threads, as [`forebay_source::decoder::decode_batch`] spreads items over them.
struct Pool(rayon::ThreadPool);

impl Parallel for Pool {
    fn for_each<T: Send, F: Fn(usize, &mut T) + Sync>(&self, work: &mut [T], f: F) {
        use rayon::prelude::*;
        self.0
            .install(|| work.par_iter_mut().enumerate().for_each(|(i, w)| f(i, w)));
    }
}

/// Decode one step's items and resolve its failures under `policy`: a failed example is replaced, whole, by another
/// of the step (outputs and identity alike); a step whose every example failed fails, or is delivered with its
/// failed examples zeroed (a failed item's slots are zeros and it has no rows). An example whose bytes were read and
/// do not decode is recorded in `log`.
#[allow(clippy::too_many_arguments)]
pub fn decode_step<D: CpuDecoder + ?Sized, P: Parallel, B: Buffers + ?Sized>(
    dec: &D,
    par: &P,
    buffers: &B,
    policy: Policy,
    step: u64,
    uses: &[RowUse],
    bufs: &[Option<impl AsRef<[u8]>>],
    log: &FailureLog,
    spans: Option<&Spans>,
) -> Result<DecodedStep> {
    let items: Vec<Option<Item<'_>>> = uses
        .iter()
        .zip(bufs)
        .map(|(u, b)| {
            b.as_ref().map(|b| {
                Item::new(b.as_ref(), u.row, u.draw).with_span(spans.map(|s| s.of(u.row, u.draw)))
            })
        })
        .collect();
    // (failed items keep what they measured until the step settles: a replacement then copies each output once)
    let mut decoded = forebay_source::decoder::decode_items_in(dec, &items, par, buffers)
        .map_err(|e| Error::Other(format!("decoder: {e}")))?;
    for (i, why) in decoded.failed.iter().enumerate() {
        if let (Some(why), Some(_)) = (why, &bufs[i]) {
            log.record(step, uses[i].row, Why::decode(why));
        }
    }
    let failed = decoded.failures();
    let n = uses.len();
    let mut uses = uses.to_vec();
    let failures = forebay_source::example::failed_examples(&failed, n);
    let mut zeroed = Vec::new();
    let settled = forebay_source::example::settle(&failed, n, policy, "decoder", step)?;
    match settled {
        forebay_source::example::Resolution::Intact | forebay_source::example::Resolution::Lost => {
            decoded.clear_failed(dec.outputs(), buffers);
        }
        forebay_source::example::Resolution::Zeroed => {
            decoded.clear_failed(dec.outputs(), buffers);
            zeroed = (0..n).filter(|&i| failed[i]).collect();
        }
        forebay_source::example::Resolution::Substituted(src) => {
            decoded.substitute(dec.outputs(), &src, buffers);
            uses = forebay_source::example::gather(&uses, Some(&src));
        }
    }
    Ok(DecodedStep {
        step,
        valid: n,
        rows: uses.iter().map(|u| u.row).collect(),
        positions: uses.iter().map(|u| u.position).collect(),
        epochs: uses.iter().map(|u| u.epoch).collect(),
        draws: uses.iter().map(|u| u.draw).collect(),
        failures,
        zeroed,
        decoded,
        device: Vec::new(),
    })
}

/// A step decoded under [`forebay_source::example::Policy::Report`], as a join's part: its failed items keep their
/// slots (zeros, no rows) until the join decides. A gather rebuilds each output from the donors, so a ragged output can
/// grow: its new buffer is charged to the join's [`Recovery`] before it is allocated.
pub struct ReportedStep {
    pub key: GroupKey,
    pub step: DecodedStep,
    pub outputs: Vec<forebay_source::decoder::Output>,
}

impl forebay_source::Batch for ReportedStep {
    fn step(&self) -> u64 {
        self.step.step
    }

    fn valid(&self) -> usize {
        self.step.valid
    }
}

impl JoinPart for ReportedStep {
    type Delivered = DecodedStep;
    type Error = Error;

    fn key(&self) -> GroupKey {
        self.key
    }

    fn slots(&self) -> usize {
        self.step.positions.len()
    }

    fn positions(&self) -> &[u64] {
        &self.step.positions
    }

    fn failed_slots(&self) -> &[usize] {
        &self.step.zeroed
    }

    fn resolve(self, d: Decision<'_>, cx: &mut Recovery) -> Result<DecodedStep> {
        use forebay_source::example::gather;
        let ReportedStep {
            mut step, outputs, ..
        } = self;
        step.failures = 0;
        if !step.device.is_empty() {
            // (uploaded by the decode thread: resolved on the device, on the outputs' stream)
            resolve_on_device(&mut step.device, &outputs, d, step.rows.len(), cx)?;
            if let Decision::Gather(src) = d {
                step.rows = gather(&step.rows, Some(src));
                step.positions = gather(&step.positions, Some(src));
                step.epochs = gather(&step.epochs, Some(src));
                step.draws = gather(&step.draws, Some(src));
            }
            step.zeroed = match d {
                Decision::Zero(slots) => slots.to_vec(),
                _ => Vec::new(),
            };
            return Ok(step);
        }
        match d {
            Decision::Keep => step.zeroed.clear(),
            Decision::Zero(slots) => {
                step.decoded.failed = (0..step.rows.len())
                    .map(|i| slots.contains(&i).then(String::new))
                    .collect();
                step.decoded
                    .clear_failed(&outputs, &forebay_source::decoder::Fresh);
                step.zeroed = slots.to_vec();
            }
            Decision::Gather(src) => {
                // The gathered outputs' bytes, from the donors' lengths, before anything is allocated.
                let mut need = 0usize;
                for (c, o) in step.decoded.columns.iter().zip(&outputs) {
                    let unit = o.elements() * o.dtype.size();
                    let units = if o.is_ragged() {
                        src.iter()
                            .try_fold(0usize, |a, &j| a.checked_add(c.rows[j]))
                    } else {
                        Some(src.len())
                    };
                    need = units
                        .and_then(|u| u.checked_mul(unit))
                        .and_then(|b| b.checked_add(need))
                        .ok_or_else(|| {
                            Error::Other("decoder: replacement size overflows".into())
                        })?;
                }
                cx.charge(need)
                    .map_err(|e| Error::Other(format!("decoder: {e}")))?;
                step.decoded
                    .substitute(&outputs, src, &forebay_source::decoder::Fresh);
                step.rows = gather(&step.rows, Some(src));
                step.positions = gather(&step.positions, Some(src));
                step.epochs = gather(&step.epochs, Some(src));
                step.draws = gather(&step.draws, Some(src));
                step.zeroed.clear();
            }
        }
        Ok(step)
    }
}

/// Resolve a reported step's outputs uploaded to the device with `d`, as [`ReportedStep::resolve`] resolves host
/// outputs: a gather copies each failed slot's fixed values and null flag from its donor in place, and rebuilds a
/// ragged output from the donors' rows (its new values charged to `cx` before they are allocated); `Zero` zeroes its
/// slots' fixed values and gives them no rows in a ragged output.
fn resolve_on_device(
    device: &mut [DeviceOutput],
    outputs: &[forebay_source::decoder::Output],
    d: Decision<'_>,
    n: usize,
    cx: &mut Recovery,
) -> Result<()> {
    match d {
        Decision::Keep => {}
        Decision::Zero(slots) => {
            for (out, o) in device.iter_mut().zip(outputs) {
                let unit = o.elements() * o.dtype.size();
                if o.is_ragged() {
                    let donors: Vec<Option<usize>> =
                        (0..n).map(|i| (!slots.contains(&i)).then_some(i)).collect();
                    regather(out, &donors, unit)?;
                } else {
                    out.values.zero_slots(slots, unit)?;
                }
                if let Some(m) = &mut out.nulls {
                    m.zero_slots(slots, 1)?;
                }
            }
        }
        Decision::Gather(src) => {
            let moves: Vec<(usize, usize)> = (0..src.len())
                .filter(|&i| src[i] != i)
                .map(|i| (i, src[i]))
                .collect();
            let mut need = 0usize;
            for (out, o) in device.iter().zip(outputs) {
                if o.is_ragged() {
                    let unit = o.elements() * o.dtype.size();
                    need = src
                        .iter()
                        .try_fold(0usize, |a, &j| a.checked_add(out.rows[j]))
                        .and_then(|u| u.checked_mul(unit))
                        .and_then(|b| b.checked_add(need))
                        .ok_or_else(|| {
                            Error::Other("decoder: replacement size overflows".into())
                        })?;
                }
            }
            cx.charge(need)
                .map_err(|e| Error::Other(format!("decoder: {e}")))?;
            for (out, o) in device.iter_mut().zip(outputs) {
                let unit = o.elements() * o.dtype.size();
                if o.is_ragged() {
                    let donors: Vec<Option<usize>> = src.iter().map(|&j| Some(j)).collect();
                    regather(out, &donors, unit)?;
                } else {
                    out.values.copy_slots(&moves, unit)?;
                }
                if let Some(m) = &mut out.nulls {
                    m.copy_slots(&moves, 1)?;
                }
            }
        }
    }
    Ok(())
}

/// Rebuild a ragged device output, slot `i` holding the rows of slot `donors[i]` (None: no rows) of `unit` bytes.
fn regather(out: &mut DeviceOutput, donors: &[Option<usize>], unit: usize) -> Result<()> {
    let mut at = Vec::with_capacity(out.rows.len());
    let mut off = 0usize;
    for &r in &out.rows {
        at.push(off);
        off += r;
    }
    let rows: Vec<usize> = donors
        .iter()
        .map(|d| d.map_or(0, |j| out.rows[j]))
        .collect();
    let ranges: Vec<(usize, usize)> = donors
        .iter()
        .flatten()
        .map(|&j| (at[j] * unit, out.rows[j] * unit))
        .collect();
    let mut shape = out.values.shape.clone();
    shape[0] = rows.iter().sum::<usize>() as i64;
    out.values = out.values.gathered(&ranges, shape)?;
    let lens: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
    let mut offsets = vec![0i64];
    offsets.extend(lens.iter().scan(0, |a, r| {
        *a += r;
        Some(*a)
    }));
    out.ragged = Some((
        out.values.sibling_i64(&offsets)?,
        out.values.sibling_i64(&lens)?,
    ));
    out.rows = rows;
    Ok(())
}

/// Where a step's output values go: on a lane that uploads to a GPU, into its pinned [`Staging`] (decoded in place
/// and copied to the device from there); otherwise, and past the staging's cap, into host buffers given back by the
/// consumer and reused by later steps: a step's values are zeroed in place and allocate only when a buffer is short.
/// It keeps at most `keep` host buffers; more are freed.
pub struct ValuePool {
    free: Mutex<Vec<Values>>,
    keep: usize,
    staging: Option<Arc<Staging>>,
}

impl ValuePool {
    /// Host buffers, `keep` of them reused.
    pub fn new(keep: usize) -> Self {
        ValuePool {
            free: Mutex::new(Vec::with_capacity(keep)),
            keep,
            staging: None,
        }
    }

    /// Values in `staging` while it has room, else host buffers as [`ValuePool::new`].
    pub fn pinned(keep: usize, staging: Arc<Staging>) -> Self {
        ValuePool {
            staging: Some(staging),
            ..ValuePool::new(keep)
        }
    }

    /// Give `v` back once nothing reads it (lent values go back to their staging when dropped).
    pub fn give(&self, v: Values) {
        if v.capacity() == 0 || matches!(v, Values::Lent(_)) {
            return;
        }
        let mut f = self.free.lock().unwrap();
        if f.len() < self.keep {
            f.push(v);
        }
    }

    /// Buffers held for reuse.
    pub fn held(&self) -> usize {
        self.free.lock().unwrap().len()
    }
}

impl Buffers for ValuePool {
    fn zeros(&self, dtype: DType, n: usize) -> Values {
        if let Some(st) = &self.staging
            && n > 0
            && let Some(mem) = st.lend(n * dtype.size())
            && let Ok(l) = Lent::zeros(dtype, n, mem)
        {
            return Values::Lent(l);
        }
        let got = {
            let mut f = self.free.lock().unwrap();
            // (the smallest buffer of the dtype that fits, else its largest: it grows once)
            let fits = f
                .iter()
                .enumerate()
                .filter(|(_, v)| v.dtype() == dtype && v.capacity() >= n)
                .min_by_key(|(_, v)| v.capacity())
                .map(|(i, _)| i);
            let any = || {
                f.iter()
                    .enumerate()
                    .filter(|(_, v)| v.dtype() == dtype)
                    .max_by_key(|(_, v)| v.capacity())
                    .map(|(i, _)| i)
            };
            fits.or_else(any).map(|i| f.swap_remove(i))
        };
        match got {
            Some(mut v) => {
                v.rezero(n);
                v
            }
            None => Values::zeros(dtype, n),
        }
    }
}

/// A decoder bound to its data: the decoder, its row source and how it runs. [`Start`] it with a feed of row groups
/// ([`PreparedItems::feed`]: the plan's own, from the configured step; or a join's tap).
pub struct PreparedItems<D> {
    dec: Arc<D>,
    src: Arc<RowSource>,
    start_step: u64,
    threads: usize,
    lookahead: usize,
    steps_in_flight: usize,
    failures: Policy,
    failure_log: FailureLog,
    gpu: Option<LaneGpu>,
    spans: Option<Spans>,
    rank: u64,
}

impl<D: CpuDecoder + 'static> PreparedItems<D> {
    /// Open the row source of `cfg.rows` (the plan, the manifest, the reads) for `dec`.
    pub fn new(dec: D, cfg: ItemConfig) -> Result<Self> {
        Self::open(|_| Ok(dec), cfg)
    }

    /// Open the row source of `cfg.rows`, then the decoder `dec` makes for it (from its manifest's kinds).
    pub fn open(dec: impl FnOnce(&RowSource) -> Result<D>, cfg: ItemConfig) -> Result<Self> {
        let rank = cfg.rows.rank.rank;
        let src = RowSource::new(cfg.rows)?;
        Ok(PreparedItems {
            dec: Arc::new(dec(&src)?),
            src: Arc::new(src),
            start_step: cfg.start_step,
            threads: cfg.threads,
            lookahead: cfg.lookahead,
            steps_in_flight: cfg.steps_in_flight,
            failures: cfg.failures,
            failure_log: cfg.failure_log,
            gpu: cfg.gpu,
            spans: cfg.spans,
            rank,
        })
    }

    /// The plan's groups from the configured first step.
    pub fn feed(&self) -> PlanFeed<RowGroups> {
        PlanFeed::new(self.src.groups().clone(), self.start_step)
    }

    /// The row source that plans and reads the steps.
    pub fn source(&self) -> &RowSource {
        &self.src
    }
}

/// Steps that take this long to decode are decoded `steps_in_flight` at a time: their threads would wait for the
/// slowest item of each. A shorter step keeps the pool busy and its memory in the caches, and one beside it only
/// competes for both.
const LONG: Duration = Duration::from_millis(2);

/// How often a waiting `next_batch` looks at the stop handle.
const POLL: Duration = Duration::from_millis(5);

impl<D, F> Start<F> for PreparedItems<D>
where
    D: CpuDecoder + 'static,
    F: ReadyFeed<Selection = RowSelection> + Send + 'static,
    F::Handle: Send + 'static,
    Error: From<F::Error>,
{
    type Running = ItemEngine<D>;

    fn start(self, feed: F) -> Result<ItemEngine<D>> {
        let PreparedItems {
            dec,
            src,
            threads,
            lookahead,
            steps_in_flight,
            failures,
            failure_log,
            gpu,
            spans,
            rank,
            ..
        } = self;
        let generation = feed.generation();
        let stop = Stop::new();
        let pool = Pool(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .thread_name(|i| format!("forebay-decode-{i}"))
                .build()
                .map_err(|e| Error::Other(format!("decode threads: {e}")))?,
        );
        let mut handles = Vec::new();
        // Reader k reads the groups k, k + n, k + 2n, ... of the feed, and the decode thread takes reader k % n's
        // next read: n steps read at once, taken back in step order. A reader that needs a later group than the feed
        // has reached takes the ones before it and holds them for their readers ([`Deal`]): no reader waits for
        // another to plan.
        let n = steps_in_flight.max(1);
        let padded = failures == Policy::Report;
        let deal = Arc::new(Mutex::new(Deal::new(feed)));
        let mut reads = Vec::with_capacity(n);
        for k in 0..n {
            let (rtx, rrx) = sync_channel::<Result<ReadStep>>(1);
            let (src, deal, stop) = (src.clone(), deal.clone(), stop.clone());
            let log = failure_log.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("forebay-decode-io-{k}"))
                    .spawn(move || {
                        for i in (k as u64..).step_by(n) {
                            if stop.is_stopped() {
                                return;
                            }
                            let Some(g) = deal.lock().unwrap().take(i) else {
                                return;
                            };
                            let got = g.and_then(|g| read_group(&src, g.borrow(), padded, &log));
                            let end = got.is_err();
                            if rtx.send(got).is_err() || end {
                                return;
                            }
                        }
                    })?,
            );
            reads.push(rrx);
        }
        let (tx, rx) = sync_channel::<Result<DecodedStep>>(lookahead.max(1));
        // (the steps decoded ahead, read, decoding and held by the consumer: each output's buffers of a few steps)
        let keep = (lookahead.max(1) + n + 4) * dec.outputs().len();
        let values = Arc::new(match &gpu {
            Some(g) => ValuePool::pinned(keep, g.staging.clone()),
            None => ValuePool::new(keep),
        });
        // (what a GPU lane's staging is sized to hold: the steps decoded ahead, decoding, uploading and held)
        let held = lookahead.max(1) + n + 2;
        let decode = {
            let (dec, values, log, spans) = (
                dec.clone(),
                values.clone(),
                failure_log.clone(),
                spans.clone(),
            );
            Arc::new(move |r: ReadStep| -> Result<(DecodedStep, Duration)> {
                let _span = forebay_core::trace::span(c"decode.step");
                let from = Instant::now();
                let mut s = decode_step(
                    &*dec,
                    &pool,
                    &*values,
                    failures,
                    r.step,
                    &r.uses,
                    &r.bufs,
                    &log,
                    spans.as_ref(),
                )?;
                s.valid = r.valid;
                Ok((s, from.elapsed()))
            })
        };
        // Helper k decodes the long steps of reader k, beside the other helpers' (none for one step at a time).
        let mut helpers = Vec::new();
        for k in 0..if n > 1 { n } else { 0 } {
            let (jtx, jrx) = sync_channel::<Result<ReadStep>>(1);
            let (dtx, drx) = sync_channel(1);
            let decode = decode.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("forebay-decode-step-{k}"))
                    .spawn(move || {
                        while let Ok(got) = jrx.recv() {
                            if dtx.send(got.and_then(&*decode)).is_err() {
                                return;
                            }
                        }
                    })?,
            );
            helpers.push((jtx, drx));
        }
        let (dec2, stop2, values2) = (dec.clone(), stop.clone(), values.clone());
        handles.push(
            std::thread::Builder::new()
                .name("forebay-decode".into())
                .spawn(move || {
                    // (dropped when the thread ends: the copies in flight finish first)
                    let mut uploads = Uploads::default();
                    let stopped = || Error::Other("decode: reader stopped".into());
                    // The next step to decode, how many before it the helpers hold, and whether the last was long.
                    let (mut next, mut ahead, mut long) = (0, 0, false);
                    loop {
                        if stop2.is_stopped() {
                            return;
                        }
                        while long && ahead < helpers.len() {
                            let k = next % n;
                            // (a step the helpers hold is delivered before a late read is waited for)
                            let got = match ahead {
                                0 => reads[k].recv().map_err(|_| stopped()).and_then(|r| r),
                                _ => match reads[k].try_recv() {
                                    Ok(got) => got,
                                    Err(_) => break,
                                },
                            };
                            if helpers[k].0.send(got).is_err() {
                                return;
                            }
                            (next, ahead) = (next + 1, ahead + 1);
                        }
                        let out = if ahead > 0 {
                            let k = (next - ahead) % n;
                            ahead -= 1;
                            helpers[k].1.recv().map_err(|_| stopped()).and_then(|r| r)
                        } else {
                            let read = &reads[next % n];
                            next += 1;
                            read.recv()
                                .map_err(|_| stopped())
                                .and_then(|r| r)
                                .and_then(&*decode)
                        };
                        let out = out.and_then(|(s, took)| {
                            long = took >= LONG;
                            match &gpu {
                                Some(g) => upload_step(s, &*dec2, g, held, &mut uploads, &values2),
                                None => Ok(s),
                            }
                        });
                        let end = out.is_err();
                        if tx.send(out).is_err() || end {
                            return;
                        }
                    }
                })?,
        );
        Ok(ItemEngine {
            dec,
            src,
            values,
            rx: Some(rx),
            threads: handles,
            stop,
            failures,
            generation,
            rank,
        })
    }
}

/// A feed's groups dealt by index to readers that each take every n-th group: a reader asking for a group past
/// the feed's position takes the groups before it and holds them for their readers.
struct Deal<F: Feed> {
    feed: F,
    /// The index of the feed's next group.
    next: u64,
    held: std::collections::BTreeMap<u64, Result<F::Handle>>,
    /// The index of the feed's error: no group after it is dealt.
    failed: Option<u64>,
}

impl<F: Feed> Deal<F>
where
    Error: From<F::Error>,
{
    fn new(feed: F) -> Self {
        Deal {
            feed,
            next: 0,
            held: Default::default(),
            failed: None,
        }
    }

    /// Group `i`, once (None: past the feed's error).
    fn take(&mut self, i: u64) -> Option<Result<F::Handle>> {
        if let Some(g) = self.held.remove(&i) {
            return Some(g);
        }
        while self.failed.is_none() && self.next <= i {
            let g = self.feed.take_group().map_err(Error::from);
            if g.is_err() {
                self.failed = Some(self.next);
            }
            self.held.insert(self.next, g);
            self.next += 1;
        }
        self.held.remove(&i)
    }
}

/// Read a group's real examples. `padded`: the step keeps its padding slots after them (a part of a join, whose
/// branches agree on every slot), unread: they decode as failed items, zeroed, and the join ignores them.
fn read_group(
    src: &RowSource,
    g: &Group<RowSelection>,
    padded: bool,
    log: &FailureLog,
) -> Result<ReadStep> {
    src.reading(g.step);
    // (a Last::Partial epoch's last step: only its real examples are read; the rest is padding)
    let sel = &g.selection;
    let valid = g.valid_prefix.min(sel.uses.len());
    let slots = if padded {
        g.slots.min(sel.uses.len())
    } else {
        valid
    };
    let uses = sel.uses[..slots.max(valid)].to_vec();
    let rows: Vec<u64> = uses[..valid].iter().map(|u| u.row).collect();
    let window = sel.window.as_ref().map(|b| (b.epoch, b.window));
    let mut bufs: Vec<Option<forebay_core::Buf>> = src
        .read(&rows, None, window)?
        .into_iter()
        .zip(&rows)
        .map(|(mut r, &row)| r.pop()?.map_err(|e| log.record(g.step, row, e.into())).ok())
        .collect();
    bufs.resize_with(uses.len(), || None);
    Ok(ReadStep {
        step: g.step,
        valid,
        uses,
        bufs,
    })
}

/// A started decoder: steps planned, read and decoded ahead on its own threads, delivered in order
/// ([`Engine::next_batch`]; under [`Policy::Report`], as a join's parts: [`Reports::next_part`]).
pub struct ItemEngine<D> {
    dec: Arc<D>,
    src: Arc<RowSource>,
    /// The output buffers its consumer gives back.
    values: Arc<ValuePool>,
    /// None once finished.
    rx: Option<Receiver<Result<DecodedStep>>>,
    threads: Vec<JoinHandle<()>>,
    stop: Stop,
    failures: Policy,
    generation: u64,
    rank: u64,
}

impl<D: CpuDecoder> ItemEngine<D> {
    /// The row source that plans and reads the steps.
    pub fn source(&self) -> &RowSource {
        &self.src
    }

    /// Where the consumer gives back each step's output values, for later steps.
    pub fn buffers(&self) -> &Arc<ValuePool> {
        &self.values
    }

    /// The decoder.
    pub fn decoder(&self) -> &D {
        &self.dec
    }

    /// The next decoded step, in order (blocking until it is ready or the engine is stopped).
    fn recv(&mut self) -> Result<DecodedStep> {
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| Error::Other("decode: the engine is finished".into()))?;
        let mut stalled = Wait::default();
        loop {
            if self.stop.is_stopped() {
                return Err(Error::Other("decode: stopped".into()));
            }
            match rx.recv_timeout(POLL) {
                Ok(r) => return r,
                Err(RecvTimeoutError::Timeout) => stalled.check(|| "a decoded step".into()),
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("decode engine stopped".into()));
                }
            }
        }
    }
}

impl<D: CpuDecoder> Engine for ItemEngine<D> {
    type Batch = DecodedStep;
    type Error = Error;

    fn next_batch(&mut self) -> Result<DecodedStep> {
        if self.failures == Policy::Report {
            return Err(Error::Other(
                "decode: the engine reports its failures to a join: take its parts (next_part)"
                    .into(),
            ));
        }
        self.recv()
    }

    fn finish(&mut self) -> Result<()> {
        self.stop.stop();
        // (a decode thread waiting to deliver returns once its receiver is gone; the others follow it)
        self.rx = None;
        let mut panicked = None;
        for t in self.threads.drain(..) {
            let name = t.thread().name().unwrap_or("decode").to_string();
            if t.join().is_err() {
                panicked.get_or_insert(name);
            }
        }
        match panicked {
            Some(name) => Err(Error::Other(format!("decode: thread {name} panicked"))),
            None => Ok(()),
        }
    }

    fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }
}

impl<D: CpuDecoder> Reports for ItemEngine<D> {
    type Part = ReportedStep;

    fn next_part(&mut self) -> Result<ReportedStep> {
        if self.failures != Policy::Report {
            return Err(Error::Other(
                "decode: the engine replaces its failures itself: take its batches (next_batch)"
                    .into(),
            ));
        }
        let step = self.recv()?;
        Ok(ReportedStep {
            key: GroupKey {
                generation: self.generation,
                rank: self.rank,
                step: step.step,
                attempt: 0,
            },
            step,
            outputs: self.dec.outputs().to_vec(),
        })
    }
}

impl<D> Drop for ItemEngine<D> {
    fn drop(&mut self) {
        self.stop.stop();
        self.rx = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// An item engine whatever its decoder: what a binding that opens decoders by name drives (one dynamic call per
/// step).
pub trait ItemRunner: Send {
    /// [`Engine::next_batch`].
    fn next_step(&mut self) -> Result<DecodedStep>;
    /// [`Reports::next_part`] (an engine started to report its failures to a join).
    fn next_part(&mut self) -> Result<ReportedStep>;
    /// [`Engine::finish`].
    fn finish(&mut self) -> Result<()>;
    /// [`Engine::stop_handle`].
    fn stop_handle(&self) -> Stop;
    /// The decoder's outputs.
    fn outputs(&self) -> &[Output];
    /// The row source that plans and reads the steps.
    fn source(&self) -> &RowSource;
    /// [`ItemEngine::buffers`].
    fn buffers(&self) -> Arc<ValuePool>;
}

impl<D: CpuDecoder + 'static> ItemRunner for ItemEngine<D> {
    fn next_step(&mut self) -> Result<DecodedStep> {
        self.next_batch()
    }

    fn next_part(&mut self) -> Result<ReportedStep> {
        Reports::next_part(self)
    }

    fn finish(&mut self) -> Result<()> {
        Engine::finish(self)
    }

    fn stop_handle(&self) -> Stop {
        Engine::stop_handle(self)
    }

    fn outputs(&self) -> &[Output] {
        self.dec.outputs()
    }

    fn source(&self) -> &RowSource {
        &self.src
    }

    fn buffers(&self) -> Arc<ValuePool> {
        self.values.clone()
    }
}

/// A started engine of any decoder joins as its runner: one dynamic call per step.
impl Engine for Box<dyn ItemRunner> {
    type Batch = DecodedStep;
    type Error = Error;

    fn next_batch(&mut self) -> Result<DecodedStep> {
        self.next_step()
    }

    fn finish(&mut self) -> Result<()> {
        ItemRunner::finish(&mut **self)
    }

    fn stop_handle(&self) -> Stop {
        ItemRunner::stop_handle(&**self)
    }
}

impl Reports for Box<dyn ItemRunner> {
    type Part = ReportedStep;

    fn next_part(&mut self) -> Result<ReportedStep> {
        ItemRunner::next_part(&mut **self)
    }
}

/// The decoder of a column's stored bytes, as they are: one ragged `uint8` output named after the column, a sample's
/// bytes per row of it. forebay's own (not a build's listed decoder): the engine of `raw_bytes`.
pub struct RawBytes(Vec<Output>);

impl CpuDecoder for RawBytes {
    fn outputs(&self) -> &[Output] {
        &self.0
    }

    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> forebay_source::decoder::Outcome {
        rows[0] = item.bytes.len();
        Ok(())
    }

    fn decode(
        &self,
        item: &Item<'_>,
        out: &mut forebay_source::decoder::Slots<'_>,
    ) -> forebay_source::decoder::Outcome {
        out.get::<u8>(0)?.copy_from_slice(item.bytes);
        Ok(())
    }
}

/// [`RawBytes`] as a registration: any column, any kind.
pub static RAW_BYTES: Registration<RawBytes> = Registration::new(
    "raw_bytes",
    "a column's stored bytes, as they are",
    |spec| Ok(RawBytes(vec![Output::ragged(&spec.column, DType::U8, &[])])),
);

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{DecodeError, Fresh, Outcome, Sequential, Slots};
    use forebay_source::example::{OnFailure, Policy};

    /// One i64 per item: its first byte; a first byte of 0 is corrupt.
    struct First(Vec<Output>);

    impl CpuDecoder for First {
        fn outputs(&self) -> &[Output] {
            &self.0
        }
        fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
            match item.bytes.first() {
                Some(0) | None => Err(DecodeError::Corrupt("zero".into())),
                Some(&b) => {
                    out.get::<i64>(0)?[0] = b as i64;
                    Ok(())
                }
            }
        }
    }

    fn uses(n: u64) -> Vec<RowUse> {
        (0..n)
            .map(|i| RowUse {
                row: 10 + i,
                position: 100 + i,
                epoch: 0,
                copy: 0,
                draw: 1000 + i,
            })
            .collect()
    }

    fn buf(b: &[u8]) -> Option<Vec<u8>> {
        Some(b.to_vec())
    }

    /// Each item's span start, in milliseconds (NaN without a span).
    struct SpanStart(Vec<Output>);

    impl CpuDecoder for SpanStart {
        fn outputs(&self) -> &[Output] {
            &self.0
        }
        fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
            out.get::<f64>(0)?[0] = item.span.map_or(f64::NAN, |s| s.start * 1000.0);
            Ok(())
        }
    }

    /// Under the plan's spans, each item covers the span its draw key and its row's duration give, as the audio
    /// engine cuts it ([`forebay_plan::augment::span_start`]); without them, no span.
    #[test]
    fn items_cover_the_span_their_draw_gives() {
        let dec = SpanStart(vec![Output::fixed("start", DType::F64, &[])]);
        let bufs = [buf(&[1]), buf(&[1]), buf(&[1]), buf(&[1])];
        let mut durations = vec![0.0; 14];
        durations[10..].copy_from_slice(&[10.0, 3.0, 0.5, f64::NAN]);
        let spans = Spans {
            seconds: 2.0,
            durations: Arc::new(durations),
        };
        let starts = |spans: Option<&Spans>| {
            let s = decode_step(
                &dec,
                &Sequential,
                &Fresh,
                Policy::default(),
                0,
                &uses(4),
                &bufs,
                &FailureLog::default(),
                spans,
            )
            .unwrap();
            match &s.decoded.columns[0].values {
                Values::F64(v) => v.clone(),
                other => panic!("{other:?}"),
            }
        };
        let got = starts(Some(&spans));
        for (i, (&ms, d)) in got.iter().zip([10.0, 3.0, 0.5, f64::NAN]).enumerate() {
            let want = forebay_plan::augment::span_start(1000 + i as u64, d, 2.0) * 1000.0;
            assert_eq!(ms, want);
        }
        // (a row of 10 s starts within its first 8 s; rows no longer than the span, or of unknown length, at 0)
        assert!(got[0] > 0.0 && got[0] < 8000.0 && got[1] < 1000.0);
        assert_eq!(got[2..], [0.0, 0.0]);
        assert!(starts(None).iter().all(|x| x.is_nan()));
    }

    /// A pool lending staging decodes into it while it has room, and into host buffers past it: the values are the
    /// same either way, replacements included.
    #[test]
    fn values_in_staging_or_past_its_cap_decode_alike() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let bufs = [buf(&[5]), buf(&[0]), None, buf(&[7])];
        let want = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            Policy::default(),
            3,
            &uses(4),
            &bufs,
            &FailureLog::default(),
            None,
        )
        .unwrap();
        for cap in [0, 1 << 20] {
            let pool = ValuePool::pinned(4, Staging::new(None, Some(cap)));
            let s = decode_step(
                &dec,
                &Sequential,
                &pool,
                Policy::default(),
                3,
                &uses(4),
                &bufs,
                &FailureLog::default(),
                None,
            )
            .unwrap();
            assert_eq!(
                matches!(s.decoded.columns[0].values, Values::Lent(_)),
                cap > 0
            );
            assert_eq!(s.decoded, want.decoded);
            assert_eq!((s.rows, s.failures), (want.rows.clone(), want.failures));
            pool.give(s.decoded.columns.into_iter().next().unwrap().values);
            assert_eq!(
                pool.held(),
                usize::from(cap == 0),
                "lent values go back to their staging"
            );
        }
    }

    #[test]
    fn a_failed_example_is_replaced_whole_and_counted() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let bufs = [buf(&[5]), buf(&[0]), None, buf(&[7])];
        let s = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            Policy::default(),
            3,
            &uses(4),
            &bufs,
            &FailureLog::default(),
            None,
        )
        .unwrap();
        assert_eq!(s.decoded.columns[0].values, Values::I64(vec![5, 7, 7, 7]));
        assert_eq!(s.rows, vec![10, 13, 13, 13]);
        assert_eq!(s.draws, vec![1000, 1003, 1003, 1003]);
        assert_eq!(s.failures, 2);
    }

    #[test]
    fn a_step_whose_every_example_failed_fails() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let bufs = [buf(&[0]), None];
        let e = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            Policy::default(),
            9,
            &uses(2),
            &bufs,
            &FailureLog::default(),
            None,
        )
        .err()
        .unwrap();
        assert!(
            e.to_string().contains("every sample of step 9 failed"),
            "{e}"
        );
        assert!(e.to_string().contains("on_failure="), "{e}");
    }

    #[test]
    fn a_lost_step_is_delivered_zeroed_with_its_planned_identity() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let deliver = Policy::Settle(OnFailure::ReplaceOrZero);
        let s = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            deliver,
            9,
            &uses(2),
            &[buf(&[0]), None],
            &FailureLog::default(),
            None,
        )
        .unwrap();
        assert_eq!(s.decoded.columns[0].values, Values::I64(vec![0, 0]));
        assert_eq!(s.rows, vec![10, 11]);
        assert_eq!(s.draws, vec![1000, 1001]);
        assert_eq!((s.failures, s.zeroed), (2, vec![0, 1]));
    }
}
