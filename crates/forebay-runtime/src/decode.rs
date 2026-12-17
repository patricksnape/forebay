//! The engine of a decoder of one item at a time on the CPU ([`forebay_source::decoder::CpuDecoder`]):
//! [`ItemEngine<D>`].
//!
//! A [`PreparedItems<D>`] is a decoder of type `D` bound to its data: the row source (the plan's
//! [`crate::group::RowGroups`], so previews and plan views walk the same groups, and the reads). Started with a feed of
//! row groups ([`Start`]), it becomes an [`ItemEngine<D>`]: `steps_in_flight` reader threads each take every n-th
//! group from the feed and read its items (coalesced reads, a window plan's from its resident window), a decode
//! thread takes the reads back in step order, decodes each step on a pool of threads, resolves its failures
//! ([`forebay_source::example`]) and delivers the steps in order, `lookahead` ahead of the consumer. A decoder sees one
//! item at a time and writes into the item's slots of the batch's outputs
//! ([`forebay_source::decoder::decode_batch`]). `D` is a type parameter from the registration to the per-item calls,
//! so they are direct calls.
//!
//! A build lists its decoders as [`Registered`] values (each a [`Registration<D>`]): the only dynamic call is the one
//! that opens and starts the engine, and one per step through [`ItemRunner`].
//!
//! The interface is unstable: decoders are listed by name in forebay's own build.
use std::borrow::Borrow;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use forebay_source::decoder::{
    Buffers, CpuDecoder, DType, Decoded, Item, Output, Parallel, Registration, Spec, Values,
};
use forebay_source::example::Policy;
use forebay_source::{
    Batch, Decision, Engine, Feed, FeedError, Group, GroupKey, JoinPart, ReadyFeed, Recovery,
    Reports, Start, Stop,
};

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
    /// An engine of the decoder opened for `spec`, started on its own plan's groups from `cfg.start_step`.
    fn start(&self, spec: &Spec, cfg: ItemConfig) -> Result<Box<dyn ItemRunner>>;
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

    fn start(&self, spec: &Spec, cfg: ItemConfig) -> Result<Box<dyn ItemRunner>> {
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
        let feed = prepared.feed();
        Ok(Box::new(prepared.start(feed)?))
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
    /// Steps read at once.
    pub steps_in_flight: usize,
    /// What a failed example becomes (see [`forebay_source::example`]).
    pub failures: Policy,
}

/// One delivered step: the slots' examples (after any replacement) and the decoded outputs.
pub struct DecodedStep {
    pub step: u64,
    pub rows: Vec<u64>,
    pub positions: Vec<u64>,
    pub epochs: Vec<u32>,
    pub draws: Vec<u64>,
    /// Examples that failed (replaced, or zeroed).
    pub failures: usize,
    /// Failed examples delivered zeroed, with their planned identity (slots; see [`forebay_source::example`]).
    pub zeroed: Vec<usize>,
    pub decoded: Decoded,
}

impl Batch for DecodedStep {
    fn step(&self) -> u64 {
        self.step
    }

    fn valid(&self) -> usize {
        self.rows.len()
    }
}

/// A step's real uses and their bytes (None: unreadable).
struct ReadStep {
    step: u64,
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
/// failed examples zeroed (a failed item's slots are zeros and it has no rows).
pub fn decode_step<D: CpuDecoder + ?Sized, P: Parallel, B: Buffers + ?Sized>(
    dec: &D,
    par: &P,
    buffers: &B,
    policy: Policy,
    step: u64,
    uses: &[RowUse],
    bufs: &[Option<impl AsRef<[u8]>>],
) -> Result<DecodedStep> {
    let items: Vec<Option<Item<'_>>> = uses
        .iter()
        .zip(bufs)
        .map(|(u, b)| {
            b.as_ref().map(|b| Item {
                bytes: b.as_ref(),
                row: u.row,
                draw: u.draw,
            })
        })
        .collect();
    // (failed items keep what they measured until the step settles: a replacement then copies each output once)
    let mut decoded = forebay_source::decoder::decode_items_in(dec, &items, par, buffers)
        .map_err(|e| Error::Other(format!("decoder: {e}")))?;
    let failed = decoded.failures();
    let n = uses.len();
    let mut uses = uses.to_vec();
    let failures = forebay_source::example::failed_examples(&failed, n);
    let mut zeroed = Vec::new();
    let settled =
        forebay_source::example::settle(&failed, n, policy, "decoder", step).map_err(|e| {
            let why = decoded.failed.iter().flatten().next().cloned();
            Error::Read(format!("{e} ({})", why.unwrap_or_default()))
        })?;
    match settled {
        forebay_source::example::Resolution::Intact | forebay_source::example::Resolution::Lost => {
            decoded.clear_failed(dec.outputs());
        }
        forebay_source::example::Resolution::Zeroed => {
            decoded.clear_failed(dec.outputs());
            zeroed = (0..n).filter(|&i| failed[i]).collect();
        }
        forebay_source::example::Resolution::Substituted(src) => {
            decoded.substitute(dec.outputs(), &src);
            uses = forebay_source::example::gather(&uses, Some(&src));
        }
    }
    Ok(DecodedStep {
        step,
        rows: uses.iter().map(|u| u.row).collect(),
        positions: uses.iter().map(|u| u.position).collect(),
        epochs: uses.iter().map(|u| u.epoch).collect(),
        draws: uses.iter().map(|u| u.draw).collect(),
        failures,
        zeroed,
        decoded,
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
        self.step.rows.len()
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
        match d {
            Decision::Keep => step.zeroed.clear(),
            Decision::ZeroAll => {
                // (a step holds its real items only: every slot is zeroed)
                for (c, o) in step.decoded.columns.iter_mut().zip(&outputs) {
                    if o.is_ragged() {
                        c.values = forebay_source::decoder::Values::zeros(o.dtype, 0);
                        c.rows.iter_mut().for_each(|r| *r = 0);
                    } else {
                        c.values = forebay_source::decoder::Values::zeros(o.dtype, c.values.len());
                    }
                }
                step.zeroed = (0..step.rows.len()).collect();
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
                step.decoded.substitute(&outputs, src);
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

/// Output buffers given back by the consumer of an engine's steps, reused by later steps: a step's values are
/// zeroed in place and allocate only when a buffer is short. It keeps at most `keep` buffers; more are freed.
pub struct ValuePool {
    free: Mutex<Vec<Values>>,
    keep: usize,
}

impl ValuePool {
    pub fn new(keep: usize) -> Self {
        ValuePool {
            free: Mutex::new(Vec::with_capacity(keep)),
            keep,
        }
    }

    /// Give `v` back once nothing reads it.
    pub fn give(&self, v: Values) {
        if v.capacity() == 0 {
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
        let deal = Arc::new(Mutex::new(Deal::new(feed)));
        let mut reads = Vec::with_capacity(n);
        for k in 0..n {
            let (rtx, rrx) = sync_channel::<Result<ReadStep>>(1);
            let (src, deal, stop) = (src.clone(), deal.clone(), stop.clone());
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
                            let got = g.and_then(|g| read_group(&src, g.borrow()));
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
        let values = Arc::new(ValuePool::new(
            (lookahead.max(1) + n + 4) * dec.outputs().len(),
        ));
        let (dec2, stop2, values2) = (dec.clone(), stop.clone(), values.clone());
        handles.push(
            std::thread::Builder::new()
                .name("forebay-decode".into())
                .spawn(move || {
                    for k in 0.. {
                        if stop2.is_stopped() {
                            return;
                        }
                        let got = reads[k % reads.len()]
                            .recv()
                            .map_err(|_| Error::Other("decode: reader stopped".into()))
                            .and_then(|r| r);
                        let out = got.and_then(|r| {
                            let _span = crate::trace::span(c"decode.step");
                            decode_step(
                                &*dec2, &pool, &*values2, failures, r.step, &r.uses, &r.bufs,
                            )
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

/// Read a group's real examples.
fn read_group(src: &RowSource, g: &Group<RowSelection>) -> Result<ReadStep> {
    src.reading(g.step);
    // (a Last::Partial epoch's last step: only its real examples; the rest is padding, never read)
    let sel = &g.selection;
    let uses = sel.uses[..g.valid_prefix.min(sel.uses.len())].to_vec();
    let rows: Vec<u64> = uses.iter().map(|u| u.row).collect();
    let window = sel.window.as_ref().map(|b| (b.epoch, b.window));
    let bufs = src
        .read(&rows, None, window)?
        .into_iter()
        .map(|mut r| r.pop().flatten())
        .collect();
    Ok(ReadStep {
        step: g.step,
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
        loop {
            if self.stop.is_stopped() {
                return Err(Error::Other("decode: stopped".into()));
            }
            match rx.recv_timeout(POLL) {
                Ok(r) => return r,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other("decode lane stopped".into()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{DecodeError, Fresh, Outcome, Sequential, Slots};
    use forebay_source::example::{FailedStep, Policy};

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
        )
        .err()
        .unwrap();
        assert!(
            e.to_string().contains("every example of step 9 failed"),
            "{e}"
        );
        assert!(e.to_string().contains("failed_step="), "{e}");
    }

    #[test]
    fn a_lost_step_is_delivered_zeroed_with_its_planned_identity() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let deliver = Policy::Replace(FailedStep::Deliver);
        let s = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            deliver,
            9,
            &uses(2),
            &[buf(&[0]), None],
        )
        .unwrap();
        assert_eq!(s.decoded.columns[0].values, Values::I64(vec![0, 0]));
        assert_eq!(s.rows, vec![10, 11]);
        assert_eq!(s.draws, vec![1000, 1001]);
        assert_eq!((s.failures, s.zeroed), (2, vec![0, 1]));
    }
}
