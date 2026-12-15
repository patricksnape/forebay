//! The runner of lanes that decode each item on the CPU ([`forebay_source::decoder::CpuDecoder`]).
//!
//! The runner owns everything but the decode: the plan (the row source's [`crate::group::RowGroups`], so previews
//! and plan views walk the same groups), the reads of each step's items (coalesced, several steps in flight, a
//! window plan's from its resident window), a pool of decode threads, the whole-example failure policy
//! ([`forebay_source::example`]) and ordered delivery. A decoder sees one item at a time and writes into the item's
//! slots of the batch's outputs ([`forebay_source::decoder::decode_batch`]).
//!
//! The interface is unstable: decoders are listed by name in forebay's own build.
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use forebay_source::decoder::{CpuDecoder, Decoded, Item, Parallel, Registration, Spec};

use crate::rows::{RowConfig, RowSource, RowUse};
use crate::{Error, Result};
use forebay_source::{Decision, GroupKey, JoinPart, Recovery};

mod npy;
mod tiles;
pub use npy::NPY;
pub use tiles::IMAGE_TILES;

/// The decoders built into the engine.
pub const BUILT_IN: &[Registration] = &[NPY, IMAGE_TILES];

/// The registration named `name` in `registry`, or an error that lists the names there are.
pub fn find<'a>(registry: &'a [Registration], name: &str) -> Result<&'a Registration> {
    registry.iter().find(|r| r.name == name).ok_or_else(|| {
        let names: Vec<&str> = registry.iter().map(|r| r.name).collect();
        Error::Other(format!(
            "no decoder named {name:?} in this build (decoders: {})",
            names.join(", ")
        ))
    })
}

/// Open `spec` with the decoder named `name` in `registry`.
pub fn open(registry: &[Registration], name: &str, spec: &Spec) -> Result<Box<dyn CpuDecoder>> {
    let r = find(registry, name)?;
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

/// What a decode lane runs.
pub struct DecodeConfig {
    /// The plan and reads: `rows.columns` is the decoder's one column.
    pub rows: RowConfig,
    /// The first step delivered.
    pub start_step: u64,
    /// Decode threads.
    pub threads: usize,
    /// Decoded steps held ahead of the consumer.
    pub lookahead: usize,
    /// Steps read at once.
    pub steps_in_flight: usize,
    /// What a failed example becomes (see [`forebay_source::example`]).
    pub failures: forebay_source::example::Policy,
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

/// A step's real uses and their bytes (None: unreadable).
type ReadStep = (u64, Vec<RowUse>, Vec<Option<forebay_core::Buf>>);

/// The decode threads, as [`forebay_source::decoder::decode_batch`] spreads items over them.
struct Pool(rayon::ThreadPool);

impl Parallel for Pool {
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        use rayon::prelude::*;
        self.0.install(|| (0..n).into_par_iter().for_each(f));
    }
}

/// Decode one step's items and resolve its failures under `policy`: a failed example is replaced, whole, by another
/// of the step (outputs and identity alike); a step whose every example failed fails, or is delivered with its
/// failed examples zeroed (a failed item's slots are zeros and it has no rows).
pub fn decode_step(
    dec: &dyn CpuDecoder,
    par: &dyn Parallel,
    policy: forebay_source::example::Policy,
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
    let mut decoded = forebay_source::decoder::decode_batch(dec, &items, par)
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
        }
        forebay_source::example::Resolution::Zeroed => {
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

/// A lane of one decoder: steps planned, read and decoded ahead on its own threads, delivered in order.
pub struct DecodeLane {
    src: Arc<RowSource>,
    rx: Mutex<Receiver<Result<DecodedStep>>>,
}

impl DecodeLane {
    pub fn new(dec: Box<dyn CpuDecoder>, cfg: DecodeConfig) -> Result<Self> {
        let dec: Arc<dyn CpuDecoder> = Arc::from(dec);
        let src = Arc::new(RowSource::new(cfg.rows)?);
        let pool = Pool(
            rayon::ThreadPoolBuilder::new()
                .num_threads(cfg.threads.max(1))
                .thread_name(|i| format!("forebay-decode-{i}"))
                .build()
                .map_err(|e| Error::Other(format!("decode threads: {e}")))?,
        );
        // Reader k reads steps start + k, start + k + n, ...: n steps in flight, taken back in step order.
        let n = cfg.steps_in_flight.max(1) as u64;
        let mut readers: Vec<Receiver<Result<ReadStep>>> = Vec::new();
        for k in 0..n {
            let (tx, rx) = sync_channel::<Result<ReadStep>>(1);
            let src = src.clone();
            std::thread::Builder::new()
                .name(format!("forebay-decode-io-{k}"))
                .spawn(move || read_steps(&src, cfg.start_step + k, n, &tx))?;
            readers.push(rx);
        }
        let (tx, rx) = sync_channel::<Result<DecodedStep>>(cfg.lookahead.max(1));
        std::thread::Builder::new()
            .name("forebay-decode".into())
            .spawn(move || {
                for k in 0.. {
                    let got = readers[k % readers.len()]
                        .recv()
                        .map_err(|_| Error::Other("decode: reader stopped".into()))
                        .and_then(|r| r);
                    let out = got.and_then(|(s, uses, bufs)| {
                        let _span = crate::trace::span(c"decode.step");
                        decode_step(&*dec, &pool, cfg.failures, s, &uses, &bufs)
                    });
                    let stop = out.is_err();
                    if tx.send(out).is_err() || stop {
                        return;
                    }
                }
            })?;
        Ok(DecodeLane {
            src,
            rx: Mutex::new(rx),
        })
    }

    /// The next step, in order (blocking).
    pub fn next(&self) -> Result<DecodedStep> {
        self.rx
            .lock()
            .map_err(|_| Error::Other("decode lane: poisoned".into()))?
            .recv()
            .map_err(|_| Error::Other("decode lane stopped".into()))?
    }

    /// The row source that plans and reads the steps.
    pub fn source(&self) -> &RowSource {
        &self.src
    }
}

/// Read steps `first`, `first + every`, ... until the receiver goes.
fn read_steps(src: &RowSource, first: u64, every: u64, tx: &SyncSender<Result<ReadStep>>) {
    let mut s = first;
    loop {
        let got = (|| {
            let mut uses = src.step(s);
            // (a Last::Partial epoch's last step: only its real examples; the rest is padding, never read)
            uses.truncate(src.valid(s) as usize);
            let rows: Vec<u64> = uses.iter().map(|u| u.row).collect();
            let bufs = src
                .read(&rows, None, src.step_window(s))?
                .into_iter()
                .map(|mut r| r.pop().flatten())
                .collect();
            Ok((s, uses, bufs))
        })();
        let stop = got.is_err();
        if tx.send(got).is_err() || stop {
            return;
        }
        s += every;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{DType, DecodeError, Outcome, Output, Sequential, Slots, Values};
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
        let s = decode_step(&dec, &Sequential, Policy::default(), 3, &uses(4), &bufs).unwrap();
        assert_eq!(s.decoded.columns[0].values, Values::I64(vec![5, 7, 7, 7]));
        assert_eq!(s.rows, vec![10, 13, 13, 13]);
        assert_eq!(s.draws, vec![1000, 1003, 1003, 1003]);
        assert_eq!(s.failures, 2);
    }

    #[test]
    fn a_step_whose_every_example_failed_fails() {
        let dec = First(vec![Output::fixed("x", DType::I64, &[])]);
        let bufs = [buf(&[0]), None];
        let e = decode_step(&dec, &Sequential, Policy::default(), 9, &uses(2), &bufs)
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
        let s = decode_step(&dec, &Sequential, deliver, 9, &uses(2), &[buf(&[0]), None]).unwrap();
        assert_eq!(s.decoded.columns[0].values, Values::I64(vec![0, 0]));
        assert_eq!(s.rows, vec![10, 11]);
        assert_eq!(s.draws, vec![1000, 1001]);
        assert_eq!((s.failures, s.zeroed), (2, vec![0, 1]));
    }

    /// A ragged npy step of four items: rows [1, 2, 0, 4] (7 values) with item 2 corrupt.
    fn npy_step() -> (DecodedStep, Vec<Output>) {
        use forebay_source::decoder::{Spec, Value};
        let spec = Spec::new("emb").with("dtype", Value::Str("float32".into()));
        let dec = (NPY.open)(&spec).unwrap();
        let arr = |n: usize, v: f32| {
            let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({n},), }}");
            while (10 + h.len() + 1) % 64 != 0 {
                h.push(' ');
            }
            h.push('\n');
            let mut b = b"\x93NUMPY\x01\x00".to_vec();
            b.extend_from_slice(&(h.len() as u16).to_le_bytes());
            b.extend_from_slice(h.as_bytes());
            (0..n).for_each(|_| b.extend_from_slice(&v.to_le_bytes()));
            b
        };
        let bufs = [
            Some(arr(1, 1.0)),
            Some(arr(2, 2.0)),
            Some(b"bad".to_vec()),
            Some(arr(4, 4.0)),
        ];
        let s = decode_step(&*dec, &Sequential, Policy::Report, 0, &uses(4), &bufs).unwrap();
        (s, dec.outputs().to_vec())
    }

    #[test]
    fn a_reported_ragged_step_grows_within_the_recovery_allowance_and_fails_beyond_it() {
        let key = GroupKey {
            generation: 1,
            rank: 0,
            step: 0,
            attempt: 0,
        };
        let (s, outputs) = npy_step();
        assert_eq!(
            (s.zeroed.clone(), s.decoded.columns[0].offsets()),
            (vec![2], vec![0, 1, 3, 3, 7])
        );
        // The join's decision: every slot takes slot 3 (slots 0 and 1 failed in other sources).
        let part = ReportedStep {
            key,
            step: s,
            outputs: outputs.clone(),
        };
        assert_eq!(part.failed_slots(), &[2]);
        let mut cx = Recovery::new(64);
        let got = part
            .resolve(Decision::Gather(&[3, 3, 3, 3]), &mut cx)
            .unwrap();
        let c = &got.decoded.columns[0];
        assert_eq!(c.offsets(), vec![0, 4, 8, 12, 16]);
        assert_eq!(c.values, Values::F32(vec![4.0; 16]));
        assert_eq!((got.rows, cx.peak()), (vec![13; 4], 64));
        // 16 float32 values need 64 bytes: an allowance of 63 refuses before allocating.
        let part = ReportedStep {
            key,
            step: npy_step().0,
            outputs,
        };
        let e = part
            .resolve(Decision::Gather(&[3, 3, 3, 3]), &mut Recovery::new(63))
            .err()
            .unwrap();
        assert!(
            e.to_string().contains("needs 64 bytes") && e.to_string().contains("63 bytes"),
            "{e}"
        );
    }

    #[test]
    fn unknown_names_list_the_decoders() {
        let e = find(BUILT_IN, "nope").err().unwrap().to_string();
        assert!(e.contains("decoders: npy"), "{e}");
    }
}
