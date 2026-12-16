//! The decoders built into the engine, on the CPU decoder extension point ([`forebay_source::decoder`]); the
//! runner that runs them is [`forebay_runtime::decode`].
use forebay_runtime::decode::Registered;

mod npy;
mod tiles;
pub use npy::NPY;
pub use tiles::IMAGE_TILES;

/// The decoders built into the engine.
pub const BUILT_IN: &[&dyn Registered] = &[&NPY, &IMAGE_TILES];

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_runtime::decode::{DecodedStep, ReportedStep, decode_step, find};
    use forebay_runtime::rows::RowUse;
    use forebay_source::decoder::{CpuDecoder, Fresh, Output, Sequential, Values};
    use forebay_source::example::Policy;
    use forebay_source::{Decision, GroupKey, JoinPart, Recovery};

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
        let s = decode_step(
            &dec,
            &Sequential,
            &Fresh,
            Policy::Report,
            0,
            &uses(4),
            &bufs,
        )
        .unwrap();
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

    mod engine {
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        use arrow::array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
        use arrow::datatypes::Schema;
        use forebay_manifest::{ManifestWriter, Meta, location_fields};
        use forebay_runtime::decode::{DecodedStep, ItemConfig, ItemEngine, PreparedItems};
        use forebay_runtime::rows::RowConfig;
        use forebay_source::decoder::{
            CpuDecoder, DType, DecodeError, Item, Outcome, Output, Slots, Values,
        };
        use forebay_source::example::{FailedStep, Policy};
        use forebay_source::{Engine, JoinPart, Reports, Start};

        /// A dataset of one blob column `x`, row `i`'s value `blobs[i]`, under a fresh directory.
        fn dataset(name: &str, blobs: &[Vec<u8>]) -> PathBuf {
            let dir =
                std::env::temp_dir().join(format!("forebay-items-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let root = forebay_manifest::store_root(dir.to_str().unwrap());
            std::fs::write(dir.join("0.bin"), blobs.concat()).unwrap();
            let mut at = 0u64;
            let offsets: Vec<u64> = blobs
                .iter()
                .map(|b| {
                    at += b.len() as u64;
                    at - b.len() as u64
                })
                .collect();
            let n = blobs.len();
            let schema = Arc::new(Schema::new(location_fields("x").to_vec()));
            let cols: Vec<ArrayRef> = vec![
                Arc::new(UInt32Array::from(vec![0u32; n])),
                Arc::new(UInt64Array::from(offsets)),
                Arc::new(UInt32Array::from_iter_values(
                    blobs.iter().map(|b| b.len() as u32),
                )),
            ];
            let mut w = ManifestWriter::create(dir.join("_forebay"), schema.clone()).unwrap();
            w.write(&RecordBatch::try_new(schema, cols).unwrap())
                .unwrap();
            let meta = Meta {
                format_version: 0,
                dataset_uri: dir.to_str().unwrap().into(),
                dataset_version: 1,
                blob_columns: vec!["x".into()],
                scalar_columns: vec![],
                rows: 0,
                builder: "test".into(),
                ..Default::default()
            };
            w.finish(&[format!("{root}/0.bin")], &[(0, 0, n as u64)], meta)
                .unwrap();
            dir
        }

        /// One i64 per item, its first byte; a first byte of 0 is corrupt. While `gate` is closed, decode waits.
        struct First {
            outputs: Vec<Output>,
            gate: Arc<AtomicBool>,
        }

        impl First {
            fn new() -> Self {
                First {
                    outputs: vec![Output::fixed("x", DType::I64, &[])],
                    gate: Arc::new(AtomicBool::new(true)),
                }
            }
        }

        impl CpuDecoder for First {
            fn outputs(&self) -> &[Output] {
                &self.outputs
            }

            fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
                while !self.gate.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                match item.bytes.first() {
                    Some(0) | None => Err(DecodeError::Corrupt("zero".into())),
                    Some(&b) => {
                        out.get::<i64>(0)?[0] = b as i64;
                        Ok(())
                    }
                }
            }
        }

        /// Row `r`'s value: `r + 1`, or 0 (corrupt) where `bad(r)`.
        fn blobs(n: u64, bad: impl Fn(u64) -> bool) -> Vec<Vec<u8>> {
            (0..n)
                .map(|r| vec![if bad(r) { 0 } else { r as u8 + 1 }])
                .collect()
        }

        /// Batches of 4 rows of `dir`, shuffled, or in storage order (`ordered`).
        fn config(dir: &std::path::Path, start_step: u64, failures: Policy) -> ItemConfig {
            ordered(dir, start_step, failures, forebay_plan::Shuffle::GLOBAL)
        }

        fn ordered(
            dir: &std::path::Path,
            start_step: u64,
            failures: Policy,
            shuffle: forebay_plan::Shuffle,
        ) -> ItemConfig {
            let mut rows = RowConfig::new(dir.to_str().unwrap(), 4, vec!["x".into()]);
            rows.shuffle = shuffle;
            ItemConfig {
                rows,
                start_step,
                threads: 3,
                lookahead: 2,
                steps_in_flight: 3,
                failures,
            }
        }

        fn started(dec: First, cfg: ItemConfig) -> ItemEngine<First> {
            let p = PreparedItems::new(dec, cfg).unwrap();
            let feed = p.feed();
            p.start(feed).unwrap()
        }

        fn values(s: &DecodedStep) -> Vec<i64> {
            match &s.decoded.columns[0].values {
                Values::I64(v) => v.clone(),
                v => panic!("{v:?}"),
            }
        }

        #[test]
        fn steps_arrive_in_plan_order_and_resume_at_a_start_step() {
            let dir = dataset("order", &blobs(40, |_| false));
            let mut a = started(First::new(), config(&dir, 0, Policy::default()));
            let all: Vec<DecodedStep> = (0..7).map(|_| a.next_batch().unwrap()).collect();
            for (s, got) in all.iter().enumerate() {
                let g = a.source().group(s as u64);
                assert_eq!(got.step, s as u64);
                assert_eq!(got.rows, g.selection.rows());
                assert_eq!(got.positions, g.selection.positions());
                let want: Vec<i64> = got.rows.iter().map(|&r| r as i64 + 1).collect();
                assert_eq!(values(got), want);
            }
            a.finish().unwrap();
            assert!(a.next_batch().is_err());
            a.finish().unwrap();
            let mut b = started(First::new(), config(&dir, 4, Policy::default()));
            for want in &all[4..] {
                let got = b.next_batch().unwrap();
                assert_eq!((got.step, &got.rows), (want.step, &want.rows));
                assert_eq!(values(&got), values(want));
            }
        }

        #[test]
        fn a_failed_example_is_replaced_whole_and_a_lost_step_raises_or_is_zeroed() {
            // In storage order: rows 0..12 corrupt where r % 3 == 0 (replaced), step 3 (rows 12..16) all corrupt.
            let dir = dataset("fail", &blobs(16, |r| r.is_multiple_of(3) || r >= 12));
            let none = forebay_plan::Shuffle::NONE;
            let mut deliver = started(
                First::new(),
                ordered(&dir, 0, Policy::Replace(FailedStep::Deliver), none),
            );
            let (mut replaced, mut zeroed) = (0, 0);
            for _ in 0..4 {
                let s = deliver.next_batch().unwrap();
                let v = values(&s);
                if s.zeroed.is_empty() {
                    // (every slot holds a good example, its identity with it)
                    for (r, x) in s.rows.iter().zip(&v) {
                        assert!(!r.is_multiple_of(3) && *r < 12, "{s:?}", s = s.rows);
                        assert_eq!(*x, *r as i64 + 1);
                    }
                    replaced += s.failures;
                } else {
                    assert_eq!(v, vec![0; 4]);
                    assert_eq!(s.failures, 4);
                    zeroed += 1;
                }
            }
            assert_eq!((replaced, zeroed), (4, 1));
            deliver.finish().unwrap();
            // Raised: the lost step is an error, after the steps before it; a new engine in the same process runs.
            let mut raise = started(First::new(), ordered(&dir, 0, Policy::default(), none));
            let e = loop {
                match raise.next_batch() {
                    Ok(s) => assert!(s.zeroed.is_empty()),
                    Err(e) => break e,
                }
            };
            assert!(e.to_string().contains("every example of step 3"), "{e}");
            raise.finish().unwrap();
            let mut again = started(First::new(), config(&dir, 0, Policy::default()));
            assert_eq!(again.next_batch().unwrap().step, 0);
            again.finish().unwrap();
        }

        #[test]
        fn a_reporting_engine_keeps_failed_slots_for_the_join() {
            let dir = dataset("report", &blobs(16, |r| r.is_multiple_of(3)));
            let mut e = started(First::new(), config(&dir, 0, Policy::Report));
            assert!(e.next_batch().is_err());
            let p = e.next_part().unwrap();
            let failed: Vec<usize> = (0..4)
                .filter(|&i| p.step.rows[i].is_multiple_of(3))
                .collect();
            assert_eq!(p.failed_slots(), failed.as_slice());
            assert_eq!((p.key().step, p.key().rank), (0, 0));
            e.finish().unwrap();
        }

        #[test]
        fn stop_wakes_a_waiting_consumer_and_finish_joins_every_thread() {
            let dir = dataset("stop", &blobs(16, |_| false));
            let dec = First::new();
            let gate = dec.gate.clone();
            gate.store(false, Ordering::Release);
            let mut e = started(dec, config(&dir, 0, Policy::default()));
            let stop = e.stop_handle();
            let t = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                stop.stop();
            });
            let err = e.next_batch().err().unwrap();
            assert!(err.to_string().contains("stopped"), "{err}");
            t.join().unwrap();
            gate.store(true, Ordering::Release);
            e.finish().unwrap();
            let mut again = started(First::new(), config(&dir, 0, Policy::default()));
            assert_eq!(again.next_batch().unwrap().step, 0);
        }
    }

    #[test]
    fn unknown_names_list_the_decoders() {
        let e = find(BUILT_IN, "nope").err().unwrap().to_string();
        assert!(e.contains("decoders: npy"), "{e}");
    }
}
