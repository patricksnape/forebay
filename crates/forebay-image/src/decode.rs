//! The decoders built into forebay-image, on the CPU decoder extension point ([`forebay_source::decoder`]); the
//! runner that runs them is [`forebay_runtime::decode`].
mod chat_images;
pub use chat_images::{CHAT_IMAGES, Store, differences, prime};

#[cfg(test)]
mod tests {
    mod engine {
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        use arrow::array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
        use arrow::datatypes::Schema;
        use forebay_manifest::{ManifestWriter, Meta, location_fields};
        use forebay_runtime::decode::{DecodedStep, ItemConfig, ItemEngine, PreparedItems};
        use forebay_runtime::rows::RowConfig;
        use forebay_source::decoder::{
            CpuDecoder, DType, DecodeError, Item, Outcome, Output, Slots, Values,
        };
        use forebay_source::example::{OnFailure, Policy};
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
                failure_log: Default::default(),
                gpu: None,
                spans: None,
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
                ordered(&dir, 0, Policy::Settle(OnFailure::ReplaceOrZero), none),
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
            assert!(e.to_string().contains("every sample of step 3"), "{e}");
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

        /// [`First`], where a step's first row takes 8 ms: the steps of 4 rows being decoded, and the most at once.
        struct Slow {
            first: First,
            seen: Arc<Mutex<(Vec<u64>, usize)>>,
        }

        impl CpuDecoder for Slow {
            fn outputs(&self) -> &[Output] {
                self.first.outputs()
            }

            fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
                let step = item.row / 4;
                {
                    let (active, most) = &mut *self.seen.lock().unwrap();
                    active.push(step);
                    let mut steps = active.clone();
                    steps.sort_unstable();
                    steps.dedup();
                    *most = (*most).max(steps.len());
                }
                let ms = if item.row.is_multiple_of(4) { 8 } else { 1 };
                std::thread::sleep(std::time::Duration::from_millis(ms));
                let done = self.first.decode(item, out);
                let active = &mut self.seen.lock().unwrap().0;
                let at = active.iter().position(|s| *s == step).unwrap();
                active.swap_remove(at);
                done
            }
        }

        /// Steps that take long to decode are decoded side by side, `steps_in_flight` at most, and arrive in order: a
        /// lost step's error after every step before it.
        #[test]
        fn long_steps_decode_side_by_side_and_arrive_in_order() {
            let dir = dataset("slow", &blobs(80, |r| (60..64).contains(&r)));
            for (n, most) in [(3, 2..=3), (1, 1..=1)] {
                let seen: Arc<Mutex<(Vec<u64>, usize)>> = Default::default();
                let dec = Slow {
                    first: First::new(),
                    seen: seen.clone(),
                };
                let none = forebay_plan::Shuffle::NONE;
                let mut cfg = ordered(&dir, 0, Policy::default(), none);
                cfg.steps_in_flight = n;
                let p = PreparedItems::new(dec, cfg).unwrap();
                let feed = p.feed();
                let mut e = p.start(feed).unwrap();
                for step in 0..15 {
                    let s = e.next_batch().unwrap();
                    assert_eq!(s.step, step);
                    let want: Vec<i64> = (0..4).map(|i| (step * 4 + i) as i64 + 1).collect();
                    assert_eq!(values(&s), want);
                }
                let err = e.next_batch().err().unwrap();
                assert!(err.to_string().contains("every sample of step 15"), "{err}");
                e.finish().unwrap();
                let got = seen.lock().unwrap().1;
                assert!(most.contains(&got), "{got} steps at once of {n}");
            }
        }

        /// A GPU lane's steps arrive uploaded by its decode thread (the consumer only takes them), the same values as
        /// on the host whether they fit the staging (sized from the steps held) or not (a cap of 0: every step from
        /// pageable memory), and the lane finishes mid-stream with steps and copies in flight. FOREBAY_GPU_TESTS=1.
        #[test]
        fn a_gpu_lane_uploads_each_step_on_its_decode_thread() {
            if std::env::var("FOREBAY_GPU_TESTS").as_deref() != Ok("1") {
                eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
                return;
            }
            let dir = dataset("gpu", &blobs(40, |r| r % 9 == 4));
            let mut host = started(First::new(), config(&dir, 0, Policy::default()));
            let want: Vec<DecodedStep> = (0..8).map(|_| host.next_batch().unwrap()).collect();
            host.finish().unwrap();
            for cap in [None, Some(0)] {
                let gpu = forebay_runtime::device::LaneGpu::new(0, cap).unwrap();
                let mut cfg = config(&dir, 0, Policy::default());
                cfg.gpu = Some(gpu.clone());
                let mut lane = started(First::new(), cfg);
                for w in &want {
                    let s = lane.next_batch().unwrap();
                    assert!(s.decoded.columns.is_empty(), "uploaded before delivery");
                    assert_eq!((s.step, &s.rows, s.failures), (w.step, &w.rows, w.failures));
                    let t = &s.device[0].values;
                    assert_eq!(t.shape, vec![4]);
                    let mut got = vec![0u8; t.bytes()];
                    t.ready.synchronize().unwrap();
                    t.copy_to_host(&mut got).unwrap();
                    let got: Vec<i64> = got
                        .chunks(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect();
                    assert_eq!(got, values(w));
                }
                let cap_bytes = gpu.staging.cap();
                assert!(gpu.staging.bytes() <= cap_bytes);
                if cap.is_none() {
                    assert!(cap_bytes > 0, "sized from the steps held");
                }
                // (mid-stream: steps decoded and uploaded ahead are dropped with their copies done)
                lane.finish().unwrap();
                drop(lane);
                gpu.stream.synchronize().unwrap();
            }
        }
    }
}
