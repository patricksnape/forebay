//! The decoders built into the engine, on the CPU decoder extension point ([`forebay_source::decoder`]); the
//! runner that runs them is [`forebay_runtime::decode`].
use forebay_source::decoder::Registration;

mod npy;
mod tiles;
pub use npy::NPY;
pub use tiles::IMAGE_TILES;

/// The decoders built into the engine.
pub const BUILT_IN: &[Registration] = &[NPY, IMAGE_TILES];

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_runtime::decode::{DecodedStep, ReportedStep, decode_step, find};
    use forebay_runtime::rows::RowUse;
    use forebay_source::decoder::{Output, Sequential, Values};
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
