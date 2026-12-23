//! The `npy` decoder: a column of raw little-endian rows, its first axis ragged.
//!
//! A built-in decoder on the same extension point as any other (`forebay_source::decoder`). It takes no options:
//! the column's kind ([`Spec::kind`], from the dataset's manifest) gives the dtype and the shape of a row,
//! `Kind(RAW, dtype, (None, *row))`. Such a column is a column of `.npy` files indexed by `forebay.index.files` or
//! `forebay.index.table` (which read each header once and record the range of the array's data), or one written
//! as `forebay.writer.Tensor(dtype, (None, *row))`. Each item is whole rows; a row with no bytes is a null sample.
use forebay_source::decoder::{
    Codec, CpuDecoder, DType, DecodeError, Item, Outcome, Output, Registration, Slots, Spec,
    shape_text,
};

pub const NPY: Registration<Npy> = Registration::new(
    "npy",
    "raw little-endian rows, the first axis ragged, as the column's kind gives them (indexed .npy files, \
            writer.Tensor(dtype, (None, ...))); no options",
    open,
);

/// How to make a column the decoder reads, for its errors.
const HOW: &str = "index its .npy files with forebay.index.files or forebay.index.table, which read each \
                   header once, or write it as forebay.writer.Tensor(dtype, (None, ...))";

fn open(spec: &Spec) -> Result<Npy, String> {
    spec.only(&[])?;
    let c = &spec.column;
    let kind = spec
        .kind
        .as_ref()
        .ok_or_else(|| format!("column {c:?} has no kind: {HOW}"))?;
    if kind.codec != Codec::Raw {
        return Err(format!(
            "column {c:?} holds {} bytes, not raw rows: {HOW}",
            kind.codec.name()
        ));
    }
    let name = kind.dtype.as_deref().unwrap_or_default();
    let dtype = DType::parse(name).ok_or_else(|| {
        format!("column {c:?}: dtype {name:?} is not one the npy decoder delivers")
    })?;
    let row: Vec<usize> = match kind.shape.as_deref() {
        Some([_, rest @ ..]) => rest.iter().map(|d| d.unwrap_or(0)).collect(),
        _ => {
            return Err(format!(
                "column {c:?}: shape {}: the npy decoder reads rows, a shape (None, *row)",
                kind.shape.as_deref().map_or("None".into(), shape_text)
            ));
        }
    };
    let row_bytes = row.iter().product::<usize>() * dtype.size();
    if row_bytes == 0 {
        return Err(format!("column {c:?}: rows of shape {row:?} hold no bytes"));
    }
    Ok(Npy {
        outputs: vec![Output::ragged(c.clone(), dtype, &row).nullable()],
        row_bytes,
    })
}

/// The `npy` decoder, as [`NPY`] opens it.
pub struct Npy {
    outputs: Vec<Output>,
    /// The bytes of one row.
    row_bytes: usize,
}

fn corrupt(m: impl Into<String>) -> DecodeError {
    DecodeError::Corrupt(m.into())
}

impl CpuDecoder for Npy {
    fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        let n = item.bytes.len();
        if !n.is_multiple_of(self.row_bytes) {
            return Err(corrupt(format!(
                "npy: {n} bytes are not whole rows of {} bytes",
                self.row_bytes
            )));
        }
        rows[0] = n / self.row_bytes;
        Ok(())
    }

    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
        let data = item.bytes;
        if data.is_empty() {
            return out.set_null(0);
        }
        if data.len() != out.rows(0) * self.row_bytes {
            return Err(DecodeError::Fatal(format!(
                "npy: {} bytes for {} rows of {} bytes",
                data.len(),
                out.rows(0),
                self.row_bytes
            )));
        }
        // (little-endian hosts copy the rows' bytes; big-endian ones swap each element)
        #[cfg(target_endian = "little")]
        macro_rules! le {
            ($t:ty, $n:literal) => {{
                let s = out.get::<$t>(0)?;
                // SAFETY: a number type has no invalid bit patterns; the view covers exactly the slice's bytes,
                // borrowed mutably from it for this copy.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        s.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(s),
                    )
                };
                dst.copy_from_slice(data);
            }};
        }
        #[cfg(target_endian = "big")]
        macro_rules! le {
            ($t:ty, $n:literal) => {{
                let s = out.get::<$t>(0)?;
                for (d, c) in s.iter_mut().zip(data.as_chunks::<$n>().0) {
                    *d = <$t>::from_le_bytes(*c);
                }
            }};
        }
        match self.outputs[0].dtype {
            DType::U8 => out.get::<u8>(0)?.copy_from_slice(data),
            DType::Bool => {
                for (d, &c) in out.get::<bool>(0)?.iter_mut().zip(data) {
                    *d = c != 0;
                }
            }
            DType::I16 => le!(i16, 2),
            DType::U16 => le!(u16, 2),
            DType::I32 => le!(i32, 4),
            DType::I64 => le!(i64, 8),
            DType::F32 => le!(f32, 4),
            DType::F64 => le!(f64, 8),
            other => {
                return Err(DecodeError::Fatal(format!(
                    "npy has no little-endian reader for {other:?}"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{Kind, Sequential, Value, Values, decode_batch};

    /// The spec of column `c` of raw rows of `dtype` and shape `row`, as the engine fills it from the manifest.
    pub(crate) fn rows_of(c: &str, dtype: &str, row: &[usize]) -> Spec {
        let shape = std::iter::once(None)
            .chain(row.iter().map(|&d| Some(d)))
            .collect();
        Spec::new(c).with_kind(Some(
            Kind::new(c, Codec::Raw, Some(dtype.into()), Some(shape)).unwrap(),
        ))
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn item(b: &[u8]) -> Option<Item<'_>> {
        Some(Item::new(b, 0, 0))
    }

    #[test]
    fn rows_of_any_count_decode_and_an_empty_row_is_null() {
        let dec = open(&rows_of("emb", "float32", &[2])).unwrap();
        let a = f32s(&[1.0, 2.0, 3.0, 4.0]);
        let part = f32s(&[1.0, 2.0, 3.0]);
        let got = decode_batch(
            &dec,
            &[item(&a), item(&[]), item(&part), item(&a[8..])],
            &Sequential,
        )
        .unwrap();
        let c = &got.columns[0];
        assert_eq!(c.values, Values::F32(vec![1.0, 2.0, 3.0, 4.0, 3.0, 4.0]));
        assert_eq!(c.rows, vec![2, 0, 0, 1]);
        assert_eq!(c.nulls, vec![false, true, false, false]);
        assert!(
            got.failed[2]
                .as_deref()
                .unwrap()
                .contains("npy: 12 bytes are not whole rows of 8 bytes")
        );
        let i64s = open(&rows_of("x", "int64", &[])).unwrap();
        let b: Vec<u8> = [-1i64, 1 << 60]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let got = decode_batch(&i64s, &[item(&b)], &Sequential).unwrap();
        assert_eq!(got.columns[0].values, Values::I64(vec![-1, 1 << 60]));
    }

    #[test]
    fn a_column_that_is_not_raw_rows_or_has_options_is_refused() {
        let opaque =
            Spec::new("emb").with_kind(Some(Kind::new("emb", Codec::Opaque, None, None).unwrap()));
        let e = open(&opaque).err().unwrap();
        assert!(
            e.contains("column \"emb\" holds opaque bytes, not raw rows: index its .npy files with forebay.index.files"),
            "{e}"
        );
        assert!(
            open(&Spec::new("emb"))
                .err()
                .unwrap()
                .contains("has no kind")
        );
        let fixed = Spec::new("x").with_kind(Some(
            Kind::new("x", Codec::Raw, Some("float32".into()), Some(vec![])).unwrap(),
        ));
        assert!(
            open(&fixed)
                .err()
                .unwrap()
                .contains("shape (): the npy decoder reads rows")
        );
        let f16 = rows_of("x", "float16", &[4]);
        assert!(
            open(&f16)
                .err()
                .unwrap()
                .contains("dtype \"float16\" is not one")
        );
        let opts = rows_of("x", "float32", &[4]).with("dtype", Value::Str("float32".into()));
        assert!(
            open(&opts)
                .err()
                .unwrap()
                .contains("unknown option \"dtype\"")
        );
    }
}

/// The npy decoder's steps in the runtime's CPU decoder engine.
#[cfg(test)]
mod step_tests {
    use super::*;
    use forebay_runtime::decode::{DecodedStep, Registered, ReportedStep, decode_step, find};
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
        let dec = (NPY.open)(&super::tests::rows_of("emb", "float32", &[])).unwrap();
        let arr = |n: usize, v: f32| -> Vec<u8> { (0..n).flat_map(|_| v.to_le_bytes()).collect() };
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
            &Default::default(),
            None,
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

    #[test]
    fn unknown_names_list_the_decoders() {
        let e = find(&[&NPY as &dyn Registered], "nope")
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("decoders: npy"), "{e}");
    }
}
