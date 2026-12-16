//! The `npy` decoder: one NumPy `.npy` array per row, its first axis ragged.
//!
//! A built-in decoder on the same extension point as any other (`forebay_source::decoder`): options `dtype` (a NumPy
//! name, required) and `row` (the shape of one row along the first axis, default `[]`). Each array must be
//! little-endian, C-ordered, of that dtype, with that row shape; its first axis is the sample's rows. A row with no
//! bytes is a null sample.
use forebay_source::decoder::{
    CpuDecoder, DType, DecodeError, Item, Outcome, Output, Registration, Slots, Spec,
};

pub const NPY: Registration<Npy> = Registration {
    name: "npy",
    about: "NumPy .npy arrays, one per row, the first axis ragged: options dtype= (required) and row= (shape of a row)",
    open,
};

fn open(spec: &Spec) -> Result<Npy, String> {
    spec.only(&["dtype", "row"])?;
    let name = spec.str("dtype", "")?;
    let dtype = DType::parse(&name).ok_or_else(|| {
        format!("option \"dtype\": {name:?} is not a NumPy dtype name (such as \"float32\")")
    })?;
    let row = spec
        .ints("row", &[])?
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| format!("option \"row\": negative size {d}")))
        .collect::<Result<Vec<usize>, String>>()?;
    Ok(Npy {
        outputs: vec![Output::ragged(spec.column.clone(), dtype, &row).nullable()],
        descr: descrs(dtype),
        row,
    })
}

/// The `descr` strings a little-endian array of `dtype` has.
fn descrs(dtype: DType) -> &'static [&'static str] {
    match dtype {
        DType::U8 => &["|u1", "<u1"],
        DType::I16 => &["<i2"],
        DType::U16 => &["<u2"],
        DType::I32 => &["<i4"],
        DType::I64 => &["<i8"],
        DType::F32 => &["<f4"],
        DType::F64 => &["<f8"],
        DType::Bool => &["|b1"],
    }
}

/// The `npy` decoder, as [`NPY`] opens it.
pub struct Npy {
    outputs: Vec<Output>,
    descr: &'static [&'static str],
    row: Vec<usize>,
}

fn corrupt(m: impl Into<String>) -> DecodeError {
    DecodeError::Corrupt(m.into())
}

/// The value of `key` in a `.npy` header's dict: the text after `'key':` up to the next `,` at depth 0 or the end.
fn field<'h>(header: &'h str, key: &str) -> Result<&'h str, DecodeError> {
    let at = header
        .find(&format!("'{key}':"))
        .ok_or_else(|| corrupt(format!("npy header has no {key}")))?;
    let rest = header[at + key.len() + 3..].trim_start();
    let mut depth = 0;
    for (i, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' | '}' if depth == 0 => return Ok(rest[..i].trim()),
            _ => {}
        }
    }
    Ok(rest.trim())
}

impl Npy {
    /// The rows of an array and where its data starts, checked against the declared dtype and row shape.
    fn parse(&self, b: &[u8]) -> Result<(usize, usize), DecodeError> {
        if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
            return Err(corrupt("not a .npy array"));
        }
        let (len, start) = match b[6] {
            1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
            2 | 3 if b.len() >= 12 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
            v => return Err(corrupt(format!("npy version {v}"))),
        };
        let header = b
            .get(start..start + len)
            .and_then(|h| std::str::from_utf8(h).ok())
            .ok_or_else(|| corrupt("npy header"))?;
        let descr = field(header, "descr")?.trim_matches(|c| c == '\'' || c == '"');
        if !self.descr.contains(&descr) {
            return Err(corrupt(format!(
                "npy dtype {descr}, declared {} ({})",
                self.outputs[0].dtype.name(),
                self.descr.join(" or ")
            )));
        }
        let shape: Vec<usize> = field(header, "shape")?
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|_| corrupt("npy shape")))
            .collect::<Result<_, _>>()?;
        if field(header, "fortran_order")? != "False" && shape.len() > 1 {
            return Err(corrupt("npy array in Fortran order"));
        }
        let rows = match shape.split_first() {
            None if self.row.is_empty() => 1,
            Some((&n, rest)) if rest == self.row.as_slice() => n,
            _ => {
                return Err(corrupt(format!(
                    "npy shape {shape:?}, declared (rows, {})",
                    self.row
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        };
        let data = start + len;
        let need = rows
            .checked_mul(self.outputs[0].elements() * self.outputs[0].dtype.size())
            .and_then(|n| n.checked_add(data))
            .ok_or_else(|| corrupt("npy shape overflows"))?;
        if need > b.len() {
            return Err(corrupt(format!(
                "npy array needs {need} bytes, has {}",
                b.len()
            )));
        }
        Ok((rows, data))
    }
}

impl CpuDecoder for Npy {
    fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        if !item.bytes.is_empty() {
            rows[0] = self.parse(item.bytes)?.0;
        }
        Ok(())
    }

    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
        if item.bytes.is_empty() {
            return out.set_null(0);
        }
        let (_, at) = self.parse(item.bytes)?;
        let data = &item.bytes[at..];
        macro_rules! le {
            ($t:ty, $n:literal) => {{
                let s = out.get::<$t>(0)?;
                for (d, c) in s.iter_mut().zip(data.as_chunks::<$n>().0) {
                    *d = <$t>::from_le_bytes(*c);
                }
            }};
        }
        match self.outputs[0].dtype {
            DType::U8 => {
                let s = out.get::<u8>(0)?;
                s.copy_from_slice(&data[..s.len()]);
            }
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
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{Sequential, Value, Values, decode_batch};

    /// A version 1 `.npy` file.
    fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(data);
        b
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn arrays_of_any_length_decode_and_an_empty_row_is_null() {
        let spec = Spec::new("emb")
            .with("dtype", Value::Str("float32".into()))
            .with("row", Value::Ints(vec![2]));
        let dec = open(&spec).unwrap();
        let a = npy("<f4", "(2, 2)", &f32s(&[1.0, 2.0, 3.0, 4.0]));
        let b = npy("<f4", "(0, 2)", &[]);
        let bad = npy("<f8", "(1, 2)", &[0; 16]);
        fn item(b: &[u8]) -> Option<Item<'_>> {
            Some(Item {
                bytes: b,
                row: 0,
                draw: 0,
            })
        }
        let got = decode_batch(
            &dec,
            &[item(&a), item(&b), item(&[]), item(&bad)],
            &Sequential,
        )
        .unwrap();
        let c = &got.columns[0];
        assert_eq!(c.values, Values::F32(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(c.rows, vec![2, 0, 0, 0]);
        assert_eq!(c.nulls, vec![false, false, true, false]);
        assert!(
            got.failed[3]
                .as_deref()
                .unwrap()
                .contains("npy dtype <f8, declared float32")
        );
    }

    #[test]
    fn a_wrong_row_shape_or_a_short_array_is_corrupt() {
        let dec = open(&Spec::new("x").with("dtype", Value::Str("int64".into()))).unwrap();
        let wide = npy("<i8", "(1, 3)", &[0; 24]);
        let short = npy("<i8", "(4,)", &[0; 16]);
        let ok = npy(
            "<i8",
            "(2,)",
            &[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
        );
        fn it(b: &[u8]) -> Option<Item<'_>> {
            Some(Item {
                bytes: b,
                row: 0,
                draw: 0,
            })
        }
        let got = decode_batch(&dec, &[it(&wide), it(&short), it(&ok)], &Sequential).unwrap();
        assert!(
            got.failed[0]
                .as_deref()
                .unwrap()
                .contains("npy shape [1, 3]")
        );
        assert!(got.failed[1].as_deref().unwrap().contains("needs"));
        assert_eq!(got.columns[0].values, Values::I64(vec![1, 2]));
        assert!(
            open(&Spec::new("x"))
                .err()
                .unwrap()
                .contains("not a NumPy dtype")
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

    #[test]
    fn unknown_names_list_the_decoders() {
        let e = find(&[&NPY as &dyn Registered], "nope")
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("decoders: npy"), "{e}");
    }
}
