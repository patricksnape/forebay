//! Columns between Python and Arrow, shared by forebay's tables and its Lance bindings: a column crosses as a
//! tuple of plain buffers that NumPy builds arrays over, so neither side needs pyarrow.
//!
//! - `("num", dtype, bytes, nullable[, valid])` (bytes: a writable bytearray when read): a primitive column (`int8` .. `uint64`, `float32`, `float64`,
//!   `bool` as one byte per value), with an optional `valid` (one byte per row, 0: null). Integers and
//!   booleans with nulls read in their own dtype, 0 at each null, with `valid`; floats with nulls read as
//!   `float64` with NaN;
//! - `("str", [str | None], nullable)`: strings (dictionary-encoded and large strings included);
//! - `("list", dtype, values, offsets, nullable[, valid[, item_valid]])`: lists of a primitive (offsets: int64, one
//!   more than rows; `valid` as for numbers, when written; `item_valid` one byte per value, 0: a null item, 0
//!   beneath it). A list read with null items has `valid` None and `item_valid`;
//! - `("strs", [[str | None] | None], nullable)`: lists of strings, such as several captions per row;
//! - `("blob", data, offsets, nullable)`: binary values (offsets: int64; written only).
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, LargeBinaryArray, LargeListArray, ListArray,
    PrimitiveArray, StringArray,
};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyList, PyTuple};
use std::sync::Arc;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// A primitive column's values as their bytes, in place.
fn prim_bytes<T: ArrowPrimitiveType>(a: &ArrayRef) -> &[u8] {
    let a = a.as_primitive::<T>();
    let v = a.values();
    // SAFETY: a primitive buffer of T::Native is plain old data; viewed as its bytes, borrowed from `a`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(&v[..])) }
}

fn dtype_name(t: &DataType) -> Option<&'static str> {
    Some(match t {
        DataType::Int8 => "int8",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::UInt8 => "uint8",
        DataType::UInt16 => "uint16",
        DataType::UInt32 => "uint32",
        DataType::UInt64 => "uint64",
        DataType::Float32 => "float32",
        DataType::Float64 => "float64",
        _ => return None,
    })
}

fn primitive(a: &ArrayRef) -> Option<(&'static str, &[u8])> {
    let name = dtype_name(a.data_type())?;
    Some((
        name,
        match a.data_type() {
            DataType::Int8 => prim_bytes::<Int8Type>(a),
            DataType::Int16 => prim_bytes::<Int16Type>(a),
            DataType::Int32 => prim_bytes::<Int32Type>(a),
            DataType::Int64 => prim_bytes::<Int64Type>(a),
            DataType::UInt8 => prim_bytes::<UInt8Type>(a),
            DataType::UInt16 => prim_bytes::<UInt16Type>(a),
            DataType::UInt32 => prim_bytes::<UInt32Type>(a),
            DataType::UInt64 => prim_bytes::<UInt64Type>(a),
            DataType::Float32 => prim_bytes::<Float32Type>(a),
            _ => prim_bytes::<Float64Type>(a),
        },
    ))
}

/// A column as its Python tuple (see the module docs).
pub fn to_python<'py>(
    py: Python<'py>,
    name: &str,
    a: &ArrayRef,
    nullable: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    use arrow::compute::cast;
    let t = a.data_type().clone();
    let is_str = match &t {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, v) => matches!(
            **v,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        _ => false,
    };
    if is_str {
        let s = cast(a, &DataType::Utf8).map_err(err)?;
        let s = s.as_string::<i32>();
        let v: Vec<Option<&str>> = s.iter().collect();
        return ("str", PyList::new(py, v)?, nullable).into_pyobject(py);
    }
    // (one byte per row, 0: null; None without nulls)
    let valid = |a: &ArrayRef| -> Option<Vec<u8>> {
        (a.null_count() > 0).then(|| (0..a.len()).map(|i| u8::from(a.is_valid(i))).collect())
    };
    if let DataType::Boolean = t {
        let b: &BooleanArray = a.as_boolean();
        let v: Vec<u8> = (0..b.len())
            .map(|i| u8::from(b.is_valid(i) && b.value(i)))
            .collect();
        return match valid(a) {
            Some(m) => (
                "num",
                "bool",
                PyByteArray::new(py, &v),
                nullable,
                PyBytes::new(py, &m),
            )
                .into_pyobject(py),
            None => ("num", "bool", PyByteArray::new(py, &v), nullable).into_pyobject(py),
        };
    }
    if matches!(t, DataType::Null) {
        let v: Vec<Option<&str>> = vec![None; a.len()];
        return ("str", PyList::new(py, v)?, true).into_pyobject(py);
    }
    if dtype_name(&t).is_some() {
        if let (Some(m), false) = (valid(a), t.is_floating()) {
            // (integers with nulls: their values, 0 at each null, and the validity)
            let (dt, bytes) = primitive(a).expect("primitive");
            let size = bytes.len() / a.len();
            let mut v = bytes.to_vec();
            for (i, chunk) in v.chunks_exact_mut(size).enumerate() {
                if m[i] == 0 {
                    chunk.fill(0);
                }
            }
            return (
                "num",
                dt,
                PyByteArray::new(py, &v),
                nullable,
                PyBytes::new(py, &m),
            )
                .into_pyobject(py);
        }
        if a.null_count() > 0 {
            // (floats with nulls: float64 with NaN)
            let f = cast(a, &DataType::Float64).map_err(err)?;
            let f = f.as_primitive::<Float64Type>();
            let v: Vec<f64> = (0..f.len())
                .map(|i| if f.is_valid(i) { f.value(i) } else { f64::NAN })
                .collect();
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            return ("num", "float64", PyByteArray::new(py, &bytes), nullable).into_pyobject(py);
        }
        let (dt, bytes) = primitive(a).expect("primitive");
        return ("num", dt, PyByteArray::new(py, bytes), nullable).into_pyobject(py);
    }
    let (values, offsets): (ArrayRef, Vec<i64>) = match &t {
        DataType::List(_) => {
            let l: &ListArray = a.as_list::<i32>();
            (
                l.values().clone(),
                l.value_offsets().iter().map(|&o| o as i64).collect(),
            )
        }
        DataType::LargeList(_) => {
            let l: &LargeListArray = a.as_list::<i64>();
            (l.values().clone(), l.value_offsets().to_vec())
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "column {name}: type {t} is not supported (numbers, booleans, strings and lists of numbers or strings)"
            )));
        }
    };
    if matches!(
        values.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    ) {
        let v = cast(&values, &DataType::Utf8).map_err(err)?;
        let v = v.as_string::<i32>();
        let rows = PyList::empty(py);
        for (i, w) in offsets.windows(2).enumerate() {
            if a.is_null(i) {
                rows.append(py.None())?;
                continue;
            }
            let items: Vec<Option<&str>> = (w[0] as usize..w[1] as usize)
                .map(|j| v.is_valid(j).then(|| v.value(j)))
                .collect();
            rows.append(PyList::new(py, items)?)?;
        }
        return ("strs", rows, nullable).into_pyobject(py);
    }
    let Some((dt, vb)) = primitive(&values) else {
        return Err(PyValueError::new_err(format!(
            "column {name}: lists of {} are not supported",
            values.data_type()
        )));
    };
    let ob: Vec<u8> = offsets.iter().flat_map(|x| x.to_le_bytes()).collect();
    if let Some(n) = values.logical_nulls().filter(|n| n.null_count() > 0) {
        let items: Vec<u8> = n.iter().map(u8::from).collect();
        return (
            "list",
            dt,
            PyBytes::new(py, vb),
            PyBytes::new(py, &ob),
            nullable,
            py.None(),
            PyBytes::new(py, &items),
        )
            .into_pyobject(py);
    }
    (
        "list",
        dt,
        PyBytes::new(py, vb),
        PyBytes::new(py, &ob),
        nullable,
    )
        .into_pyobject(py)
}

fn from_bytes<T: ArrowPrimitiveType>(b: &[u8]) -> ArrayRef
where
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    let n = b.len() / std::mem::size_of::<T::Native>();
    let mut v: Vec<T::Native> = Vec::with_capacity(n);
    // SAFETY: T::Native is plain old data; `n` whole values are copied from the caller's buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(
            b.as_ptr(),
            v.as_mut_ptr().cast::<u8>(),
            n * std::mem::size_of::<T::Native>(),
        );
        v.set_len(n);
    }
    Arc::new(PrimitiveArray::<T>::from(v))
}

fn prim_from(dt: &str, b: &[u8]) -> PyResult<ArrayRef> {
    Ok(match dt {
        "int8" => from_bytes::<Int8Type>(b),
        "int16" => from_bytes::<Int16Type>(b),
        "int32" => from_bytes::<Int32Type>(b),
        "int64" => from_bytes::<Int64Type>(b),
        "uint8" => from_bytes::<UInt8Type>(b),
        "uint16" => from_bytes::<UInt16Type>(b),
        "uint32" => from_bytes::<UInt32Type>(b),
        "uint64" => from_bytes::<UInt64Type>(b),
        "float32" => from_bytes::<Float32Type>(b),
        "float64" => from_bytes::<Float64Type>(b),
        "bool" => Arc::new(BooleanArray::from(
            b.iter().map(|&x| x != 0).collect::<Vec<bool>>(),
        )),
        _ => {
            return Err(PyValueError::new_err(format!(
                "dtype {dt}: not a supported column type"
            )));
        }
    })
}

/// The optional validity mask at `index` of a column tuple (bytes, one per row or list value; absent or None: no nulls).
fn validity(c: &Bound<'_, PyTuple>, index: usize) -> PyResult<Option<arrow::buffer::NullBuffer>> {
    if c.len() <= index {
        return Ok(None);
    }
    let v: Option<Vec<u8>> = c.get_item(index)?.extract()?;
    Ok(
        v.map(|v| {
            arrow::buffer::NullBuffer::from(v.iter().map(|&x| x != 0).collect::<Vec<bool>>())
        }),
    )
}

fn offsets_i64(b: &[u8]) -> Vec<i64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|x| i64::from_le_bytes(*x))
        .collect()
}

/// A column from its Python tuple (see the module docs): the array and whether it is nullable.
pub fn from_python(name: &str, c: &Bound<'_, PyTuple>) -> PyResult<(ArrayRef, bool)> {
    let kind: String = c.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "num" => {
            let dt: String = c.get_item(1)?.extract()?;
            let b: Vec<u8> = c.get_item(2)?.extract()?;
            let a = prim_from(&dt, &b)?;
            let a = match validity(c, 4)? {
                Some(nb) => arrow::array::make_array(
                    a.to_data()
                        .into_builder()
                        .nulls(Some(nb))
                        .build()
                        .map_err(err)?,
                ),
                None => a,
            };
            (a, c.get_item(3)?.extract()?)
        }
        "str" => {
            let v: Vec<Option<String>> = c.get_item(1)?.extract()?;
            (Arc::new(StringArray::from(v)), c.get_item(2)?.extract()?)
        }
        "list" => {
            let dt: String = c.get_item(1)?.extract()?;
            let vb: Vec<u8> = c.get_item(2)?.extract()?;
            let ob: Vec<u8> = c.get_item(3)?.extract()?;
            let values = prim_from(&dt, &vb)?;
            let items = validity(c, 6)?;
            let held = items.is_some();
            let values = match items {
                Some(nb) => arrow::array::make_array(
                    values
                        .to_data()
                        .into_builder()
                        .nulls(Some(nb))
                        .build()
                        .map_err(err)?,
                ),
                None => values,
            };
            let offs: Vec<i32> = offsets_i64(&ob)
                .into_iter()
                .map(i32::try_from)
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(
                        "a list column holds more than 2^31 - 1 values in all; split the dataset",
                    )
                })?;
            let field = Arc::new(Field::new("item", values.data_type().clone(), held));
            let l = ListArray::try_new(
                field,
                arrow::buffer::OffsetBuffer::new(offs.into()),
                values,
                validity(c, 5)?,
            )
            .map_err(err)?;
            (Arc::new(l), c.get_item(4)?.extract()?)
        }
        "strs" => {
            let rows: Vec<Option<Vec<Option<String>>>> = c.get_item(1)?.extract()?;
            let mut b = arrow::array::ListBuilder::new(arrow::array::StringBuilder::new());
            for r in rows {
                match r {
                    Some(items) => {
                        for x in items {
                            b.values().append_option(x);
                        }
                        b.append(true);
                    }
                    None => b.append(false),
                }
            }
            (Arc::new(b.finish()) as ArrayRef, c.get_item(2)?.extract()?)
        }
        "blob" => {
            let data: Vec<u8> = c.get_item(1)?.extract()?;
            let ob: Vec<u8> = c.get_item(2)?.extract()?;
            let offs = offsets_i64(&ob);
            let nullable: bool = c.get_item(3)?.extract()?;
            let a = LargeBinaryArray::try_new(
                arrow::buffer::OffsetBuffer::new(offs.into()),
                data.into(),
                None,
            )
            .map_err(err)?;
            (Arc::new(a) as ArrayRef, nullable)
        }
        k => {
            return Err(PyValueError::new_err(format!(
                "column {name}: unknown form {k}"
            )));
        }
    })
}
