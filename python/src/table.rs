//! Arrow tables and whole objects for the Python layer (manifests, annotations, attribute tables): Arrow IPC files
//! encoded and decoded here, and objects read, written and listed on local disks, S3 and HTTP, so the Python side
//! needs no pyarrow. Columns cross to Python as plain buffers (NumPy builds arrays over them):
//!
//! - `("num", dtype, bytes, nullable)`: a primitive column (`int8` .. `uint64`, `float32`, `float64`, `bool` as
//!   one byte per value); integers with nulls decode as `float64` with NaN;
//! - `("str", [str | None], nullable)`: strings (dictionary-encoded and large strings included);
//! - `("list", dtype, values, offsets, nullable)`: lists of a primitive (offsets: int64, one more than rows).
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, LargeListArray, ListArray, PrimitiveArray, StringArray,
};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, Schema, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::{FileWriter, IpcWriteOptions};
use arrow::record_batch::RecordBatch;
use object_store::{ObjectStore, ObjectStoreExt};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime")
    })
}

enum Loc {
    Local(PathBuf),
    Remote(Arc<dyn ObjectStore>, object_store::path::Path),
}

fn locate(uri: &str, endpoint: Option<&str>) -> PyResult<Loc> {
    if let Some(p) = uri.strip_prefix("file://") {
        return Ok(Loc::Local(PathBuf::from(p)));
    }
    if !uri.contains("://") {
        return Ok(Loc::Local(PathBuf::from(uri)));
    }
    match forebay_io::transport::remote_store(uri, endpoint, "us-east-1").map_err(err)? {
        Some(r) => Ok(Loc::Remote(
            r.store,
            object_store::path::Path::from(r.prefix),
        )),
        None => Err(PyValueError::new_err(format!(
            "{uri}: local paths, s3:// and http(s):// are supported"
        ))),
    }
}

fn not_found(uri: &str) -> PyErr {
    PyFileNotFoundError::new_err(format!("{uri}: no such object"))
}

/// The whole object at `uri` (a local path, `s3://bucket/key` or `http(s)://host/path`).
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_get<'py>(
    py: Python<'py>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    let data: Vec<u8> = match locate(uri, endpoint)? {
        Loc::Local(p) => py
            .detach(|| std::fs::read(&p))
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => not_found(uri),
                _ => err(e),
            })?,
        Loc::Remote(store, path) => py
            .detach(|| {
                rt().block_on(async move {
                    let r = store.get(&path).await?;
                    r.bytes().await
                })
            })
            .map_err(|e| match e {
                object_store::Error::NotFound { .. } => not_found(uri),
                e => err(e),
            })?
            .to_vec(),
    };
    Ok(PyBytes::new(py, &data))
}

/// Delete the object at `uri` (a missing object is not an error).
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_delete(py: Python<'_>, uri: &str, endpoint: Option<&str>) -> PyResult<()> {
    match locate(uri, endpoint)? {
        Loc::Local(p) => match py.detach(|| std::fs::remove_file(&p)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(err(e)),
            _ => Ok(()),
        },
        Loc::Remote(store, path) => {
            match py.detach(|| rt().block_on(async move { store.delete(&path).await })) {
                Err(e) if !matches!(e, object_store::Error::NotFound { .. }) => Err(err(e)),
                _ => Ok(()),
            }
        }
    }
}

/// The size of the object at `uri` in bytes.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_size(py: Python<'_>, uri: &str, endpoint: Option<&str>) -> PyResult<u64> {
    match locate(uri, endpoint)? {
        Loc::Local(p) => py
            .detach(|| std::fs::metadata(&p))
            .map(|m| m.len())
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => not_found(uri),
                _ => err(e),
            }),
        Loc::Remote(store, path) => py
            .detach(|| rt().block_on(async move { store.head(&path).await }))
            .map(|m| m.size)
            .map_err(|e| match e {
                object_store::Error::NotFound { .. } => not_found(uri),
                e => err(e),
            }),
    }
}

/// Bytes `[offset, offset + length)` of the object at `uri` (the range must lie within the object; local files
/// return fewer at their end).
#[pyfunction]
#[pyo3(signature = (uri, offset, length, endpoint=None))]
fn store_get_range<'py>(
    py: Python<'py>,
    uri: &str,
    offset: u64,
    length: u64,
    endpoint: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    let data: Vec<u8> = match locate(uri, endpoint)? {
        Loc::Local(p) => py
            .detach(|| -> std::io::Result<Vec<u8>> {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(&p)?;
                f.seek(SeekFrom::Start(offset))?;
                let mut v = Vec::new();
                f.take(length).read_to_end(&mut v)?;
                Ok(v)
            })
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => not_found(uri),
                _ => err(e),
            })?,
        Loc::Remote(store, path) => py
            .detach(|| {
                rt().block_on(async move {
                    if length == 0 {
                        return Ok(bytes::Bytes::new());
                    }
                    store.get_range(&path, offset..offset + length).await
                })
            })
            .map_err(|e| match e {
                object_store::Error::NotFound { .. } => not_found(uri),
                e => err(e),
            })?
            .to_vec(),
    };
    Ok(PyBytes::new(py, &data))
}

/// Write `data` as the object at `uri` (local parent directories are created).
#[pyfunction]
#[pyo3(signature = (uri, data, endpoint=None))]
fn store_put(py: Python<'_>, uri: &str, data: &[u8], endpoint: Option<&str>) -> PyResult<()> {
    let data = data.to_vec();
    match locate(uri, endpoint)? {
        Loc::Local(p) => py
            .detach(|| {
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                // (write then rename: a reader never sees a partial file)
                let tmp = p.with_extension("forebay-tmp");
                std::fs::write(&tmp, &data)?;
                std::fs::rename(&tmp, &p)
            })
            .map_err(err),
        Loc::Remote(store, path) => py
            .detach(|| rt().block_on(async move { store.put(&path, data.into()).await }))
            .map(|_| ())
            .map_err(err),
    }
}

/// The objects under `uri` (recursively): `(path relative to uri, size)`, sorted. A missing local directory or
/// an empty prefix lists nothing.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_list(py: Python<'_>, uri: &str, endpoint: Option<&str>) -> PyResult<Vec<(String, u64)>> {
    let mut out: Vec<(String, u64)> = match locate(uri, endpoint)? {
        Loc::Local(root) => py.detach(|| {
            let mut v = Vec::new();
            let mut stack = vec![root.clone()];
            while let Some(d) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&d) else {
                    continue;
                };
                for e in rd.flatten() {
                    let p = e.path();
                    match e.metadata() {
                        Ok(m) if m.is_dir() => stack.push(p),
                        Ok(m) => {
                            let rel = p
                                .strip_prefix(&root)
                                .unwrap_or(&p)
                                .to_string_lossy()
                                .into_owned();
                            v.push((rel, m.len()));
                        }
                        Err(_) => {}
                    }
                }
            }
            v
        }),
        Loc::Remote(store, prefix) => py
            .detach(|| {
                rt().block_on(async move {
                    use futures::TryStreamExt;
                    let base = prefix.to_string();
                    let metas: Vec<object_store::ObjectMeta> =
                        store.list(Some(&prefix)).try_collect().await?;
                    Ok::<_, object_store::Error>(
                        metas
                            .into_iter()
                            .map(|m| {
                                let full = m.location.to_string();
                                let rel = full
                                    .strip_prefix(&base)
                                    .unwrap_or(&full)
                                    .trim_start_matches('/');
                                (rel.to_string(), m.size)
                            })
                            .collect(),
                    )
                })
            })
            .map_err(err)?,
    };
    out.sort();
    Ok(out)
}

fn prim_bytes<T: ArrowPrimitiveType>(a: &ArrayRef) -> Vec<u8> {
    let a = a.as_primitive::<T>();
    let v = a.values();
    // SAFETY: a primitive buffer of T::Native is plain old data; viewed as its bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(&v[..])) }
        .to_vec()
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

fn primitive(a: &ArrayRef) -> Option<(&'static str, Vec<u8>)> {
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

fn column<'py>(
    py: Python<'py>,
    name: &str,
    a: &ArrayRef,
    nullable: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    use arrow::compute::cast;
    let t = a.data_type().clone();
    let is_str = match &t {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, v) => matches!(**v, DataType::Utf8 | DataType::LargeUtf8),
        _ => false,
    };
    if is_str {
        let s = cast(a, &DataType::Utf8).map_err(err)?;
        let s = s.as_string::<i32>();
        let v: Vec<Option<&str>> = s.iter().collect();
        return ("str", PyList::new(py, v)?, nullable).into_pyobject(py);
    }
    if let DataType::Boolean = t {
        let b: &BooleanArray = a.as_boolean();
        let v: Vec<u8> = (0..b.len())
            .map(|i| u8::from(b.is_valid(i) && b.value(i)))
            .collect();
        return ("num", "bool", PyBytes::new(py, &v), nullable).into_pyobject(py);
    }
    if matches!(t, DataType::Null) {
        let v: Vec<Option<&str>> = vec![None; a.len()];
        return ("str", PyList::new(py, v)?, true).into_pyobject(py);
    }
    if dtype_name(&t).is_some() {
        if a.null_count() > 0 {
            // (integers with nulls: float64 with NaN, as pandas reads them)
            let f = cast(a, &DataType::Float64).map_err(err)?;
            let f = f.as_primitive::<Float64Type>();
            let v: Vec<f64> = (0..f.len())
                .map(|i| if f.is_valid(i) { f.value(i) } else { f64::NAN })
                .collect();
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            return ("num", "float64", PyBytes::new(py, &bytes), nullable).into_pyobject(py);
        }
        let (dt, bytes) = primitive(a).expect("primitive");
        return ("num", dt, PyBytes::new(py, &bytes), nullable).into_pyobject(py);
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
                "column {name}: type {t} is not supported (numbers, booleans, strings and lists of numbers)"
            )));
        }
    };
    let Some((dt, vb)) = primitive(&values) else {
        return Err(PyValueError::new_err(format!(
            "column {name}: lists of {} are not supported",
            values.data_type()
        )));
    };
    let ob: Vec<u8> = offsets.iter().flat_map(|x| x.to_le_bytes()).collect();
    (
        "list",
        dt,
        PyBytes::new(py, &vb),
        PyBytes::new(py, &ob),
        nullable,
    )
        .into_pyobject(py)
}

/// Decode an Arrow IPC file (all batches, or the named `columns`): `{name: column}` in schema order (see the
/// module docs for a column's form), plus the schema's metadata under the key `None`.
#[pyfunction]
#[pyo3(signature = (data, columns=None))]
fn arrow_decode<'py>(
    py: Python<'py>,
    data: &[u8],
    columns: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = data.to_vec();
    let (schema, batches) = py
        .detach(|| -> Result<_, arrow::error::ArrowError> {
            let r = FileReader::try_new(std::io::Cursor::new(data), None)?;
            let schema = r.schema();
            let batches = r.collect::<Result<Vec<RecordBatch>, _>>()?;
            Ok((schema, batches))
        })
        .map_err(err)?;
    let out = PyDict::new(py);
    for (i, f) in schema.fields().iter().enumerate() {
        if columns
            .as_ref()
            .is_some_and(|c| !c.iter().any(|n| n == f.name()))
        {
            continue;
        }
        let parts: Vec<ArrayRef> = batches.iter().map(|b| b.column(i).clone()).collect();
        let a: ArrayRef = if parts.is_empty() {
            arrow::array::new_empty_array(f.data_type())
        } else {
            arrow::compute::concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>())
                .map_err(err)?
        };
        out.set_item(f.name(), column(py, f.name(), &a, f.is_nullable())?)?;
    }
    let meta = PyDict::new(py);
    for (k, v) in schema.metadata() {
        meta.set_item(k, v)?;
    }
    out.set_item(py.None(), meta)?;
    Ok(out)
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

/// Encode columns `[(name, column)]` (the module docs' forms) as an Arrow IPC file, zstd-compressed, in batches
/// of `batch_rows`; `metadata` goes into the schema.
#[pyfunction]
#[pyo3(signature = (columns, batch_rows=65536, metadata=None))]
fn arrow_encode<'py>(
    py: Python<'py>,
    columns: Vec<(String, Bound<'py, PyTuple>)>,
    batch_rows: usize,
    metadata: Option<std::collections::HashMap<String, String>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut fields = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    for (name, c) in &columns {
        let kind: String = c.get_item(0)?.extract()?;
        let (a, nullable): (ArrayRef, bool) = match kind.as_str() {
            "num" => {
                let dt: String = c.get_item(1)?.extract()?;
                let b: Vec<u8> = c.get_item(2)?.extract()?;
                (prim_from(&dt, &b)?, c.get_item(3)?.extract()?)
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
                let offs: Vec<i32> = ob
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| i64::from_le_bytes(*x) as i32)
                    .collect();
                let field = Arc::new(Field::new("item", values.data_type().clone(), false));
                let l = ListArray::try_new(
                    field,
                    arrow::buffer::OffsetBuffer::new(offs.into()),
                    values,
                    None,
                )
                .map_err(err)?;
                (Arc::new(l), c.get_item(4)?.extract()?)
            }
            k => {
                return Err(PyValueError::new_err(format!(
                    "column {name}: unknown form {k}"
                )));
            }
        };
        fields.push(Field::new(name, a.data_type().clone(), nullable));
        arrays.push(a);
    }
    let n = arrays.first().map_or(0, |a| a.len());
    if let Some((i, _)) = arrays.iter().enumerate().find(|(_, a)| a.len() != n) {
        return Err(PyValueError::new_err(format!(
            "column {} has {} rows, the first has {n}",
            columns[i].0,
            arrays[i].len()
        )));
    }
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        metadata.unwrap_or_default(),
    ));
    let buf = py
        .detach(|| -> Result<Vec<u8>, arrow::error::ArrowError> {
            let opts = IpcWriteOptions::default()
                .try_with_compression(Some(arrow::ipc::CompressionType::ZSTD))?;
            let mut out = Vec::new();
            {
                let mut w = FileWriter::try_new_with_options(&mut out, &schema, opts)?;
                let batch = RecordBatch::try_new(schema.clone(), arrays)?;
                let step = batch_rows.max(1);
                let mut at = 0;
                while at < n {
                    w.write(&batch.slice(at, step.min(n - at)))?;
                    at += step;
                }
                if n == 0 {
                    w.write(&batch)?;
                }
                w.finish()?;
            }
            Ok(out)
        })
        .map_err(err)?;
    Ok(PyBytes::new(py, &buf))
}

/// Write every string column of an Arrow IPC file as three flat files for memory-mapping without pyarrow:
/// `<prefix>.<column>.offsets` (int64 little-endian, rows + 1), `.data` (the UTF-8 bytes) and, when the column
/// has nulls, `.valid` (one byte per row). Each file appears whole (written, then renamed). Returns the
/// columns written and their row counts.
#[pyfunction]
fn arrow_text_files(py: Python<'_>, data: &[u8], prefix: &str) -> PyResult<Vec<(String, u64)>> {
    let data = data.to_vec();
    let prefix = prefix.to_string();
    py.detach(
        move || -> Result<Vec<(String, u64)>, Box<dyn std::error::Error + Send + Sync>> {
            let r = FileReader::try_new(std::io::Cursor::new(data), None)?;
            let schema = r.schema();
            let batches = r.collect::<Result<Vec<RecordBatch>, _>>()?;
            let mut out = Vec::new();
            for (i, f) in schema.fields().iter().enumerate() {
                let is_str = match f.data_type() {
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
                    DataType::Dictionary(_, v) => {
                        matches!(**v, DataType::Utf8 | DataType::LargeUtf8)
                    }
                    _ => false,
                };
                if !is_str {
                    continue;
                }
                let (mut offs, mut bytes, mut valid) =
                    (vec![0i64], Vec::<u8>::new(), Vec::<u8>::new());
                let mut nulls = false;
                for b in &batches {
                    let a = arrow::compute::cast(b.column(i), &DataType::LargeUtf8)?;
                    let a = a.as_string::<i64>();
                    for j in 0..a.len() {
                        if a.is_valid(j) {
                            bytes.extend_from_slice(a.value(j).as_bytes());
                            valid.push(1);
                        } else {
                            nulls = true;
                            valid.push(0);
                        }
                        offs.push(bytes.len() as i64);
                    }
                }
                let base = format!("{prefix}.{}", f.name());
                let put = |ext: &str, b: &[u8]| -> std::io::Result<()> {
                    let tmp = format!("{base}.{ext}.{}.tmp", std::process::id());
                    std::fs::write(&tmp, b)?;
                    std::fs::rename(&tmp, format!("{base}.{ext}"))
                };
                put("data", &bytes)?;
                if nulls {
                    put("valid", &valid)?;
                }
                let ob: Vec<u8> = offs.iter().flat_map(|x| x.to_le_bytes()).collect();
                put("offsets", &ob)?; // (last: its presence means the column is complete)
                out.push((f.name().clone(), (offs.len() - 1) as u64));
            }
            Ok(out)
        },
    )
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arrow_text_files, m)?)?;
    m.add_function(wrap_pyfunction!(store_get, m)?)?;
    m.add_function(wrap_pyfunction!(store_put, m)?)?;
    m.add_function(wrap_pyfunction!(store_list, m)?)?;
    m.add_function(wrap_pyfunction!(store_size, m)?)?;
    m.add_function(wrap_pyfunction!(store_delete, m)?)?;
    m.add_function(wrap_pyfunction!(store_get_range, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_decode, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_encode, m)?)?;
    Ok(())
}
