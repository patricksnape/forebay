//! Python bindings (`forebay._forebay.lance`, wrapped by `forebay.lance`): Lance datasets for forebay without pylance.
//! Columns cross as forebay-columns' buffer tuples. Writes stream: `Writer.write` hands each batch to a writer
//! thread that runs `Dataset::write`, so a primed dataset of any size holds a few batches at a time.
use crate::{BuildOptions, build};
use arrow::array::{Array, ArrayRef, RecordBatch, RecordBatchReader, StringArray, StructArray};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::{WriteMode, WriteParams};
use lance::{BlobFieldOptions, Dataset, blob_field_with_options};
use lance_io::object_store::{ObjectStoreParams, StorageOptionsAccessor};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};

/// Blobs at most this large go to packed `.blob` files (all of them: one ranged read serves many rows).
const PACK_ALL: usize = 1 << 40;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
    })
}

fn open(uri: &str, storage_options: Option<HashMap<String, String>>) -> PyResult<Dataset> {
    rt().block_on(async {
        DatasetBuilder::from_uri(uri)
            .with_storage_options(storage_options.unwrap_or_default())
            .load()
            .await
    })
    .map_err(err)
}

fn is_blob(f: &Field) -> bool {
    f.metadata()
        .get("ARROW:extension:name")
        .is_some_and(|v| v == lance_arrow::BLOB_V2_EXT_NAME)
        || f.metadata().contains_key(lance_arrow::BLOB_META_KEY)
}

/// The dataset at `uri`: `{"rows", "version", "fragments", "fields": [(name, arrow type, is_blob)]}`.
#[pyfunction]
#[pyo3(signature = (uri, storage_options=None))]
fn info<'py>(
    py: Python<'py>,
    uri: &str,
    storage_options: Option<HashMap<String, String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ds = py.detach(|| open(uri, storage_options))?;
    let rows = py
        .detach(|| rt().block_on(ds.count_rows(None)))
        .map_err(err)?;
    let schema = Schema::from(ds.schema());
    let fields: Vec<(String, String, bool)> = schema
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().to_string(), is_blob(f)))
        .collect();
    let d = PyDict::new(py);
    d.set_item("rows", rows)?;
    d.set_item("version", ds.version().version)?;
    d.set_item("fragments", ds.get_fragments().len())?;
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The named (non-blob) columns of the dataset at `uri`, in row order: `{name: column tuple}`.
#[pyfunction]
#[pyo3(signature = (uri, columns, storage_options=None))]
fn read<'py>(
    py: Python<'py>,
    uri: &str,
    columns: Vec<String>,
    storage_options: Option<HashMap<String, String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ds = py.detach(|| open(uri, storage_options))?;
    let batches: Vec<RecordBatch> = py
        .detach(|| {
            rt().block_on(async {
                let mut scan = ds.scan();
                scan.project(&columns)?;
                scan.try_into_stream().await?.try_collect::<Vec<_>>().await
            })
        })
        .map_err(err)?;
    let out = PyDict::new(py);
    for (i, name) in columns.iter().enumerate() {
        let parts: Vec<&dyn Array> = batches.iter().map(|b| b.column(i).as_ref()).collect();
        let a: ArrayRef = if parts.is_empty() {
            arrow::array::new_empty_array(&DataType::Null)
        } else {
            arrow::compute::concat(&parts).map_err(err)?
        };
        out.set_item(name, forebay_columns::to_python(py, name, &a, true)?)?;
    }
    Ok(out)
}

/// Build the forebay manifest of the Lance dataset at `uri` into the local directory `out`: the byte ranges of
/// `blobs` and the values of `columns`. Returns the build's statistics.
#[pyfunction]
#[pyo3(signature = (uri, out, blobs, columns=Vec::new(), version=None, storage_options=None, batch_size=65536))]
#[allow(clippy::too_many_arguments)]
fn build_manifest<'py>(
    py: Python<'py>,
    uri: &str,
    out: &str,
    blobs: Vec<String>,
    columns: Vec<String>,
    version: Option<u64>,
    storage_options: Option<HashMap<String, String>>,
    batch_size: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = BuildOptions {
        uri,
        version,
        blob_columns: blobs,
        columns,
        storage_options: storage_options.unwrap_or_default(),
        batch_size,
    };
    let s = py
        .detach(|| rt().block_on(build(&opts, std::path::Path::new(out))))
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("rows", s.rows)?;
    d.set_item("objects", s.objects)?;
    d.set_item("fragments", s.fragments)?;
    d.set_item("dataset_version", s.dataset_version)?;
    d.set_item("fallback_rows", s.fallback_rows)?;
    d.set_item("bytes", s.bytes)?;
    d.set_item("seconds", s.open_s + s.scan_s)?;
    Ok(d)
}

fn dtype(name: &str) -> PyResult<DataType> {
    Ok(match name {
        "int8" => DataType::Int8,
        "int16" => DataType::Int16,
        "int32" => DataType::Int32,
        "int64" => DataType::Int64,
        "uint8" => DataType::UInt8,
        "uint16" => DataType::UInt16,
        "uint32" => DataType::UInt32,
        "uint64" => DataType::UInt64,
        "float32" => DataType::Float32,
        "float64" => DataType::Float64,
        "bool" => DataType::Boolean,
        _ => {
            return Err(PyValueError::new_err(format!(
                "dtype {name}: not a column type"
            )));
        }
    })
}

/// The Arrow field of a column spec `(name, kind, dtype, nullable)`: kind `num` / `list` (with a dtype), `str`
/// or `blob` (a Lance blob v2 column kept in packed files).
fn field(name: &str, kind: &str, dt: Option<&str>, nullable: bool) -> PyResult<Field> {
    let need = || {
        dt.map(dtype)
            .transpose()?
            .ok_or_else(|| PyValueError::new_err(format!("column {name}: {kind} needs a dtype")))
    };
    Ok(match kind {
        "num" => Field::new(name, need()?, nullable),
        "str" => Field::new(name, DataType::Utf8, nullable),
        "list" => Field::new(
            name,
            DataType::List(Arc::new(Field::new("item", need()?, false))),
            nullable,
        ),
        "blob" => blob_field_with_options(
            name,
            nullable,
            BlobFieldOptions::default()
                .with_dedicated_size_threshold(NonZeroUsize::new(PACK_ALL).expect("non-zero")),
        ),
        k => {
            return Err(PyValueError::new_err(format!(
                "column {name}: unknown kind {k}"
            )));
        }
    })
}

/// A batch's arrays shaped for `schema` (binary values of blob columns wrapped as blob v2 structs; other
/// columns cast to the declared type).
fn shape(schema: &SchemaRef, arrays: Vec<ArrayRef>) -> PyResult<RecordBatch> {
    let mut out = Vec::with_capacity(arrays.len());
    for (f, a) in schema.fields().iter().zip(arrays) {
        if is_blob(f) {
            let DataType::Struct(fields) = f.data_type() else {
                return Err(PyValueError::new_err(format!(
                    "{}: blob field is not a struct",
                    f.name()
                )));
            };
            let n = a.len();
            let uri: ArrayRef = Arc::new(StringArray::new_null(n));
            let mut children: Vec<ArrayRef> = vec![a];
            children.extend(fields.iter().skip(1).map(|c| {
                if c.data_type() == &DataType::Utf8 {
                    uri.clone()
                } else {
                    arrow::array::new_null_array(c.data_type(), n)
                }
            }));
            out.push(Arc::new(
                StructArray::try_new(Fields::clone(fields), children, None).map_err(err)?,
            ) as ArrayRef);
        } else if a.data_type() == f.data_type() {
            out.push(a);
        } else {
            out.push(arrow::compute::cast(&a, f.data_type()).map_err(err)?);
        }
    }
    RecordBatch::try_new(schema.clone(), out).map_err(err)
}

struct ChannelReader {
    schema: SchemaRef,
    rx: Receiver<RecordBatch>,
}

impl Iterator for ChannelReader {
    type Item = Result<RecordBatch, arrow::error::ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        self.rx.recv().ok().map(Ok)
    }
}

impl RecordBatchReader for ChannelReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

type Done = std::thread::JoinHandle<Result<(u64, u64), String>>;

/// A streaming write of a Lance dataset: `Writer(uri, schema, mode)`, then `write(columns)` per batch and
/// `finish()`. `schema`: `[(name, kind, dtype or None, nullable)]` (see `field`); `mode`: `create`, `append` or
/// `overwrite`; `metadata`: the schema's key-value metadata.
#[pyclass(module = "forebay._forebay.lance")]
struct Writer {
    schema: SchemaRef,
    tx: Mutex<Option<SyncSender<RecordBatch>>>,
    done: Mutex<Option<Done>>,
}

#[pymethods]
impl Writer {
    #[new]
    #[pyo3(signature = (uri, schema, mode="create", storage_options=None, max_rows_per_file=None, metadata=None))]
    fn new(
        uri: String,
        schema: Vec<(String, String, Option<String>, bool)>,
        mode: &str,
        storage_options: Option<HashMap<String, String>>,
        max_rows_per_file: Option<usize>,
        metadata: Option<HashMap<String, String>>,
    ) -> PyResult<Self> {
        let fields = schema
            .iter()
            .map(|(n, k, d, nl)| field(n, k, d.as_deref(), *nl))
            .collect::<PyResult<Vec<_>>>()?;
        let schema: SchemaRef = Arc::new(Schema::new_with_metadata(
            fields,
            metadata.unwrap_or_default(),
        ));
        let mode = match mode {
            "create" => WriteMode::Create,
            "append" => WriteMode::Append,
            "overwrite" => WriteMode::Overwrite,
            m => {
                return Err(PyValueError::new_err(format!(
                    "mode {m}: create, append or overwrite"
                )));
            }
        };
        let mut params = WriteParams {
            mode,
            ..Default::default()
        };
        if let Some(n) = max_rows_per_file {
            params.max_rows_per_file = n;
        }
        if let Some(so) = storage_options {
            params.store_params = Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(so),
                )),
                ..Default::default()
            });
        }
        let (tx, rx) = sync_channel::<RecordBatch>(2);
        let reader = ChannelReader {
            schema: schema.clone(),
            rx,
        };
        let done = std::thread::spawn(move || {
            rt().block_on(async move {
                let ds = Dataset::write(reader, uri.as_str(), Some(params))
                    .await
                    .map_err(|e| e.to_string())?;
                let rows = ds.count_rows(None).await.map_err(|e| e.to_string())? as u64;
                Ok((rows, ds.version().version))
            })
        });
        Ok(Writer {
            schema,
            tx: Mutex::new(Some(tx)),
            done: Mutex::new(Some(done)),
        })
    }

    /// Write one batch: `[(name, column tuple)]` in the schema's order.
    fn write(&self, py: Python<'_>, columns: Vec<(String, Bound<'_, PyTuple>)>) -> PyResult<()> {
        if columns.len() != self.schema.fields().len() {
            return Err(PyValueError::new_err(format!(
                "{} columns for a schema of {}",
                columns.len(),
                self.schema.fields().len()
            )));
        }
        let mut arrays = Vec::with_capacity(columns.len());
        for ((name, c), f) in columns.iter().zip(self.schema.fields()) {
            if name != f.name() {
                return Err(PyValueError::new_err(format!(
                    "column {name}: the schema has {} here",
                    f.name()
                )));
            }
            arrays.push(forebay_columns::from_python(name, c)?.0);
        }
        let batch = shape(&self.schema, arrays)?;
        let tx = self.tx.lock().unwrap().clone();
        let Some(tx) = tx else {
            return Err(PyRuntimeError::new_err("the writer is finished"));
        };
        if py.detach(|| tx.send(batch)).is_err() {
            // (the writer thread stopped: its error is the reason)
            return Err(self
                .join(py)
                .err()
                .unwrap_or_else(|| PyRuntimeError::new_err("lance writer stopped")));
        }
        Ok(())
    }

    /// Finish the write; returns `(rows, version)` of the dataset written.
    fn finish(&self, py: Python<'_>) -> PyResult<(u64, u64)> {
        self.join(py)
    }
}

impl Writer {
    fn join(&self, py: Python<'_>) -> PyResult<(u64, u64)> {
        self.tx.lock().unwrap().take();
        let done = self.done.lock().unwrap().take();
        let Some(done) = done else {
            return Err(PyRuntimeError::new_err("the writer is finished"));
        };
        py.detach(|| done.join())
            .map_err(|_| PyRuntimeError::new_err("lance writer panicked"))?
            .map_err(PyRuntimeError::new_err)
    }
}

/// Register the bindings into `m` (forebay's extension module adds them as `forebay._forebay.lance`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(build_manifest, m)?)?;
    m.add_class::<Writer>()?;
    Ok(())
}
