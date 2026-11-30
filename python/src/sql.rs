//! The one SQL engine (DataFusion) for the Python layer: a query over named in-memory tables (Arrow IPC bytes) or
//! Parquet files, answered as Arrow IPC bytes.
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// NaN (forebay's missing number) as NULL, which no comparison matches.
fn nan_to_null(a: &ArrayRef) -> PyResult<ArrayRef> {
    use arrow::array::{Array, AsArray};
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::{DataType, Float32Type, Float64Type};

    let valid: Option<Vec<bool>> = match a.data_type() {
        DataType::Float64 => Some(
            a.as_primitive::<Float64Type>()
                .iter()
                .map(|x| x.is_some_and(|v| !v.is_nan()))
                .collect(),
        ),
        DataType::Float32 => Some(
            a.as_primitive::<Float32Type>()
                .iter()
                .map(|x| x.is_some_and(|v| !v.is_nan()))
                .collect(),
        ),
        _ => None,
    };
    match valid {
        Some(v) if v.iter().any(|x| !x) => {
            let data = a
                .to_data()
                .into_builder()
                .nulls(Some(NullBuffer::from(v)))
                .build()
                .map_err(err)?;
            Ok(arrow::array::make_array(data))
        }
        _ => Ok(a.clone()),
    }
}

fn decode(ipc: &[u8]) -> PyResult<(arrow::datatypes::SchemaRef, Vec<RecordBatch>)> {
    use arrow::datatypes::{Field, Schema};

    let r = FileReader::try_new(std::io::Cursor::new(ipc), None).map_err(err)?;
    let schema = r.schema();
    let schema = Arc::new(Schema::new(
        schema
            .fields()
            .iter()
            .map(|f| Field::new(f.name(), f.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let mut out = Vec::new();
    for b in r {
        let b = b.map_err(err)?;
        let cols = b
            .columns()
            .iter()
            .map(nan_to_null)
            .collect::<PyResult<Vec<_>>>()?;
        out.push(RecordBatch::try_new(schema.clone(), cols).map_err(err)?);
    }
    Ok((schema, out))
}

/// Register an S3 (or S3-compatible `endpoint`) store for every bucket the Parquet paths name; credentials and
/// region come from the process's AWS environment, as forebay's other S3 reads take them.
fn register_s3(ctx: &SessionContext, paths: &[String], endpoint: Option<&str>) -> PyResult<()> {
    use object_store_df::ClientOptions;
    use object_store_df::aws::AmazonS3Builder;

    let mut done = std::collections::HashSet::new();
    for p in paths {
        let Some(rest) = p.strip_prefix("s3://") else {
            continue;
        };
        let bucket = rest.split('/').next().unwrap_or_default().to_string();
        if bucket.is_empty() || !done.insert(bucket.clone()) {
            continue;
        }
        let mut b = AmazonS3Builder::from_env()
            .with_bucket_name(&bucket)
            .with_client_options(
                ClientOptions::new()
                    .with_allow_http(endpoint.is_some_and(|e| e.starts_with("http://"))),
            );
        if std::env::var("AWS_REGION").is_err() && std::env::var("AWS_DEFAULT_REGION").is_err() {
            b = b.with_region("us-east-1");
        }
        if let Some(e) = endpoint {
            b = b.with_endpoint(e);
        }
        let store = b.build().map_err(err)?;
        let u = url::Url::parse(&format!("s3://{bucket}")).map_err(err)?;
        ctx.register_object_store(&u, Arc::new(store));
    }
    Ok(())
}

/// Run `query` over `tables` (name, Arrow IPC file bytes) and `parquet` (name, Parquet files: local paths or
/// `s3://` URIs, read in place), and return the result as an Arrow IPC file.
#[pyfunction]
#[pyo3(signature = (query, tables, parquet=Vec::new(), endpoint=None))]
fn sql_query<'py>(
    py: Python<'py>,
    query: String,
    tables: Vec<(String, Vec<u8>)>,
    parquet: Vec<(String, Vec<String>)>,
    endpoint: Option<String>,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.detach(|| -> PyResult<Vec<u8>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(err)?;
        rt.block_on(async {
            let ctx = SessionContext::new_with_config(
                SessionConfig::new().with_information_schema(false),
            );
            for (name, ipc) in &tables {
                let (schema, batches) = decode(ipc)?;
                let t = MemTable::try_new(schema, vec![batches]).map_err(err)?;
                ctx.register_table(name.as_str(), Arc::new(t))
                    .map_err(err)?;
            }
            for (name, paths) in &parquet {
                register_s3(&ctx, paths, endpoint.as_deref())?;
                let df = ctx
                    .read_parquet(paths.clone(), ParquetReadOptions::default())
                    .await
                    .map_err(err)?;
                ctx.register_table(name.as_str(), df.into_view())
                    .map_err(err)?;
            }
            let df = ctx.sql(&query).await.map_err(err)?;
            let schema = Arc::new(df.schema().as_arrow().clone());
            let batches = df.collect().await.map_err(err)?;
            let mut buf = Vec::new();
            {
                let mut w = FileWriter::try_new(&mut buf, &schema).map_err(err)?;
                for b in &batches {
                    w.write(b).map_err(err)?;
                }
                w.finish().map_err(err)?;
            }
            Ok(buf)
        })
    })?;
    Ok(PyBytes::new(py, &out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sql_query, m)?)?;
    Ok(())
}
