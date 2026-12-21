//! Arrow tables and whole objects for the Python layer (manifests, annotations, attribute tables): Arrow IPC files
//! encoded and decoded here, and objects read, written and listed on local disks, S3 and HTTP, so the Python side
//! needs no pyarrow. Columns cross to Python as plain buffers (the forms are forebay-columns').
use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::{FileWriter, IpcWriteOptions};
use arrow::record_batch::RecordBatch;
use object_store::{ObjectStore, ObjectStoreExt};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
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

#[derive(Clone)]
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
    // One store per bucket (or host) and endpoint for the process: its connections are pooled and reused, where a
    // client per call opened a connection per read (many readers at once then failed to connect).
    let (scheme, rest) = uri.split_once("://").unwrap_or(("", uri));
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let root = format!("{scheme}://{host}");
    let key = (root.clone(), endpoint.map(str::to_string));
    let cached = STORES.lock().unwrap().get(&key).cloned();
    let store = match cached {
        Some(s) => s,
        None => {
            match forebay_io::transport::remote_store(&root, endpoint, "us-east-1").map_err(err)? {
                Some(r) => {
                    STORES.lock().unwrap().insert(key, r.store.clone());
                    r.store
                }
                None => {
                    return Err(PyValueError::new_err(format!(
                        "{uri}: local paths, s3:// and http(s):// are supported"
                    )));
                }
            }
        }
    };
    Ok(Loc::Remote(
        store,
        object_store::path::Path::from(path.trim_end_matches('/')),
    ))
}

type StoreKey = (String, Option<String>);
static STORES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<StoreKey, Arc<dyn object_store::ObjectStore>>>,
> = std::sync::LazyLock::new(Default::default);

/// Retry a store request on transient errors (connection, timeout, server): 3 more attempts, backing off 0.1 s,
/// 0.4 s, 1.6 s. A missing object, an existing one (create-only puts) and failed preconditions are answers, not
/// faults, and return at once.
async fn retry<T, F, Fut>(f: F) -> object_store::Result<T>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = object_store::Result<T>>,
{
    let mut wait = std::time::Duration::from_millis(100);
    for _ in 0..3 {
        match f().await {
            Err(object_store::Error::Generic { .. }) => {
                tokio::time::sleep(wait).await;
                wait *= 4;
            }
            r => return r,
        }
    }
    f().await
}

fn not_found(uri: &str) -> PyErr {
    PyFileNotFoundError::new_err(format!("{uri}: no such object"))
}

/// A URI that passes through a penstock (`.../v00000003.penstock/rows.arrow`): `(the penstock's URI, the member
/// path)`. A URI ending in `.penstock` names the penstock as a directory of members (member path empty).
fn split_penstock(uri: &str) -> Option<(&str, &str)> {
    const EXT: &str = ".penstock";
    // (or a backslash: a Windows path joined with os.path.join)
    if let Some(i) = uri.find(".penstock/").or_else(|| uri.find(".penstock\\")) {
        return Some((&uri[..i + EXT.len()], &uri[i + EXT.len() + 1..]));
    }
    uri.ends_with(EXT).then_some((uri, ""))
}

type PenstockKey = (String, Option<String>, (u64, String));
/// Each penstock's members, read once per file: keyed by URI, size and identity tag (a local file's modification
/// time, a remote object's ETag), so a dataset written again under the same name is read afresh.
static PENSTOCKS: std::sync::LazyLock<
    std::sync::Mutex<
        std::collections::HashMap<PenstockKey, Arc<Vec<forebay_manifest::penstock::Entry>>>,
    >,
> = std::sync::LazyLock::new(Default::default);

/// Bytes `[offset, offset + length)` of the object at `loc` (`uri` names it in errors).
fn read_range(py: Python<'_>, loc: &Loc, offset: u64, length: u64, uri: &str) -> PyResult<Vec<u8>> {
    match loc.clone() {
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
            }),
        Loc::Remote(store, path) => Ok(py
            .detach(|| {
                rt().block_on(async move {
                    if length == 0 {
                        return Ok(bytes::Bytes::new());
                    }
                    retry(|| store.get_range(&path, offset..offset + length)).await
                })
            })
            .map_err(|e| match e {
                object_store::Error::NotFound { .. } => not_found(uri),
                e => err(e),
            })?
            .to_vec()),
    }
}

/// The penstock at `uri`: its location and members (cached, see `PENSTOCKS`).
fn penstock_at(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<(Loc, Arc<Vec<forebay_manifest::penstock::Entry>>)> {
    use forebay_manifest::penstock;
    let loc = locate(uri, endpoint)?;
    let stamp = match &loc {
        Loc::Local(p) => {
            let m = std::fs::metadata(p).map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => not_found(uri),
                _ => err(e),
            })?;
            (m.len(), local_tag(&m))
        }
        // (a penstock written again at the same URL is another: its size and tag key the cache, as a file's do)
        Loc::Remote(store, path) => py
            .detach(|| rt().block_on(async { retry(|| store.head(path)).await }))
            .map(|m| (m.size, remote_tag(&m)))
            .map_err(|e| match e {
                object_store::Error::NotFound { .. } => not_found(uri),
                e => err(e),
            })?,
    };
    let key = (uri.to_string(), endpoint.map(str::to_string), stamp);
    if let Some(e) = PENSTOCKS.lock().unwrap().get(&key) {
        return Ok((loc, e.clone()));
    }
    let bad = |e: penstock::PenstockError| match e {
        penstock::PenstockError::Io(e) if e.kind() == std::io::ErrorKind::NotFound => {
            not_found(uri)
        }
        e => PyValueError::new_err(format!("{uri}: {e}")),
    };
    let entries = match loc.clone() {
        Loc::Local(p) => py.detach(|| penstock::index_file(&p)).map_err(bad)?,
        Loc::Remote(store, path) => py
            .detach(|| {
                rt().block_on(async move {
                    let io = |e: object_store::Error| match e {
                        object_store::Error::NotFound { .. } => penstock::PenstockError::Io(
                            std::io::Error::from(std::io::ErrorKind::NotFound),
                        ),
                        e => penstock::PenstockError::Io(std::io::Error::other(e)),
                    };
                    let opts = object_store::GetOptions {
                        range: Some(object_store::GetRange::Suffix(penstock::TAIL)),
                        ..Default::default()
                    };
                    let got = retry(|| store.get_opts(&path, opts.clone()))
                        .await
                        .map_err(io)?;
                    let size = got.meta.size;
                    let tail = got.bytes().await.map_err(io)?;
                    let (cd_off, cd_len) = penstock::central_directory(&tail, size)?;
                    let head_len = penstock::MARKER_OFFSET + penstock::MARKER.len() as u64;
                    let ranges = [cd_off..cd_off + cd_len, 0..head_len];
                    let parts = retry(|| store.get_ranges(&path, &ranges))
                        .await
                        .map_err(io)?;
                    if !penstock::is_penstock(&parts[1]) {
                        return Err(penstock::PenstockError::Invalid(
                            "no penstock marker at the start".into(),
                        ));
                    }
                    penstock::entries(&parts[0])
                })
            })
            .map_err(bad)?,
    };
    let entries = Arc::new(entries);
    PENSTOCKS.lock().unwrap().insert(key, entries.clone());
    Ok((loc, entries))
}

/// The member a URI names inside a penstock: `(penstock location, member)`; `None` when the URI does not pass
/// through a penstock, or names the penstock file itself.
fn penstock_member(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Option<(Loc, forebay_manifest::penstock::Entry)>> {
    let Some((file, name)) = split_penstock(uri) else {
        return Ok(None);
    };
    if name.is_empty() {
        return Ok(None); // (the penstock file itself: an object like any other)
    }
    let (loc, entries) = penstock_at(py, file, endpoint)?;
    match forebay_manifest::penstock::find(&entries, name) {
        Some(e) => Ok(Some((loc, e.clone()))),
        None => Err(not_found(uri)),
    }
}

fn read_only(uri: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{uri}: a penstock's members are read-only (a version is written whole)"
    ))
}

/// The whole object at `uri` (a local path, `s3://bucket/key` or `http(s)://host/path`).
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_get<'py>(
    py: Python<'py>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    if let Some((loc, e)) = penstock_member(py, uri, endpoint)? {
        return Ok(PyBytes::new(
            py,
            &read_range(py, &loc, e.offset, e.len, uri)?,
        ));
    }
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
                    retry(|| async { store.get(&path).await?.bytes().await }).await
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
    if split_penstock(uri).is_some_and(|(_, m)| !m.is_empty()) {
        return Err(read_only(uri));
    }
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
    if let Some((_, e)) = penstock_member(py, uri, endpoint)? {
        return Ok(e.len);
    }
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

/// An object's identity tag: its ETag on an object store (else its version, else its last-modified time); a local
/// file's modification time in nanoseconds. A same-size replacement changes it.
fn local_tag(m: &std::fs::Metadata) -> String {
    let ns = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    format!("mtime:{ns}")
}

fn remote_tag(m: &object_store::ObjectMeta) -> String {
    match (&m.e_tag, &m.version) {
        (Some(e), _) => format!("etag:{e}"),
        (None, Some(v)) => format!("version:{v}"),
        _ => format!(
            "modified:{}",
            m.last_modified.timestamp_nanos_opt().unwrap_or(0)
        ),
    }
}

/// The size of the object at `uri` and its identity tag (see `local_tag`, `remote_tag`).
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_stat(py: Python<'_>, uri: &str, endpoint: Option<&str>) -> PyResult<(u64, String)> {
    if let Some((_, e)) = penstock_member(py, uri, endpoint)? {
        return Ok((e.len, format!("penstock:{}:{:08x}", e.offset, e.crc32)));
    }
    match locate(uri, endpoint)? {
        Loc::Local(p) => py
            .detach(|| std::fs::metadata(&p))
            .map(|m| (m.len(), local_tag(&m)))
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => not_found(uri),
                _ => err(e),
            }),
        Loc::Remote(store, path) => py
            .detach(|| rt().block_on(async move { store.head(&path).await }))
            .map(|m| (m.size, remote_tag(&m)))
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
    if let Some((loc, e)) = penstock_member(py, uri, endpoint)? {
        // (within the member: a range past its end returns fewer bytes, as a local file does)
        let start = offset.min(e.len);
        let n = length.min(e.len - start);
        return Ok(PyBytes::new(
            py,
            &read_range(py, &loc, e.offset + start, n, uri)?,
        ));
    }
    let loc = locate(uri, endpoint)?;
    Ok(PyBytes::new(
        py,
        &read_range(py, &loc, offset, length, uri)?,
    ))
}

/// A penstock (forebay's one-file manifest version) of `members`, in order, as bytes.
#[pyfunction]
fn penstock_encode<'py>(
    py: Python<'py>,
    members: Vec<(String, Vec<u8>)>,
) -> PyResult<Bound<'py, PyBytes>> {
    let data = py
        .detach(|| {
            forebay_manifest::penstock::encode(
                members.iter().map(|(n, d)| (n.as_str(), d.as_slice())),
            )
        })
        .map_err(err)?;
    Ok(PyBytes::new(py, &data))
}

/// The members of the penstock at `uri`: `(name, offset of its data, length)`, in file order. Reads the file's
/// tail, its central directory and its marker: three ranged reads.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn penstock_index(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Vec<(String, u64, u64, u32)>> {
    let (_, entries) = penstock_at(py, uri, endpoint)?;
    Ok(entries
        .iter()
        .map(|e| (e.name.clone(), e.offset, e.len, e.crc32))
        .collect())
}

/// Remote overwrites above this go up as multipart uploads, in parts of `MULTIPART_PART` (each part a request
/// with its own timeout).
const MULTIPART_BYTES: usize = 32 << 20;
const MULTIPART_PART: usize = 16 << 20;

/// Write `data` as the object at `uri` (local parent directories are created).
#[pyfunction]
#[pyo3(signature = (uri, data, endpoint=None, create=false))]
fn store_put(
    py: Python<'_>,
    uri: &str,
    data: &[u8],
    endpoint: Option<&str>,
    create: bool,
) -> PyResult<()> {
    put_owned(py, uri, data.to_vec(), endpoint, create)
}

/// [`store_put`] of bytes Rust already owns (moved into the write, not copied).
pub(crate) fn put_owned(
    py: Python<'_>,
    uri: &str,
    data: Vec<u8>,
    endpoint: Option<&str>,
    create: bool,
) -> PyResult<()> {
    if split_penstock(uri).is_some_and(|(_, m)| !m.is_empty()) {
        return Err(read_only(uri));
    }
    let exists = || pyo3::exceptions::PyFileExistsError::new_err(uri.to_string());
    match locate(uri, endpoint)? {
        Loc::Local(p) => {
            let r = py.detach(|| -> std::io::Result<()> {
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                // (write then rename: a reader never sees a partial file; create-only: a hard link, which fails
                // when the name exists, so two writers cannot both claim it)
                let tmp = p.with_extension(format!("forebay-tmp-{}", std::process::id()));
                std::fs::write(&tmp, &data)?;
                let out = if create {
                    std::fs::hard_link(&tmp, &p)
                } else {
                    std::fs::rename(&tmp, &p)
                };
                if create || out.is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
                out
            });
            match r {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(exists()),
                r => r.map_err(err),
            }
        }
        Loc::Remote(store, path) => {
            let mode = if create {
                object_store::PutMode::Create
            } else {
                object_store::PutMode::Overwrite
            };
            // A large overwrite (a primed media file, up to `file_mb`) goes up in parts: one PUT of a gigabyte had
            // to finish within the client's 30 s request timeout and failed on a slow or busy link. A create-only
            // write (a commit point) stays one conditional PUT; those are small.
            if !create && data.len() > MULTIPART_BYTES {
                let r = py.detach(|| {
                    rt().block_on(async move {
                        let upload = store.put_multipart(&path).await?;
                        let mut w = object_store::WriteMultipart::new_with_chunk_size(
                            upload,
                            MULTIPART_PART,
                        );
                        w.write(&data);
                        w.finish().await
                    })
                });
                return r.map(|_| ()).map_err(err);
            }
            let r = py.detach(|| {
                rt().block_on(async move { store.put_opts(&path, data.into(), mode.into()).await })
            });
            match r {
                Err(object_store::Error::AlreadyExists { .. })
                | Err(object_store::Error::Precondition { .. }) => Err(exists()),
                r => r.map(|_| ()).map_err(err),
            }
        }
    }
}

/// The objects under `uri` (recursively): `(path relative to uri, size)`, sorted. A missing local directory or
/// an empty prefix lists nothing.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_list(py: Python<'_>, uri: &str, endpoint: Option<&str>) -> PyResult<Vec<(String, u64)>> {
    Ok(list_tagged(py, uri, endpoint)?
        .into_iter()
        .map(|(p, n, _)| (p, n))
        .collect())
}

/// The objects under `uri` (recursively): `(path relative to uri, size, identity tag)`, sorted (see `store_stat`).
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_list_stat(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Vec<(String, u64, String)>> {
    list_tagged(py, uri, endpoint)
}

/// The objects directly or recursively under `uri`: `(path relative to uri, size, modified)`, modified in
/// nanoseconds since the epoch (a local file's modification time, an object's last-modified time), sorted.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None))]
fn store_list_modified(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Vec<(String, u64, i64)>> {
    let mut out: Vec<(String, u64, i64)> = match locate(uri, endpoint)? {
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
                                .components()
                                .map(|c| c.as_os_str().to_string_lossy())
                                .collect::<Vec<_>>()
                                .join("/");
                            let ns = m
                                .modified()
                                .ok()
                                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                .map_or(0, |d| d.as_nanos() as i64);
                            v.push((rel, m.len(), ns));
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
                                (
                                    rel.to_string(),
                                    m.size,
                                    m.last_modified.timestamp_nanos_opt().unwrap_or(0),
                                )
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

fn list_tagged(
    py: Python<'_>,
    uri: &str,
    endpoint: Option<&str>,
) -> PyResult<Vec<(String, u64, String)>> {
    if let Some((file, inner)) = split_penstock(uri) {
        // A penstock listed as a directory of its members (or a prefix of them).
        let (_, entries) = penstock_at(py, file, endpoint)?;
        let prefix = if inner.is_empty() {
            String::new()
        } else {
            format!("{}/", inner.trim_end_matches('/'))
        };
        let mut out: Vec<(String, u64, String)> = entries
            .iter()
            .filter(|e| {
                e.name != forebay_manifest::penstock::MARKER_NAME && e.name.starts_with(&prefix)
            })
            .map(|e| {
                (
                    e.name[prefix.len()..].to_string(),
                    e.len,
                    format!("penstock:{}:{:08x}", e.offset, e.crc32),
                )
            })
            .collect();
        out.sort();
        return Ok(out);
    }
    let mut out: Vec<(String, u64, String)> = match locate(uri, endpoint)? {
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
                            // '/'-separated on every platform (as remote listings are).
                            let rel = p
                                .strip_prefix(&root)
                                .unwrap_or(&p)
                                .components()
                                .map(|c| c.as_os_str().to_string_lossy())
                                .collect::<Vec<_>>()
                                .join("/");
                            v.push((rel, m.len(), local_tag(&m)));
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
                                (rel.to_string(), m.size, remote_tag(&m))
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

/// Decode an Arrow IPC file (all batches, or the named `columns`): `{name: column}` in schema order (see the
/// module docs for a column's form), plus the schema's metadata under the key `None`.
#[pyfunction]
#[pyo3(signature = (data, columns=None))]
fn arrow_decode<'py>(
    py: Python<'py>,
    data: &[u8],
    columns: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (schema, batches) = py
        .detach(|| -> Result<_, arrow::error::ArrowError> {
            // (the file read where it is, and only the named columns decoded)
            let r = FileReader::try_new(std::io::Cursor::new(data), None)?;
            let projection = columns.as_ref().map(|c| {
                let fields = r.schema();
                (0..fields.fields().len())
                    .filter(|&i| c.iter().any(|n| n == fields.field(i).name()))
                    .collect::<Vec<usize>>()
            });
            // (a projected reader still reports the whole file's schema)
            let (r, schema) = match projection {
                Some(p) => {
                    let schema = Arc::new(r.schema().project(&p)?);
                    (
                        FileReader::try_new(std::io::Cursor::new(data), Some(p))?,
                        schema,
                    )
                }
                None => {
                    let schema = r.schema();
                    (r, schema)
                }
            };
            let batches = r.collect::<Result<Vec<RecordBatch>, _>>()?;
            Ok((schema, batches))
        })
        .map_err(err)?;
    columns_dict(py, &schema, &batches, columns.as_deref())
}

/// `{name: column}` of `batches` in schema order (all columns, or the named ones), plus the schema's metadata
/// under the key `None`: what [`arrow_decode`] and [`arrow_stream`] return.
fn columns_dict<'py>(
    py: Python<'py>,
    schema: &Schema,
    batches: &[RecordBatch],
    columns: Option<&[String]>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (i, f) in schema.fields().iter().enumerate() {
        if columns.is_some_and(|c| !c.iter().any(|n| n == f.name())) {
            continue;
        }
        let parts: Vec<ArrayRef> = batches.iter().map(|b| b.column(i).clone()).collect();
        let a: ArrayRef = if parts.is_empty() {
            arrow::array::new_empty_array(f.data_type())
        } else if parts.len() == 1 {
            parts[0].clone() // (one record batch: its column as it is)
        } else {
            arrow::compute::concat(&parts.iter().map(|a| a.as_ref()).collect::<Vec<_>>())
                .map_err(err)?
        };
        out.set_item(
            f.name(),
            forebay_columns::to_python(py, f.name(), &a, f.is_nullable())?,
        )?;
    }
    let meta = PyDict::new(py);
    for (k, v) in schema.metadata() {
        meta.set_item(k, v)?;
    }
    out.set_item(py.None(), meta)?;
    Ok(out)
}

/// Read a table from any object with the Arrow PyCapsule stream interface (`__arrow_c_stream__`: pyarrow,
/// pandas, polars, DuckDB, ...), as [`arrow_decode`] reads a file. The stream is moved out of its capsule (left
/// released, as the interface requires) and read without Python.
#[pyfunction]
#[pyo3(signature = (table, columns=None))]
fn arrow_stream<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    columns: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
    use arrow::record_batch::RecordBatchReader;
    use pyo3::types::PyCapsule;

    let capsule = table.call_method0("__arrow_c_stream__")?;
    let capsule = capsule
        .cast::<PyCapsule>()
        .map_err(|_| PyValueError::new_err("__arrow_c_stream__ did not return a capsule"))?;
    let raw = capsule
        .pointer_checked(Some(c"arrow_array_stream"))?
        .as_ptr()
        .cast::<FFI_ArrowArrayStream>();
    // SAFETY: the capsule holds a valid FFI_ArrowArrayStream (its name says so); from_raw moves it out and leaves
    // a released stream behind, which the capsule's destructor then skips, as the interface specifies.
    let stream = unsafe { FFI_ArrowArrayStream::from_raw(raw) };
    let (schema, batches) = py
        .detach(|| -> Result<_, arrow::error::ArrowError> {
            let reader = ArrowArrayStreamReader::try_new(stream)?;
            let schema = reader.schema();
            let batches = reader.collect::<Result<Vec<RecordBatch>, _>>()?;
            Ok((schema, batches))
        })
        .map_err(err)?;
    columns_dict(py, &schema, &batches, columns.as_deref())
}

/// One column of one row group from Python: `(values, offsets, valid)`: the rows' values as a list of bytes
/// (concatenated here, once), offsets as little-endian int64 bytes, valid one byte per row.
type MediaColumnIn<'py> = (Vec<Bound<'py, PyAny>>, Vec<u8>, Vec<u8>);

/// Per column, `(offsets, lengths)` of its rows in a media file (little-endian uint64 bytes).
type MediaRangesOut<'py> = Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>;

/// A primed media file (`forebay_manifest::write_media`): `groups` are row groups, each a list per column of
/// `(values, offsets, valid)` (values: a list of bytes per row; offsets little-endian int64, rows + 1; valid one
/// byte per row, empty: every row holds a value). Writes the file to `out` (local path or object URI; None: not
/// written, e.g. to measure it) and returns its size and per column `(offsets, lengths)` of its rows in the file
/// (little-endian uint64 bytes).
#[pyfunction]
#[pyo3(signature = (names, groups, out=None, endpoint=None))]
fn media_write<'py>(
    py: Python<'py>,
    names: Vec<String>,
    groups: Vec<Vec<MediaColumnIn<'py>>>,
    out: Option<&str>,
    endpoint: Option<&str>,
) -> PyResult<(usize, MediaRangesOut<'py>)> {
    let groups: Vec<forebay_manifest::MediaGroup> = groups
        .into_iter()
        .map(|g| {
            g.into_iter()
                .map(|(vals, o, valid)| {
                    // (any bytes-like value, read in place: bytes, bytearray, memoryview, NumPy)
                    let held = vals
                        .iter()
                        .map(|b| crate::borrowed::Borrowed::<u8>::get(b, "media_write(values)"))
                        .collect::<PyResult<Vec<_>>>()?;
                    let mut v = Vec::with_capacity(held.iter().map(|b| b.slice().len()).sum());
                    for b in &held {
                        v.extend_from_slice(b.slice());
                    }
                    let valid: Vec<bool> = valid.iter().map(|&b| b != 0).collect();
                    let offs: Vec<i64> = o
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|x| i64::from_le_bytes(*x))
                        .collect();
                    Ok((v, offs, valid))
                })
                .collect::<PyResult<_>>()
        })
        .collect::<PyResult<_>>()?;
    let (bytes, ranges) = py
        .detach(|| forebay_manifest::write_media(&names, groups))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let size = bytes.len();
    if let Some(out) = out {
        put_owned(py, out, bytes, endpoint, false)?;
    }
    let ranges = ranges
        .iter()
        .map(|r| {
            let o: Vec<u8> = r.iter().flat_map(|x| x.0.to_le_bytes()).collect();
            let l: Vec<u8> = r.iter().flat_map(|x| x.1.to_le_bytes()).collect();
            (PyBytes::new(py, &o), PyBytes::new(py, &l))
        })
        .collect();
    Ok((size, ranges))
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
        let (a, nullable) = forebay_columns::from_python(name, c)?;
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
                        matches!(
                            **v,
                            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                        )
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
    m.add_function(wrap_pyfunction!(store_stat, m)?)?;
    m.add_function(wrap_pyfunction!(store_list_stat, m)?)?;
    m.add_function(wrap_pyfunction!(store_delete, m)?)?;
    m.add_function(wrap_pyfunction!(store_get_range, m)?)?;
    m.add_function(wrap_pyfunction!(penstock_encode, m)?)?;
    m.add_function(wrap_pyfunction!(penstock_index, m)?)?;
    m.add_function(wrap_pyfunction!(store_list_modified, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_decode, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_stream, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_encode, m)?)?;
    m.add_function(wrap_pyfunction!(media_write, m)?)?;
    Ok(())
}
