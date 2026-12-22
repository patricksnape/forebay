//! A dataset as a reader opens it: its transport and its manifest at one version. A remote dataset's manifest is
//! fetched (its newest version, unless the reader names a manifest) and mirrored locally; the handle pins the
//! version it was opened at, and the reader's cache of remote reads is kept under that version
//! ([`crate::plan_cache::for_dataset`]).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use forebay_io::{FileTransport, ObjectStoreTransport, Transport};

use crate::{Error, Result};

/// A dataset opened at one manifest version. Its reads go through `transport` and its cache of remote reads is kept
/// under the version it was opened at, so readers of two versions of one dataset, open at once, never share
/// entries.
#[derive(Clone)]
pub struct Dataset {
    /// The dataset's URI (a local path, `s3://` or `http(s)://`).
    pub uri: String,
    pub transport: Arc<dyn Transport>,
    /// The manifest directory it was opened at (a remote dataset's: one version's local mirror).
    pub manifest: PathBuf,
    /// A remote dataset's manifest version: the name of its manifest directory.
    version: Option<String>,
}

impl Dataset {
    /// Open the dataset at `uri`: its transport and its local manifest directory, `manifest` when given, else
    /// fetched for a remote dataset (its newest version) or the dataset's own `_forebay` directory.
    pub fn open(
        uri: &str,
        endpoint: Option<&str>,
        region: &str,
        manifest: Option<&PathBuf>,
        rt: &tokio::runtime::Runtime,
    ) -> Result<Self> {
        let remote = forebay_io::remote_store(uri, endpoint, region)
            .map_err(|e| Error::Read(e.to_string()))?;
        if remote.is_some() {
            log::debug!("reading {uri} from its store");
        }
        Ok(match remote {
            Some(r) => {
                let dir = match manifest {
                    Some(d) => d.clone(),
                    None => {
                        fetch_manifest(rt, &r.store, &r.key, &r.prefix, (uri, endpoint, region))?
                    }
                };
                Dataset::remote(
                    uri,
                    Arc::new(forebay_io::InflateTransport::new(Arc::new(
                        ObjectStoreTransport::new(r.store),
                    ))),
                    dir,
                )
            }
            None => {
                let manifest = manifest
                    .cloned()
                    .unwrap_or_else(|| PathBuf::from(uri).join("_forebay"));
                let files = FileTransport::new("/").expecting(indexed_sizes(uri, &manifest));
                Dataset {
                    uri: uri.to_string(),
                    transport: Arc::new(forebay_io::InflateTransport::new(Arc::new(files))),
                    manifest,
                    version: None,
                }
            }
        })
    }

    /// A remote dataset whose manifest directory `manifest` the caller fetched or was given, read through
    /// `transport`: pinned at that directory's version.
    pub fn remote(uri: &str, transport: Arc<dyn Transport>, manifest: PathBuf) -> Self {
        // (the cache keeps each manifest version's entries apart)
        let version = manifest
            .file_name()
            .map(|v| v.to_string_lossy().into_owned());
        Dataset {
            uri: uri.to_string(),
            transport,
            manifest,
            version,
        }
    }

    /// The manifest version a remote dataset was opened at (None: a local dataset).
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }
}

/// The sizes the files of the local dataset at `uri` had when it was indexed.
pub fn indexed_sizes(uri: &str, manifest: &Path) -> forebay_io::Sizes {
    let (uri, manifest) = (uri.to_string(), manifest.to_path_buf());
    forebay_io::Sizes::new(move || {
        let mut sizes = Vec::new();
        // (a dataset without a manifest has none to compare)
        let _ = forebay_manifest::Manifest::object_sizes(&manifest, &uri, |object, n| {
            sizes.push((forebay_io::object_hash(object), n));
        });
        sizes
    })
}

/// The runtime remote manifests fetch their index parts on (two workers, for the process).
fn fetch_runtime() -> &'static tokio::runtime::Runtime {
    static RT: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("forebay-manifest-fetch")
            .enable_all()
            .build()
            .expect("forebay: the manifest fetch runtime")
    })
}

/// The dataset a remote manifest belongs to: its URI, endpoint and region (the fetcher of its index parts opens
/// its own store from them).
pub type RemoteSource<'a> = (&'a str, Option<&'a str>, &'a str);

/// A remote dataset's key (`http/host:port/path`, `bucket/prefix`) as one directory name that is valid on every
/// platform (Windows refuses `:` and other characters in names): the characters other than letters, digits, `.`,
/// `_` and `-` replaced by `_`, then a hash of the whole key, so two keys never share a directory.
pub fn local_name(key: &str) -> String {
    let safe: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // (FNV-1a)
    for b in key.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{safe}-{h:016x}")
}

pub fn fetch_manifest(
    rt: &tokio::runtime::Runtime,
    store: &Arc<dyn object_store::ObjectStore>,
    key: &str,
    prefix: &str,
    source: RemoteSource<'_>,
) -> Result<PathBuf> {
    use forebay_io::retry_brief;
    use object_store::ObjectStoreExt;
    let dir = forebay_manifest::default_cache_dir()
        .join("remote")
        .join(local_name(key));
    std::fs::create_dir_all(&dir)?;
    // The newest version's penstock, mirrored here as a directory of its tables (fetched by byte range), which
    // Manifest::open reads as a version. Index parts are fetched when a row of theirs is first read.
    let base = object_store::path::Path::from(format!("{prefix}/_forebay"));
    let listed = rt
        .block_on(async { retry_brief(|| store.list_with_delimiter(Some(&base))).await })
        .map_err(|e| Error::Read(format!("{base}: {e}")))?;
    let version = listed
        .objects
        .iter()
        .filter_map(|o| forebay_manifest::version_of(o.location.filename()?))
        .max();
    let v = version.ok_or_else(|| {
        Error::Read(forebay_manifest::ManifestError::Missing(base.to_string()).to_string())
    })?;
    use forebay_manifest::penstock;
    let name = format!("v{v:08}.penstock");
    let path = object_store::path::Path::from(format!("{prefix}/_forebay/{name}"));
    let read = |e: object_store::Error| Error::Read(format!("{path}: {e}"));
    let opts = object_store::GetOptions {
        range: Some(object_store::GetRange::Suffix(penstock::TAIL)),
        ..Default::default()
    };
    let got = rt
        .block_on(async { retry_brief(|| store.get_opts(&path, opts.clone())).await })
        .map_err(read)?;
    let size = got.meta.size;
    let tail = rt.block_on(got.bytes()).map_err(read)?;
    let bad = |e: penstock::PenstockError| Error::Read(format!("{path}: {e}"));
    let (cd_off, cd_len) = penstock::central_directory(&tail, size).map_err(bad)?;
    let head_len = penstock::MARKER_OFFSET + penstock::MARKER.len() as u64;
    let parts = rt
        .block_on(async {
            store
                .get_ranges(&path, &[cd_off..cd_off + cd_len, 0..head_len])
                .await
        })
        .map_err(read)?;
    if !penstock::is_penstock(&parts[1]) {
        return Err(Error::Read(format!("{path}: not a penstock")));
    }
    let entries = penstock::entries(&parts[0]).map_err(bad)?;
    // (the mirror is named by the penstock's size and central directory, which hold every member's place: another
    // penstock at this key and version, such as a dataset written again, never reads this one's index parts)
    let mut id: u64 = 0xcbf2_9ce4_8422_2325; // (FNV-1a)
    for b in size.to_le_bytes().iter().chain(parts[0].iter()) {
        id = (id ^ *b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    let local = dir.join(format!("v{v:08}-{id:016x}-penstock"));
    std::fs::create_dir_all(&local)?;
    for e in entries
        .iter()
        .filter(|e| e.name != penstock::MARKER_NAME && !e.name.starts_with("index/"))
    {
        let b = rt
            .block_on(async {
                retry_brief(|| store.get_range(&path, e.offset..e.offset + e.len)).await
            })
            .map_err(read)?;
        std::fs::write(local.join(&e.name), b)?;
    }
    // (each member's byte range in the penstock, for the index parts fetched later)
    let members: std::collections::HashMap<String, (u64, u64)> = entries
        .into_iter()
        .map(|e| (e.name, (e.offset, e.len)))
        .collect();
    let base = format!("{prefix}/_forebay/{name}");
    let (uri, endpoint, region) = (
        source.0.to_string(),
        source.1.map(str::to_string),
        source.2.to_string(),
    );
    // (the fetcher's own store, made on the fetch runtime: a store's connections live on the runtime that
    // made them, and the engine's may be gone by the time a part is first needed)
    let own: Arc<tokio::sync::OnceCell<Arc<dyn object_store::ObjectStore>>> =
        Arc::new(Default::default());
    forebay_manifest::register_fetcher(
        &local,
        Arc::new(move |name: &str| {
            // A part is fetched where a row is first located: any thread, a worker of a runtime or none, and the
            // runtime that opened the manifest may be gone or idle. The fetch runs on forebay's own fetch runtime,
            // and the caller waits for its answer.
            // (a member is a byte range of the penstock)
            let &(off, len) = members.get(name).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::NotFound, format!("{base}/{name}"))
            })?;
            let path = object_store::path::Path::from(base.as_str());
            let range = off..off + len;
            let (tx, rx) = std::sync::mpsc::channel();
            let (own, p, range) = (own.clone(), path.clone(), range.clone());
            let (uri, endpoint, region) = (uri.clone(), endpoint.clone(), region.clone());
            fetch_runtime().spawn(async move {
                let r = async {
                    let st = own
                        .get_or_try_init(|| async {
                            forebay_io::remote_store(&uri, endpoint.as_deref(), &region)?
                                .map(|r| r.store)
                                .ok_or_else(|| object_store::Error::Generic {
                                    store: "forebay",
                                    source: format!("{uri}: not a remote dataset").into(),
                                })
                        })
                        .await?;
                    st.get_range(&p, range).await
                }
                .await;
                let _ = tx.send(r);
            });
            let got = match tokio::runtime::Handle::try_current() {
                Ok(c) if c.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                    tokio::task::block_in_place(|| rx.recv())
                }
                _ => rx.recv(),
            };
            got.map_err(|e| std::io::Error::other(format!("{path}: {e}")))?
                .map(|b| b.to_vec())
                .map_err(|e| std::io::Error::other(format!("{path}: {e}")))
        }),
    );
    Ok(local)
}

#[cfg(test)]
mod tests {
    use super::local_name;

    /// A remote key becomes one directory name with no character Windows refuses, distinct per key.
    #[test]
    fn remote_keys_make_valid_distinct_names() {
        let a = local_name("http/127.0.0.1:59312/ds");
        assert!(
            !a.contains([':', '/', '\\', '*', '?', '"', '<', '>', '|']),
            "{a}"
        );
        assert!(a.starts_with("http_127.0.0.1_59312_ds-"), "{a}");
        assert_ne!(a, local_name("http/127.0.0.1_59312/ds")); // (the same safe text, another key)
        assert_eq!(local_name("bucket/x/y"), local_name("bucket/x/y"));
    }
}
