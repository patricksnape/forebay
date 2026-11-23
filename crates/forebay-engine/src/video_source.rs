//! Where a video lane's rows come from, and their media indexes.
//!
//! * A forebay manifest (Lance dataset + `_forebay/`): each row has its media byte range and a
//!   precomputed media index blob (`media_index`), read with one small ranged read.
//! * A plain folder of media files, local or `s3://bucket/prefix/` (no ingest step): each file is a
//!   row, labelled by its first sub-directory (ImageFolder style). There is no precomputed index, so
//!   the lane builds one with ffprobe the first time it touches a file (an S3 object is downloaded
//!   whole for that) and caches it on disk (`~/.cache/forebay/index`). This is the "meet people where
//!   they are" path; [`IndexStats`] records what it costs so `explain` can point at `ingest`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use forebay_index::MediaIndex;
use forebay_io::{Read, Scheduler};

use crate::{Error, Result};

pub(crate) struct Row {
    /// (object, offset, length) of the media bytes.
    pub media: (u32, u64, u64),
    /// (object, offset, length) of the precomputed index blob; None = build it (folder source).
    pub index: Option<(u32, u64, u32)>,
    pub label: i64,
    /// Seconds / pixels when known up front (manifest columns, or after indexing); NaN / 0 if not.
    pub duration: f64,
    pub width: u32,
    pub height: u32,
}

/// What getting indexes cost (all monotonic counters).
#[derive(Default)]
pub struct IndexStats {
    /// Index blobs read from the manifest's dataset.
    pub blob_reads: AtomicU64,
    pub blob_bytes: AtomicU64,
    /// Indexes built with ffprobe (folder source), and the wall time spent building them.
    pub built: AtomicU64,
    pub build_ns: AtomicU64,
    /// Bytes downloaded only to build an index (whole S3 objects).
    pub download_bytes: AtomicU64,
    /// Indexes found in the on-disk cache.
    pub disk_hits: AtomicU64,
    /// Lookups served by the in-memory cache.
    pub memory_hits: AtomicU64,
    pub failed: AtomicU64,
}

/// Objects, rows and class names of a folder source.
pub(crate) type Listing = (Vec<Arc<str>>, Vec<Row>, Vec<String>);

const MEDIA_EXT: &[&str] = &["mp4", "m4v", "mov", "mkv", "webm"];

/// List a local folder of media files (recursive, sorted): objects are paths relative to `/` (the
/// lane reads them through `FileTransport::new("/")`), labels the index of the first sub-directory.
pub(crate) fn folder_rows(dir: &Path) -> Result<Listing> {
    fn walk(d: &Path, out: &mut Vec<(PathBuf, u64)>) -> std::io::Result<()> {
        for e in std::fs::read_dir(d)? {
            let p = e?.path();
            // Follows symlinks (a folder of links to videos elsewhere works).
            let Ok(m) = std::fs::metadata(&p) else {
                continue;
            };
            if m.is_dir() {
                walk(&p, out)?;
            } else if p
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| MEDIA_EXT.contains(&x.to_ascii_lowercase().as_str()))
            {
                out.push((p, m.len()));
            }
        }
        Ok(())
    }
    let dir = std::fs::canonicalize(dir)?;
    let mut files = Vec::new();
    walk(&dir, &mut files)?;
    files.sort();
    let names: Vec<Option<String>> = files
        .iter()
        .map(|(p, _)| {
            let rel = p.strip_prefix(&dir).ok()?;
            let mut c = rel.components();
            let first = c.next()?;
            c.next()?; // a file directly in `dir` has no class
            Some(first.as_os_str().to_string_lossy().into_owned())
        })
        .collect();
    let mut classes: Vec<String> = names.iter().flatten().cloned().collect();
    classes.sort();
    classes.dedup();
    let objects = files
        .iter()
        .map(|(p, _)| Arc::from(p.to_string_lossy().trim_start_matches('/')))
        .collect();
    let rows = files
        .iter()
        .zip(&names)
        .enumerate()
        .map(|(i, ((_, len), name))| Row {
            media: (i as u32, 0, *len),
            index: None,
            label: name
                .as_ref()
                .map_or(-1, |n| classes.binary_search(n).unwrap() as i64),
            duration: f64::NAN,
            width: 0,
            height: 0,
        })
        .collect();
    Ok((objects, rows, classes))
}

/// List `s3://bucket/prefix/` media objects (sorted keys), labelled like [`folder_rows`].
pub(crate) async fn s3_folder_rows(
    store: &Arc<dyn object_store::ObjectStore>,
    prefix: &str,
) -> Result<Listing> {
    use futures::TryStreamExt;
    let p = object_store::path::Path::from(prefix);
    let mut metas: Vec<(String, u64)> = store
        .list(Some(&p))
        .map_ok(|m| (m.location.to_string(), m.size))
        .try_collect::<Vec<_>>()
        .await
        .map_err(|e| Error::Read(format!("list {prefix}: {e}")))?
        .into_iter()
        .filter(|(k, _)| {
            k.rsplit_once('.')
                .is_some_and(|(_, x)| MEDIA_EXT.contains(&x.to_ascii_lowercase().as_str()))
        })
        .collect();
    metas.sort();
    let base = prefix.trim_end_matches('/');
    let names: Vec<Option<String>> = metas
        .iter()
        .map(|(k, _)| {
            let rel = k.strip_prefix(base)?.trim_start_matches('/');
            let (first, rest) = rel.split_once('/')?;
            (!rest.is_empty()).then(|| first.to_string())
        })
        .collect();
    let mut classes: Vec<String> = names.iter().flatten().cloned().collect();
    classes.sort();
    classes.dedup();
    let objects = metas.iter().map(|(k, _)| Arc::from(k.as_str())).collect();
    let rows = metas
        .iter()
        .zip(&names)
        .enumerate()
        .map(|(i, ((_, len), name))| Row {
            media: (i as u32, 0, *len),
            index: None,
            label: name
                .as_ref()
                .map_or(-1, |n| classes.binary_search(n).unwrap() as i64),
            duration: f64::NAN,
            width: 0,
            height: 0,
        })
        .collect();
    Ok((objects, rows, classes))
}

/// Fetches (manifest) or builds (folder) media indexes, with an in-memory and an on-disk cache.
pub(crate) struct Indexes {
    sched: Scheduler,
    objects: Arc<Vec<Arc<str>>>,
    rows: Arc<Vec<Row>>,
    /// Set for S3 folders: objects are downloaded whole to build their index.
    store: Option<Arc<dyn object_store::ObjectStore>>,
    memory: Mutex<HashMap<u64, Arc<MediaIndex>>>,
    disk: Option<PathBuf>,
    /// ffprobe processes at once.
    builders: tokio::sync::Semaphore,
    pub stats: Arc<IndexStats>,
}

fn cache_root() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home).join(".cache/forebay/index")
}

impl Indexes {
    pub fn new(
        sched: Scheduler,
        objects: Arc<Vec<Arc<str>>>,
        rows: Arc<Vec<Row>>,
        store: Option<Arc<dyn object_store::ObjectStore>>,
        disk_cache: bool,
        builders: usize,
    ) -> Self {
        Indexes {
            sched,
            objects,
            rows,
            store,
            memory: Mutex::new(HashMap::new()),
            disk: disk_cache.then(cache_root),
            builders: tokio::sync::Semaphore::new(builders.max(1)),
            stats: Arc::default(),
        }
    }

    /// The index of `row` (None when it cannot be read, built or parsed).
    pub async fn get(&self, row: u64) -> Option<Arc<MediaIndex>> {
        if let Some(ix) = self.memory.lock().unwrap().get(&row).cloned() {
            self.stats.memory_hits.fetch_add(1, Relaxed);
            return Some(ix);
        }
        let r = &self.rows[row as usize];
        let ix = match r.index {
            Some((o, off, len)) => {
                let rd = Read::new(self.objects[o as usize].clone(), off..off + len as u64);
                let bytes = self
                    .sched
                    .read(rd)
                    .await
                    .map_err(|e| debug(format_args!("index read row {row}: {e}")))
                    .ok()?;
                self.stats.blob_reads.fetch_add(1, Relaxed);
                self.stats.blob_bytes.fetch_add(len as u64, Relaxed);
                MediaIndex::from_bytes(&bytes)
                    .map_err(|e| debug(format_args!("index parse row {row}: {e}")))
                    .ok()
            }
            None => self.build(row).await,
        };
        let Some(ix) = ix else {
            self.stats.failed.fetch_add(1, Relaxed);
            return None;
        };
        let ix = Arc::new(ix);
        let mut m = self.memory.lock().unwrap();
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(row, ix.clone());
        Some(ix)
    }

    fn disk_key(&self, object: &str, len: u64) -> Option<PathBuf> {
        use std::hash::{Hash, Hasher};
        let dir = self.disk.as_ref()?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mtime = match &self.store {
            None => std::fs::metadata(format!("/{object}"))
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos()),
            Some(_) => 0, // S3: keyed by key + size
        };
        (object, len, mtime, self.store.is_some()).hash(&mut h);
        Some(dir.join(format!("{:016x}.fbix", h.finish())))
    }

    /// Build the index of a folder row: disk cache, else ffprobe (downloading S3 objects first).
    async fn build(&self, row: u64) -> Option<MediaIndex> {
        let r = &self.rows[row as usize];
        let object = self.objects[r.media.0 as usize].clone();
        let key = self.disk_key(&object, r.media.2);
        if let Some(k) = &key
            && let Ok(b) = std::fs::read(k)
            && let Ok(ix) = MediaIndex::from_bytes(&b)
        {
            self.stats.disk_hits.fetch_add(1, Relaxed);
            return Some(ix);
        }
        let _permit = self.builders.acquire().await.ok()?;
        let t = Instant::now();
        let (path, tmp) = match &self.store {
            None => (PathBuf::from(format!("/{object}")), None),
            Some(store) => {
                use object_store::ObjectStoreExt;
                let p = object_store::path::Path::from(&*object);
                let bytes = async { store.get(&p).await?.bytes().await }
                    .await
                    .map_err(|e| debug(format_args!("download {object}: {e}")))
                    .ok()?;
                self.stats
                    .download_bytes
                    .fetch_add(bytes.len() as u64, Relaxed);
                let dir = cache_root().join("tmp");
                std::fs::create_dir_all(&dir).ok()?;
                let ext = object.rsplit_once('.').map_or("mp4", |(_, x)| x);
                let f = dir.join(format!("{}-{row}.{ext}", std::process::id()));
                std::fs::write(&f, &bytes).ok()?;
                (f.clone(), Some(f))
            }
        };
        let ix = tokio::task::spawn_blocking(move || {
            forebay_index::ingest_with(&path, forebay_index::IngestOptions { validate: false })
        })
        .await
        .ok()?
        .map_err(|e| debug(format_args!("index build {object}: {e}")))
        .ok();
        if let Some(f) = tmp {
            let _ = std::fs::remove_file(f);
        }
        self.stats.built.fetch_add(1, Relaxed);
        self.stats
            .build_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        let ix = ix?;
        if let Some(k) = key
            && std::fs::create_dir_all(k.parent().unwrap()).is_ok()
        {
            let tmp = k.with_extension(format!("tmp{}", std::process::id()));
            if std::fs::write(&tmp, ix.to_bytes()).is_ok() {
                let _ = std::fs::rename(&tmp, &k);
            }
        }
        Some(ix)
    }
}

fn debug(m: std::fmt::Arguments) {
    if std::env::var_os("FOREBAY_DEBUG").is_some() {
        eprintln!("forebay video: {m}");
    }
}
