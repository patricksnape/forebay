//! Where a video lane's rows come from, and their media indexes.
//!
//! * A forebay manifest (Lance dataset + `_forebay/`): each row has its media byte range and a
//!   precomputed media index blob (`media_index`), read with one small ranged read.
//! * A plain folder of media files, local or `s3://bucket/prefix/` (no ingest step): each file is a
//!   row, labelled by its first sub-directory (ImageFolder style). There is no precomputed index, so
//!   the lane builds one (in-process, libavformat) the first time it touches a file (an S3 object is downloaded
//!   whole for that) and caches it on disk (`~/.cache/forebay/index`). This is the "meet people where
//!   they are" path; [`IndexStats`] records what it costs so `explain` can point at `ingest`.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use forebay_index::MediaIndex;
use forebay_io::{Read, Scheduler};
use forebay_runtime::failures::Why;

use crate::{Error, Result};

#[derive(Clone)]
pub(crate) struct Row {
    /// (object, offset, length) of the media bytes.
    pub media: (u32, u64, u64),
    /// (object, offset, length) of the precomputed index blob; None = build it (folder source).
    pub index: Option<(u32, u64, u32)>,
    /// Seconds / pixels when known up front (manifest columns, or after indexing); NaN / 0 if not.
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    /// (object, offset, length) of the row's tensor per `VideoConfig::feats` column.
    pub feat: Vec<(u32, u64, u64)>,
}

/// The lane's videos: a folder source holds its rows; a manifest source reads each row's locations from
/// the manifest when it is planned or read (its arrays are memory-mapped, shared by every process on the machine),
/// keeping only what planning needs of every video (duration and frame size).
pub(crate) enum VideoRows {
    Owned(Vec<Row>),
    Manifest {
        m: Arc<forebay_manifest::Manifest>,
        media: usize,
        index: usize,
        feats: Vec<usize>,
        /// Per video: (duration s, width, height), NaN / 0 when unknown.
        meta: Vec<(f64, u32, u32)>,
    },
}

impl VideoRows {
    pub(crate) fn len(&self) -> usize {
        match self {
            VideoRows::Owned(v) => v.len(),
            VideoRows::Manifest { meta, .. } => meta.len(),
        }
    }

    /// Video `r`.
    pub(crate) fn get(&self, r: u64) -> Row {
        match self {
            VideoRows::Owned(v) => v[r as usize].clone(),
            VideoRows::Manifest {
                m,
                media,
                index,
                feats,
                meta,
            } => {
                let (l, i) = (m.location_index(r, *media), m.location_index(r, *index));
                let (duration, width, height) = meta[r as usize];
                Row {
                    media: (l.0, l.1, l.2 as u64),
                    index: Some(i),
                    duration,
                    width,
                    height,
                    feat: feats
                        .iter()
                        .map(|&c| {
                            let f = m.location_index(r, c);
                            (f.0, f.1, f.2 as u64)
                        })
                        .collect(),
                }
            }
        }
    }

    /// The same rows of another video column, for its indexes alone.
    pub(crate) fn camera(&self, blob: &str) -> Result<VideoRows> {
        let VideoRows::Manifest { m, meta, .. } = self else {
            return Err(Error::Other(format!(
                "camera {blob:?}: a folder of videos has one video a row"
            )));
        };
        let of = |c: &str| m.file_column(c).map_err(Error::Other);
        Ok(VideoRows::Manifest {
            m: m.clone(),
            media: of(blob)?,
            index: of(&format!("{blob}_index"))?,
            feats: Vec::new(),
            meta: meta.clone(),
        })
    }

    /// Every video's (duration s, width, height).
    pub(crate) fn meta(&self) -> Vec<(f64, u32, u32)> {
        match self {
            VideoRows::Owned(v) => v.iter().map(|r| (r.duration, r.width, r.height)).collect(),
            VideoRows::Manifest { meta, .. } => meta.clone(),
        }
    }

    /// The videos' `(unique_count, total_media_bytes)`, counting each `(object, offset, len)` blob
    /// once (exact for held rows and manifests that share blobs across frame rows; estimated from a
    /// sample of rows otherwise).
    pub(crate) fn media_stats(&self) -> (u64, u64) {
        match self {
            VideoRows::Owned(v) => {
                let mut seen = HashSet::new();
                let mut bytes = 0u64;
                for r in v {
                    if seen.insert(r.media) {
                        bytes += r.media.2;
                    }
                }
                (seen.len() as u64, bytes)
            }
            VideoRows::Manifest { m, media, .. } => {
                let mut seen = HashSet::new();
                let mut sum = 0u64;
                let mut k = 0u64;
                let mut shared = false;
                for r in forebay_runtime::rows::sample_rows(m.len()) {
                    let loc = m.location_index(r, *media);
                    k += 1;
                    if seen.insert(loc) {
                        sum += loc.2 as u64;
                    } else {
                        shared = true;
                    }
                }
                if !shared {
                    return (m.len(), sum / k.max(1) * m.len());
                }
                // Shared video blobs (e.g. LeRobot frame tables): count every unique blob once.
                seen.clear();
                let mut bytes = 0u64;
                for r in 0..m.len() {
                    let loc = m.location_index(r, *media);
                    if seen.insert(loc) {
                        bytes += loc.2 as u64;
                    }
                }
                (seen.len() as u64, bytes)
            }
        }
    }
}

/// What getting indexes cost (all monotonic counters).
#[derive(Default)]
pub struct IndexStats {
    /// Index blobs read from the manifest's dataset.
    pub blob_reads: AtomicU64,
    pub blob_bytes: AtomicU64,
    /// Indexes built on the fly (folder source), and the wall time spent building them.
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
pub(crate) type Listing = (Vec<Arc<str>>, Vec<Row>, Vec<i64>, Vec<String>);

/// Each file's position in the sorted `classes`, -1 for a file in none.
fn class_codes(names: &[Option<String>], classes: &[String]) -> Vec<i64> {
    names
        .iter()
        .map(|n| {
            n.as_ref()
                .and_then(|n| classes.binary_search(n).ok())
                .map_or(-1, |c| c as i64)
        })
        .collect()
}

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
        .enumerate()
        .map(|(i, (_, len))| Row {
            media: (i as u32, 0, *len),
            index: None,
            duration: f64::NAN,
            width: 0,
            height: 0,
            feat: Vec::new(),
        })
        .collect();
    let labels = class_codes(&names, &classes);
    Ok((objects, rows, labels, classes))
}

/// The videos of the folder `uri` (local, or `s3://bucket/prefix`) as a folder source lists them: each one's class
/// (its first sub-directory, -1 for a video in none) and the classes' names, sorted.
pub fn folder_labels(
    uri: &str,
    endpoint: Option<&str>,
    region: &str,
) -> Result<(Vec<i64>, Vec<String>)> {
    let remote =
        forebay_io::remote_store(uri, endpoint, region).map_err(|e| Error::Read(e.to_string()))?;
    let (_, _, labels, classes) = match remote {
        Some(r) => tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(s3_folder_rows(&r.store, &r.prefix))?,
        None => folder_rows(Path::new(uri))?,
    };
    Ok((labels, classes))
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
        .enumerate()
        .map(|(i, (_, len))| Row {
            media: (i as u32, 0, *len),
            index: None,
            duration: f64::NAN,
            width: 0,
            height: 0,
            feat: Vec::new(),
        })
        .collect();
    let labels = class_codes(&names, &classes);
    Ok((objects, rows, labels, classes))
}

/// A row's media bytes (object, offset, length): rows of one video share its index.
type MediaKey = (u32, u64, u64);

/// Fetches (manifest) or builds (folder) media indexes, with an in-memory and an on-disk cache.
pub(crate) struct Indexes {
    sched: Scheduler,
    objects: Arc<Vec<Arc<str>>>,
    rows: Arc<VideoRows>,
    /// Set for S3 folders: objects are downloaded whole to build their index.
    store: Option<Arc<dyn object_store::ObjectStore>>,
    /// Parsed indexes by media (object, offset, length): rows of one video share it (LeRobot: one
    /// row per anchor frame, 25,650 rows of one video, parsed once instead of per row).
    /// One load in flight per media: the clips planned at once all ask for the same index at the
    /// start (lookahead 16 started ~2,000 parses of pusht's one 225 KB index, ~1 MB each, at once).
    memory: Mutex<HashMap<MediaKey, Arc<tokio::sync::OnceCell<Arc<MediaIndex>>>>>,
    /// Each cached index's video timeline (display order, frame period, keyframes), derived once.
    timelines: Mutex<HashMap<MediaKey, Arc<forebay_index::Timeline>>>,
    disk: Option<PathBuf>,
    /// Videos indexed at once (one blocking thread each).
    builders: tokio::sync::Semaphore,
    /// Whole-object downloads at once (S3 folders; network-bound, so separate from `builders`).
    downloads: tokio::sync::Semaphore,
    whole: Option<Arc<WholeObjects>>,
    pub stats: Arc<IndexStats>,
}

/// S3 folders: objects downloaded whole to build their index, kept (up to a byte budget, oldest
/// out first) and served to the scheduler as a cache, so the item that triggered the download, and
/// later clips of the same video, decode from those bytes instead of fetching them again.
pub(crate) struct WholeObjects {
    arena: forebay_core::arena::Arena,
    held: Mutex<std::collections::VecDeque<(Arc<str>, forebay_core::arena::Buf)>>,
}

impl WholeObjects {
    pub fn new(budget: usize) -> Self {
        WholeObjects {
            arena: forebay_core::arena::Arena::heap(budget),
            held: Mutex::new(Default::default()),
        }
    }

    fn insert(&self, object: Arc<str>, data: &[u8]) {
        let mut held = self.held.lock().unwrap();
        loop {
            match self.arena.try_alloc(data.len()) {
                Ok(Some(mut b)) => {
                    b.copy_from_slice(data);
                    held.push_back((object, b.freeze()));
                    return;
                }
                // Full: drop the oldest (its bytes free once no read still holds a slice).
                Ok(None) if !held.is_empty() => {
                    held.pop_front();
                }
                _ => return,
            }
        }
    }
}

impl forebay_io::Cache for WholeObjects {
    fn get(&self, object: &str, range: std::ops::Range<u64>) -> Option<forebay_core::arena::Buf> {
        let held = self.held.lock().unwrap();
        let (_, b) = held.iter().rev().find(|(o, _)| &**o == object)?;
        (range.end as usize <= b.len()).then(|| b.slice(range.start as usize..range.end as usize))
    }
    fn put(&self, _object: &str, _offset: u64, _data: &[u8]) {}
}

fn cache_root() -> PathBuf {
    // (the home directory on every platform: Windows has no HOME, only a profile directory)
    std::env::home_dir()
        .map(|h| h.join(".cache").join("forebay").join("index"))
        .unwrap_or_else(|| std::env::temp_dir().join("forebay-index"))
}

impl Indexes {
    pub fn new(
        sched: Scheduler,
        objects: Arc<Vec<Arc<str>>>,
        rows: Arc<VideoRows>,
        store: Option<Arc<dyn object_store::ObjectStore>>,
        disk_cache: bool,
        builders: usize,
        whole: Option<Arc<WholeObjects>>,
    ) -> Self {
        Indexes {
            sched,
            objects,
            rows,
            store,
            memory: Mutex::new(HashMap::new()),
            timelines: Mutex::new(HashMap::new()),
            disk: disk_cache.then(cache_root),
            builders: tokio::sync::Semaphore::new(builders.max(1)),
            downloads: tokio::sync::Semaphore::new(16),
            whole,
            stats: Arc::default(),
        }
    }

    /// The index of `row` (an error when it cannot be read, built or parsed; a failure is not kept,
    /// the next use tries again).
    pub async fn get(&self, row: u64) -> std::result::Result<Arc<MediaIndex>, Why> {
        let media = self.rows.get(row).media;
        let cell = {
            let mut m = self.memory.lock().unwrap();
            if m.len() > 1 << 16 {
                m.clear();
            }
            m.entry(media).or_default().clone()
        };
        let mut loaded = false;
        let ix = cell
            .get_or_try_init(|| {
                loaded = true;
                async { self.load(row).await.map(Arc::new) }
            })
            .await
            .cloned();
        if !loaded && ix.is_ok() {
            self.stats.memory_hits.fetch_add(1, Relaxed);
        }
        ix
    }

    async fn load(&self, row: u64) -> std::result::Result<MediaIndex, Why> {
        let r = &self.rows.get(row);
        let ix = match r.index {
            Some((_, _, 0)) => Err(Why::decode(
                "it has no media index: the file could not be read when the dataset was indexed",
            )),
            Some((o, off, len)) => {
                let rd = Read::new(self.objects[o as usize].clone(), off..off + len as u64);
                match self.sched.read(rd).await {
                    Ok(bytes) => {
                        self.stats.blob_reads.fetch_add(1, Relaxed);
                        self.stats.blob_bytes.fetch_add(len as u64, Relaxed);
                        MediaIndex::from_bytes(&bytes)
                            .map_err(|e| Why::decode(format!("its stored index: {e}")))
                    }
                    Err(e) => Err(Why::from(e).within("its stored index")),
                }
            }
            None => self.build(row).await,
        };
        if ix.is_err() {
            self.stats.failed.fetch_add(1, Relaxed);
        }
        ix
    }

    /// The video timeline of `row`'s index `ix` (None: no video track), derived on first use and
    /// kept with the index.
    pub fn timeline(&self, row: u64, ix: &MediaIndex) -> Option<Arc<forebay_index::Timeline>> {
        let v = ix.video.as_ref()?;
        let media = self.rows.get(row).media;
        // Built under the lock (one sort of the packets, ~ms once per video): the clips planned at
        // once would otherwise each build and hold their own.
        let mut m = self.timelines.lock().unwrap();
        if m.len() > 1 << 16 {
            m.clear();
        }
        Some(
            m.entry(media)
                .or_insert_with(|| Arc::new(forebay_index::Timeline::new(v)))
                .clone(),
        )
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

    /// Build the index of a folder row: disk cache, else index it (downloading S3 objects first).
    async fn build(&self, row: u64) -> std::result::Result<MediaIndex, Why> {
        let r = &self.rows.get(row);
        let object = self.objects[r.media.0 as usize].clone();
        let key = self.disk_key(&object, r.media.2);
        if let Some(k) = &key
            && let Ok(b) = std::fs::read(k)
            && let Ok(ix) = MediaIndex::from_bytes(&b)
        {
            self.stats.disk_hits.fetch_add(1, Relaxed);
            return Ok(ix);
        }
        let t = Instant::now();
        let (path, tmp) = match &self.store {
            None => (PathBuf::from(format!("/{object}")), None),
            Some(store) => {
                use object_store::ObjectStoreExt;
                let p = object_store::path::Path::from(&*object);
                // Downloads overlap freely (up to `downloads`); only indexing is limited by `builders`.
                let bytes = {
                    let _d = self.downloads.acquire().await.map_err(Why::read)?;
                    self.sched
                        .config()
                        .retry
                        .run(|| async { store.get(&p).await?.bytes().await })
                        .await
                        .map_err(|e| Why::from(e).within(&format!("downloading {object}")))?
                };
                if let Some(w) = &self.whole {
                    w.insert(object.clone(), &bytes);
                }
                self.stats
                    .download_bytes
                    .fetch_add(bytes.len() as u64, Relaxed);
                let dir = cache_root().join("tmp");
                std::fs::create_dir_all(&dir)
                    .map_err(|e| Why::read(format!("{}: {e}", dir.display())))?;
                let ext = object.rsplit_once('.').map_or("mp4", |(_, x)| x);
                let f = dir.join(format!("{}-{row}.{ext}", std::process::id()));
                std::fs::write(&f, &bytes)
                    .map_err(|e| Why::read(format!("{}: {e}", f.display())))?;
                (f.clone(), Some(f))
            }
        };
        let _permit = self.builders.acquire().await.map_err(Why::read)?;
        let ix = tokio::task::spawn_blocking(move || {
            let mut ix = forebay_index::ingest_with(
                &path,
                forebay_index::IngestOptions { validate: false },
            )?;
            if let Err(e) = forebay_index::audio::refine_file(&mut ix, &path) {
                log::debug!("audio timeline {}: {e}", path.display());
            }
            Ok::<_, forebay_index::IngestError>(ix)
        })
        .await
        .map_err(Why::decode)
        .and_then(|r| r.map_err(Why::decode));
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
        Ok(ix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_bytes_deduplicates_shared_blobs() {
        let shared = Row {
            media: (0, 0, 1024),
            index: None,
            duration: 1.0,
            width: 320,
            height: 180,
            feat: vec![],
        };
        let other = Row {
            media: (1, 128, 2048),
            index: None,
            duration: 1.0,
            width: 320,
            height: 180,
            feat: vec![],
        };
        let rows = VideoRows::Owned(vec![shared.clone(), shared, other]);
        assert_eq!(rows.media_stats(), (2, 3072));
    }
}
