//! forebay manifest: per-sample byte ranges (one triple per blob column) plus planner metadata.
//!
//! On disk a manifest is a directory:
//! - `rows.arrow`: Arrow IPC file, one row per sample, written batch by batch. For every blob column
//!   `b` it has `b_object` (u32 index into the object table), `b_offset` (u64) and `b_len` (u32),
//!   followed by any carried scalar/list columns.
//! - `objects.arrow`: object table (`path`: utf8), relative to the object store root, and for local files their
//!   `size` when indexed (u64, optional).
//! - `fragments.arrow`: (`fragment_id`, `first_row`, `rows`) so Lance row addresses can be derived
//!   without storing them per row.
//! - `meta.arrow` (one row) and `columns.arrow` (one row per column): [`Meta`]; meta.arrow is written last.
//! - Grouped datasets (primed or written: rows stored in groups) keep their locations as `groups.arrow` (per
//!   group and blob column: the chunk's object and base offset) and `index/part-NNNNN.arrow` (per row: its offset
//!   from the base and its length; rows whose value lives in another chunk in `part-NNNNN.shared.arrow`), listed
//!   in `index.arrow`; rows.arrow then carries only the scalar columns. A part is read when a row of it is first
//!   located.
//!
//! A dataset's `_forebay/` holds committed versions: `vNNNNNNNN.arrow` roots, each naming the directory of its
//! files; [`Manifest::open`] resolves the newest ([`resolve`]).
//!
//! The files are written zstd-compressed (2.4-8.7x smaller to store and move: a manifest is what
//! every rank fetches first). [`Manifest::open`] decompresses `rows.arrow` once per node into an
//! uncompressed copy in a local cache directory (atomic rename; keyed by path, size and mtime), then
//! memory-maps that copy and decodes it zero-copy, so every rank on a node shares one copy through
//! the page cache. Uncompressed manifests (older ones) are mapped directly.
pub mod penstock;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, StringArray, UInt32Array, UInt64Array};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt32Type, UInt64Type};
use arrow::ipc::CompressionType;
use arrow::ipc::convert::fb_to_schema;
use arrow::ipc::reader::{FileDecoder, read_footer_length};
use arrow::ipc::root_as_footer;
use arrow::ipc::writer::{FileWriter, IpcWriteOptions};
use forebay_source::decoder::{Codec, Kind};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Version 3: a blob column's locations are `<column>_object`, `_offset` and `_len` (`_base` and `_rel` grouped).
pub const FORMAT_VERSION: u32 = 3;
pub const ROWS: &str = "rows.arrow";
pub const OBJECTS: &str = "objects.arrow";
pub const FRAGMENTS: &str = "fragments.arrow";
pub const META: &str = "meta.arrow";
/// Grouped locations: per group (see `Grouped`), and the list of per-row index parts.
pub const GROUPS: &str = "groups.arrow";
pub const INDEX: &str = "index.arrow";
pub const COLUMNS: &str = "columns.arrow";
/// Kind corrections (`forebay.kinds.set_kinds`): the columns of columns.arrow's kind, one row per corrected column.
pub const KINDS: &str = "kinds.arrow";

/// A zstd-compressing IPC writer (the manifest's on-disk format).
fn compressed_writer(path: &Path, schema: &Schema) -> Result<FileWriter<File>, ManifestError> {
    let opts = IpcWriteOptions::default().try_with_compression(Some(CompressionType::ZSTD))?;
    Ok(FileWriter::try_new_with_options(
        File::create(path)?,
        schema,
        opts,
    )?)
}

/// The default node-local cache for decompressed manifests: ~/.cache/forebay/manifests (the
/// system temp directory without a home directory).
pub fn default_cache_dir() -> PathBuf {
    std::env::home_dir()
        .map(|h| h.join(".cache").join("forebay").join("manifests"))
        .unwrap_or_else(|| std::env::temp_dir().join("forebay-manifests"))
}

/// A temporary file's tag, unique to this process and call: two threads (or two `Manifest`s) filling
/// the same cache file at once each write their own, and the last rename wins whole.
fn tmp_tag() -> String {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}-{n}", std::process::id())
}

/// Is the IPC file in `buf` compressed (its first record batch carries a compression codec)?
fn ipc_compressed(buf: &[u8]) -> Result<bool, ManifestError> {
    let short = || ManifestError::Invalid(format!("IPC file cut short ({} bytes)", buf.len()));
    if buf.len() < 10 {
        return Err(short());
    }
    let trailer: [u8; 10] = buf[buf.len() - 10..].try_into().unwrap();
    let footer_len = read_footer_length(trailer)?;
    if footer_len + 10 > buf.len() {
        return Err(short());
    }
    let footer = root_as_footer(&buf[buf.len() - 10 - footer_len..buf.len() - 10])
        .map_err(|e| ManifestError::Invalid(format!("bad IPC footer: {e}")))?;
    let Some(blk) = footer.recordBatches().and_then(|b| b.iter().next()) else {
        return Ok(false);
    };
    // Message: 4-byte continuation (0xFFFFFFFF), 4-byte length, flatbuffer.
    let start = blk.offset() as usize + 8;
    let end = blk.offset() as usize + blk.metaDataLength() as usize;
    let msg = arrow::ipc::root_as_message(&buf[start..end])
        .map_err(|e| ManifestError::Invalid(format!("bad IPC message: {e}")))?;
    Ok(msg
        .header_as_record_batch()
        .is_some_and(|rb| rb.compression().is_some()))
}

/// A stable cache name for `key`: FNV-1a, without a hashing dependency.
fn cache_name(key: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// `(canonical path, size, mtime in ns)` of a file: what its cached copies are keyed by.
fn file_key(path: &Path) -> Result<String, ManifestError> {
    let md = std::fs::metadata(path)?;
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(format!("{}|{}|{}", canon.display(), md.len(), mtime))
}

/// The uncompressed copy, in `cache_dir`, of the compressed IPC file read from `data` and identified by `key`
/// (written once, atomically).
fn uncompressed_copy(
    key: &str,
    data: impl std::io::Read + std::io::Seek,
    cache_dir: &Path,
) -> Result<PathBuf, ManifestError> {
    let h = cache_name(key);
    let out = cache_dir.join(format!("{h}.arrow"));
    if out.exists() {
        return Ok(out);
    }
    std::fs::create_dir_all(cache_dir)?;
    let tmp = cache_dir.join(format!("{h}.{}.tmp", tmp_tag()));
    {
        let r = arrow::ipc::reader::FileReader::try_new(data, None)?;
        let schema = r.schema();
        let mut w = FileWriter::try_new(File::create(&tmp)?, &schema)?;
        for b in r {
            w.write(&b?)?;
        }
        w.finish()?;
    }
    std::fs::rename(&tmp, &out)?;
    Ok(out)
}

/// Where one manifest version's tables are: the members of a memory-mapped penstock, or a directory of files (a
/// remote penstock's local mirror, see forebay-runtime's `fetch_manifest`).
enum Files {
    Dir(PathBuf),
    Penstock {
        path: PathBuf,
        map: Arc<memmap2::Mmap>,
        entries: Vec<penstock::Entry>,
    },
}

fn is_penstock_path(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "penstock")
}

impl Files {
    /// The version at `p`: a penstock file, or a directory.
    fn open(p: &Path) -> Result<Self, ManifestError> {
        if !is_penstock_path(p) {
            if !p.is_dir() {
                return Err(ManifestError::Missing(p.display().to_string()));
            }
            return Ok(Files::Dir(p.to_path_buf()));
        }
        let f = File::open(p)?;
        // SAFETY: a version's file is immutable once published; we never write through the mapping.
        let map = Arc::new(unsafe { memmap2::Mmap::map(&f)? });
        let entries = penstock::index(map.len() as u64, |o, n| {
            Ok(map[o as usize..(o + n) as usize].to_vec())
        })
        .map_err(|e| ManifestError::Invalid(format!("{}: {e}", p.display())))?;
        Ok(Files::Penstock {
            path: p.to_path_buf(),
            map,
            entries,
        })
    }

    fn label(&self, name: &str) -> String {
        match self {
            Files::Dir(d) => d.join(name).display().to_string(),
            Files::Penstock { path, .. } => format!("{}/{name}", path.display()),
        }
    }

    fn exists(&self, name: &str) -> bool {
        match self {
            Files::Dir(d) => d.join(name).exists(),
            Files::Penstock { entries, .. } => penstock::find(entries, name).is_some(),
        }
    }

    /// The table `name`'s bytes: read from its file, or the penstock member's range of the mapping (no copy).
    fn get(&self, name: &str) -> Result<Buffer, ManifestError> {
        match self {
            Files::Dir(d) => Ok(Buffer::from(std::fs::read(d.join(name))?)),
            Files::Penstock { map, entries, .. } => {
                let e = penstock::find(entries, name).ok_or_else(|| {
                    ManifestError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        self.label(name),
                    ))
                })?;
                let ptr = std::ptr::NonNull::new(map.as_ptr() as *mut u8)
                    .ok_or_else(|| ManifestError::Invalid("empty penstock mapping".into()))?;
                // SAFETY: the mapping outlives the buffer (the buffer holds an Arc of it) and is never written.
                let whole = unsafe { Buffer::from_custom_allocation(ptr, map.len(), map.clone()) };
                Ok(whole.slice_with_length(e.offset as usize, e.len as usize))
            }
        }
    }

    /// The table `name`'s bytes as a memory mapping, ready for zero-copy decoding: a compressed table (as the
    /// manifest stores them) maps its uncompressed copy in `cache_dir`, written once per machine and shared by
    /// every process there through the page cache; an uncompressed one maps where it is.
    fn mapped(&self, name: &str, cache_dir: &Path) -> Result<Buffer, ManifestError> {
        let raw = self.get(name)?;
        let file = if raw.len() >= 10 && ipc_compressed(&raw)? {
            uncompressed_copy(
                &self.cache_key(name)?,
                std::io::Cursor::new(raw.as_slice()),
                cache_dir,
            )?
        } else {
            match self {
                Files::Penstock { .. } => return Ok(raw), // (already a slice of the mapped penstock)
                Files::Dir(d) => d.join(name),
            }
        };
        let f = File::open(file)?;
        // SAFETY: cache copies and manifest files are written once, then only read.
        let map = Arc::new(unsafe { memmap2::Mmap::map(&f)? });
        let ptr = std::ptr::NonNull::new(map.as_ptr() as *mut u8)
            .ok_or_else(|| ManifestError::Invalid(format!("{}: empty", self.label(name))))?;
        // SAFETY: the buffer holds an Arc of the mapping, which is never written.
        Ok(unsafe { Buffer::from_custom_allocation(ptr, map.len(), map) })
    }

    /// The table `name` as one record batch.
    fn small(&self, name: &str) -> Result<RecordBatch, ManifestError> {
        let batches = decode_ipc(self.get(name)?)?;
        let schema = batches
            .first()
            .map(|b| b.schema())
            .ok_or_else(|| ManifestError::Invalid(format!("{}: empty", self.label(name))))?;
        Ok(arrow::compute::concat_batches(&schema, &batches)?)
    }

    /// A key for cached copies of the table `name`: its file's, or the penstock's plus the member's offset.
    fn cache_key(&self, name: &str) -> Result<String, ManifestError> {
        match self {
            Files::Dir(d) => file_key(&d.join(name)),
            Files::Penstock { path, entries, .. } => {
                let off = penstock::find(entries, name).map_or(0, |e| e.offset);
                Ok(format!("{}#{off}", file_key(path)?))
            }
        }
    }

    /// The local directory of a mirrored remote version (where its index parts are fetched to).
    fn dir(&self) -> Option<&Path> {
        match self {
            Files::Dir(d) => Some(d),
            Files::Penstock { .. } => None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("arrow: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error(
        "manifest format version {0}: this forebay reads version 3 (index the dataset again, or prime it again)"
    )]
    Version(u32),
    #[error("{0}")]
    Invalid(String),
    /// A dataset with no manifest: its files were never indexed or written by forebay. Holds the manifest
    /// directory (`<dataset>/_forebay`, a local path or a store's prefix).
    #[error("{}", missing(.0))]
    Missing(String),
}

/// [`ManifestError::Missing`]'s message, naming the dataset (the manifest directory's parent) and what to do.
fn missing(manifest_dir: &str) -> String {
    let dataset = manifest_dir
        .strip_suffix("/_forebay")
        .or_else(|| manifest_dir.strip_suffix("\\_forebay"))
        .unwrap_or(manifest_dir);
    format!(
        "{dataset} has no forebay manifest (no {manifest_dir}): index its files first, with \
         forebay.index.files (or forebay.index.lance, forebay.ingest.from_loader), or write the \
         dataset with forebay.writer"
    )
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta {
    pub format_version: u32,
    pub dataset_uri: String,
    pub dataset_version: u64,
    pub blob_columns: Vec<String>,
    pub scalar_columns: Vec<String>,
    /// String scalar columns declared categories (role `category` in columns.arrow): attributes however many of
    /// their values differ.
    pub category_columns: Vec<String>,
    /// Each number or bool scalar column's dtype as written, by NumPy's name (`int32`, `uint8`, `float32`,
    /// `bool`): columns.arrow's `dtype`, which the readers keep. [`ManifestWriter::finish`] records the rows'
    /// schema's type for a column not named here.
    pub dtypes: BTreeMap<String, String>,
    /// Each blob column's kind that the manifest records (columns.arrow), with the corrections of kinds.arrow
    /// over them; a column without a codec is absent.
    pub kinds: BTreeMap<String, Kind>,
    pub rows: u64,
    pub builder: String,
}

/// The NumPy name of a number or bool Arrow type (what columns.arrow's `dtype` records); `None` for others.
pub fn numpy_dtype(t: &DataType) -> Option<&'static str> {
    Some(match t {
        DataType::Boolean => "bool",
        DataType::Int8 => "int8",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::UInt8 => "uint8",
        DataType::UInt16 => "uint16",
        DataType::UInt32 => "uint32",
        DataType::UInt64 => "uint64",
        DataType::Float16 => "float16",
        DataType::Float32 => "float32",
        DataType::Float64 => "float64",
        _ => return None,
    })
}

/// The store-relative path of a dataset URI, which its objects are named under: `s3://bucket/a/b`
/// -> `a/b`; `/a/b` or `file:///a/b` -> `a/b`.
pub fn store_root(uri: &str) -> String {
    let p = match uri.split_once("://") {
        Some(("file", rest)) => local_slashes(rest),
        Some((_, rest)) => rest
            .split_once('/')
            .map(|(_, p)| p)
            .unwrap_or("")
            .to_string(),
        None => local_slashes(uri),
    };
    p.trim_matches('/').to_string()
}

/// A local path with '/' separators: objects are named with '/' on every platform (Windows' own separator is
/// '\'; a drive stays at the front: `C:/data/ds`).
fn local_slashes(p: &str) -> String {
    if cfg!(windows) {
        p.replace('\\', "/")
    } else {
        p.to_string()
    }
}

/// Arrow fields holding the location of blob column `blob`, as this crate writes them. A manifest may store them
/// more compactly (forebay's writer does): no `_object` when each row's object is the row's own (files indexed in
/// place, in row order), no `_offset` when every value starts its object, and a `UInt32` `_offset` when every
/// offset fits in 32 bits.
pub fn location_fields(blob: &str) -> [Field; 3] {
    [
        Field::new(format!("{blob}_object"), DataType::UInt32, false),
        Field::new(format!("{blob}_offset"), DataType::UInt64, false),
        Field::new(format!("{blob}_len"), DataType::UInt32, false),
    ]
}

/// Streaming writer: rows are appended batch by batch; objects/fragments are written at the end.
pub struct ManifestWriter {
    dir: PathBuf,
    rows: FileWriter<File>,
    schema: SchemaRef,
    n: u64,
}

impl ManifestWriter {
    pub fn create(dir: impl AsRef<Path>, schema: SchemaRef) -> Result<Self, ManifestError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let rows = compressed_writer(&dir.join(ROWS), &schema)?;
        Ok(Self {
            dir,
            rows,
            schema,
            n: 0,
        })
    }

    pub fn write(&mut self, batch: &RecordBatch) -> Result<(), ManifestError> {
        self.rows.write(batch)?;
        self.n += batch.num_rows() as u64;
        Ok(())
    }

    pub fn rows(&self) -> u64 {
        self.n
    }

    pub fn finish(
        mut self,
        objects: &[String],
        fragments: &[(u64, u64, u64)],
        mut meta: Meta,
    ) -> Result<(), ManifestError> {
        self.rows.finish()?;
        let os = Arc::new(Schema::new(vec![Field::new("path", DataType::Utf8, false)]));
        let ob = RecordBatch::try_new(
            os.clone(),
            vec![Arc::new(StringArray::from_iter_values(objects.iter()))],
        )?;
        let mut w = compressed_writer(&self.dir.join(OBJECTS), &os)?;
        w.write(&ob)?;
        w.finish()?;
        let fs = Arc::new(Schema::new(vec![
            Field::new("fragment_id", DataType::UInt64, false),
            Field::new("first_row", DataType::UInt64, false),
            Field::new("rows", DataType::UInt64, false),
        ]));
        let col = |i: usize| {
            Arc::new(UInt64Array::from_iter_values(
                fragments.iter().map(move |f| [f.0, f.1, f.2][i]),
            )) as ArrayRef
        };
        let fb = RecordBatch::try_new(fs.clone(), vec![col(0), col(1), col(2)])?;
        let mut w = compressed_writer(&self.dir.join(FRAGMENTS), &fs)?;
        w.write(&fb)?;
        w.finish()?;
        meta.rows = self.n;
        meta.format_version = FORMAT_VERSION;
        // (each number or bool scalar column's dtype, as the rows store it, unless the caller named another)
        for f in self.schema.fields() {
            if let Some(d) = numpy_dtype(f.data_type())
                && meta.scalar_columns.contains(f.name())
            {
                meta.dtypes
                    .entry(f.name().clone())
                    .or_insert_with(|| d.to_string());
            }
        }
        write_meta(&self.dir, &meta)
    }
}

/// Write `meta.arrow` (one row) and `columns.arrow` (one row per column: name, role and kind) into `dir`; meta.arrow
/// goes last, so a manifest is complete once it exists. A blob's kind is its [`Meta::kinds`] entry (unset without
/// one); a scalar column's `dtype` is its [`Meta::dtypes`] entry, and a [`Meta::category_columns`] column has the
/// role `category`.
pub fn write_meta(dir: &Path, meta: &Meta) -> Result<(), ManifestError> {
    use arrow::array::{Int32Array, Int64Builder, ListBuilder, UInt32Array as U32};

    let names: Vec<&String> = meta
        .blob_columns
        .iter()
        .chain(
            meta.scalar_columns
                .iter()
                .filter(|c| !meta.blob_columns.contains(c)),
        )
        .collect();
    let roles: Vec<&str> = names
        .iter()
        .map(|c| {
            if meta.blob_columns.contains(c) {
                "blob"
            } else if meta.category_columns.contains(c) {
                "category"
            } else {
                "scalar"
            }
        })
        .collect();
    let n = names.len();
    let kind = |c: &String| {
        meta.blob_columns
            .contains(c)
            .then(|| meta.kinds.get(c.as_str()))
            .flatten()
    };
    let mut shape = ListBuilder::new(Int64Builder::new());
    let mut ndim = Vec::with_capacity(n);
    for c in &names {
        let s = kind(c).and_then(|k| k.shape.as_ref());
        for d in s.into_iter().flatten() {
            shape.values().append_option(d.map(|d| d as i64));
        }
        shape.append(true);
        ndim.push(s.map_or(-1, |s| s.len() as i32));
    }
    let cs = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("role", DataType::Utf8, true),
        Field::new("codec", DataType::Utf8, true),
        Field::new("dtype", DataType::Utf8, true),
        Field::new("ndim", DataType::Int32, true),
        Field::new(
            "shape",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
    ]));
    let cb = RecordBatch::try_new(
        cs.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(
                names.iter().map(|s| s.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(roles.iter().copied())),
            Arc::new(StringArray::from_iter(
                names.iter().map(|c| kind(c).map(|k| k.codec.name())),
            )),
            Arc::new(StringArray::from_iter(names.iter().map(|c| {
                if meta.blob_columns.contains(c) {
                    kind(c).and_then(|k| k.dtype.as_deref())
                } else {
                    meta.dtypes.get(c.as_str()).map(String::as_str)
                }
            }))),
            Arc::new(Int32Array::from(ndim)),
            Arc::new(shape.finish()),
        ],
    )?;
    let mut w = compressed_writer(&dir.join(COLUMNS), &cs)?;
    w.write(&cb)?;
    w.finish()?;
    let ms = Arc::new(Schema::new(vec![
        Field::new("format_version", DataType::UInt32, true),
        Field::new("dataset_uri", DataType::Utf8, true),
        Field::new("dataset_version", DataType::UInt64, true),
        Field::new("rows", DataType::UInt64, true),
        Field::new("builder", DataType::Utf8, true),
    ]));
    let mb = RecordBatch::try_new(
        ms.clone(),
        vec![
            Arc::new(U32::from(vec![meta.format_version])),
            Arc::new(StringArray::from(vec![meta.dataset_uri.as_str()])),
            Arc::new(UInt64Array::from(vec![meta.dataset_version])),
            Arc::new(UInt64Array::from(vec![meta.rows])),
            Arc::new(StringArray::from(vec![meta.builder.as_str()])),
        ],
    )?;
    let mut w = compressed_writer(&dir.join(META), &ms)?;
    w.write(&mb)?;
    w.finish()?;
    Ok(())
}

/// The version number of a `_forebay` entry `vNNNNNNNN.penstock`.
pub fn version_of(name: &str) -> Option<u64> {
    let v = name.strip_prefix('v')?.strip_suffix(".penstock")?;
    (v.len() == 8 && v.bytes().all(|b| b.is_ascii_digit())).then(|| v.parse().ok())?
}

/// The newest version under a `_forebay` directory (the highest `vNNNNNNNN.penstock`).
pub fn newest_version(dir: &Path) -> Option<u64> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|e| version_of(&e.file_name().into_string().ok()?))
        .max()
}

/// Where the current manifest's tables are: the newest version's penstock under the `_forebay` directory `dir`;
/// `dir` itself when it is a version already (a penstock, or a remote version's local mirror).
pub fn resolve(dir: &Path) -> PathBuf {
    if is_penstock_path(dir) {
        return dir.to_path_buf();
    }
    match newest_version(dir) {
        Some(v) => dir.join(format!("v{v:08}.penstock")),
        None => dir.to_path_buf(),
    }
}

/// Read a manifest's metadata from `meta.arrow` and `columns.arrow` of the current version in `dir` (a
/// `_forebay` directory, or a version's).
pub fn read_meta(dir: &Path) -> Result<Meta, ManifestError> {
    let resolved = resolve(dir);
    let files = Files::open(&resolved)?;
    read_meta_of(&files)
}

fn read_meta_of(files: &Files) -> Result<Meta, ManifestError> {
    use arrow::array::AsArray;
    use arrow::datatypes::UInt32Type;

    let m = files.small(META)?;
    let c = files.small(COLUMNS)?;
    let s = |b: &RecordBatch, name: &str| -> Result<Vec<String>, ManifestError> {
        let col = b
            .column_by_name(name)
            .ok_or_else(|| ManifestError::Invalid(format!("no column {name}")))?;
        let col = arrow::compute::cast(col, &DataType::Utf8)?;
        Ok(col
            .as_string::<i32>()
            .iter()
            .map(|x| x.unwrap_or_default().to_string())
            .collect())
    };
    let u64_of = |name: &str| -> Result<u64, ManifestError> {
        let col = m
            .column_by_name(name)
            .ok_or_else(|| ManifestError::Invalid(format!("meta.arrow: no {name}")))?;
        let col = arrow::compute::cast(col, &DataType::UInt64)?;
        Ok(col.as_primitive::<UInt64Type>().value(0))
    };
    let names = s(&c, "name")?;
    let roles = s(&c, "role")?;
    let dtypes = match c.column_by_name("dtype") {
        Some(_) => s(&c, "dtype")?,
        None => vec![String::new(); names.len()],
    };
    let fv = arrow::compute::cast(
        m.column_by_name("format_version")
            .ok_or_else(|| ManifestError::Invalid("meta.arrow: no format_version".into()))?,
        &DataType::UInt32,
    )?;
    Ok(Meta {
        format_version: fv.as_primitive::<UInt32Type>().value(0),
        dataset_uri: s(&m, "dataset_uri")?.remove(0),
        dataset_version: u64_of("dataset_version")?,
        blob_columns: names
            .iter()
            .zip(&roles)
            .filter(|(_, r)| r.as_str() == "blob")
            .map(|(n, _)| n.clone())
            .collect(),
        scalar_columns: names
            .iter()
            .zip(&roles)
            .filter(|(_, r)| r.as_str() != "blob")
            .map(|(n, _)| n.clone())
            .collect(),
        category_columns: names
            .iter()
            .zip(&roles)
            .filter(|(_, r)| r.as_str() == "category")
            .map(|(n, _)| n.clone())
            .collect(),
        dtypes: names
            .iter()
            .zip(&roles)
            .zip(&dtypes)
            .filter(|((_, r), d)| r.as_str() != "blob" && !d.is_empty())
            .map(|((n, _), d)| (n.clone(), d.clone()))
            .collect(),
        kinds: {
            let mut k = kinds_of(&c, Some(&meta_blobs(&names, &roles)))?;
            if files.exists(KINDS) {
                k.extend(kinds_of(&files.small(KINDS)?, None)?);
            }
            k
        },
        rows: u64_of("rows")?,
        builder: s(&m, "builder")?.remove(0),
    })
}

/// The blob columns of columns.arrow's names and roles.
fn meta_blobs(names: &[String], roles: &[String]) -> Vec<String> {
    names
        .iter()
        .zip(roles)
        .filter(|(_, r)| r.as_str() == "blob")
        .map(|(n, _)| n.clone())
        .collect()
}

/// The kinds of a table of kinds (columns.arrow or kinds.arrow: `name`, `codec`, `dtype`, `ndim`, `shape`), of the
/// rows of `only` (every row: `None`) that have a codec. A shape item that is null is a ragged axis; one past the
/// first axis, or an unknown codec, is refused naming the column.
fn kinds_of(
    t: &RecordBatch,
    only: Option<&[String]>,
) -> Result<BTreeMap<String, Kind>, ManifestError> {
    use arrow::array::AsArray;
    use arrow::datatypes::{Int32Type, Int64Type};

    let col = |name: &str| {
        t.column_by_name(name)
            .ok_or_else(|| ManifestError::Invalid(format!("kinds: no column {name}")))
    };
    let (names, codecs) = (
        col("name")?.as_string::<i32>(),
        col("codec")?.as_string::<i32>(),
    );
    let dtypes = arrow::compute::cast(col("dtype")?, &DataType::Utf8)?;
    let dtypes = dtypes.as_string::<i32>();
    let ndim = arrow::compute::cast(col("ndim")?, &DataType::Int32)?;
    let ndim = ndim.as_primitive::<Int32Type>();
    let shapes = col("shape")?.as_list::<i32>();
    let mut out = BTreeMap::new();
    for i in 0..t.num_rows() {
        let name = names.value(i);
        if codecs.is_null(i) || only.is_some_and(|o| !o.iter().any(|c| c == name)) {
            continue;
        }
        let codec = Codec::parse(codecs.value(i)).ok_or_else(|| {
            ManifestError::Invalid(format!(
                "column {name:?}: unknown codec {:?}",
                codecs.value(i)
            ))
        })?;
        let shape = (ndim.is_valid(i) && ndim.value(i) >= 0)
            .then(|| {
                let v = shapes.value(i);
                let v = v.as_primitive::<Int64Type>();
                v.iter()
                    .map(|d| d.map(usize::try_from).transpose())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| {
                        ManifestError::Invalid(format!("column {name:?}: a negative shape"))
                    })
            })
            .transpose()?;
        let dtype = dtypes.is_valid(i).then(|| dtypes.value(i).to_string());
        let k = Kind::new(name, codec, dtype, shape).map_err(ManifestError::Invalid)?;
        out.insert(name.to_string(), k);
    }
    Ok(out)
}

/// An integer column read per row (labels, image sizes): the manifest's own `Int64` arrays (no copy), or coded
/// values held here.
#[derive(Clone)]
pub enum IntColumn {
    Int64 {
        arrays: Vec<arrow::array::Int64Array>,
        starts: Arc<[u64]>,
    },
    /// As stored when every value fits (forebay's writer narrows integer columns): still mapped, not copied.
    Int32 {
        arrays: Vec<arrow::array::Int32Array>,
        starts: Arc<[u64]>,
    },
    Owned(Arc<[i64]>),
}

impl IntColumn {
    /// The value of `row` (`-1` for a missing value).
    pub fn get(&self, row: u64) -> i64 {
        match self {
            IntColumn::Int64 { arrays, starts } => {
                let b = starts.partition_point(|&s| s <= row) - 1;
                arrays[b].value((row - starts[b]) as usize)
            }
            IntColumn::Int32 { arrays, starts } => {
                let b = starts.partition_point(|&s| s <= row) - 1;
                arrays[b].value((row - starts[b]) as usize) as i64
            }
            IntColumn::Owned(v) => v[row as usize],
        }
    }
}

/// Where one blob value lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location<'a> {
    pub object: &'a str,
    pub offset: u64,
    pub len: u32,
}

/// A blob column's per-row locations as stored: `object` and `offset` may be implied (see [`location_fields`]).
struct BlobCols {
    /// `None`: row `r`'s object is object `r`.
    object: Option<Vec<UInt32Array>>,
    offset: Offsets,
    len: Vec<UInt32Array>,
}

enum Offsets {
    /// Every value starts its object.
    Zero,
    U32(Vec<UInt32Array>),
    U64(Vec<UInt64Array>),
}

impl BlobCols {
    /// `(object index, offset, len)` of row `i` of batch `b`, which is manifest row `row`.
    fn at(&self, b: usize, i: usize, row: u64) -> (u32, u64, u32) {
        let object = self.object.as_ref().map_or(row as u32, |o| o[b].value(i));
        let offset = match &self.offset {
            Offsets::Zero => 0,
            Offsets::U32(o) => o[b].value(i) as u64,
            Offsets::U64(o) => o[b].value(i),
        };
        (object, offset, self.len[b].value(i))
    }
}

/// Grouped locations (`groups.arrow` + `index/part-NNNNN.arrow`, written by priming and forebay.writer): per
/// group and blob column the chunk's object and base offset, loaded at open; per row its offset from the base
/// and its length, in parts loaded when a row of theirs is first located (or ahead of that: [`Manifest::prefetch`]).
struct Grouped {
    first_row: Vec<u64>,
    /// `[blob][group]`.
    object: Vec<Vec<u32>>,
    base: Vec<Vec<u64>>,
    parts: Arc<Parts>,
}

/// A grouped manifest's index parts, each loaded once: shared with the thread that loads them ahead of use.
struct Parts {
    first: Vec<u64>,
    shared: Vec<bool>,
    slots: Vec<std::sync::OnceLock<Part>>,
    /// Held while a part loads, so two threads never fetch the same part.
    loading: Vec<std::sync::Mutex<()>>,
    files: Arc<Files>,
    names: Vec<String>,
    /// Where parts' uncompressed copies go (shared by every process on the machine).
    cache_dir: PathBuf,
    /// The parts are fetched from a remote store (a fetcher is registered for the local mirror).
    remote: bool,
}

/// Index parts loaded at once by [`Manifest::prefetch`] and the background loader.
const PART_FETCHES: usize = 16;

/// The most index parts (of about a million rows each) a remote manifest fetches in the background: past that
/// (about a billion rows), each part is fetched when a row of it is first read, so a machine never copies an
/// index of hundreds of gigabytes it may not need.
const BACKGROUND_PARTS: usize = 1024;

/// One index part: per blob column each row's (offset from its group's base, length), and the rows whose value
/// lives elsewhere (a value shared with an earlier group): `(row, blob) -> (object, offset, len)`.
struct Part {
    /// First row (within the part) of each of its record batches.
    starts: Vec<u64>,
    /// `[blob][batch]`: the part's own (mapped) arrays, not copies.
    rel: Vec<Vec<UInt32Array>>,
    len: Vec<Vec<UInt32Array>>,
    shared: HashMap<(u64, u16), (u32, u64, u32)>,
}

/// Fetches a file of a remote manifest by its path relative to the version's directory.
pub type Fetcher = Arc<dyn Fn(&str) -> std::io::Result<Vec<u8>> + Send + Sync>;

static FETCHERS: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, Fetcher>>> =
    std::sync::LazyLock::new(Default::default);

/// Register how to fetch the index parts of the remote manifest mirrored in the local version directory `dir`:
/// a grouped manifest reads a part when a row of it is first located, so a node fetches only the parts of the
/// rows it reads (one request per part of [about a million rows]).
pub fn register_fetcher(dir: &Path, f: Fetcher) {
    FETCHERS.lock().unwrap().insert(dir.to_path_buf(), f);
}

fn fetcher(dir: &Path) -> Option<Fetcher> {
    FETCHERS.lock().unwrap().get(dir).cloned()
}

impl Grouped {
    fn open(
        files: &Arc<Files>,
        names: &[String],
        cache_dir: &Path,
    ) -> Result<Option<Grouped>, ManifestError> {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;

        if !files.exists(GROUPS) {
            return Ok(None);
        }
        let gp = files.label(GROUPS);
        let g = files.small(GROUPS)?;
        let u64s = |b: &RecordBatch, c: &str| -> Result<Vec<u64>, ManifestError> {
            let a = b
                .column_by_name(c)
                .ok_or_else(|| ManifestError::Invalid(format!("{gp}: no {c}")))?;
            Ok(arrow::compute::cast(a, &DataType::UInt64)?
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec())
        };
        let mut object = Vec::new();
        let mut base = Vec::new();
        for c in names {
            let o = g
                .column_by_name(&format!("{c}_object"))
                .ok_or_else(|| ManifestError::Invalid(format!("{gp}: no {c}_object")))?;
            object.push(
                arrow::compute::cast(o, &DataType::UInt32)?
                    .as_primitive::<UInt32Type>()
                    .values()
                    .to_vec(),
            );
            base.push(u64s(&g, &format!("{c}_base"))?);
        }
        let h = files.small(INDEX)?;
        let part_first = u64s(&h, "first_row")?;
        let shared = h
            .column_by_name("shared")
            .ok_or_else(|| ManifestError::Invalid("index.arrow: no shared".into()))?;
        let part_shared: Vec<bool> = shared
            .as_boolean()
            .iter()
            .map(|x| x.unwrap_or(false))
            .collect();
        if files.dir().is_none_or(|d| fetcher(d).is_none()) {
            for i in 0..part_first.len() {
                let p = format!("index/part-{i:05}.arrow");
                if !files.exists(&p) {
                    return Err(ManifestError::Invalid(format!(
                        "{}: missing",
                        files.label(&p)
                    )));
                }
            }
        }
        let remote = files.dir().is_some_and(|d| fetcher(d).is_some());
        let n = part_first.len();
        Ok(Some(Grouped {
            first_row: u64s(&g, "first_row")?,
            object,
            base,
            parts: Arc::new(Parts {
                first: part_first,
                shared: part_shared,
                slots: (0..n).map(|_| std::sync::OnceLock::new()).collect(),
                loading: (0..n).map(|_| std::sync::Mutex::new(())).collect(),
                files: files.clone(),
                names: names.to_vec(),
                cache_dir: cache_dir.to_path_buf(),
                remote,
            }),
        }))
    }

    /// `(object index, offset, len)` of `row`'s value of blob column `blob`.
    fn locate(&self, row: u64, blob: usize) -> (u32, u64, u32) {
        let parts = &self.parts;
        let p = parts.of(row);
        let part = parts.get_or_retry(p);
        let i = row - parts.first[p];
        let b = part.starts.partition_point(|&s| s <= i) - 1;
        let j = (i - part.starts[b]) as usize;
        let (rel, len) = (part.rel[blob][b].value(j), part.len[blob][b].value(j));
        if rel == 0
            && len == 0
            && let Some(&loc) = part.shared.get(&(row, blob as u16))
        {
            return loc;
        }
        let g = self.first_row.partition_point(|&s| s <= row) - 1;
        (self.object[blob][g], self.base[blob][g] + rel as u64, len)
    }
}

impl Parts {
    /// The part holding `row`.
    fn of(&self, row: u64) -> usize {
        self.first.partition_point(|&s| s <= row) - 1
    }

    /// Part `p`, loaded (and fetched, when remote) on first use.
    fn get(&self, p: usize) -> Result<&Part, ManifestError> {
        if let Some(part) = self.slots[p].get() {
            return Ok(part);
        }
        let _held = self.loading[p].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(part) = self.slots[p].get() {
            return Ok(part);
        }
        let part = self.load(p)?;
        Ok(self.slots[p].get_or_init(|| part))
    }

    /// Part `p` for a row being located, which has no error to return: a remote part is fetched up to three times
    /// before the read fails. ([`Manifest::prefetch`] reports a part that cannot be read as an error.)
    fn get_or_retry(&self, p: usize) -> &Part {
        let mut tries = 0;
        loop {
            match self.get(p) {
                Ok(part) => return part,
                Err(e) if !self.remote || tries == 2 => panic!(
                    "forebay manifest {}: index part {p} unreadable: {e}",
                    self.files.label("")
                ),
                Err(_) => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(100 << (2 * tries)));
                }
            }
        }
    }

    /// Load parts `ps`, [`PART_FETCHES`] at a time; the first error, if any.
    fn load_all(&self, ps: &[usize]) -> Result<(), ManifestError> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let first_err = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..PART_FETCHES.min(ps.len()) {
                sc.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&p) = ps.get(k) else { break };
                        if let Err(e) = self.get(p) {
                            first_err.lock().unwrap().get_or_insert(e);
                            break;
                        }
                    }
                });
            }
        });
        first_err.into_inner().unwrap().map_or(Ok(()), Err)
    }

    /// The parts not loaded yet, of `ps`.
    fn missing(&self, ps: impl IntoIterator<Item = usize>) -> Vec<usize> {
        ps.into_iter()
            .filter(|&p| self.slots[p].get().is_none())
            .collect()
    }

    fn load(&self, p: usize) -> Result<Part, ManifestError> {
        use arrow::array::AsArray;
        use arrow::datatypes::{UInt16Type, UInt32Type};

        let name = format!("index/part-{p:05}.arrow");
        self.fetch_missing(&name)?;
        if self.shared[p] {
            self.fetch_missing(&format!("index/part-{p:05}.shared.arrow"))?;
        }
        // (the part's mapped batches: shared by every process on the machine, nothing copied)
        let batches = decode_ipc(self.files.mapped(&name, &self.cache_dir)?)?;
        let mut starts = vec![0u64];
        for b in &batches {
            starts.push(starts.last().unwrap() + b.num_rows() as u64);
        }
        starts.pop();
        let col = |c: &str| -> Result<Vec<UInt32Array>, ManifestError> {
            batches
                .iter()
                .map(|b| {
                    Ok(b.column_by_name(c)
                        .ok_or_else(|| ManifestError::Invalid(format!("index part {p}: no {c}")))?
                        .as_primitive::<UInt32Type>()
                        .clone())
                })
                .collect()
        };
        let mut rel = Vec::new();
        let mut len = Vec::new();
        for c in &self.names {
            rel.push(col(&format!("{c}_rel"))?);
            len.push(col(&format!("{c}_len"))?);
        }
        let mut shared = HashMap::new();
        if self.shared[p] {
            let s = self
                .files
                .small(&format!("index/part-{p:05}.shared.arrow"))?;
            let a = |c: &str| {
                s.column_by_name(c)
                    .cloned()
                    .ok_or_else(|| ManifestError::Invalid(format!("shared: no {c}")))
            };
            let (row, column, object, offset, l) = (
                a("row")?,
                a("column")?,
                a("object")?,
                a("offset")?,
                a("len")?,
            );
            let (row, column) = (
                row.as_primitive::<UInt64Type>(),
                column.as_primitive::<UInt16Type>(),
            );
            let (object, offset, l) = (
                object.as_primitive::<UInt32Type>(),
                offset.as_primitive::<UInt64Type>(),
                l.as_primitive::<UInt32Type>(),
            );
            for i in 0..s.num_rows() {
                shared.insert(
                    (row.value(i), column.value(i)),
                    (object.value(i), offset.value(i), l.value(i)),
                );
            }
        }
        Ok(Part {
            starts,
            rel,
            len,
            shared,
        })
    }

    /// Fetch `name` into the local mirror when it is missing there and the manifest is remote.
    fn fetch_missing(&self, name: &str) -> Result<(), ManifestError> {
        let Some(dir) = self.files.dir() else {
            return Ok(()); // (a local penstock holds every part)
        };
        let path = dir.join(name);
        if path.exists() {
            return Ok(());
        }
        let Some(f) = fetcher(dir) else {
            return Err(ManifestError::Invalid(format!(
                "{}: missing",
                path.display()
            )));
        };
        let bytes = f(name)?;
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension(format!("tmp-{}", tmp_tag()));
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }
}

/// A memory-mapped manifest.
pub struct Manifest {
    pub meta: Meta,
    /// Object paths, shared with the lanes that read them (a files-in-place dataset holds one per row).
    objects: Vec<Arc<str>>,
    fragments: Vec<(u64, u64, u64)>,
    batches: Vec<RecordBatch>,
    /// Cumulative row counts: batch `i` holds rows `starts[i]..starts[i + 1]`.
    starts: Vec<u64>,
    blobs: Vec<BlobCols>,
    grouped: Option<Grouped>,
}

/// Zero-copy decode of an Arrow IPC file held in `buf`.
fn decode_ipc(buf: Buffer) -> Result<Vec<RecordBatch>, ManifestError> {
    let short = || ManifestError::Invalid(format!("IPC file cut short ({} bytes)", buf.len()));
    if buf.len() < 10 {
        return Err(short());
    }
    let trailer: [u8; 10] = buf[buf.len() - 10..].try_into().unwrap();
    let footer_len = read_footer_length(trailer)?;
    if footer_len + 10 > buf.len() {
        return Err(short());
    }
    let footer = root_as_footer(&buf[buf.len() - 10 - footer_len..buf.len() - 10])
        .map_err(|e| ManifestError::Invalid(format!("bad IPC footer: {e}")))?;
    let schema = fb_to_schema(
        footer
            .schema()
            .ok_or_else(|| ManifestError::Invalid("IPC file without schema".into()))?,
    );
    let mut dec = FileDecoder::new(Arc::new(schema), footer.version());
    for d in footer.dictionaries().iter().flatten() {
        let b = buf.slice_with_length(
            d.offset() as usize,
            d.metaDataLength() as usize + d.bodyLength() as usize,
        );
        dec.read_dictionary(d, &b)?;
    }
    let mut out = Vec::new();
    for blk in footer.recordBatches().iter().flatten() {
        let b = buf.slice_with_length(
            blk.offset() as usize,
            blk.metaDataLength() as usize + blk.bodyLength() as usize,
        );
        if let Some(batch) = dec.read_record_batch(blk, &b)? {
            out.push(batch);
        }
    }
    Ok(out)
}

/// Per media column, each row's `(offset, length)` in a media file.
pub type MediaRanges = Vec<Vec<(u64, u64)>>;

/// One row group of a media file: per column, the rows' values back to back, their `rows + 1` offsets, and
/// which rows hold a value (empty: all of them). A row without one is null: its value is stored elsewhere
/// (a shared value written at its first use) and takes no bytes here.
pub type MediaGroup = Vec<(Vec<u8>, Vec<i64>, Vec<bool>)>;

/// Write a primed media file: Arrow IPC, one record batch per row group, uncompressed nullable `LargeBinary`
/// columns named `names`, so every value is a plain byte range of the file.
///
/// Returns the file's bytes and, per column, each row's `(offset, length)` in the file, read back from the
/// written bytes (and checked against the values).
pub fn write_media(
    names: &[String],
    groups: Vec<MediaGroup>,
) -> Result<(Vec<u8>, MediaRanges), ManifestError> {
    use arrow::array::LargeBinaryArray;
    use arrow::buffer::OffsetBuffer;

    let schema = Arc::new(Schema::new(
        names
            .iter()
            .map(|n| Field::new(n, DataType::LargeBinary, true))
            .collect::<Vec<_>>(),
    ));
    let mut w = FileWriter::try_new_with_options(Vec::new(), &schema, IpcWriteOptions::default())?;
    // (The values move into the arrays, which are kept to check the written file against.)
    let mut written: Vec<RecordBatch> = Vec::with_capacity(groups.len());
    for g in groups {
        if g.len() != names.len() {
            return Err(ManifestError::Invalid(format!(
                "a row group has {} columns, the file {}",
                g.len(),
                names.len()
            )));
        }
        let cols: Vec<ArrayRef> = g
            .into_iter()
            .map(|(values, offsets, valid)| {
                let nulls = (!valid.is_empty() && valid.iter().any(|v| !v))
                    .then(|| arrow::buffer::NullBuffer::from(valid));
                Arc::new(LargeBinaryArray::new(
                    OffsetBuffer::new(offsets.into()),
                    Buffer::from(values),
                    nulls,
                )) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), cols)?;
        w.write(&batch)?;
        written.push(batch);
    }
    w.finish()?;
    let buf = Buffer::from(w.into_inner()?);
    let (base, len) = (buf.as_ptr() as usize, buf.len());
    let mut ranges: MediaRanges = vec![Vec::new(); names.len()];
    for (batch, input) in decode_ipc(buf.clone())?.iter().zip(&written) {
        for (c, rc) in ranges.iter_mut().enumerate() {
            let a = batch.column(c).as_binary::<i64>();
            let want = input.column(c).as_binary::<i64>();
            let start = a.values().as_ptr() as usize;
            if start < base || start + a.values().len() > base + len {
                return Err(ManifestError::Invalid(
                    "the IPC reader copied a buffer: values are not byte ranges of the file".into(),
                ));
            }
            let start = (start - base) as u64;
            for w in want.value_offsets().windows(2) {
                rc.push((start + w[0] as u64, (w[1] - w[0]) as u64));
            }
            if a.values().as_slice() != want.values().as_slice() {
                return Err(ManifestError::Invalid(
                    "a written value differs from its input".into(),
                ));
            }
        }
    }
    drop(written);
    // (The decoded batches are gone, so the file's buffer is ours alone again: no copy.)
    let bytes = buf.into_vec::<u8>().unwrap_or_else(|b| b.to_vec());
    Ok((bytes, ranges))
}

/// Object `o` of a dataset at the store root `old`, now at `new`; None where its name stays.
fn rebase(o: &str, old: &str, new: &str) -> Option<String> {
    if old == new {
        return None;
    }
    let rest = o.strip_prefix(old)?;
    if old.is_empty() {
        return Some(format!("{new}/{rest}").trim_start_matches('/').to_string());
    }
    (rest.is_empty() || rest.starts_with('/'))
        .then(|| format!("{new}{rest}").trim_start_matches('/').to_string())
}

impl Manifest {
    /// Open the manifest in `dir`, decompressing into [`default_cache_dir`] (see the module docs).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, ManifestError> {
        Self::open_with_cache(dir, &default_cache_dir())
    }

    /// [`Manifest::open`] with an explicit node-local cache for the decompressed rows.
    pub fn open_with_cache(dir: impl AsRef<Path>, cache_dir: &Path) -> Result<Self, ManifestError> {
        let resolved = resolve(dir.as_ref());
        let files = Arc::new(Files::open(&resolved)?);
        let meta = read_meta_of(&files)?;
        if meta.format_version != FORMAT_VERSION {
            return Err(ManifestError::Version(meta.format_version));
        }
        log::debug!("manifest {}: {} rows", resolved.display(), meta.rows);
        // (compressed at rest: the node's decompressed copy, mapped and shared through the page cache)
        let batches = decode_ipc(files.mapped(ROWS, cache_dir)?)?;
        let mut starts = vec![0u64];
        for b in &batches {
            starts.push(starts.last().unwrap() + b.num_rows() as u64);
        }
        if *starts.last().unwrap() != meta.rows {
            return Err(ManifestError::Invalid(format!(
                "meta says {} rows, rows.arrow has {}",
                meta.rows,
                starts.last().unwrap()
            )));
        }
        let grouped = Grouped::open(&files, &meta.blob_columns, cache_dir)?;
        let ob = files.small(OBJECTS)?;
        let objects: Vec<Arc<str>> = ob
            .column(0)
            .as_string::<i32>()
            .iter()
            .map(|s| Arc::from(s.unwrap_or("")))
            .collect();
        let objects_n = objects.len() as u64;
        let mut blobs = Vec::new();
        for c in meta.blob_columns.iter().filter(|_| grouped.is_none()) {
            // (a column stored in every batch, or in none: the writer decides per manifest)
            let get = |suffix: &str| -> Result<Option<Vec<ArrayRef>>, ManifestError> {
                let name = format!("{c}_{suffix}");
                let cols: Vec<Option<ArrayRef>> = batches
                    .iter()
                    .map(|b| b.column_by_name(&name).cloned())
                    .collect();
                if !cols.is_empty() && cols.iter().all(Option::is_none) {
                    return Ok(None);
                }
                cols.into_iter()
                    .map(|a| {
                        a.ok_or_else(|| {
                            ManifestError::Invalid(format!("{name} missing from a batch"))
                        })
                    })
                    .collect::<Result<_, _>>()
                    .map(Some)
            };
            let u32s = |v: Vec<ArrayRef>| -> Result<Vec<UInt32Array>, ManifestError> {
                v.iter()
                    .map(|a| {
                        a.as_primitive_opt::<UInt32Type>().cloned().ok_or_else(|| {
                            ManifestError::Invalid(format!(
                                "{c}: a location column is {}, not UInt32",
                                a.data_type()
                            ))
                        })
                    })
                    .collect()
            };
            let offset = match get("offset")? {
                None => Offsets::Zero,
                Some(v)
                    if v.first()
                        .is_some_and(|a| a.data_type() == &DataType::UInt32) =>
                {
                    Offsets::U32(u32s(v)?)
                }
                Some(v) => Offsets::U64(
                    v.iter()
                        .map(|a| {
                            a.as_primitive_opt::<UInt64Type>().cloned().ok_or_else(|| {
                                ManifestError::Invalid(format!(
                                    "{c}_offset is {}, not UInt32 or UInt64",
                                    a.data_type()
                                ))
                            })
                        })
                        .collect::<Result<_, _>>()?,
                ),
            };
            let object = get("object")?.map(u32s).transpose()?;
            if object.is_none() && meta.rows > 0 && objects_n != meta.rows {
                return Err(ManifestError::Invalid(format!(
                    "{c}: no {c}_object column, so one object per row, but {} rows and {objects_n} objects",
                    meta.rows
                )));
            }
            let len = u32s(
                get("len")?.ok_or_else(|| ManifestError::Invalid(format!("missing {c}_len")))?,
            )?;
            blobs.push(BlobCols {
                object,
                offset,
                len,
            });
        }
        let fb = files.small(FRAGMENTS)?;
        let fc = |i: usize| fb.column(i).as_primitive::<UInt64Type>().values().to_vec();
        let (a, b, c) = (fc(0), fc(1), fc(2));
        let fragments = (0..a.len()).map(|i| (a[i], b[i], c[i])).collect();
        Ok(Self {
            meta,
            objects,
            fragments,
            batches,
            starts,
            blobs,
            grouped,
        })
    }

    pub fn len(&self) -> u64 {
        self.meta.rows
    }
    pub fn is_empty(&self) -> bool {
        self.meta.rows == 0
    }
    /// The dataset's stored bytes: every row's blob lengths, summed in place (no copy of the length columns).
    pub fn blob_bytes(&self) -> u64 {
        if self.grouped.is_some() {
            let n = self.meta.blob_columns.len();
            return (0..self.len())
                .map(|r| (0..n).map(|c| self.location(r, c).len as u64).sum::<u64>())
                .sum();
        }
        self.blobs
            .iter()
            .flat_map(|c| &c.len)
            .map(|a| a.values().iter().map(|&l| l as u64).sum::<u64>())
            .sum()
    }

    /// Each object's `(name at `dataset_uri`, bytes)` when it was indexed, passed to `f`; objects without a recorded
    /// size (remote ones, directories) are left out. Reads only the object table of the manifest in `dir`.
    pub fn object_sizes(
        dir: &Path,
        dataset_uri: &str,
        mut f: impl FnMut(&str, u64),
    ) -> Result<(), ManifestError> {
        let files = Files::open(&resolve(dir))?;
        let table = files.small(OBJECTS)?;
        let Some(sizes) = table.column_by_name("size") else {
            return Ok(());
        };
        let sizes = arrow::compute::cast(sizes, &DataType::UInt64)?;
        let sizes = sizes.as_primitive::<UInt64Type>();
        let (old, new) = (
            store_root(&read_meta_of(&files)?.dataset_uri),
            store_root(dataset_uri),
        );
        let paths = table.column(0).as_string::<i32>();
        for (path, size) in paths.iter().zip(sizes) {
            if let (Some(p), Some(n)) = (path, size) {
                match rebase(p, &old, &new) {
                    Some(moved) => f(&moved, n),
                    None => f(p, n),
                }
            }
        }
        Ok(())
    }

    pub fn objects(&self) -> &[Arc<str>] {
        &self.objects
    }

    /// Object paths for the dataset as it is now found at `dataset_uri`. Objects are named
    /// relative to the store root of the URI the manifest was built from (`meta.dataset_uri`), so a
    /// dataset copied elsewhere (a local build uploaded to S3, or a moved directory) is rebased onto
    /// its new root. Objects outside the old root are kept as they are.
    /// Shared with the manifest (no copy of a path) where the root is unchanged.
    pub fn objects_at(&self, dataset_uri: &str) -> Vec<Arc<str>> {
        let (old, new) = (store_root(&self.meta.dataset_uri), store_root(dataset_uri));
        if old == new {
            return self.objects.clone();
        }
        self.objects
            .iter()
            .map(|o| rebase(o, &old, &new).map_or_else(|| o.clone(), Arc::from))
            .collect()
    }
    pub fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }

    fn locate(&self, row: u64) -> (usize, usize) {
        let b = self.starts.partition_point(|&s| s <= row) - 1;
        (b, (row - self.starts[b]) as usize)
    }

    /// Index of blob column `name`.
    pub fn blob(&self, name: &str) -> Option<usize> {
        self.meta.blob_columns.iter().position(|c| c == name)
    }

    /// The index of blob column `name`, which a source reads (error: it names the columns there are).
    pub fn file_column(&self, name: &str) -> Result<usize, String> {
        self.blob(name).ok_or_else(|| {
            let have: Vec<_> = (self.meta.blob_columns.iter())
                .filter(|c| !c.ends_with("_index"))
                .map(|c| format!("'{c}'"))
                .collect();
            format!(
                "the dataset stores no files or bytes in a column '{name}' (the columns that do: {})",
                if have.is_empty() { "none".into() } else { have.join(", ") }
            )
        })
    }

    pub fn location(&self, row: u64, blob: usize) -> Location<'_> {
        if let Some(g) = &self.grouped {
            let (o, offset, len) = g.locate(row, blob);
            return Location {
                object: &self.objects[o as usize],
                offset,
                len,
            };
        }
        let (b, i) = self.locate(row);
        let (o, offset, len) = self.blobs[blob].at(b, i, row);
        Location {
            object: &self.objects[o as usize],
            offset,
            len,
        }
    }

    /// Where `row`'s value of blob column `blob` is, as `(object index, offset, length)`: the index into
    /// [`Manifest::objects`] (and [`Manifest::objects_at`], same order), without naming the object.
    pub fn location_index(&self, row: u64, blob: usize) -> (u32, u64, u32) {
        if let Some(g) = &self.grouped {
            return g.locate(row, blob);
        }
        let (b, i) = self.locate(row);
        self.blobs[blob].at(b, i, row)
    }

    /// Load the index parts that hold `rows`, [`PART_FETCHES`] at a time, so locating those rows reads no part.
    /// A grouped manifest loads a part when a row of it is first located, one part after another, and a remote
    /// one fetches it first: prefetching the rows a lane reads at open turns those fetches into one parallel wait,
    /// and reports a part that cannot be read as an error. Other manifests hold every location already.
    pub fn prefetch(&self, rows: impl IntoIterator<Item = u64>) -> Result<(), ManifestError> {
        let Some(g) = &self.grouped else {
            return Ok(());
        };
        let parts = &g.parts;
        let mut want: Vec<usize> = rows
            .into_iter()
            .filter(|&r| r < self.meta.rows)
            .map(|r| parts.of(r))
            .collect();
        want.sort_unstable();
        want.dedup();
        parts.load_all(&parts.missing(want))
    }

    /// Fetch a remote grouped manifest's remaining index parts on a background thread, [`PART_FETCHES`] at a
    /// time, in row order. A row whose part has not arrived yet waits for it (or fetches it, when its turn has not
    /// come). The thread ends when every part is loaded or the manifest is dropped; a part it cannot read is
    /// left to the row that needs it. A local manifest maps its parts on use, and a manifest of more than
    /// [`BACKGROUND_PARTS`] parts fetches each on use: neither starts a thread.
    pub fn prefetch_rest(&self) {
        let Some(g) = self
            .grouped
            .as_ref()
            .filter(|g| g.parts.remote && g.parts.slots.len() <= BACKGROUND_PARTS)
        else {
            return;
        };
        let weak = Arc::downgrade(&g.parts);
        let n = g.parts.slots.len();
        let _ = std::thread::Builder::new()
            .name("forebay-index-parts".into())
            .spawn(move || {
                for at in (0..n).step_by(PART_FETCHES) {
                    let Some(parts) = weak.upgrade() else {
                        return;
                    };
                    let _ = parts.load_all(&parts.missing(at..(at + PART_FETCHES).min(n)));
                }
            });
    }

    /// Column `column` read per row, or `None` when the manifest does not carry it. `Int64` columns are read from
    /// the manifest's own (mapped) arrays; see [`Manifest::labels`] for how other types are coded.
    pub fn int_column(&self, column: &str) -> Option<IntColumn> {
        let cols: Vec<&ArrayRef> = self
            .batches
            .iter()
            .map(|b| b.column_by_name(column))
            .collect::<Option<_>>()?;
        let starts: Arc<[u64]> = self.starts.clone().into();
        if cols
            .iter()
            .all(|c| c.data_type() == &DataType::Int64 && c.null_count() == 0)
        {
            return Some(IntColumn::Int64 {
                arrays: cols
                    .iter()
                    .map(|c| c.as_primitive::<arrow::datatypes::Int64Type>().clone())
                    .collect(),
                starts,
            });
        }
        if cols
            .iter()
            .all(|c| c.data_type() == &DataType::Int32 && c.null_count() == 0)
        {
            return Some(IntColumn::Int32 {
                arrays: cols
                    .iter()
                    .map(|c| c.as_primitive::<arrow::datatypes::Int32Type>().clone())
                    .collect(),
                starts,
            });
        }
        Some(IntColumn::Owned(self.labels(column)?.into()))
    }
    /// Lance row address (`fragment_id << 32 | offset in fragment`) of `row`, for fallbacks/debugging.
    pub fn row_addr(&self, row: u64) -> Option<u64> {
        let f = self
            .fragments
            .iter()
            .find(|f| row >= f.1 && row < f.1 + f.2)?;
        Some((f.0 << 32) | (row - f.1))
    }

    /// Column `column` of every row as integer labels, or `None` when the manifest does not carry it.
    ///
    /// Integers are their values. Strings are codes numbering the sorted distinct values, as
    /// `Pipeline.fields` codes them, so a dataset and its primed dataset label a class alike. Other types are cast to
    /// integers where Arrow can. Nulls, and values that do not cast, are -1.
    pub fn labels(&self, column: &str) -> Option<Vec<i64>> {
        let cols: Vec<&ArrayRef> = self
            .batches
            .iter()
            .map(|b| b.column_by_name(column))
            .collect::<Option<_>>()?;
        let is_str = |t: &DataType| match t {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
            DataType::Dictionary(_, v) => matches!(
                **v,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ),
            _ => false,
        };
        let mut out = Vec::with_capacity(self.len() as usize);
        if cols.first().is_some_and(|c| is_str(c.data_type())) {
            let strs: Vec<ArrayRef> = cols
                .iter()
                .map(|c| arrow::compute::cast(c, &DataType::Utf8))
                .collect::<Result<_, _>>()
                .ok()?;
            let mut names: Vec<&str> = strs
                .iter()
                .flat_map(|a| a.as_string::<i32>().iter().flatten())
                .collect();
            names.sort_unstable();
            names.dedup();
            for a in &strs {
                for v in a.as_string::<i32>().iter() {
                    out.push(v.map_or(-1, |v| names.binary_search(&v).map_or(-1, |i| i as i64)));
                }
            }
            return Some(out);
        }
        for c in cols {
            match arrow::compute::cast(c, &DataType::Int64) {
                Ok(a) => {
                    let a = a.as_primitive::<arrow::datatypes::Int64Type>();
                    out.extend((0..a.len()).map(|i| if a.is_valid(i) { a.value(i) } else { -1 }));
                }
                Err(_) => out.extend(std::iter::repeat_n(-1, c.len())),
            }
        }
        Some(out)
    }

    /// The value of a carried column for `row` (as a length-1 array slice).
    pub fn value(&self, row: u64, column: &str) -> Option<ArrayRef> {
        let (b, i) = self.locate(row);
        Some(self.batches[b].column_by_name(column)?.slice(i, 1))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_directory_without_a_manifest_is_missing_and_names_its_dataset() {
        let d = tempfile::tempdir().unwrap();
        let err = Manifest::open(d.path().join("_forebay"))
            .err()
            .expect("no manifest to open");
        assert!(matches!(err, ManifestError::Missing(_)), "{err}");
        let msg = err.to_string();
        assert!(
            msg.starts_with(&format!("{} has no forebay manifest", d.path().display())),
            "{msg}"
        );
        assert!(msg.contains("forebay.index.files"), "{msg}");
    }

    use super::*;
    use arrow::array::Float64Array;

    #[test]
    fn media_values_are_byte_ranges_of_the_file() {
        let names = vec!["image".to_string(), "aux".to_string()];
        let group = |seed: u8, rows: usize| -> MediaGroup {
            (0..2)
                .map(|c| {
                    let vals: Vec<Vec<u8>> = (0..rows)
                        .map(|r| vec![seed.wrapping_add((r * 7 + c) as u8); 10 + r * 3 + c])
                        .collect();
                    let mut offs = vec![0i64];
                    for v in &vals {
                        offs.push(offs.last().unwrap() + v.len() as i64);
                    }
                    (vals.concat(), offs, Vec::new())
                })
                .collect()
        };
        let groups = vec![group(1, 4), group(9, 3), group(50, 1)];
        let (bytes, ranges) = write_media(&names, groups.clone()).unwrap();
        for (c, r) in ranges.iter().enumerate() {
            assert_eq!(r.len(), 8);
            let mut row = 0;
            for g in &groups {
                let (vals, offs, _) = &g[c];
                for w in offs.windows(2) {
                    let (o, l) = r[row];
                    assert_eq!(
                        &bytes[o as usize..(o + l) as usize],
                        &vals[w[0] as usize..w[1] as usize]
                    );
                    row += 1;
                }
            }
        }
        // A group's values of one column are one contiguous range.
        assert_eq!(ranges[0][1].0, ranges[0][0].0 + ranges[0][0].1);
    }

    #[test]
    fn labels_code_strings_by_sorted_value() {
        let dir = tempfile::tempdir().unwrap();
        let mut fields = location_fields("image").to_vec();
        fields.push(Field::new("label", DataType::Utf8, true));
        let schema = Arc::new(Schema::new(fields));
        let mut w = ManifestWriter::create(dir.path(), schema.clone()).unwrap();
        for chunk in [
            vec![Some("cat"), Some("dog")],
            vec![None, Some("airplane"), Some("cat")],
        ] {
            let n = chunk.len();
            let b = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(vec![0; n])),
                    Arc::new(UInt64Array::from(vec![0; n])),
                    Arc::new(UInt32Array::from(vec![1; n])),
                    Arc::new(StringArray::from(chunk)),
                ],
            )
            .unwrap();
            w.write(&b).unwrap();
        }
        let meta = Meta {
            format_version: FORMAT_VERSION,
            dataset_uri: "x".into(),
            dataset_version: 1,
            blob_columns: vec!["image".into()],
            scalar_columns: vec!["label".into()],
            rows: 0,
            builder: "test".into(),
            ..Default::default()
        };
        w.finish(&["o".to_string()], &[], meta).unwrap();
        let m = Manifest::open_with_cache(dir.path(), &dir.path().join("cache")).unwrap();
        assert_eq!(m.labels("label").unwrap(), vec![1, 2, -1, 0, 1]);
        assert_eq!(m.labels("missing"), None);
    }

    #[test]
    fn roundtrip_streamed_batches() {
        let dir = tempfile::tempdir().unwrap();
        let mut fields: Vec<Field> = location_fields("media").into();
        fields.push(Field::new("duration_s", DataType::Float64, false));
        let schema = Arc::new(Schema::new(fields));
        let mut w = ManifestWriter::create(dir.path(), schema.clone()).unwrap();
        for b in 0..3u64 {
            let n = 1000u64;
            let rows: Vec<u64> = (b * n..(b + 1) * n).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from_iter_values(
                        rows.iter().map(|r| (r % 2) as u32),
                    )),
                    Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r * 4096))),
                    Arc::new(UInt32Array::from_iter_values(
                        rows.iter().map(|r| *r as u32 + 1),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        rows.iter().map(|r| *r as f64 / 10.0),
                    )),
                ],
            )
            .unwrap();
            w.write(&batch).unwrap();
        }
        let meta = Meta {
            format_version: 0,
            dataset_uri: "s3://x/y".into(),
            dataset_version: 7,
            blob_columns: vec!["media".into()],
            scalar_columns: vec!["duration_s".into()],
            rows: 0,
            builder: "test".into(),
            ..Default::default()
        };
        w.finish(
            &["a.blob".into(), "b.blob".into()],
            &[(0, 0, 1500), (3, 1500, 1500)],
            meta,
        )
        .unwrap();
        let m = Manifest::open(dir.path()).unwrap();
        assert_eq!(m.len(), 3000);
        let mb = m.blob("media").unwrap();
        assert_eq!(
            m.location(2001, mb),
            Location {
                object: "b.blob",
                offset: 2001 * 4096,
                len: 2002
            }
        );
        assert_eq!(m.row_addr(1499), Some(1499));
        assert_eq!(m.row_addr(1500), Some(3 << 32));
        let d = m.value(2999, "duration_s").unwrap();
        assert_eq!(
            d.as_primitive::<arrow::datatypes::Float64Type>().value(0),
            299.9
        );
    }

    #[test]
    fn blob_kinds_round_trip_with_a_ragged_first_axis() {
        let dir = tempfile::tempdir().unwrap();
        let kind = |codec, dtype: Option<&str>, shape: Option<Vec<Option<usize>>>| {
            Kind::new("", codec, dtype.map(String::from), shape).unwrap()
        };
        let mut meta = Meta {
            format_version: FORMAT_VERSION,
            dataset_uri: "x".into(),
            blob_columns: ["emb", "fixed", "image", "bare"].map(String::from).into(),
            scalar_columns: vec!["label".into()],
            dtypes: [("label".to_string(), "int64".to_string())].into(),
            kinds: [
                (
                    "emb",
                    kind(Codec::Raw, Some("float32"), Some(vec![None, Some(16)])),
                ),
                (
                    "fixed",
                    kind(Codec::Fbzc, Some("uint8"), Some(vec![Some(4), Some(2)])),
                ),
                ("image", kind(Codec::Jpeg, None, None)),
            ]
            .map(|(c, k)| (c.to_string(), k))
            .into(),
            ..Default::default()
        };
        write_meta(dir.path(), &meta).unwrap();
        let got = read_meta(dir.path()).unwrap();
        assert_eq!(got.kinds, meta.kinds);
        assert_eq!(got.dtypes, meta.dtypes);
        // (an axis past the first may vary: the writer records each row's lengths)
        meta.kinds.insert(
            "bare".into(),
            kind(Codec::Raw, Some("int16"), Some(vec![Some(3), None])),
        );
        write_meta(dir.path(), &meta).unwrap();
        assert_eq!(read_meta(dir.path()).unwrap().kinds, meta.kinds);
    }

    #[test]
    fn scalar_columns_record_their_written_dtypes_and_categories() {
        use arrow::array::{BooleanArray, Float32Array, Int32Array, UInt8Array};

        let dir = tempfile::tempdir().unwrap();
        let mut fields: Vec<Field> = location_fields("media").into();
        fields.extend([
            Field::new("i32", DataType::Int32, false),
            Field::new("u8", DataType::UInt8, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("flag", DataType::Boolean, false),
            Field::new("speaker", DataType::Utf8, false),
        ]);
        let schema = Arc::new(Schema::new(fields));
        let mut w = ManifestWriter::create(dir.path(), schema.clone()).unwrap();
        let b = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(vec![0, 0])),
                Arc::new(UInt64Array::from(vec![0, 4])),
                Arc::new(UInt32Array::from(vec![4, 4])),
                Arc::new(Int32Array::from(vec![-7, 1 << 30])),
                Arc::new(UInt8Array::from(vec![3, 255])),
                Arc::new(Float32Array::from(vec![0.5, 1.5])),
                Arc::new(BooleanArray::from(vec![true, false])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        w.write(&b).unwrap();
        let meta = Meta {
            format_version: FORMAT_VERSION,
            dataset_uri: "x".into(),
            dataset_version: 1,
            blob_columns: vec!["media".into()],
            scalar_columns: ["i32", "u8", "f32", "flag", "speaker"]
                .map(String::from)
                .into(),
            category_columns: vec!["speaker".into()],
            rows: 0,
            builder: "test".into(),
            ..Default::default()
        };
        w.finish(&["o".to_string()], &[], meta).unwrap();
        let got = read_meta(dir.path()).unwrap();
        let want: BTreeMap<String, String> = [
            ("i32", "int32"),
            ("u8", "uint8"),
            ("f32", "float32"),
            ("flag", "bool"),
        ]
        .map(|(c, d)| (c.to_string(), d.to_string()))
        .into();
        assert_eq!(got.dtypes, want);
        assert_eq!(got.category_columns, vec!["speaker".to_string()]);
        // (columns.arrow as the Python readers see it: each scalar's role and dtype)
        let files = Files::open(&resolve(dir.path())).unwrap();
        let c = files.small(COLUMNS).unwrap();
        let col = |n: &str| -> Vec<Option<String>> {
            c.column_by_name(n)
                .unwrap()
                .as_string::<i32>()
                .iter()
                .map(|v| v.map(str::to_string))
                .collect()
        };
        let s = |v: &[Option<&str>]| -> Vec<Option<String>> {
            v.iter().map(|x| x.map(str::to_string)).collect()
        };
        assert_eq!(
            col("role"),
            s(&[
                Some("blob"),
                Some("scalar"),
                Some("scalar"),
                Some("scalar"),
                Some("scalar"),
                Some("category")
            ])
        );
        assert_eq!(
            col("dtype"),
            s(&[
                None,
                Some("int32"),
                Some("uint8"),
                Some("float32"),
                Some("bool"),
                None
            ])
        );
    }

    #[test]
    fn store_roots() {
        assert_eq!(store_root("s3://bucket/a/b/"), "a/b");
        assert_eq!(store_root("s3://bucket"), "");
        assert_eq!(store_root("/home/u/ds"), "home/u/ds");
        assert_eq!(store_root("file:///home/u/ds"), "home/u/ds");
    }

    #[test]
    fn objects_rebase_onto_the_dataset_s_new_root() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(Vec::from(location_fields("media"))));
        let w = ManifestWriter::create(dir.path(), schema).unwrap();
        let meta = Meta {
            format_version: 0,
            dataset_uri: "/home/u/ds".into(),
            dataset_version: 1,
            blob_columns: vec!["media".into()],
            scalar_columns: vec![],
            rows: 0,
            builder: "test".into(),
            ..Default::default()
        };
        let objs = [
            "home/u/ds/data/a.blob".to_string(),
            "elsewhere/b.blob".to_string(),
        ];
        w.finish(&objs, &[], meta).unwrap();
        let m = Manifest::open(dir.path()).unwrap();
        // Built locally, read from S3 (local -> bucket prefix) or from a moved directory.
        let at = |u: &str| {
            m.objects_at(u)
                .iter()
                .map(|o| o.to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(at("/home/u/ds"), objs.to_vec());
        assert_eq!(
            at("s3://bench/flow/ds"),
            ["flow/ds/data/a.blob", "elsewhere/b.blob"]
        );
        assert_eq!(at("s3://bench"), ["data/a.blob", "elsewhere/b.blob"]);
        assert_eq!(at("/mnt/x"), ["mnt/x/data/a.blob", "elsewhere/b.blob"]);
    }

    #[test]
    fn open_resolves_the_newest_version() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::UInt64, false)]));
        // Each version's tables, written to a scratch directory and packed as `vNNNNNNNN.penstock`.
        let publish = |v: u64, n: u64| {
            let d = tempfile::tempdir().unwrap();
            let mut w = ManifestWriter::create(d.path(), schema.clone()).unwrap();
            let b = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(UInt64Array::from_iter_values(0..n))],
            )
            .unwrap();
            w.write(&b).unwrap();
            let meta = Meta {
                format_version: FORMAT_VERSION,
                dataset_uri: "x".into(),
                dataset_version: v,
                blob_columns: vec![],
                scalar_columns: vec!["x".into()],
                rows: 0,
                builder: "test".into(),
                ..Default::default()
            };
            w.finish(&[], &[(0, 0, n)], meta).unwrap();
            let names = [ROWS, OBJECTS, FRAGMENTS, COLUMNS, META];
            let data: Vec<Vec<u8>> = names
                .iter()
                .map(|f| std::fs::read(d.path().join(f)).unwrap())
                .collect();
            let file =
                penstock::encode(names.iter().copied().zip(data.iter().map(|d| d.as_slice())))
                    .unwrap();
            std::fs::write(dir.path().join(format!("v{v:08}.penstock")), file).unwrap();
        };
        publish(1, 3);
        // A claim without a penstock (a writer still uploading) is not a version.
        std::fs::write(dir.path().join("v00000002.claim"), b"").unwrap();
        let cache = tempfile::tempdir().unwrap();
        let open = || {
            Manifest::open_with_cache(dir.path(), cache.path())
                .unwrap()
                .len()
        };
        assert_eq!(open(), 3);
        publish(2, 5);
        assert_eq!(newest_version(dir.path()), Some(2));
        assert_eq!(open(), 5);
        assert_eq!(read_meta(dir.path()).unwrap().dataset_version, 2);
        assert_eq!(
            Manifest::open_with_cache(dir.path().join("v00000001.penstock"), cache.path())
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn grouped_locations_load_parts_on_first_use() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let write = |name: &str, b: RecordBatch| {
            if let Some(p) = d.join(name).parent() {
                std::fs::create_dir_all(p).unwrap();
            }
            let f = File::create(d.join(name)).unwrap();
            let mut w = FileWriter::try_new(f, &b.schema()).unwrap();
            w.write(&b).unwrap();
            w.finish().unwrap();
        };
        let batch = |cols: Vec<(&str, ArrayRef)>| RecordBatch::try_from_iter(cols).unwrap();
        // 5 rows in groups of 2: groups at rows 0, 2, 4 in objects 0, 0, 1; row 3 shares row 0's value.
        write(
            GROUPS,
            batch(vec![
                ("first_row", Arc::new(UInt64Array::from(vec![0u64, 2, 4]))),
                ("img_object", Arc::new(UInt32Array::from(vec![0u32, 0, 1]))),
                (
                    "img_base",
                    Arc::new(UInt64Array::from(vec![100u64, 500, 0])),
                ),
            ]),
        );
        write(
            INDEX,
            batch(vec![
                ("first_row", Arc::new(UInt64Array::from(vec![0u64]))),
                ("rows", Arc::new(UInt64Array::from(vec![5u64]))),
                (
                    "shared",
                    Arc::new(arrow::array::BooleanArray::from(vec![true])),
                ),
            ]),
        );
        write(
            "index/part-00000.arrow",
            batch(vec![
                (
                    "img_rel",
                    Arc::new(UInt32Array::from(vec![0u32, 10, 0, 0, 7])),
                ),
                (
                    "img_len",
                    Arc::new(UInt32Array::from(vec![10u32, 20, 30, 0, 3])),
                ),
            ]),
        );
        write(
            "index/part-00000.shared.arrow",
            batch(vec![
                ("row", Arc::new(UInt64Array::from(vec![3u64]))),
                (
                    "column",
                    Arc::new(arrow::array::UInt16Array::from(vec![0u16])),
                ),
                ("object", Arc::new(UInt32Array::from(vec![0u32]))),
                ("offset", Arc::new(UInt64Array::from(vec![100u64]))),
                ("len", Arc::new(UInt32Array::from(vec![10u32]))),
            ]),
        );
        let cache = tempfile::tempdir().unwrap();
        let g = Grouped::open(
            &Arc::new(Files::Dir(d.to_path_buf())),
            &["img".to_string()],
            cache.path(),
        )
        .unwrap()
        .unwrap();
        assert!(g.parts.slots[0].get().is_none()); // (not read until a row is located)
        let got: Vec<_> = (0..5).map(|r| g.locate(r, 0)).collect();
        assert_eq!(
            got,
            vec![
                (0, 100, 10),
                (0, 110, 20),
                (0, 500, 30),
                (0, 100, 10),
                (1, 7, 3)
            ]
        );
        assert!(g.parts.slots[0].get().is_some());
        // Loaded ahead of use, in parallel: and a part that cannot be read is an error, not a panic.
        let open = || {
            Grouped::open(
                &Arc::new(Files::Dir(d.to_path_buf())),
                &["img".to_string()],
                cache.path(),
            )
            .unwrap()
            .unwrap()
        };
        let g = open();
        assert_eq!(g.parts.missing(0..1), vec![0]);
        g.parts.load_all(&[0]).unwrap();
        assert!(g.parts.missing(0..1).is_empty());
        let g = open();
        std::fs::remove_file(d.join("index/part-00000.arrow")).unwrap();
        assert!(g.parts.load_all(&[0]).is_err());
        assert!(g.parts.slots[0].get().is_none());
    }

    #[test]
    fn compact_locations_read_as_written_in_full() {
        // Two batches of 2 rows: object implied (row r in object r), no offsets / 32-bit / 64-bit offsets.
        let len = vec![
            UInt32Array::from(vec![5u32, 6]),
            UInt32Array::from(vec![7u32, 8]),
        ];
        let implied = BlobCols {
            object: None,
            offset: Offsets::Zero,
            len: len.clone(),
        };
        assert_eq!(implied.at(0, 1, 1), (1, 0, 6));
        assert_eq!(implied.at(1, 0, 2), (2, 0, 7));
        let u32s = BlobCols {
            object: Some(vec![
                UInt32Array::from(vec![0u32, 0]),
                UInt32Array::from(vec![1u32, 1]),
            ]),
            offset: Offsets::U32(vec![
                UInt32Array::from(vec![0u32, 5]),
                UInt32Array::from(vec![0u32, 7]),
            ]),
            len: len.clone(),
        };
        assert_eq!(u32s.at(1, 1, 3), (1, 7, 8));
        let big = BlobCols {
            object: Some(vec![
                UInt32Array::from(vec![0u32, 0]),
                UInt32Array::from(vec![0u32, 0]),
            ]),
            offset: Offsets::U64(vec![
                UInt64Array::from(vec![0u64, 5 << 32]),
                UInt64Array::from(vec![6 << 32, 7 << 32]),
            ]),
            len,
        };
        assert_eq!(big.at(0, 1, 1), (0, 5 << 32, 6));
    }
}
