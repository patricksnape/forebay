//! Builds forebay manifests from Lance datasets (tool-only; keeps the Lance dependency out of the engine).
//!
//! One streaming scan of the pinned dataset version reads the carried columns, row addresses and the
//! blob descriptors. Inline, packed and dedicated blobs are resolved locally with Lance's public
//! `blob_path`; any other kind (external, managed) falls back to `take_blobs_by_addresses` for just
//! those rows. Each scan batch is written straight to the manifest, so memory does not grow with rows.
//!
//! A plain binary column (`Binary` / `LargeBinary`, not a blob column) is read in place too when its data
//! files use Lance's legacy file format (0.x), as most Lance datasets written before blob columns do: that
//! format writes a batch's values as raw bytes back to back, followed by an array of their absolute file
//! positions, so each row's bytes are one range. [`legacy_binary_ranges`] reads those position arrays once
//! (the values themselves are never read). Plain binary in the 2.x formats is encoded in pages and has no
//! byte range: the build refuses it.
#[cfg(feature = "python")]
pub mod py;

use arrow::array::{ArrayRef, AsArray, RecordBatch, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, UInt8Type, UInt32Type, UInt64Type};
use forebay_manifest::{ManifestWriter, Meta, location_fields};
use futures::TryStreamExt;
use lance::dataset::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance_core::datatypes::BlobKind;
use lance_core::utils::blob::blob_path;
use lance_file::versions::v1::page_table::PageTable;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_table::format::DataFile;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error("lance: {0}")]
    Lance(#[from] lance::Error),
    #[error("arrow: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error(transparent)]
    Manifest(#[from] forebay_manifest::ManifestError),
    #[error("{0}")]
    Invalid(String),
}

pub struct BuildOptions<'a> {
    pub uri: &'a str,
    pub version: Option<u64>,
    pub blob_columns: Vec<String>,
    pub columns: Vec<String>,
    pub storage_options: HashMap<String, String>,
    pub batch_size: usize,
}

#[derive(Debug, Default, Clone)]
pub struct BuildStats {
    pub rows: u64,
    pub objects: usize,
    pub fragments: usize,
    pub fallback_rows: u64,
    pub dataset_version: u64,
    pub open_s: f64,
    pub scan_s: f64,
    pub bytes: u64,
}

/// Interns object paths into dense u32 ids.
#[derive(Default)]
struct Objects {
    paths: Vec<String>,
    ids: HashMap<String, u32>,
}

impl Objects {
    fn id(&mut self, p: &str) -> u32 {
        if let Some(&i) = self.ids.get(p) {
            return i;
        }
        let i = self.paths.len() as u32;
        self.paths.push(p.to_string());
        self.ids.insert(p.to_string(), i);
        i
    }
}

/// Fragment id to each row's `(start, length)` in its data file.
type RangesByFragment = HashMap<u64, Vec<(u64, u32)>>;

/// Every row's `(start, length)` in a legacy (0.x) Lance data file for the plain binary field `field_id`.
///
/// The legacy format writes each batch of a binary column as its values, back to back, followed by
/// `rows + 1` little-endian i64 absolute file positions; the page table points at those positions. Only
/// the position arrays are read.
pub async fn legacy_binary_ranges(
    ds: &Dataset,
    df: &DataFile,
    field_id: i32,
) -> Result<Vec<(u64, u32)>, BuildError> {
    let store = ds.object_store(None).await?;
    let path = ds.data_dir().join(df.path.as_str());
    let reader = store.open(&path).await?;
    let meta = V1FileReader::read_metadata(reader.as_ref(), None).await?;
    let min_field = df.fields.first().copied().unwrap_or(0);
    let max_field = *df
        .fields
        .iter()
        .max()
        .ok_or_else(|| BuildError::Invalid(format!("data file {} has no fields", df.path)))?;
    let pages = PageTable::load(
        reader.as_ref(),
        meta.page_table_position,
        min_field,
        max_field,
        meta.num_batches() as i32,
    )
    .await?;
    let mut out = Vec::with_capacity(meta.len());
    for b in 0..meta.num_batches() {
        let page = pages.get(field_id, b as i32).ok_or_else(|| {
            BuildError::Invalid(format!(
                "{}: no page for field {field_id}, batch {b}",
                df.path
            ))
        })?;
        let rows = page.length;
        let bytes = reader
            .get_range(page.position..page.position + (rows + 1) * 8)
            .await
            .map_err(|e| BuildError::Invalid(format!("{}: {e}", df.path)))?;
        let pos: Vec<i64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        for w in pos.windows(2) {
            let len = w[1] - w[0];
            if w[0] < 0 || len < 0 || len > u32::MAX as i64 {
                return Err(BuildError::Invalid(format!(
                    "{}: batch {b} has an invalid value range {}..{}",
                    df.path, w[0], w[1]
                )));
            }
            out.push((w[0] as u64, len as u32));
        }
    }
    Ok(out)
}

pub async fn build(opts: &BuildOptions<'_>, out: &Path) -> Result<BuildStats, BuildError> {
    let t = Instant::now();
    let mut b =
        DatasetBuilder::from_uri(opts.uri).with_storage_options(opts.storage_options.clone());
    if let Some(v) = opts.version {
        b = b.with_version(v);
    }
    let ds = Arc::new(b.load().await?);
    let mut stats = BuildStats {
        dataset_version: ds.version().version,
        open_s: t.elapsed().as_secs_f64(),
        ..Default::default()
    };
    let t = Instant::now();

    let frags = ds.manifest().fragments.clone();
    let has_deletions = frags.iter().any(|f| f.deletion_file.is_some());
    let data_dir = ds.data_dir();
    // fragment id -> (blob column -> data file path) for local resolution.
    let mut file_of: HashMap<u64, Vec<String>> = HashMap::new();
    for f in frags.iter() {
        let mut per_col = Vec::new();
        for c in &opts.blob_columns {
            let fid = ds
                .schema()
                .field(c)
                .ok_or_else(|| BuildError::Invalid(format!("no column {c}")))?
                .id;
            let df = f
                .files
                .iter()
                .find(|d| d.fields.contains(&fid))
                .ok_or_else(|| {
                    BuildError::Invalid(format!("fragment {} has no data file for {c}", f.id))
                })?;
            per_col.push(if df.base_id.is_some() {
                String::new()
            } else {
                df.path.clone()
            });
        }
        file_of.insert(f.id, per_col);
    }

    // Plain binary columns: every row's range, per fragment, from the legacy files' position arrays.
    let mut plain: Vec<Option<RangesByFragment>> = Vec::new();
    for c in &opts.blob_columns {
        let field = ds.schema().field(c).expect("checked above");
        if field.is_blob() || !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
        {
            plain.push(None);
            continue;
        }
        let mut per_frag = HashMap::new();
        for f in frags.iter() {
            let df = f
                .files
                .iter()
                .find(|d| d.fields.contains(&field.id))
                .expect("checked above");
            if df.file_major_version != 0 || df.base_id.is_some() {
                return Err(BuildError::Invalid(format!(
                    "{c} is a plain binary column in a Lance {}.{} data file, whose values are encoded \
                     in pages and cannot be read as byte ranges; write it as a blob column \
                     (forebay.lance.write with forebay.lance.Blob)",
                    df.file_major_version, df.file_minor_version
                )));
            }
            per_frag.insert(f.id, legacy_binary_ranges(&ds, df, field.id).await?);
        }
        plain.push(Some(per_frag));
    }

    let mut proj = opts.columns.clone();
    // (plain binary columns are not scanned: their ranges are known; the scan reads only small columns)
    proj.extend(
        opts.blob_columns
            .iter()
            .zip(&plain)
            .filter(|(_, p)| p.is_none())
            .map(|(c, _)| c.clone()),
    );
    let mut scan = ds.scan();
    scan.project(&proj)?
        .with_row_address()
        .batch_size(opts.batch_size)
        .scan_in_order(true);
    let mut stream = scan.try_into_stream().await?;

    let mut objects = Objects::default();
    let mut writer: Option<ManifestWriter> = None;
    let mut fragments: Vec<(u64, u64, u64)> = Vec::new();
    let mut row = 0u64;
    while let Some(batch) = stream.try_next().await? {
        let ra = batch
            .column_by_name("_rowaddr")
            .ok_or_else(|| BuildError::Invalid("scan without _rowaddr".into()))?
            .as_primitive::<UInt64Type>()
            .clone();
        let n = batch.num_rows();
        // Fragment runs (row addresses are consecutive within a fragment unless rows were deleted).
        for i in 0..n {
            let (fid, off) = (ra.value(i) >> 32, ra.value(i) & 0xffff_ffff);
            match fragments.last_mut() {
                Some(last) if last.0 == fid => last.2 += 1,
                _ => fragments.push((fid, row + i as u64, 1)),
            }
            if !has_deletions && off != row + i as u64 - fragments.last().unwrap().1 {
                return Err(BuildError::Invalid(
                    "row addresses not consecutive in a fragment without deletions".into(),
                ));
            }
        }
        let mut cols: Vec<ArrayRef> = Vec::new();
        let mut fields: Vec<Field> = Vec::new();
        for (ci, c) in opts.blob_columns.iter().enumerate() {
            if let Some(ranges) = &plain[ci] {
                let file = &file_of[&(ra.value(0) >> 32)][ci];
                let (mut o, mut off, mut len) = (
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                );
                for i in 0..n {
                    let (fid, physical) = (ra.value(i) >> 32, (ra.value(i) & 0xffff_ffff) as usize);
                    let path = if fid == ra.value(0) >> 32 {
                        file
                    } else {
                        &file_of[&fid][ci]
                    };
                    let (start, l) = *ranges[&fid].get(physical).ok_or_else(|| {
                        BuildError::Invalid(format!(
                            "{c}: row {physical} of fragment {fid} is past its file"
                        ))
                    })?;
                    o.push(objects.id(data_dir.clone().join(path.as_str()).as_ref()));
                    off.push(start);
                    len.push(l);
                }
                fields.extend(location_fields(c));
                cols.push(Arc::new(UInt32Array::from(o)));
                cols.push(Arc::new(UInt64Array::from(off)));
                cols.push(Arc::new(UInt32Array::from(len)));
                continue;
            }
            let d = batch.column_by_name(c).unwrap().as_struct();
            let kind = d
                .column_by_name("kind")
                .ok_or_else(|| BuildError::Invalid(format!("{c} is not a blob v2 column")))?
                .as_primitive::<UInt8Type>();
            let pos = d
                .column_by_name("position")
                .unwrap()
                .as_primitive::<UInt64Type>();
            let size = d
                .column_by_name("size")
                .unwrap()
                .as_primitive::<UInt64Type>();
            let bid = d
                .column_by_name("blob_id")
                .unwrap()
                .as_primitive::<UInt32Type>();
            let (mut o, mut off, mut len) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            let mut fallback: Vec<(usize, u64)> = Vec::new();
            for i in 0..n {
                let a = ra.value(i);
                let file = &file_of[&(a >> 32)][ci];
                let key = file.strip_suffix(".lance").unwrap_or(file);
                let sz = size.value(i);
                if sz > u32::MAX as u64 {
                    return Err(BuildError::Invalid(format!(
                        "{c} value of {sz} bytes exceeds the 4 GiB per-blob limit"
                    )));
                }
                let local = !file.is_empty();
                let (obj, start) = match kind.value(i) {
                    k if local && k == BlobKind::Inline as u8 => (
                        data_dir.clone().join(file.as_str()).to_string(),
                        pos.value(i),
                    ),
                    k if local && k == BlobKind::Packed as u8 => (
                        blob_path(&data_dir, key, bid.value(i)).to_string(),
                        pos.value(i),
                    ),
                    k if local && k == BlobKind::Dedicated as u8 => {
                        (blob_path(&data_dir, key, bid.value(i)).to_string(), 0)
                    }
                    _ => {
                        fallback.push((i, a));
                        (String::new(), 0)
                    }
                };
                o.push(objects.id(&obj));
                off.push(start);
                len.push(sz as u32);
            }
            if !fallback.is_empty() {
                let addrs: Vec<u64> = fallback.iter().map(|f| f.1).collect();
                let files = ds.take_blobs_by_addresses(&addrs, c.as_str()).await?;
                for ((i, _), f) in fallback.iter().zip(files) {
                    let f = f.ok_or_else(|| BuildError::Invalid(format!("null {c} value")))?;
                    o[*i] = objects.id(f.data_path().as_ref());
                    off[*i] = f.position();
                    len[*i] = f.size() as u32;
                }
                stats.fallback_rows += fallback.len() as u64;
            }
            fields.extend(location_fields(c));
            cols.push(Arc::new(UInt32Array::from(o)));
            cols.push(Arc::new(UInt64Array::from(off)));
            cols.push(Arc::new(UInt32Array::from(len)));
        }
        if has_deletions {
            fields.push(Field::new("row_addr", DataType::UInt64, false));
            cols.push(Arc::new(ra.clone()));
        }
        for c in &opts.columns {
            let a = batch
                .column_by_name(c)
                .ok_or_else(|| BuildError::Invalid(format!("no column {c}")))?;
            let f = batch.schema().field_with_name(c)?.clone();
            fields.push(f);
            cols.push(a.clone());
        }
        let schema = Arc::new(Schema::new(fields));
        let out_batch = RecordBatch::try_new(schema.clone(), cols)?;
        if writer.is_none() {
            writer = Some(ManifestWriter::create(out, schema)?);
        }
        writer.as_mut().unwrap().write(&out_batch)?;
        row += n as u64;
    }
    let writer = writer.ok_or_else(|| BuildError::Invalid("dataset is empty".into()))?;
    stats.rows = writer.rows();
    stats.objects = objects.paths.len();
    stats.fragments = fragments.len();
    let meta = Meta {
        format_version: forebay_manifest::FORMAT_VERSION,
        dataset_uri: opts.uri.to_string(),
        dataset_version: stats.dataset_version,
        blob_columns: opts.blob_columns.clone(),
        scalar_columns: opts.columns.clone(),
        rows: 0,
        builder: concat!(
            "forebay-lance ",
            env!("CARGO_PKG_VERSION"),
            " (lance 14.0.3)"
        )
        .into(),
    };
    writer.finish(&objects.paths, &fragments, meta)?;
    stats.scan_s = t.elapsed().as_secs_f64();
    stats.bytes = std::fs::read_dir(out)
        .map(|d| {
            d.flatten()
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0);
    Ok(stats)
}
