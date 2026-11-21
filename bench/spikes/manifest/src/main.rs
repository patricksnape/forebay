//! Prototype manifest builder: Lance dataset -> compact Arrow IPC manifest of
//! (row_addr, object, offset, len, kind, <scalar columns>) per row, for the engine's own IO.
//!
//! Two strategies, to profile against each other:
//!   take  : scan scalars + row addresses, then Dataset::take_blobs_by_addresses (Lance resolves locations)
//!   local : one scan including blob descriptors, resolve paths locally with lance_core::utils::blob::blob_path;
//!           kinds other than inline/packed/dedicated fall back to take_blobs_by_addresses.
use anyhow::{Context, Result, bail};
use arrow::array::{
    Array, ArrayRef, AsArray, DictionaryArray, RecordBatch, StringArray, UInt8Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema, UInt8Type, UInt32Type, UInt64Type};
use arrow::ipc::writer::FileWriter;
use clap::{Parser, Subcommand, ValueEnum};
use futures::{StreamExt, TryStreamExt, stream};
use lance::dataset::{Dataset, builder::DatasetBuilder};
use lance_core::datatypes::BlobKind;
use lance_core::utils::blob::blob_path;
use object_store::{ObjectStoreExt, aws::AmazonS3Builder, path::Path};
use rand::seq::IndexedRandom;
use std::{collections::HashMap, fs::File, sync::Arc, time::Instant};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Strategy { Take, Local }

#[derive(Subcommand)]
enum Cmd {
    Build {
        #[arg(long)] uri: String,
        #[arg(long, default_value = "payload")] blob_column: String,
        /// Extra scalar columns to carry into the manifest (planner metadata).
        #[arg(long, value_delimiter = ',')] columns: Vec<String>,
        #[arg(long)] version: Option<u64>,
        #[arg(long, value_enum, default_value = "local")] strategy: Strategy,
        /// Rows per take_blobs call / scan batch.
        #[arg(long, default_value_t = 8192)] chunk: usize,
        /// Concurrent take_blobs calls.
        #[arg(long, default_value_t = 8)] conc: usize,
        #[arg(long)] out: String,
    },
    /// Check random manifest rows: raw ranged GET of (object, offset, len) == Lance BlobFile::read().
    Verify {
        #[arg(long)] uri: String,
        #[arg(long, default_value = "payload")] blob_column: String,
        #[arg(long)] manifest: String,
        #[arg(long, default_value_t = 16)] samples: usize,
    },
}

fn storage_options() -> HashMap<String, String> {
    [("aws_endpoint", "http://localhost:9000"), ("aws_access_key_id", "spike"), ("aws_secret_access_key", "spikespike"),
     ("aws_region", "us-east-1"), ("allow_http", "true")]
        .into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1024.0))
        .unwrap_or(0.0)
}

struct Phase(Instant);
impl Phase {
    fn new() -> Self { Phase(Instant::now()) }
    fn lap(&mut self, name: &str) { println!("  {name:<28} {:>9.1} ms   peak RSS {:>7.1} MB", self.0.elapsed().as_secs_f64() * 1e3, peak_rss_mb()); self.0 = Instant::now(); }
}

/// Location columns being accumulated.
#[derive(Default)]
struct Locs { addr: Vec<u64>, obj: Vec<u32>, off: Vec<u64>, len: Vec<u64>, kind: Vec<u8>, objects: Vec<String>, obj_ix: HashMap<String, u32> }
impl Locs {
    fn push(&mut self, addr: u64, object: &str, off: u64, len: u64, kind: u8) {
        let ix = match self.obj_ix.get(object) { Some(&i) => i, None => {
            let i = self.objects.len() as u32; self.objects.push(object.to_string()); self.obj_ix.insert(object.to_string(), i); i } };
        self.addr.push(addr); self.obj.push(ix); self.off.push(off); self.len.push(len); self.kind.push(kind);
    }
}

async fn open(uri: &str, version: Option<u64>) -> Result<Arc<Dataset>> {
    let mut b = DatasetBuilder::from_uri(uri).with_storage_options(storage_options());
    if let Some(v) = version { b = b.with_version(v); }
    Ok(Arc::new(b.load().await?))
}

async fn take_resolve(ds: &Arc<Dataset>, col: &str, addrs: &[u64], chunk: usize, conc: usize, locs: &mut Locs) -> Result<()> {
    let chunks: Vec<&[u64]> = addrs.chunks(chunk).collect();
    let results: Vec<(usize, Vec<_>)> = stream::iter(chunks.iter().enumerate())
        .map(|(i, c)| { let ds = ds.clone(); async move { Ok::<_, anyhow::Error>((i, ds.take_blobs_by_addresses(c, col).await?)) } })
        .buffer_unordered(conc).try_collect().await?;
    let mut results = results; results.sort_by_key(|(i, _)| *i);
    for ((_, files), c) in results.into_iter().zip(chunks) {
        if files.len() != c.len() { bail!("take_blobs returned {} for {} addrs (nulls?)", files.len(), c.len()); }
        for (f, &a) in files.iter().zip(c) {
            let f = f.as_ref().context("null blob")?;
            locs.push(a, f.data_path().as_ref(), f.position(), f.size(), f.kind() as u8);
        }
    }
    Ok(())
}

async fn build(uri: &str, col: &str, columns: &[String], version: Option<u64>, strategy: Strategy, chunk: usize, conc: usize, out: &str) -> Result<()> {
    let mut ph = Phase::new();
    let ds = open(uri, version).await?;
    ph.lap("open");
    let n = ds.count_rows(None).await?;
    let frags = ds.manifest().fragments.clone();
    println!("  rows={n} fragments={} version={}", frags.len(), ds.version().version);

    // Which data file holds the blob column, per fragment (for local resolution).
    let blob_field_id = ds.schema().field(col).context("no such blob column")?.id;
    let data_dir: Path = ds.data_dir();
    let mut frag_file: HashMap<u64, String> = HashMap::new();
    for f in frags.iter() {
        let df = f.files.iter().find(|d| d.fields.contains(&blob_field_id)).context("no data file for blob field")?;
        if df.base_id.is_some() { bail!("multi-base datasets not handled in prototype"); }
        frag_file.insert(f.id, df.path.clone());
    }

    let mut proj: Vec<String> = columns.to_vec();
    if strategy == Strategy::Local { proj.push(col.to_string()); }
    let mut scan = ds.scan();
    scan.project(&proj)?.with_row_address().batch_size(chunk).scan_in_order(true);
    let mut stream = scan.try_into_stream().await?;
    let mut locs = Locs::default();
    let mut scalars: Vec<RecordBatch> = Vec::new();
    let mut addrs: Vec<u64> = Vec::new();
    let mut fallback: Vec<u64> = Vec::new();
    while let Some(b) = stream.try_next().await? {
        let ra = b.column_by_name("_rowaddr").context("no _rowaddr")?.as_primitive::<UInt64Type>().clone();
        if strategy == Strategy::Local {
            let d = b.column_by_name(col).unwrap().as_struct();
            let kinds = d.column_by_name("kind").unwrap().as_primitive::<UInt8Type>();
            let pos = d.column_by_name("position").unwrap().as_primitive::<UInt64Type>();
            let size = d.column_by_name("size").unwrap().as_primitive::<UInt64Type>();
            let bid = d.column_by_name("blob_id").unwrap().as_primitive::<UInt32Type>();
            for i in 0..b.num_rows() {
                let a = ra.value(i);
                let file = &frag_file[&(a >> 32)];
                let key = file.strip_suffix(".lance").unwrap();
                match kinds.value(i) {
                    k if k == BlobKind::Inline as u8 => locs.push(a, data_dir.clone().join(file.as_str()).as_ref(), pos.value(i), size.value(i), k),
                    k if k == BlobKind::Packed as u8 => locs.push(a, blob_path(&data_dir, key, bid.value(i)).as_ref(), pos.value(i), size.value(i), k),
                    k if k == BlobKind::Dedicated as u8 => locs.push(a, blob_path(&data_dir, key, bid.value(i)).as_ref(), 0, size.value(i), k),
                    _ => fallback.push(a),
                }
            }
        } else {
            addrs.extend(ra.values().iter().copied());
        }
        let keep: Vec<usize> = (0..b.num_columns()).filter(|&i| columns.iter().any(|c| c == b.schema().field(i).name())).collect();
        scalars.push(b.project(&keep)?);
    }
    ph.lap(if strategy == Strategy::Local { "scan scalars+descriptors" } else { "scan scalars+rowaddr" });

    if strategy == Strategy::Take {
        take_resolve(&ds, col, &addrs, chunk, conc, &mut locs).await?;
        ph.lap("take_blobs_by_addresses");
    } else if !fallback.is_empty() {
        println!("  {} rows need Lance fallback (external/managed)", fallback.len());
        bail!("fallback rows present; ordering merge not implemented in prototype");
    }

    // Write manifest: location columns + carried scalars, one IPC file.
    let keys = UInt32Array::from(std::mem::take(&mut locs.obj));
    let dict = DictionaryArray::<UInt32Type>::try_new(keys, Arc::new(StringArray::from(locs.objects.clone())) as ArrayRef)?;
    let scal = arrow::compute::concat_batches(&scalars[0].schema(), &scalars)?;
    let mut fields = vec![
        Field::new("row_addr", DataType::UInt64, false),
        Field::new("object", dict.data_type().clone(), false),
        Field::new("offset", DataType::UInt64, false),
        Field::new("len", DataType::UInt64, false),
        Field::new("kind", DataType::UInt8, false),
    ];
    fields.extend(scal.schema().fields().iter().map(|f| f.as_ref().clone()));
    let mut cols: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(std::mem::take(&mut locs.addr))), Arc::new(dict),
        Arc::new(UInt64Array::from(std::mem::take(&mut locs.off))), Arc::new(UInt64Array::from(std::mem::take(&mut locs.len))),
        Arc::new(UInt8Array::from(std::mem::take(&mut locs.kind))),
    ];
    cols.extend(scal.columns().iter().cloned());
    let schema = Arc::new(Schema::new(fields).with_metadata(HashMap::from([
        ("dataset_uri".into(), uri.into()), ("dataset_version".into(), ds.version().version.to_string()),
        ("blob_column".into(), col.into()), ("lance_crate".into(), "14.0.3".into())])));
    let batch = RecordBatch::try_new(schema.clone(), cols)?;
    let mut w = FileWriter::try_new(File::create(out)?, &schema)?;
    w.write(&batch)?; w.finish()?;
    ph.lap("write manifest");
    let bytes = std::fs::metadata(out)?.len();
    println!("  manifest: {} rows, {} objects, {:.2} MB ({:.1} B/row)", batch.num_rows(), locs.objects.len(), bytes as f64 / 1e6, bytes as f64 / batch.num_rows() as f64);
    Ok(())
}

async fn verify(uri: &str, col: &str, manifest: &str, samples: usize) -> Result<()> {
    let r = arrow::ipc::reader::FileReader::try_new(File::open(manifest)?, None)?;
    let batches: Vec<RecordBatch> = r.collect::<Result<_, _>>()?;
    let b = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    let addr = b.column(0).as_primitive::<UInt64Type>();
    let obj = b.column(1).as_dictionary::<UInt32Type>();
    let names = obj.values().as_string::<i32>();
    let off = b.column(2).as_primitive::<UInt64Type>();
    let len = b.column(3).as_primitive::<UInt64Type>();
    let ds = open(uri, None).await?;
    let bucket = uri.trim_start_matches("s3://").split('/').next().unwrap();
    let s3 = AmazonS3Builder::new().with_endpoint("http://localhost:9000").with_allow_http(true).with_bucket_name(bucket)
        .with_region("us-east-1").with_access_key_id("spike").with_secret_access_key("spikespike").build()?;
    let rows: Vec<usize> = (0..b.num_rows()).collect::<Vec<_>>().choose_multiple(&mut rand::rng(), samples).copied().collect();
    let mut ok = 0;
    for i in rows {
        let name = names.value(obj.keys().value(i) as usize);
        let raw = s3.get_range(&Path::from(name), off.value(i)..off.value(i) + len.value(i)).await?;
        let want = ds.take_blobs_by_addresses(&[addr.value(i)], col).await?.remove(0).unwrap().read().await?;
        ok += (raw == want) as usize;
    }
    println!("verify: {ok}/{samples} rows byte-identical");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Build { uri, blob_column, columns, version, strategy, chunk, conc, out } =>
            build(&uri, &blob_column, &columns, version, strategy, chunk, conc, &out).await,
        Cmd::Verify { uri, blob_column, manifest, samples } => verify(&uri, &blob_column, &manifest, samples).await,
    }
}
